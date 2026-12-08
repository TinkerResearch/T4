//! Host, GPU and optional NVML telemetry.
//!
//! CUDA discovery always goes through `t4-cuda` (the same path the trainer
//! uses). Utilisation, VRAM-in-use and temperature are *optional*: they come
//! from NVML when the vendor library is present. When it is not, the fields
//! stay `None` so the UI can say "unavailable" instead of inventing zeros.

use std::ffi::{c_char, c_void};
use std::sync::OnceLock;

use libloading::Library;
use t4_studio_api::{GpuInfo, SystemInfo};

use crate::settings;
use crate::util;

#[derive(Debug, Clone, Copy, Default)]
pub struct NvmlSample {
    pub used_memory: Option<u64>,
    pub free_memory: Option<u64>,
    pub utilization_percent: Option<f32>,
    pub temperature_c: Option<f32>,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct NvmlMemory {
    total: u64,
    free: u64,
    used: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct NvmlUtilization {
    gpu: u32,
    memory: u32,
}

type NvmlInit = unsafe extern "C" fn() -> i32;
type NvmlShutdown = unsafe extern "C" fn() -> i32;
type NvmlGetCount = unsafe extern "C" fn(*mut u32) -> i32;
type NvmlGetHandle = unsafe extern "C" fn(u32, *mut *mut c_void) -> i32;
type NvmlGetName = unsafe extern "C" fn(*mut c_void, *mut c_char, u32) -> i32;
type NvmlGetMemory = unsafe extern "C" fn(*mut c_void, *mut NvmlMemory) -> i32;
type NvmlGetUtilization = unsafe extern "C" fn(*mut c_void, *mut NvmlUtilization) -> i32;
type NvmlGetTemperature = unsafe extern "C" fn(*mut c_void, u32, *mut u32) -> i32;

struct Nvml {
    _lib: Library,
    shutdown: NvmlShutdown,
    get_count: NvmlGetCount,
    get_handle: NvmlGetHandle,
    get_name: NvmlGetName,
    get_memory: NvmlGetMemory,
    get_utilization: NvmlGetUtilization,
    get_temperature: NvmlGetTemperature,
}

impl Nvml {
    fn load() -> Option<Self> {
        let candidates: &[&str] = if cfg!(target_os = "windows") {
            &["nvml.dll"]
        } else if cfg!(target_os = "macos") {
            &["libnvidia-ml.dylib"]
        } else {
            &["libnvidia-ml.so.1", "libnvidia-ml.so"]
        };
        let lib = candidates
            .iter()
            .find_map(|name| unsafe { Library::new(name).ok() })?;
        unsafe {
            let init: NvmlInit = *lib.get(b"nvmlInit_v2\0").ok()?;
            if init() != 0 {
                return None;
            }
            let shutdown: NvmlShutdown = *lib.get(b"nvmlShutdown\0").ok()?;
            let get_count: NvmlGetCount = *lib.get(b"nvmlDeviceGetCount_v2\0").ok()?;
            let get_handle: NvmlGetHandle = *lib.get(b"nvmlDeviceGetHandleByIndex_v2\0").ok()?;
            let get_name: NvmlGetName = *lib.get(b"nvmlDeviceGetName\0").ok()?;
            let get_memory: NvmlGetMemory = *lib.get(b"nvmlDeviceGetMemoryInfo\0").ok()?;
            let get_utilization: NvmlGetUtilization =
                *lib.get(b"nvmlDeviceGetUtilizationRates\0").ok()?;
            let get_temperature: NvmlGetTemperature =
                *lib.get(b"nvmlDeviceGetTemperature\0").ok()?;
            Some(Self {
                _lib: lib,
                shutdown,
                get_count,
                get_handle,
                get_name,
                get_memory,
                get_utilization,
                get_temperature,
            })
        }
    }

    fn count(&self) -> Option<u32> {
        let mut n = 0u32;
        (unsafe { (self.get_count)(&mut n) } == 0).then_some(n)
    }

    fn handle(&self, index: usize) -> Option<*mut c_void> {
        let mut handle: *mut c_void = std::ptr::null_mut();
        (unsafe { (self.get_handle)(index as u32, &mut handle) } == 0 && !handle.is_null())
            .then_some(handle)
    }

    fn name(&self, index: usize) -> Option<String> {
        let handle = self.handle(index)?;
        let mut buf = [0i8; 96];
        if unsafe { (self.get_name)(handle, buf.as_mut_ptr(), buf.len() as u32) } != 0 {
            return None;
        }
        let len = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
        let bytes: Vec<u8> = buf[..len].iter().map(|&c| c as u8).collect();
        Some(String::from_utf8_lossy(&bytes).into_owned())
    }

    fn sample(&self, index: usize) -> NvmlSample {
        let Some(handle) = self.handle(index) else {
            return NvmlSample::default();
        };
        let mut out = NvmlSample::default();
        let mut mem = NvmlMemory::default();
        if unsafe { (self.get_memory)(handle, &mut mem) } == 0 {
            out.used_memory = Some(mem.used);
            out.free_memory = Some(mem.free);
        }
        let mut util = NvmlUtilization::default();
        if unsafe { (self.get_utilization)(handle, &mut util) } == 0 {
            out.utilization_percent = Some(util.gpu as f32);
        }
        let mut temp = 0u32;
        // 0 = NVML_TEMPERATURE_GPU
        if unsafe { (self.get_temperature)(handle, 0, &mut temp) } == 0 {
            out.temperature_c = Some(temp as f32);
        }
        out
    }
}

impl Drop for Nvml {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.shutdown)();
        }
    }
}

static NVML: OnceLock<Option<Nvml>> = OnceLock::new();

fn nvml() -> Option<&'static Nvml> {
    NVML.get_or_init(Nvml::load).as_ref()
}

/// Live sample for the device at `index`, if NVML can report it.
pub fn sample_gpu(index: usize) -> NvmlSample {
    nvml().map(|n| n.sample(index)).unwrap_or_default()
}

fn nvml_names() -> Vec<String> {
    let Some(n) = nvml() else {
        return Vec::new();
    };
    let count = n.count().unwrap_or(0);
    (0..count as usize).filter_map(|i| n.name(i)).collect()
}

pub fn gpu_info() -> (bool, Option<String>, Vec<GpuInfo>) {
    let names = nvml_names();
    match t4_cuda::enumerate_devices() {
        Ok(devices) => {
            let out = devices
                .iter()
                .map(|d| {
                    let sample = sample_gpu(d.index);
                    GpuInfo {
                        index: d.index,
                        name: d.name.clone(),
                        capability: d.capability().describe().to_string(),
                        total_memory: d.total_memory,
                        used_memory: sample.used_memory,
                        free_memory: sample.free_memory,
                        utilization_percent: sample.utilization_percent,
                        temperature_c: sample.temperature_c,
                        source: "cuda".into(),
                    }
                })
                .collect();
            (true, None, out)
        }
        Err(e) => {
            let error = e.to_string();
            if names.is_empty() {
                (false, Some(error), Vec::new())
            } else {
                let out = names
                    .iter()
                    .enumerate()
                    .map(|(index, name)| {
                        let sample = sample_gpu(index);
                        GpuInfo {
                            index,
                            name: name.clone(),
                            capability: "unknown".into(),
                            total_memory: sample.used_memory.unwrap_or(0)
                                + sample.free_memory.unwrap_or(0),
                            used_memory: sample.used_memory,
                            free_memory: sample.free_memory,
                            utilization_percent: sample.utilization_percent,
                            temperature_c: sample.temperature_c,
                            source: "nvml".into(),
                        }
                    })
                    .collect();
                (false, Some(error), out)
            }
        }
    }
}

pub fn system_info() -> SystemInfo {
    let (cuda_available, cuda_error, devices) = gpu_info();
    let (total_ram, available_ram) = memory_info();
    SystemInfo {
        t4_version: env!("CARGO_PKG_VERSION").to_string(),
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
        cpu_model: cpu_model(),
        cpu_threads: std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1),
        total_ram,
        available_ram,
        process_rss: t4_trainer::process_rss_bytes(),
        cuda_available,
        cuda_error,
        devices,
        data_dir: settings::data_dir().to_string_lossy().into_owned(),
    }
}

fn cpu_model() -> Option<String> {
    #[cfg(target_os = "linux")]
    {
        let raw = std::fs::read_to_string("/proc/cpuinfo").ok()?;
        raw.lines()
            .find_map(|line| line.strip_prefix("model name"))
            .and_then(|rest| rest.split_once(':'))
            .map(|(_, v)| v.trim().to_string())
    }
    #[cfg(target_os = "macos")]
    {
        let out = std::process::Command::new("sysctl")
            .args(["-n", "machdep.cpu.brand_string"])
            .output()
            .ok()?;
        let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
        (!s.is_empty()).then_some(s)
    }
    #[cfg(target_os = "windows")]
    {
        std::env::var("PROCESSOR_IDENTIFIER").ok()
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
    {
        None
    }
}

fn memory_info() -> (Option<u64>, Option<u64>) {
    #[cfg(target_os = "linux")]
    {
        let Ok(raw) = std::fs::read_to_string("/proc/meminfo") else {
            return (None, None);
        };
        let get = |key: &str| {
            raw.lines()
                .find(|l| l.starts_with(key))
                .and_then(|l| l.split_whitespace().nth(1))
                .and_then(|v| v.parse::<u64>().ok())
                .map(|kb| kb * 1024)
        };
        (get("MemTotal:"), get("MemAvailable:"))
    }
    #[cfg(target_os = "macos")]
    {
        let total = std::process::Command::new("sysctl")
            .args(["-n", "hw.memsize"])
            .output()
            .ok()
            .and_then(|o| {
                String::from_utf8_lossy(&o.stdout)
                    .trim()
                    .parse::<u64>()
                    .ok()
            });
        (total, None)
    }
    #[cfg(target_os = "windows")]
    {
        use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
        // The Win32 struct is plain old data; zero is a valid initial state.
        let mut status: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
        status.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
        let ok = unsafe { GlobalMemoryStatusEx(&mut status) } != 0;
        if ok {
            (Some(status.ullTotalPhys), Some(status.ullAvailPhys))
        } else {
            (None, None)
        }
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
    {
        (None, None)
    }
}

/// Machine-readable report used by the self-test and support bundles.
pub fn report() -> String {
    let info = system_info();
    let mut out = format!(
        "T4 Studio {} on {} {}\nCPU: {} ({} threads)\nRAM: {} / {}\nCUDA: {}",
        info.t4_version,
        info.os,
        info.arch,
        info.cpu_model.as_deref().unwrap_or("unknown"),
        info.cpu_threads,
        info.available_ram
            .map(util::human_bytes)
            .unwrap_or_else(|| "?".into()),
        info.total_ram
            .map(util::human_bytes)
            .unwrap_or_else(|| "?".into()),
        if info.cuda_available {
            "available"
        } else {
            info.cuda_error.as_deref().unwrap_or("unavailable")
        }
    );
    for gpu in &info.devices {
        out.push_str(&format!(
            "\nGPU {}: {} ({}, {}) util {}, temp {}",
            gpu.index,
            gpu.name,
            gpu.capability,
            util::human_bytes(gpu.total_memory),
            gpu.utilization_percent
                .map(|v| format!("{v:.0}%"))
                .unwrap_or_else(|| "n/a".into()),
            gpu.temperature_c
                .map(|v| format!("{v:.0}C"))
                .unwrap_or_else(|| "n/a".into())
        ));
    }
    out
}

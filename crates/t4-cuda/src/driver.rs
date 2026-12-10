//! Raw CUDA Driver API bindings, loaded dynamically at runtime.
//!
//! No CUDA headers or toolkit are required to build this crate. The
//! platform driver library (`nvcuda.dll`, `libcuda.dylib`, `libcuda.so.1`)
//! is opened with `libloading`, which maps to `LoadLibrary` on Windows and
//! `dlopen` elsewhere. Symbols are resolved lazily; versioned names
//! (`cuXxx_v2`) are preferred with the plain names as fallback.

use std::ffi::{c_char, c_int, c_void, CStr};
use std::sync::OnceLock;

use libloading::Library;
use t4_core::{Error, Result};

// CUDA Driver API types (from cuda.h, ABI-stable).
pub(crate) type CUresult = u32;
pub(crate) type CUdevice = u32;
pub(crate) type CUcontext = *mut c_void;
pub(crate) type CUdeviceptr = u64;
pub(crate) type CUstream = *mut c_void;
pub(crate) type CUevent = *mut c_void;

/// CUDA_SUCCESS.
const CU_SUCCESS: CUresult = 0;
/// CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR.
const CU_ATTR_CC_MAJOR: c_int = 75;
/// CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR.
const CU_ATTR_CC_MINOR: c_int = 76;

/// The resolved driver function table.
#[allow(non_snake_case)]
pub(crate) struct Driver {
    _lib: usize, // leaked Library kept alive for the process lifetime
    pub cu_init: unsafe extern "system" fn(flags: u32) -> CUresult,
    pub cu_device_get_count: unsafe extern "system" fn(count: *mut c_int) -> CUresult,
    pub cu_device_get: unsafe extern "system" fn(dev: *mut CUdevice, ordinal: c_int) -> CUresult,
    pub cu_device_get_name:
        unsafe extern "system" fn(name: *mut c_char, len: c_int, dev: CUdevice) -> CUresult,
    pub cu_device_get_attribute:
        unsafe extern "system" fn(value: *mut c_int, attr: c_int, dev: CUdevice) -> CUresult,
    pub cu_device_total_mem:
        unsafe extern "system" fn(bytes: *mut usize, dev: CUdevice) -> CUresult,
    pub cu_ctx_create:
        unsafe extern "system" fn(ctx: *mut CUcontext, flags: u32, dev: CUdevice) -> CUresult,
    pub cu_ctx_set_current: unsafe extern "system" fn(ctx: CUcontext) -> CUresult,
    pub cu_ctx_destroy: unsafe extern "system" fn(ctx: CUcontext) -> CUresult,
    pub cu_mem_get_info: unsafe extern "system" fn(free: *mut usize, total: *mut usize) -> CUresult,
    pub cu_mem_alloc: unsafe extern "system" fn(ptr: *mut CUdeviceptr, bytes: usize) -> CUresult,
    pub cu_mem_free: unsafe extern "system" fn(ptr: CUdeviceptr) -> CUresult,
    pub cu_memcpy_htod:
        unsafe extern "system" fn(dst: CUdeviceptr, src: *const c_void, bytes: usize) -> CUresult,
    pub cu_memcpy_dtoh:
        unsafe extern "system" fn(dst: *mut c_void, src: CUdeviceptr, bytes: usize) -> CUresult,
    pub cu_memcpy_dtod:
        unsafe extern "system" fn(dst: CUdeviceptr, src: CUdeviceptr, bytes: usize) -> CUresult,
    pub cu_memset_d32:
        unsafe extern "system" fn(dst: CUdeviceptr, value: u32, count: usize) -> CUresult,
    pub cu_mem_alloc_host:
        unsafe extern "system" fn(ptr: *mut *mut c_void, bytes: usize) -> CUresult,
    pub cu_mem_free_host: unsafe extern "system" fn(ptr: *mut c_void) -> CUresult,
    pub cu_ctx_synchronize: unsafe extern "system" fn() -> CUresult,
    pub cu_stream_create: unsafe extern "system" fn(stream: *mut CUstream, flags: u32) -> CUresult,
    pub cu_stream_destroy: unsafe extern "system" fn(stream: CUstream) -> CUresult,
    pub cu_stream_synchronize: unsafe extern "system" fn(stream: CUstream) -> CUresult,
    pub cu_event_create: unsafe extern "system" fn(event: *mut CUevent, flags: u32) -> CUresult,
    pub cu_event_record: unsafe extern "system" fn(event: CUevent, stream: CUstream) -> CUresult,
    pub cu_event_synchronize: unsafe extern "system" fn(event: CUevent) -> CUresult,
    pub cu_event_destroy: unsafe extern "system" fn(event: CUevent) -> CUresult,
    pub cu_event_elapsed_time:
        unsafe extern "system" fn(ms: *mut f32, start: CUevent, end: CUevent) -> CUresult,
    pub cu_get_error_string:
        unsafe extern "system" fn(err: CUresult, msg: *mut *const c_char) -> CUresult,
}

static DRIVER: OnceLock<Driver> = OnceLock::new();

fn candidate_libraries() -> &'static [&'static str] {
    #[cfg(target_os = "windows")]
    {
        &["nvcuda.dll"]
    }
    #[cfg(target_os = "macos")]
    {
        &["libcuda.dylib", "/usr/local/cuda/lib/libcuda.dylib"]
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        &["libcuda.so.1", "libcuda.so"]
    }
}

/// Load the platform CUDA driver library and resolve every symbol.
fn load_driver() -> Result<Driver> {
    let mut last_err = String::new();
    let mut library = None;
    for name in candidate_libraries() {
        match unsafe { Library::new(name) } {
            Ok(lib) => {
                library = Some(lib);
                break;
            }
            Err(e) => last_err = format!("{name}: {e}"),
        }
    }
    let Some(library) = library else {
        return Err(Error::Cuda(format!(
            "NVIDIA CUDA driver library not found ({last_err}). \
             Install the NVIDIA driver, or use T4's CPU backend (this machine \
             currently has no usable CUDA driver)."
        )));
    };
    // The driver stays loaded for the whole process; leaking the handle
    // keeps the function pointers valid and makes the table Sync.
    let lib: &'static Library = Box::leak(Box::new(library));

    macro_rules! sym {
        ($ty:ty, $first:literal $(, $rest:literal)*) => {{
            let mut fp: Option<$ty> = None;
            if let Ok(s) = unsafe { lib.get::<$ty>(concat!($first, "\0").as_bytes()) } {
                fp = Some(*s);
            }
            $(
                if fp.is_none() {
                    if let Ok(s) = unsafe { lib.get::<$ty>(concat!($rest, "\0").as_bytes()) } {
                        fp = Some(*s);
                    }
                }
            )*
            fp.ok_or_else(|| {
                Error::Cuda(format!(
                    "CUDA driver symbol '{}' not found in libcuda — driver too old?",
                    $first
                ))
            })?
        }};
    }

    Ok(Driver {
        _lib: lib as *const Library as usize,
        cu_init: sym!(unsafe extern "system" fn(u32) -> CUresult, "cuInit"),
        cu_device_get_count: sym!(
            unsafe extern "system" fn(*mut c_int) -> CUresult,
            "cuDeviceGetCount"
        ),
        cu_device_get: sym!(
            unsafe extern "system" fn(*mut CUdevice, c_int) -> CUresult,
            "cuDeviceGet"
        ),
        cu_device_get_name: sym!(
            unsafe extern "system" fn(*mut c_char, c_int, CUdevice) -> CUresult,
            "cuDeviceGetName"
        ),
        cu_device_get_attribute: sym!(
            unsafe extern "system" fn(*mut c_int, c_int, CUdevice) -> CUresult,
            "cuDeviceGetAttribute"
        ),
        cu_device_total_mem: sym!(
            unsafe extern "system" fn(*mut usize, CUdevice) -> CUresult,
            "cuDeviceTotalMem_v2",
            "cuDeviceTotalMem"
        ),
        cu_ctx_create: sym!(
            unsafe extern "system" fn(*mut CUcontext, u32, CUdevice) -> CUresult,
            "cuCtxCreate_v2",
            "cuCtxCreate"
        ),
        cu_ctx_set_current: sym!(
            unsafe extern "system" fn(CUcontext) -> CUresult,
            "cuCtxSetCurrent"
        ),
        cu_ctx_destroy: sym!(
            unsafe extern "system" fn(CUcontext) -> CUresult,
            "cuCtxDestroy_v2",
            "cuCtxDestroy"
        ),
        cu_mem_get_info: sym!(
            unsafe extern "system" fn(*mut usize, *mut usize) -> CUresult,
            "cuMemGetInfo_v2",
            "cuMemGetInfo"
        ),
        cu_mem_alloc: sym!(
            unsafe extern "system" fn(*mut CUdeviceptr, usize) -> CUresult,
            "cuMemAlloc_v2",
            "cuMemAlloc"
        ),
        cu_mem_free: sym!(
            unsafe extern "system" fn(CUdeviceptr) -> CUresult,
            "cuMemFree_v2",
            "cuMemFree"
        ),
        cu_memcpy_htod: sym!(
            unsafe extern "system" fn(CUdeviceptr, *const c_void, usize) -> CUresult,
            "cuMemcpyHtoD_v2",
            "cuMemcpyHtoD"
        ),
        cu_memcpy_dtoh: sym!(
            unsafe extern "system" fn(*mut c_void, CUdeviceptr, usize) -> CUresult,
            "cuMemcpyDtoH_v2",
            "cuMemcpyDtoH"
        ),
        cu_memcpy_dtod: sym!(
            unsafe extern "system" fn(CUdeviceptr, CUdeviceptr, usize) -> CUresult,
            "cuMemcpyDtoD_v2",
            "cuMemcpyDtoD"
        ),
        cu_memset_d32: sym!(
            unsafe extern "system" fn(CUdeviceptr, u32, usize) -> CUresult,
            "cuMemsetD32_v2",
            "cuMemsetD32"
        ),
        cu_mem_alloc_host: sym!(
            unsafe extern "system" fn(*mut *mut c_void, usize) -> CUresult,
            "cuMemAllocHost_v2",
            "cuMemAllocHost"
        ),
        cu_mem_free_host: sym!(
            unsafe extern "system" fn(*mut c_void) -> CUresult,
            "cuMemFreeHost"
        ),
        cu_ctx_synchronize: sym!(unsafe extern "system" fn() -> CUresult, "cuCtxSynchronize"),
        cu_stream_create: sym!(
            unsafe extern "system" fn(*mut CUstream, u32) -> CUresult,
            "cuStreamCreate"
        ),
        cu_stream_destroy: sym!(
            unsafe extern "system" fn(CUstream) -> CUresult,
            "cuStreamDestroy"
        ),
        cu_stream_synchronize: sym!(
            unsafe extern "system" fn(CUstream) -> CUresult,
            "cuStreamSynchronize"
        ),
        cu_event_create: sym!(
            unsafe extern "system" fn(*mut CUevent, u32) -> CUresult,
            "cuEventCreate"
        ),
        cu_event_record: sym!(
            unsafe extern "system" fn(CUevent, CUstream) -> CUresult,
            "cuEventRecord"
        ),
        cu_event_synchronize: sym!(
            unsafe extern "system" fn(CUevent) -> CUresult,
            "cuEventSynchronize"
        ),
        cu_event_destroy: sym!(
            unsafe extern "system" fn(CUevent) -> CUresult,
            "cuEventDestroy"
        ),
        cu_event_elapsed_time: sym!(
            unsafe extern "system" fn(*mut f32, CUevent, CUevent) -> CUresult,
            "cuEventElapsedTime"
        ),
        cu_get_error_string: sym!(
            unsafe extern "system" fn(CUresult, *mut *const c_char) -> CUresult,
            "cuGetErrorString"
        ),
    })
}

/// The process-wide driver table (loaded once, never unloaded).
pub(crate) fn driver() -> Result<&'static Driver> {
    if let Some(d) = DRIVER.get() {
        return Ok(d);
    }
    let d = load_driver()?;
    let _ = DRIVER.set(d);
    Ok(DRIVER.get().expect("driver just set"))
}

/// Whether a CUDA driver library could be loaded at all.
pub fn driver_available() -> bool {
    driver().is_ok()
}

/// Translate a CUresult into a readable error.
pub(crate) fn check(res: CUresult) -> Result<()> {
    if res == CU_SUCCESS {
        return Ok(());
    }
    let d = driver();
    let msg = match d {
        Ok(d) => unsafe {
            let mut p: *const c_char = std::ptr::null();
            if (d.cu_get_error_string)(res, &mut p) == CU_SUCCESS && !p.is_null() {
                CStr::from_ptr(p).to_string_lossy().to_string()
            } else {
                format!("CUresult {res}")
            }
        },
        Err(_) => format!("CUresult {res}"),
    };
    Err(Error::Cuda(msg))
}

/// One-time `cuInit`.
pub(crate) fn init_once() -> Result<()> {
    static INIT: OnceLock<std::result::Result<(), String>> = OnceLock::new();
    if let Some(r) = INIT.get() {
        return r.clone().map_err(Error::Cuda);
    }
    let d = driver()?;
    let r = unsafe { check((d.cu_init)(0)) };
    let stored = r.map_err(|e| e.to_string());
    let _ = INIT.set(stored.clone());
    stored.map_err(Error::Cuda)
}

/// Synchronize the calling thread's current CUDA context. Used after
/// every kernel launch to turn asynchronous launch errors into `Error::Cuda`.
pub fn synchronize_current() -> Result<()> {
    let d = driver()?;
    unsafe { check((d.cu_ctx_synchronize)()) }
}

/// Query a device attribute (int).
pub(crate) fn device_attribute(dev: CUdevice, attr: c_int) -> Result<c_int> {
    let d = driver()?;
    let mut v: c_int = 0;
    unsafe { check((d.cu_device_get_attribute)(&mut v, attr, dev))? };
    Ok(v)
}

/// Compute capability of a device.
pub(crate) fn device_cc(dev: CUdevice) -> Result<(u16, u16)> {
    let major = device_attribute(dev, CU_ATTR_CC_MAJOR)?;
    let minor = device_attribute(dev, CU_ATTR_CC_MINOR)?;
    Ok((major as u16, minor as u16))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_driver_reports_clear_error() {
        // On a machine WITH an NVIDIA driver this passes trivially; on a
        // machine without one (like the dev sandbox) we assert the failure
        // is the documented, actionable error.
        match driver() {
            Ok(_) => {}
            Err(e) => {
                let msg = e.to_string();
                assert!(msg.contains("CUDA driver"), "unexpected error: {msg}");
                assert!(
                    msg.contains("Install the NVIDIA driver") || msg.contains("no usable CUDA")
                );
            }
        }
    }

    #[test]
    fn driver_available_matches_driver() {
        assert_eq!(driver_available(), driver().is_ok());
    }
}

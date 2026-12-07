//! CUDA device enumeration and capability checks.

use t4_core::{Device, Error, Result};

use crate::capability::Capability;
use crate::driver::{check, device_cc, driver, init_once, CUdevice};

/// What a T4-visible GPU looks like.
#[derive(Debug, Clone)]
pub struct CudaDeviceInfo {
    /// Index passed to `cuda:0` style device selectors.
    pub index: usize,
    /// Human-readable device name (e.g. "Tesla T4").
    pub name: String,
    /// Compute capability, e.g. (7, 5) for T4, (8, 0) for A100.
    pub cc_major: u16,
    pub cc_minor: u16,
    /// Total VRAM in bytes.
    pub total_memory: u64,
}

impl CudaDeviceInfo {
    /// Capability helper.
    pub fn capability(&self) -> Capability {
        Capability::new(self.cc_major, self.cc_minor)
    }

    /// The `Device` handle for this GPU.
    pub fn device(&self) -> Device {
        Device::Cuda { index: self.index }
    }
}

/// Whether a usable CUDA driver **and** at least one device exist.
///
/// This is the check behind `t4.cuda_available()` in Python. It never
/// panics and never claims a GPU that is not there.
pub fn cuda_available() -> bool {
    device_count().map(|n| n > 0).unwrap_or(false)
}

/// Number of visible CUDA devices (0 when no driver or none attached).
pub fn device_count() -> Result<i32> {
    init_once()?;
    let d = driver()?;
    let mut n: i32 = 0;
    unsafe { check((d.cu_device_get_count)(&mut n))? };
    Ok(n)
}

/// Full info for every visible device.
pub fn enumerate_devices() -> Result<Vec<CudaDeviceInfo>> {
    init_once()?;
    let d = driver()?;
    let n = device_count()?;
    let mut out = Vec::with_capacity(n as usize);
    for i in 0..n {
        let mut dev: CUdevice = 0;
        unsafe { check((d.cu_device_get)(&mut dev, i))? };
        let mut name_buf = [0u8; 256];
        unsafe {
            check((d.cu_device_get_name)(
                name_buf.as_mut_ptr() as *mut std::ffi::c_char,
                256,
                dev,
            ))?
        };
        let name = {
            let len = name_buf.iter().position(|&c| c == 0).unwrap_or(256);
            String::from_utf8_lossy(&name_buf[..len]).to_string()
        };
        let (cc_major, cc_minor) = device_cc(dev)?;
        let mut bytes: usize = 0;
        unsafe { check((d.cu_device_total_mem)(&mut bytes, dev))? };
        out.push(CudaDeviceInfo {
            index: i as usize,
            name,
            cc_major,
            cc_minor,
            total_memory: bytes as u64,
        });
    }
    Ok(out)
}

/// Validate that a device index exists (used by callers that accept
/// `Device::Cuda { index }`).
pub(crate) fn validate_index(index: usize) -> Result<CUdevice> {
    init_once()?;
    let d = driver()?;
    let n = device_count()?;
    if index >= n as usize {
        return Err(Error::InvalidArgument(format!(
            "CUDA device index {index} out of range: {n} device(s) present"
        )));
    }
    let mut dev: CUdevice = 0;
    unsafe { check((d.cu_device_get)(&mut dev, index as i32))? };
    Ok(dev)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enumeration_degrades_gracefully() {
        match enumerate_devices() {
            Ok(devices) => {
                // A GPU machine: at least one device with a name and cc.
                let first = &devices[0];
                assert!(!first.name.is_empty());
                assert!(first.total_memory > 0);
            }
            Err(e) => {
                // No driver in this environment: the documented error.
                let msg = e.to_string();
                assert!(
                    msg.contains("CUDA driver") || msg.contains("libcuda"),
                    "got: {msg}"
                );
            }
        }
    }

    #[test]
    fn cuda_available_is_consistent() {
        let available = cuda_available();
        let n = device_count().unwrap_or(0);
        if available {
            assert!(n > 0);
        } else {
            // Either no driver at all, or zero devices — both are "no GPU".
            assert!(device_count().is_err() || n == 0);
        }
    }
}

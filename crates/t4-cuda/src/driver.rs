//! Raw CUDA Driver API bindings via `dlopen`.
//!
//! No CUDA headers are required to build this crate. Symbols are resolved
//! lazily; versioned names (`cuXxx_v2`) are preferred with the plain names
//! as fallback.

use std::ffi::{c_char, c_int, c_void, CStr};
use std::sync::OnceLock;

use t4_core::{Error, Result};

// CUDA Driver API types (from cuda.h, ABI-stable).
pub(crate) type CUresult = u32;
pub(crate) type CUdevice = u32;
pub(crate) type CUcontext = *mut c_void;
pub(crate) type CUdeviceptr = u64;

/// CUDA_SUCCESS.
const CU_SUCCESS: CUresult = 0;
/// CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR.
const CU_ATTR_CC_MAJOR: c_int = 75;
/// CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR.
const CU_ATTR_CC_MINOR: c_int = 76;

extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}

const RTLD_NOW: c_int = 0x2;
const RTLD_LOCAL: c_int = 0x0;

/// The resolved driver function table.
#[allow(non_snake_case)]
pub(crate) struct Driver {
    _lib: usize, // dlopen handle kept as integer for Sync
    pub cu_init: unsafe extern "C" fn(flags: u32) -> CUresult,
    pub cu_device_get_count: unsafe extern "C" fn(count: *mut c_int) -> CUresult,
    pub cu_device_get: unsafe extern "C" fn(dev: *mut CUdevice, ordinal: c_int) -> CUresult,
    pub cu_device_get_name:
        unsafe extern "C" fn(name: *mut c_char, len: c_int, dev: CUdevice) -> CUresult,
    pub cu_device_get_attribute:
        unsafe extern "C" fn(value: *mut c_int, attr: c_int, dev: CUdevice) -> CUresult,
    pub cu_device_total_mem: unsafe extern "C" fn(bytes: *mut usize, dev: CUdevice) -> CUresult,
    pub cu_ctx_create:
        unsafe extern "C" fn(ctx: *mut CUcontext, flags: u32, dev: CUdevice) -> CUresult,
    pub cu_ctx_set_current: unsafe extern "C" fn(ctx: CUcontext) -> CUresult,
    pub cu_ctx_destroy: unsafe extern "C" fn(ctx: CUcontext) -> CUresult,
    pub cu_mem_get_info: unsafe extern "C" fn(free: *mut usize, total: *mut usize) -> CUresult,
    pub cu_mem_alloc: unsafe extern "C" fn(ptr: *mut CUdeviceptr, bytes: usize) -> CUresult,
    pub cu_mem_free: unsafe extern "C" fn(ptr: CUdeviceptr) -> CUresult,
    pub cu_memcpy_htod:
        unsafe extern "C" fn(dst: CUdeviceptr, src: *const c_void, bytes: usize) -> CUresult,
    pub cu_memcpy_dtoh:
        unsafe extern "C" fn(dst: *mut c_void, src: CUdeviceptr, bytes: usize) -> CUresult,
    pub cu_memset_d32: unsafe extern "C" fn(dst: CUdeviceptr, value: u32, count: usize) -> CUresult,
    pub cu_mem_alloc_host: unsafe extern "C" fn(ptr: *mut *mut c_void, bytes: usize) -> CUresult,
    pub cu_mem_free_host: unsafe extern "C" fn(ptr: *mut c_void) -> CUresult,
    pub cu_get_error_string:
        unsafe extern "C" fn(err: CUresult, msg: *mut *const c_char) -> CUresult,
}

static DRIVER: OnceLock<Driver> = OnceLock::new();

/// Load `libcuda.so.1` / `libcuda.so` and resolve all symbols.
fn load_driver() -> Result<Driver> {
    unsafe {
        let mut lib: *mut c_void = std::ptr::null_mut();
        let mut last_err = String::new();
        for name in [
            b"libcuda.so.1\0".as_ptr() as *const c_char,
            b"libcuda.so\0".as_ptr() as *const c_char,
        ] {
            let h = dlopen(name, RTLD_NOW | RTLD_LOCAL);
            if !h.is_null() {
                lib = h;
                break;
            }
            let e = dlerror();
            last_err = if e.is_null() {
                "unknown dlopen error".to_string()
            } else {
                CStr::from_ptr(e).to_string_lossy().to_string()
            };
        }
        if lib.is_null() {
            return Err(Error::Cuda(format!(
                "NVIDIA CUDA driver library not found ({last_err}). \
                 Install the NVIDIA driver, or use T4's CPU backend (this machine \
                 currently has no usable CUDA driver)."
            )));
        }

        macro_rules! sym {
            ($name:literal, $($fallback:literal,)*) => {{
                #[allow(unused_mut)]
                let mut fp = dlsym(lib, concat!($name, "\0").as_ptr() as *const c_char);
                if fp.is_null() {
                    $(
                        fp = dlsym(lib, concat!($fallback, "\0").as_ptr() as *const c_char);
                    )*
                }
                if fp.is_null() {
                    return Err(Error::Cuda(format!(
                        "CUDA driver symbol '{}' not found in libcuda — driver too old?", $name
                    )));
                }
                fp
            }};
        }

        Ok(Driver {
            _lib: lib as usize,
            cu_init: std::mem::transmute::<*mut std::ffi::c_void, unsafe extern "C" fn(u32) -> u32>(
                sym!("cuInit",),
            ),
            cu_device_get_count: std::mem::transmute::<
                *mut std::ffi::c_void,
                unsafe extern "C" fn(*mut i32) -> u32,
            >(sym!("cuDeviceGetCount",)),
            cu_device_get: std::mem::transmute::<
                *mut std::ffi::c_void,
                unsafe extern "C" fn(*mut u32, i32) -> u32,
            >(sym!("cuDeviceGet",)),
            cu_device_get_name: std::mem::transmute::<
                *mut std::ffi::c_void,
                unsafe extern "C" fn(*mut i8, i32, u32) -> u32,
            >(sym!("cuDeviceGetName",)),
            cu_device_get_attribute: std::mem::transmute::<
                *mut std::ffi::c_void,
                unsafe extern "C" fn(*mut i32, i32, u32) -> u32,
            >(sym!("cuDeviceGetAttribute",)),
            cu_device_total_mem: std::mem::transmute::<
                *mut std::ffi::c_void,
                unsafe extern "C" fn(*mut usize, u32) -> u32,
            >(sym!("cuDeviceTotalMem_v2", "cuDeviceTotalMem",)),
            cu_ctx_create: std::mem::transmute::<
                *mut std::ffi::c_void,
                unsafe extern "C" fn(*mut *mut std::ffi::c_void, u32, u32) -> u32,
            >(sym!("cuCtxCreate_v2", "cuCtxCreate",)),
            cu_ctx_set_current: std::mem::transmute::<
                *mut std::ffi::c_void,
                unsafe extern "C" fn(*mut std::ffi::c_void) -> u32,
            >(sym!("cuCtxSetCurrent",)),
            cu_ctx_destroy: std::mem::transmute::<
                *mut std::ffi::c_void,
                unsafe extern "C" fn(*mut std::ffi::c_void) -> u32,
            >(sym!("cuCtxDestroy_v2", "cuCtxDestroy",)),
            cu_mem_get_info: std::mem::transmute::<
                *mut std::ffi::c_void,
                unsafe extern "C" fn(*mut usize, *mut usize) -> u32,
            >(sym!("cuMemGetInfo_v2", "cuMemGetInfo",)),
            cu_mem_alloc: std::mem::transmute::<
                *mut std::ffi::c_void,
                unsafe extern "C" fn(*mut u64, usize) -> u32,
            >(sym!("cuMemAlloc_v2", "cuMemAlloc",)),
            cu_mem_free: std::mem::transmute::<
                *mut std::ffi::c_void,
                unsafe extern "C" fn(u64) -> u32,
            >(sym!("cuMemFree_v2", "cuMemFree",)),
            cu_memcpy_htod: std::mem::transmute::<
                *mut std::ffi::c_void,
                unsafe extern "C" fn(u64, *const std::ffi::c_void, usize) -> u32,
            >(sym!("cuMemcpyHtoD_v2", "cuMemcpyHtoD",)),
            cu_memcpy_dtoh: std::mem::transmute::<
                *mut std::ffi::c_void,
                unsafe extern "C" fn(*mut std::ffi::c_void, u64, usize) -> u32,
            >(sym!("cuMemcpyDtoH_v2", "cuMemcpyDtoH",)),
            cu_memset_d32: std::mem::transmute::<
                *mut std::ffi::c_void,
                unsafe extern "C" fn(u64, u32, usize) -> u32,
            >(sym!("cuMemsetD32_v2", "cuMemsetD32",)),
            cu_mem_alloc_host: std::mem::transmute::<
                *mut std::ffi::c_void,
                unsafe extern "C" fn(*mut *mut std::ffi::c_void, usize) -> u32,
            >(sym!("cuMemAllocHost_v2", "cuMemAllocHost",)),
            cu_mem_free_host: std::mem::transmute::<
                *mut std::ffi::c_void,
                unsafe extern "C" fn(*mut std::ffi::c_void) -> u32,
            >(sym!("cuMemFreeHost",)),
            cu_get_error_string: std::mem::transmute::<
                *mut std::ffi::c_void,
                unsafe extern "C" fn(u32, *mut *const i8) -> u32,
            >(sym!("cuGetErrorString",)),
        })
    }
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
        // machine without one (like the Phase 1-2 dev sandbox) we assert
        // the failure is the documented, actionable error.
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

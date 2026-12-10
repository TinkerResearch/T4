//! Typed, reference-counted storage for tensors (host, plus a device variant).

use std::sync::Arc;

use t4_core::{Bf16, DType, F16};

use crate::device::CudaStorage;

/// Contiguous host storage holding one element per entry, keyed by dtype.
///
/// Data is owned in `Vec`s and shared through `Arc` by [`crate::Tensor`].
/// Tensors are immutable once created (functional style); mutation happens
/// by building new storage. This keeps aliasing trivially memory-safe.
#[derive(Clone)]
pub enum Storage {
    F64(Vec<f64>),
    F32(Vec<f32>),
    F16(Vec<F16>),
    Bf16(Vec<Bf16>),
    I64(Vec<i64>),
    I32(Vec<i32>),
    I8(Vec<i8>),
    U8(Vec<u8>),
    /// Device-resident f32 storage (the CUDA engine's tensor backing).
    Cuda(Arc<CudaStorage>),
}

impl Storage {
    /// A zero-filled storage of `len` elements of `dtype`.
    pub fn zeros(dtype: DType, len: usize) -> Storage {
        match dtype {
            DType::F64 => Storage::F64(vec![0.0; len]),
            DType::F32 => Storage::F32(vec![0.0; len]),
            DType::F16 => Storage::F16(vec![F16::ZERO; len]),
            DType::Bf16 => Storage::Bf16(vec![Bf16::ZERO; len]),
            DType::I64 => Storage::I64(vec![0; len]),
            DType::I32 => Storage::I32(vec![0; len]),
            DType::I8 => Storage::I8(vec![0; len]),
            DType::U8 => Storage::U8(vec![0; len]),
        }
    }

    /// Number of elements.
    pub fn len(&self) -> usize {
        match self {
            Storage::F64(v) => v.len(),
            Storage::F32(v) => v.len(),
            Storage::F16(v) => v.len(),
            Storage::Bf16(v) => v.len(),
            Storage::I64(v) => v.len(),
            Storage::I32(v) => v.len(),
            Storage::I8(v) => v.len(),
            Storage::U8(v) => v.len(),
            Storage::Cuda(c) => c.buffer().len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The dtype of this storage.
    pub fn dtype(&self) -> DType {
        match self {
            Storage::F64(_) => DType::F64,
            Storage::F32(_) => DType::F32,
            Storage::F16(_) => DType::F16,
            Storage::Bf16(_) => DType::Bf16,
            Storage::I64(_) => DType::I64,
            Storage::I32(_) => DType::I32,
            Storage::I8(_) => DType::I8,
            Storage::U8(_) => DType::U8,
            Storage::Cuda(_) => DType::F32,
        }
    }

    /// True for device-resident storage.
    pub fn is_cuda(&self) -> bool {
        matches!(self, Storage::Cuda(_))
    }

    /// The device storage, when this is a device buffer.
    pub fn cuda(&self) -> Option<&Arc<CudaStorage>> {
        match self {
            Storage::Cuda(c) => Some(c),
            _ => None,
        }
    }

    /// The device this storage lives on.
    pub fn device(&self) -> t4_core::Device {
        match self {
            Storage::Cuda(c) => c.buffer().device(),
            _ => t4_core::Device::Cpu,
        }
    }

    /// Read element `i` widened to f64 (exact for every dtype except
    /// u64/i64 values above 2^53, which T4 never produces).
    pub fn get_f64(&self, i: usize) -> f64 {
        match self {
            Storage::F64(v) => v[i],
            Storage::F32(v) => v[i] as f64,
            Storage::F16(v) => v[i].to_f32() as f64,
            Storage::Bf16(v) => v[i].to_f32() as f64,
            Storage::I64(v) => v[i] as f64,
            Storage::I32(v) => v[i] as f64,
            Storage::I8(v) => v[i] as f64,
            Storage::U8(v) => v[i] as f64,
            Storage::Cuda(c) => c.host()[i] as f64,
        }
    }

    /// Read element `i` as i64 (integer dtypes; floats truncate).
    pub fn get_i64(&self, i: usize) -> i64 {
        match self {
            Storage::F64(v) => v[i] as i64,
            Storage::F32(v) => v[i] as i64,
            Storage::F16(v) => v[i].to_f32() as i64,
            Storage::Bf16(v) => v[i].to_f32() as i64,
            Storage::I64(v) => v[i],
            Storage::I32(v) => v[i] as i64,
            Storage::I8(v) => v[i] as i64,
            Storage::U8(v) => v[i] as i64,
            Storage::Cuda(c) => c.host()[i] as i64,
        }
    }

    /// Copy the whole storage widened to f64.
    pub fn to_f64s(&self) -> Vec<f64> {
        (0..self.len()).map(|i| self.get_f64(i)).collect()
    }

    /// Copy the whole storage widened to f32.
    pub fn to_f32s(&self) -> Vec<f32> {
        (0..self.len()).map(|i| self.get_f64(i) as f32).collect()
    }

    /// Build storage of `dtype` from f64 values (rounding as needed).
    pub fn from_f64s(vals: Vec<f64>, dtype: DType) -> Storage {
        match dtype {
            DType::F64 => Storage::F64(vals),
            DType::F32 => Storage::F32(vals.into_iter().map(|v| v as f32).collect()),
            DType::F16 => Storage::F16(vals.iter().map(|&v| F16::from_f32(v as f32)).collect()),
            DType::Bf16 => Storage::Bf16(vals.iter().map(|&v| Bf16::from_f32(v as f32)).collect()),
            DType::I64 => Storage::I64(vals.into_iter().map(|v| v as i64).collect()),
            DType::I32 => Storage::I32(vals.into_iter().map(|v| v as i32).collect()),
            DType::I8 => Storage::I8(vals.into_iter().map(|v| v as i8).collect()),
            DType::U8 => Storage::U8(vals.into_iter().map(|v| v as u8).collect()),
        }
    }

    /// Build storage of `dtype` from f32 values.
    pub fn from_f32s(vals: Vec<f32>, dtype: DType) -> Storage {
        match dtype {
            DType::F32 => Storage::F32(vals),
            other => {
                let widened: Vec<f64> = vals.into_iter().map(|v| v as f64).collect();
                Storage::from_f64s(widened, other)
            }
        }
    }

    /// Direct f32 slice access when the storage is F32 (host only: a
    /// device buffer's values live in device memory, read them through
    /// `to_f32s`).
    pub fn as_f32_slice(&self) -> Option<&[f32]> {
        match self {
            Storage::F32(v) => Some(v),
            _ => None,
        }
    }

    /// Direct f64 slice access when the storage is F64 (host only).
    pub fn as_f64_slice(&self) -> Option<&[f64]> {
        match self {
            Storage::F64(v) => Some(v),
            _ => None,
        }
    }

    /// Direct F16 slice access when the storage is F16 (host only). The
    /// raw bits are what a serializer must emit — going through `f64`
    /// would lose NaN payloads.
    pub fn as_f16_slice(&self) -> Option<&[F16]> {
        match self {
            Storage::F16(v) => Some(v),
            _ => None,
        }
    }

    /// Direct BF16 slice access when the storage is Bf16 (host only).
    pub fn as_bf16_slice(&self) -> Option<&[Bf16]> {
        match self {
            Storage::Bf16(v) => Some(v),
            _ => None,
        }
    }

    /// Direct i64 slice access when the storage is I64 (host only).
    pub fn as_i64_slice(&self) -> Option<&[i64]> {
        match self {
            Storage::I64(v) => Some(v),
            _ => None,
        }
    }

    /// Direct i32 slice access when the storage is I32 (host only).
    pub fn as_i32_slice(&self) -> Option<&[i32]> {
        match self {
            Storage::I32(v) => Some(v),
            _ => None,
        }
    }

    /// Direct i8 slice access when the storage is I8 (host only).
    pub fn as_i8_slice(&self) -> Option<&[i8]> {
        match self {
            Storage::I8(v) => Some(v),
            _ => None,
        }
    }

    /// Direct u8 slice access when the storage is U8 (host only).
    pub fn as_u8_slice(&self) -> Option<&[u8]> {
        match self {
            Storage::U8(v) => Some(v),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn len_and_dtype() {
        let s = Storage::zeros(DType::Bf16, 7);
        assert_eq!(s.len(), 7);
        assert_eq!(s.dtype(), DType::Bf16);
        assert!(!s.is_empty());
    }

    #[test]
    fn roundtrip_through_f64() {
        // Float dtypes roundtrip within their precision budget.
        for dt in [DType::F64, DType::F32, DType::F16, DType::Bf16] {
            let src = vec![0.5, 1.25, -2.0, 3.0];
            let s = Storage::from_f64s(src.clone(), dt);
            let back = s.to_f64s();
            for (a, b) in src.iter().zip(back.iter()) {
                assert!((a - b).abs() < 1e-2 * (1.0 + a.abs()), "{dt}: {a} -> {b}");
            }
        }
    }

    #[test]
    fn int_dtypes_truncate() {
        let s = Storage::from_f64s(vec![2.9, -2.9], DType::I32);
        assert_eq!(s.get_i64(0), 2);
        assert_eq!(s.get_i64(1), -2);
        let u8s = Storage::from_f64s(vec![255.0], DType::U8);
        assert_eq!(u8s.get_i64(0), 255);
    }
}

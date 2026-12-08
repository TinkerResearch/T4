//! Element types supported by the T4 tensor engine.

use std::fmt;

use crate::error::{Error, Result};

/// Data type of a tensor element.
///
/// FP32/FP16/BF16 are the workhorses of LLM training. FP64 exists for
/// reference/numerical-validation work. Integer types (I64/I32/I8/U8) exist
/// for indices, quantized storage and accumulators.
///
/// INT4 / NF4 (the `t4-quant` engine, Phase 7) are *packed* formats: they
/// are represented by dedicated quantized containers rather than a `DType`
/// variant, exactly like in other frameworks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    /// Double-precision float (64 bit).
    F64,
    /// Single-precision float (32 bit).
    F32,
    /// Half-precision IEEE 754 float (16 bit).
    F16,
    /// Brain float 16 (8 bit exponent, 7 bit mantissa).
    Bf16,
    /// 64-bit signed integer.
    I64,
    /// 32-bit signed integer.
    I32,
    /// 8-bit signed integer (quantization workhorse).
    I8,
    /// 8-bit unsigned integer.
    U8,
}

impl DType {
    /// Size of one element in bytes.
    pub const fn size_bytes(self) -> usize {
        match self {
            DType::F64 | DType::I64 => 8,
            DType::F32 | DType::I32 => 4,
            DType::F16 | DType::Bf16 => 2,
            DType::I8 | DType::U8 => 1,
        }
    }

    /// True for float formats (F64/F32/F16/Bf16).
    pub const fn is_float(self) -> bool {
        matches!(self, DType::F64 | DType::F32 | DType::F16 | DType::Bf16)
    }

    /// True for integer formats (I64/I32/I8/U8).
    pub const fn is_integer(self) -> bool {
        matches!(self, DType::I64 | DType::I32 | DType::I8 | DType::U8)
    }

    /// Canonical short name, e.g. `"bf16"`.
    pub const fn name(self) -> &'static str {
        match self {
            DType::F64 => "f64",
            DType::F32 => "f32",
            DType::F16 => "f16",
            DType::Bf16 => "bf16",
            DType::I64 => "i64",
            DType::I32 => "i32",
            DType::I8 => "i8",
            DType::U8 => "u8",
        }
    }

    /// Parse a dtype from its name (used by the JSON config and the Python
    /// API, e.g. `dtype="bf16"`).
    pub fn parse(s: &str) -> Result<DType> {
        match s.trim().to_ascii_lowercase().as_str() {
            "f64" | "float64" | "double" | "fp64" => Ok(DType::F64),
            "f32" | "float32" | "float" | "fp32" => Ok(DType::F32),
            "f16" | "float16" | "half" | "fp16" => Ok(DType::F16),
            "bf16" | "bfloat16" => Ok(DType::Bf16),
            "i64" | "int64" | "long" => Ok(DType::I64),
            "i32" | "int32" | "int" => Ok(DType::I32),
            "i8" | "int8" | "char" => Ok(DType::I8),
            "u8" | "uint8" | "byte" => Ok(DType::U8),
            other => Err(Error::InvalidArgument(format!(
                "unknown dtype '{other}' (expected one of f64, f32, f16, bf16, i64, i32, i8, u8)"
            ))),
        }
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.name())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes() {
        assert_eq!(DType::F32.size_bytes(), 4);
        assert_eq!(DType::F64.size_bytes(), 8);
        assert_eq!(DType::Bf16.size_bytes(), 2);
        assert_eq!(DType::F16.size_bytes(), 2);
        // Found (and fixed) during Phase 4 safetensors work: I8/U8 are one
        // byte each; the pre-Phase-4 constant wrongly grouped them with the
        // 16-bit float formats.
        assert_eq!(DType::I8.size_bytes(), 1);
        assert_eq!(DType::U8.size_bytes(), 1);
    }

    #[test]
    fn parse_roundtrip() {
        for dt in [
            DType::F64,
            DType::F32,
            DType::F16,
            DType::Bf16,
            DType::I64,
            DType::I32,
            DType::I8,
            DType::U8,
        ] {
            assert_eq!(DType::parse(dt.name()).unwrap(), dt);
        }
        assert_eq!(DType::parse("bf16").unwrap(), DType::Bf16);
        assert_eq!(DType::parse("float16").unwrap(), DType::F16);
        assert!(DType::parse("fp8").is_err());
    }

    #[test]
    fn float_vs_integer() {
        assert!(DType::Bf16.is_float() && !DType::Bf16.is_integer());
        assert!(DType::I8.is_integer() && !DType::I8.is_float());
    }
}

//! Hand-written IEEE 754 `binary16` (F16) and `bfloat16` (Bf16) formats.
//!
//! T4 implements these conversions itself (bit-level, round-to-nearest-even)
//! instead of pulling in a third-party half-precision crate: LLM training
//! correctness depends on these exact bit patterns, and we want full control
//! and full test coverage.
//!
//! Reference: IEEE 754-2008; bfloat16 as defined by Google Brain.

use std::fmt;

/// IEEE 754 half precision (1 sign + 5 exponent + 10 mantissa bits).
///
/// `PartialEq` compares **bit patterns**; `PartialOrd` compares numeric
/// values through f32. NaN payloads may compare equal only if bits match.
#[derive(Debug, Clone, Copy, Default)]
#[repr(transparent)]
pub struct F16 {
    bits: u16,
}

impl F16 {
    /// Positive zero.
    pub const ZERO: F16 = F16 { bits: 0 };
    /// Smallest positive subnormal, 2^-24.
    pub const MIN_SUBNORMAL: F16 = F16 { bits: 0x0001 };
    /// Largest finite value, 65504.
    pub const MAX: F16 = F16 { bits: 0x7BFF };
    /// Positive infinity.
    pub const INFINITY: F16 = F16 { bits: 0x7C00 };

    /// Build from raw bits.
    pub const fn from_bits(bits: u16) -> F16 {
        F16 { bits }
    }

    /// Raw bits.
    pub const fn to_bits(self) -> u16 {
        self.bits
    }

    /// Convert from f32 with round-to-nearest-even (IEEE 754 default).
    /// Overflows become ±Inf; underflows become ±0 (subnormals included).
    pub fn from_f32(x: f32) -> F16 {
        let bits = x.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp32 = (bits >> 23) & 0xff; // biased f32 exponent
        let mant = bits & 0x7f_ffff;

        // Inf / NaN
        if exp32 == 0xff {
            if mant == 0 {
                return F16 {
                    bits: sign | 0x7C00,
                }; // Inf
            }
            // Quiet NaN carrying a few payload bits.
            return F16 {
                bits: sign | 0x7E00 | ((mant >> 13) as u16 & 0x01FF),
            };
        }

        let unbiased = exp32 as i32 - 127;

        // Large exponent: round up to Inf (covers rounding overflow too).
        if unbiased > 15 {
            return F16 {
                bits: sign | 0x7C00,
            };
        }

        // Normal f16 (including the boundary case where mantissa rounding
        // overflows the exponent field into Inf).
        if unbiased >= -14 {
            let e = (unbiased + 15) as u32; // 1..=30
            let mut m = (mant >> 13) as u16;
            let rem = mant & 0x1F_FF;
            // round to nearest, ties to even
            if rem > 0x10_00 || (rem == 0x10_00 && (m & 1) == 1) {
                m += 1;
            }
            if m == 0x0400 {
                // mantissa carry: exponent+1 (may become Inf at the top)
                let e1 = e + 1;
                if e1 >= 31 {
                    return F16 {
                        bits: sign | 0x7C00,
                    };
                }
                return F16 {
                    bits: sign | ((e1 << 10) as u16),
                };
            }
            return F16 {
                bits: sign | ((e << 10) as u16) | m,
            };
        }

        // Subnormal / zero region: value = (2^23 + mant) * 2^(unbiased+1)
        if unbiased >= -25 {
            let implicit = (mant | 0x80_0000) as u64; // 24 bits
            let shift = -(unbiased + 1) as u32; // 14..=24
            let half = 1u64 << (shift - 1);
            let k = implicit >> shift;
            let rem = implicit & ((1u64 << shift) - 1);
            let mut k = k;
            if rem > half || (rem == half && (k & 1) == 1) {
                k += 1;
            }
            if k >= 0x0400 {
                // rounded up into the smallest normal
                return F16 {
                    bits: sign | 0x04_00,
                };
            }
            return F16 {
                bits: sign | k as u16,
            };
        }

        // Underflow to signed zero.
        F16 { bits: sign }
    }

    /// Convert to f32 exactly (f32 is a superset of f16).
    pub fn to_f32(self) -> f32 {
        let sign = ((self.bits & 0x8000) as u32) << 16;
        let exp = ((self.bits >> 10) & 0x1F) as u32;
        let mant = (self.bits & 0x03_FF) as u32;

        if exp == 0 {
            if mant == 0 {
                // (signed) zero
                return f32::from_bits(sign);
            }
            // Subnormal: value = mant * 2^-24. Normalize into f32.
            // mant's leading 1 sits at bit (lead-1), so the normalized
            // exponent is (lead-1) - 24 and the fraction is the bits below it.
            let lead = 32 - mant.leading_zeros(); // 1..=10
            let e = lead as i32 - 1 - 24; // -24 ..= -15
            let exp32 = (e + 127) as u32; // = lead + 102
            let m32 = (mant << (23 - (lead - 1))) & 0x7F_FF_FF;
            return f32::from_bits(sign | (exp32 << 23) | m32);
        }
        if exp == 0x1F {
            if mant == 0 {
                return f32::from_bits(sign | 0x7F80_0000); // Inf
            }
            return f32::from_bits(sign | 0x7FC0_0000); // quiet NaN
        }
        // Normal f16.
        let exp32 = exp + 112; // (exp - 15) + 127
        f32::from_bits(sign | (exp32 << 23) | (mant << 13))
    }

    /// True if this is NaN.
    pub fn is_nan(self) -> bool {
        (self.bits & 0x7C00) == 0x7C00 && (self.bits & 0x03FF) != 0
    }
}

impl From<f32> for F16 {
    fn from(x: f32) -> F16 {
        F16::from_f32(x)
    }
}

impl From<F16> for f32 {
    fn from(x: F16) -> f32 {
        x.to_f32()
    }
}

impl PartialEq for F16 {
    fn eq(&self, other: &F16) -> bool {
        self.bits == other.bits
    }
}

impl PartialOrd for F16 {
    fn partial_cmp(&self, other: &F16) -> Option<std::cmp::Ordering> {
        self.to_f32().partial_cmp(&other.to_f32())
    }
}

impl fmt::Display for F16 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.to_f32())
    }
}

/// Google Brain bfloat16 (1 sign + 8 exponent + 7 mantissa bits):
/// the top 16 bits of an f32, with round-to-nearest-even on truncation.
///
/// Same exponent range as f32 — ideal for LLM training. `PartialEq`
/// compares bit patterns; `PartialOrd` numeric values.
#[derive(Debug, Clone, Copy, Default)]
#[repr(transparent)]
pub struct Bf16 {
    bits: u16,
}

impl Bf16 {
    pub const ZERO: Bf16 = Bf16 { bits: 0 };
    pub const MAX: Bf16 = Bf16 { bits: 0x7F7F };
    pub const INFINITY: Bf16 = Bf16 { bits: 0x7F80 };

    pub const fn from_bits(bits: u16) -> Bf16 {
        Bf16 { bits }
    }

    pub const fn to_bits(self) -> u16 {
        self.bits
    }

    /// Convert from f32 by rounding the low 16 bits to nearest, ties to
    /// even. NaN stays NaN (quiet bit preserved).
    pub fn from_f32(x: f32) -> Bf16 {
        let bits = x.to_bits();
        if (bits & 0x7F80_0000) == 0x7F80_0000 && (bits & 0x007F_FFFF) != 0 {
            // NaN: truncate; keep payload (top bits) as-is.
            return Bf16 {
                bits: (bits >> 16) as u16,
            };
        }
        let top = bits >> 16;
        let lsb = top & 1;
        let half = bits & 0xFF_FF;
        let mut rounded = top;
        if half > 0x80_00 || (half == 0x80_00 && lsb == 1) {
            rounded += 1; // may carry into exponent (correct: e.g. max finite -> Inf)
        }
        Bf16 {
            bits: rounded as u16,
        }
    }

    /// Convert to f32 exactly.
    pub fn to_f32(self) -> f32 {
        f32::from_bits((self.bits as u32) << 16)
    }

    pub fn is_nan(self) -> bool {
        (self.bits & 0x7F80) == 0x7F80 && (self.bits & 0x007F) != 0
    }
}

impl From<f32> for Bf16 {
    fn from(x: f32) -> Bf16 {
        Bf16::from_f32(x)
    }
}

impl From<Bf16> for f32 {
    fn from(x: Bf16) -> f32 {
        x.to_f32()
    }
}

impl PartialEq for Bf16 {
    fn eq(&self, other: &Bf16) -> bool {
        self.bits == other.bits
    }
}

impl PartialOrd for Bf16 {
    fn partial_cmp(&self, other: &Bf16) -> Option<std::cmp::Ordering> {
        self.to_f32().partial_cmp(&other.to_f32())
    }
}

impl fmt::Display for Bf16 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.to_f32())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f32_of(bits: u32) -> f32 {
        f32::from_bits(bits)
    }

    #[test]
    fn f16_known_bit_patterns() {
        // Golden vectors computed by hand from the IEEE 754 layout.
        assert_eq!(F16::from_f32(0.0).to_bits(), 0x0000);
        assert_eq!(F16::from_f32(-0.0).to_bits(), 0x8000);
        assert_eq!(F16::from_f32(1.0).to_bits(), 0x3C00);
        assert_eq!(F16::from_f32(-1.0).to_bits(), 0xBC00);
        assert_eq!(F16::from_f32(2.0).to_bits(), 0x4000);
        assert_eq!(F16::from_f32(0.5).to_bits(), 0x3800);
        assert_eq!(F16::from_f32(65504.0).to_bits(), 0x7BFF); // max finite
        assert_eq!(F16::from_f32(65520.0).to_bits(), 0x7C00); // rounds to Inf
        assert_eq!(F16::from_f32(65536.0).to_bits(), 0x7C00); // Inf
        assert_eq!(F16::from_f32(f32::INFINITY).to_bits(), 0x7C00);
        assert!(F16::from_f32(f32::NAN).is_nan());
        // Subnormals.
        assert_eq!(F16::from_f32(2.0f32.powi(-24)).to_bits(), 0x0001);
        assert_eq!(F16::from_f32(2.0f32.powi(-25)).to_bits(), 0x0000); // tie -> even 0
        assert_eq!(F16::from_f32(1.5 * 2.0f32.powi(-25)).to_bits(), 0x0001); // rounds up
                                                                             // Smallest normal.
        assert_eq!(F16::from_f32(2.0f32.powi(-14)).to_bits(), 0x0400);
        // Round-to-nearest-even on ties.
        assert_eq!(F16::from_f32(2049.0).to_bits(), 0x6800); // tie -> 2048
        assert_eq!(F16::from_f32(2051.0).to_bits(), 0x6802); // tie -> 2052
    }

    #[test]
    fn f16_to_f32_known_values() {
        assert_eq!(F16::from_bits(0x3C00).to_f32(), 1.0);
        assert_eq!(F16::from_bits(0x0001).to_f32(), 2.0f32.powi(-24));
        assert_eq!(F16::from_bits(0x0400).to_f32(), 2.0f32.powi(-14));
        assert_eq!(F16::from_bits(0x7BFF).to_f32(), 65504.0);
        assert_eq!(F16::from_bits(0x7C00).to_f32(), f32::INFINITY);
        assert_eq!(F16::from_bits(0x8000).to_f32(), -0.0);
        assert!(F16::from_bits(0x7E00).to_f32().is_nan());
        assert_eq!(F16::from_bits(0x3555).to_f32(), 0.333_251_95); // 1/3 rounded
    }

    #[test]
    fn f16_roundtrip_accuracy() {
        // Deterministic sweep of bit patterns of "nice" f32 values.
        let mut state = 0x1234_5678u64;
        for _ in 0..2000 {
            // xorshift64*
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let f = ((state.wrapping_mul(0x2545F4914F6CDD1D) >> 40) as f64 / 1e6) - 0.5;
            let x = f as f32;
            let back = F16::from_f32(x).to_f32();
            if x.is_nan() {
                continue;
            }
            // f16 has ~11 bits of precision: allow 2^-10 relative error,
            // with an absolute floor for values near zero.
            let tol = 9.77e-4f32; // 2^-10
            assert!(
                (back - x).abs() <= tol * (1.0 + x.abs()),
                "roundtrip too lossy for {x}: got {back}"
            );
        }
    }

    #[test]
    fn bf16_known_bit_patterns() {
        assert_eq!(Bf16::from_f32(0.0).to_bits(), 0x0000);
        assert_eq!(Bf16::from_f32(1.0).to_bits(), 0x3F80);
        assert_eq!(Bf16::from_f32(-1.0).to_bits(), 0xBF80);
        assert_eq!(Bf16::from_f32(0.25).to_bits(), 0x3E80);
        assert_eq!(Bf16::from_f32(f32::INFINITY).to_bits(), 0x7F80);
        assert!(Bf16::from_f32(f32::NAN).is_nan());
        // Round-to-nearest-even on the tie bit pattern.
        // 0x3F800001 (1 + 2^-23): low half == 0x0001 > nothing; rounds down.
        assert_eq!(Bf16::from_f32(f32_of(0x3F80_0001)).to_bits(), 0x3F80);
        // 0x3F80_8000: exactly halfway between 0x3F80 and 0x3F81 -> even.
        assert_eq!(Bf16::from_f32(f32_of(0x3F80_8000)).to_bits(), 0x3F80);
        // 0x3F80_8001: just above halfway -> round up.
        assert_eq!(Bf16::from_f32(f32_of(0x3F80_8001)).to_bits(), 0x3F81);
    }

    #[test]
    fn bf16_roundtrip_accuracy() {
        assert_eq!(Bf16::from_f32(2.0).to_f32(), 2.0);
        assert_eq!(Bf16::from_f32(-0.5).to_f32(), -0.5);
        let x = 0.1f32;
        let back = Bf16::from_f32(x).to_f32();
        assert!((back - x).abs() <= x.abs() * 1e-2); // ~2^-8 relative
    }

    #[test]
    fn ordering_and_display() {
        assert!(F16::from_f32(1.0) < F16::from_f32(2.0));
        assert!(Bf16::from_f32(3.0) > Bf16::from_f32(2.5));
        assert_eq!(F16::from_f32(1.5).to_string(), "1.5");
    }
}

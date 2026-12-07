//! GPU compute-capability checks.
//!
//! T4 never assumes all GPUs support the same precisions or features:
//! every CUDA feature is gated through a `Capability` check before use,
//! and unsupported requests report explicit errors.

use std::fmt;

/// Compute capability (major.minor) of a CUDA device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Capability {
    pub major: u16,
    pub minor: u16,
}

impl Capability {
    /// Build from major/minor.
    pub const fn new(major: u16, minor: u16) -> Capability {
        Capability { major, minor }
    }

    /// Numeric form, e.g. 75 for sm_75.
    pub fn sm(&self) -> u32 {
        self.major as u32 * 10 + self.minor as u32
    }

    /// `sm_XX` label used in nvcc flags and logs.
    pub fn arch_label(&self) -> String {
        format!("sm_{}{}", self.major, self.minor)
    }

    /// FP16 storage is supported everywhere modern; fast FP16 arithmetic
    /// needs Pascal+ (sm_53).
    pub fn supports_fp16_arith(&self) -> bool {
        self.sm() >= 53
    }

    /// BF16 arithmetic needs Ampere (sm_80): T4, V100, GTX cards cannot.
    /// This is exactly the kind of check that keeps QLoRA-on-T4 honest.
    pub fn supports_bf16(&self) -> bool {
        self.sm() >= 80
    }

    /// TF32 tensor-core path needs Ampere+.
    pub fn supports_tf32(&self) -> bool {
        self.sm() >= 80
    }

    /// INT8 DP4A mma instructions need Pascal+ (sm_61).
    pub fn supports_int8_dp4a(&self) -> bool {
        self.sm() >= 61
    }

    /// True async-capable attention kernels (Flash-Attention style) prefer
    /// sm_80+ for bf16/tf32; sm_90 adds TMA/WGMMA.
    pub fn supports_flash_attention_bf16(&self) -> bool {
        self.sm() >= 80
    }

    /// Hopper (sm_90) features such as grouped GEMM via TMA.
    pub fn is_hopper(&self) -> bool {
        self.sm() >= 90
    }

    /// Human-readable summary for logs and the Python `device_info()`.
    pub fn describe(&self) -> String {
        let mut s = format!(
            "sm_{}{} (compute capability {}.{})",
            self.major, self.minor, self.major, self.minor
        );
        s.push_str(&format!(
            " | fp16-arith: {} | bf16: {} | tf32: {} | int8-dp4a: {} | flash-attn-bf16: {}",
            yn(self.supports_fp16_arith()),
            yn(self.supports_bf16()),
            yn(self.supports_tf32()),
            yn(self.supports_int8_dp4a()),
            yn(self.supports_flash_attention_bf16())
        ));
        s
    }
}

fn yn(b: bool) -> &'static str {
    if b {
        "yes"
    } else {
        "no"
    }
}

impl fmt::Display for Capability {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.arch_label())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arch_matrix() {
        // Colab T4 (7.5): no bf16, no tf32.
        let t4 = Capability::new(7, 5);
        assert_eq!(t4.sm(), 75);
        assert!(t4.supports_fp16_arith());
        assert!(!t4.supports_bf16());
        assert!(!t4.supports_tf32());
        assert!(t4.supports_int8_dp4a());

        // Colab L4 (8.9): bf16 yes.
        let l4 = Capability::new(8, 9);
        assert!(l4.supports_bf16());
        assert!(l4.supports_tf32());

        // A100 (8.0).
        let a100 = Capability::new(8, 0);
        assert!(a100.supports_bf16());
        assert!(a100.supports_flash_attention_bf16());
        assert!(!a100.is_hopper());

        // H100 (9.0).
        let h100 = Capability::new(9, 0);
        assert!(h100.is_hopper());

        // Old Maxwell (5.2): no dp4a.
        assert!(!Capability::new(5, 2).supports_int8_dp4a());
    }

    #[test]
    fn labels() {
        assert_eq!(Capability::new(8, 6).arch_label(), "sm_86");
        assert!(Capability::new(7, 5).describe().contains("bf16: no"));
    }
}

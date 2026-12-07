//! Compute devices known to T4.

use std::fmt;

/// Where a tensor or buffer lives.
///
/// `Device::Cpu` is always available. `Device::Cuda` refers to a GPU by
/// index; the actual GPU access goes through the `t4-cuda` crate, which
/// loads the CUDA driver dynamically and fails gracefully when no NVIDIA
/// driver is present.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Device {
    /// Host memory (RAM), computed with CPU kernels.
    #[default]
    Cpu,
    /// GPU `index` (0 = first GPU).
    Cuda { index: usize },
}

impl Device {
    /// The CPU device.
    pub const CPU: Device = Device::Cpu;

    /// True if this is the CPU device.
    pub fn is_cpu(&self) -> bool {
        matches!(self, Device::Cpu)
    }

    /// True if this is a CUDA device.
    pub fn is_cuda(&self) -> bool {
        matches!(self, Device::Cuda { .. })
    }

    /// GPU index if this is a CUDA device.
    pub fn cuda_index(&self) -> Option<usize> {
        match self {
            Device::Cuda { index } => Some(*index),
            Device::Cpu => None,
        }
    }
}

impl fmt::Display for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Device::Cpu => write!(f, "cpu"),
            Device::Cuda { index } => write!(f, "cuda:{index}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn display_and_predicates() {
        assert_eq!(Device::Cpu.to_string(), "cpu");
        assert_eq!(Device::Cuda { index: 3 }.to_string(), "cuda:3");
        assert!(Device::Cpu.is_cpu() && !Device::Cpu.is_cuda());
        assert_eq!(Device::Cuda { index: 3 }.cuda_index(), Some(3));
        assert_eq!(Device::Cpu.cuda_index(), None);
        assert_eq!(Device::default(), Device::Cpu);
    }
}

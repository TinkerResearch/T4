//! Unified error type for the T4 framework.
//!
//! Rules enforced project-wide:
//! * errors are surfaced, never silently swallowed,
//! * unsupported functionality reports itself explicitly through
//!   [`Error::NotImplemented`] (including the roadmap phase that will
//!   deliver it),
//! * CUDA failures carry a human-readable driver message.

use std::fmt;

use crate::{DType, Device};

/// Result alias used across all T4 crates.
pub type Result<T> = std::result::Result<T, Error>;

/// Every error the T4 framework can produce.
#[derive(Debug)]
pub enum Error {
    /// A caller passed an invalid argument (bad axis, zero step, etc.).
    InvalidArgument(String),
    /// A tensor shape did not match the operation's expectation.
    ShapeMismatch {
        expected: Vec<usize>,
        actual: Vec<usize>,
        context: String,
    },
    /// Two shapes cannot be broadcast against each other.
    BroadcastIncompatible { a: Vec<usize>, b: Vec<usize> },
    /// Two dtypes that must agree did not.
    DtypeMismatch {
        expected: DType,
        actual: DType,
        context: String,
    },
    /// An operation does not support this dtype yet.
    UnsupportedDtype { dtype: DType, context: String },
    /// An operation is not available on this device (e.g. CPU-only op).
    UnsupportedDevice { device: Device, context: String },
    /// An allocation failed.
    OutOfMemory {
        requested_bytes: u64,
        available_bytes: Option<u64>,
        device: Device,
    },
    /// A CUDA driver/runtime call failed. The string is the driver message.
    Cuda(String),
    /// Functionality that is planned but not implemented yet. The payload
    /// states what is missing and which roadmap phase covers it.
    NotImplemented(String),
    /// I/O failure (file missing, unreadable, etc.).
    Io(String),
    /// (De)serialization failure (JSON, safetensors, checkpoints).
    Serde(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::InvalidArgument(msg) => write!(f, "invalid argument: {msg}"),
            Error::ShapeMismatch {
                expected,
                actual,
                context,
            } => write!(
                f,
                "shape mismatch: expected {expected:?}, got {actual:?} ({context})"
            ),
            Error::BroadcastIncompatible { a, b } => {
                write!(f, "cannot broadcast shapes {a:?} and {b:?}")
            }
            Error::DtypeMismatch {
                expected,
                actual,
                context,
            } => write!(
                f,
                "dtype mismatch: expected {expected}, got {actual} ({context})"
            ),
            Error::UnsupportedDtype { dtype, context } => {
                write!(f, "dtype {dtype} not supported here: {context}")
            }
            Error::UnsupportedDevice { device, context } => {
                write!(f, "device {device} not supported here: {context}")
            }
            Error::OutOfMemory {
                requested_bytes,
                available_bytes,
                device,
            } => write!(
                f,
                "out of memory on {device}: requested {requested_bytes} bytes, {}",
                available_bytes
                    .map(|a| format!("{a} available"))
                    .unwrap_or_else(|| "availability unknown".to_string())
            ),
            Error::Cuda(msg) => write!(f, "CUDA error: {msg}"),
            Error::NotImplemented(what) => write!(
                f,
                "not implemented yet: {what} (see ROADMAP.md for the phase that delivers it)"
            ),
            Error::Io(msg) => write!(f, "io error: {msg}"),
            Error::Serde(msg) => write!(f, "serialization error: {msg}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn not_implemented_mentions_roadmap() {
        let e = Error::NotImplemented("LoRA injection".into());
        assert!(e.to_string().contains("LoRA injection"));
        assert!(e.to_string().contains("ROADMAP"));
    }

    #[test]
    fn oom_message_is_actionable() {
        let e = Error::OutOfMemory {
            requested_bytes: 1024,
            available_bytes: Some(512),
            device: Device::Cpu,
        };
        let msg = e.to_string();
        assert!(msg.contains("1024") && msg.contains("512"));
    }
}

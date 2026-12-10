//! Hugging Face **safetensors** reading and writing, implemented from the
//! public file-format specification (no external safetensors dependency).
//!
//! Format:
//!
//! ```text
//! | u64 (LE) header_size N | JSON header, N bytes | tensor data blob |
//! ```
//!
//! The JSON header maps each tensor name to
//! `{"dtype": "F32", "shape": [2, 3], "data_offsets": [start, end]}` where
//! offsets index into the trailing data blob (little-endian elements).
//! A special `__metadata__` key may carry an arbitrary string map.
//!
//! Supported dtypes: `F64`, `F32`, `F16`, `BF16`, `I64`, `I32`, `I8`,
//! `U8` — exactly T4's element types. `BOOL`, `F8_*`, `I16`, `U16`, `U32`,
//! `U64` are rejected with an explicit error (T4 has no such dtypes).
//!
//! Validation on read: header length bounded and in-bounds, entries
//! well-formed, offsets non-overlapping and inside the data section, and
//! `end - start == numel * dtype_size`. The writer emits contiguous,
//! non-overlapping sections — always valid per the spec.
//!
//! Cross-implementation interop is proven in the test suites: this reader
//! loads files written byte-by-byte from Python (independent writer), and
//! `tests/reference_forward.py` reads this writer's output with an
//! independent pure-NumPy reader.

use std::collections::BTreeMap;

use t4_core::{DType, Error, Result, Shape};
use t4_tensor::{Storage, Tensor};

/// Safety bound for the JSON header size (the spec has none; real files
/// are < 1 MB — anything bigger is corruption, not a model).
const MAX_HEADER_BYTES: usize = 64 * 1024 * 1024;

/// A parsed safetensors file: named tensors plus the optional metadata map.
#[derive(Debug, Clone)]
pub struct SafetensorsFile {
    /// `(name, tensor)` pairs in file order.
    pub tensors: Vec<(String, Tensor)>,
    /// The `__metadata__` map, if present.
    pub metadata: Option<serde_json::Map<String, serde_json::Value>>,
}

/// Parse a safetensors file from disk.
pub fn read_file(path: &str) -> Result<SafetensorsFile> {
    let bytes = std::fs::read(path).map_err(|e| Error::Io(format!("{path}: {e}")))?;
    let parsed = read_bytes(&bytes)?;
    Ok(parsed)
}

/// Parse a safetensors file from an in-memory buffer.
pub fn read_bytes(bytes: &[u8]) -> Result<SafetensorsFile> {
    if bytes.len() < 8 {
        return Err(Error::InvalidArgument(format!(
            "safetensors: file too short ({}) to hold the 8-byte header length",
            bytes.len()
        )));
    }
    let header_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
    if header_len == 0 {
        return Err(Error::InvalidArgument(
            "safetensors: zero-length JSON header".into(),
        ));
    }
    if header_len > MAX_HEADER_BYTES {
        return Err(Error::InvalidArgument(format!(
            "safetensors: header length {header_len} exceeds the {MAX_HEADER_BYTES} byte sanity bound"
        )));
    }
    let header_end = 8 + header_len;
    if bytes.len() < header_end {
        return Err(Error::InvalidArgument(format!(
            "safetensors: header claims {header_len} bytes but only {} remain",
            bytes.len() - 8
        )));
    }
    let header_str = std::str::from_utf8(&bytes[8..header_end])
        .map_err(|e| Error::Serde(format!("safetensors: header is not UTF-8: {e}")))?;
    let header: serde_json::Value = serde_json::from_str(header_str)
        .map_err(|e| Error::Serde(format!("safetensors: header JSON: {e}")))?;
    let map = header
        .as_object()
        .ok_or_else(|| Error::Serde("safetensors: header must be a JSON object".into()))?;

    let data = &bytes[header_end..];
    let mut tensors = Vec::with_capacity(map.len());
    let mut metadata = None;
    // Tracked as (start, end) for overlap detection.
    let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(map.len());

    for (name, entry) in map {
        if name == "__metadata__" {
            metadata = Some(
                entry
                    .as_object()
                    .ok_or_else(|| {
                        Error::Serde("safetensors: __metadata__ must be a JSON object".into())
                    })?
                    .clone(),
            );
            continue;
        }
        let entry = entry.as_object().ok_or_else(|| {
            Error::Serde(format!("safetensors: entry '{name}' must be a JSON object"))
        })?;
        let dtype_str = entry.get("dtype").and_then(|v| v.as_str()).ok_or_else(|| {
            Error::Serde(format!("safetensors: entry '{name}' has no string 'dtype'"))
        })?;
        let dtype = parse_dtype(dtype_str, name)?;
        let shape_val = entry.get("shape").ok_or_else(|| {
            Error::Serde(format!("safetensors: entry '{name}' has no 'shape' array"))
        })?;
        let shape_arr = shape_val.as_array().ok_or_else(|| {
            Error::Serde(format!(
                "safetensors: entry '{name}': 'shape' must be an array"
            ))
        })?;
        let mut dims = Vec::with_capacity(shape_arr.len());
        for d in shape_arr {
            let d = d.as_u64().ok_or_else(|| {
                Error::Serde(format!(
                    "safetensors: entry '{name}': non-integer shape dim"
                ))
            })? as usize;
            dims.push(d);
        }
        let offsets = entry.get("data_offsets").ok_or_else(|| {
            Error::Serde(format!("safetensors: entry '{name}' has no 'data_offsets'"))
        })?;
        let off_arr = offsets.as_array().ok_or_else(|| {
            Error::Serde(format!(
                "safetensors: entry '{name}': 'data_offsets' must be an array"
            ))
        })?;
        if off_arr.len() != 2 {
            return Err(Error::Serde(format!(
                "safetensors: entry '{name}': 'data_offsets' must have exactly 2 elements"
            )));
        }
        let (start, end) = (
            off_arr[0].as_u64().ok_or_else(|| {
                Error::Serde(format!("safetensors: entry '{name}': non-integer offset"))
            })? as usize,
            off_arr[1].as_u64().ok_or_else(|| {
                Error::Serde(format!("safetensors: entry '{name}': non-integer offset"))
            })? as usize,
        );
        if end < start {
            return Err(Error::InvalidArgument(format!(
                "safetensors: entry '{name}': data_offsets [{start}, {end}] are inverted"
            )));
        }
        if end > data.len() {
            return Err(Error::InvalidArgument(format!(
                "safetensors: entry '{name}' ends at {end} but the data section is only {} bytes",
                data.len()
            )));
        }
        let shape = Shape::new(dims.clone())?;
        let numel: usize = dims.iter().product();
        let expect_bytes = numel * dtype.size_bytes();
        let got_bytes = end - start;
        if got_bytes != expect_bytes {
            return Err(Error::InvalidArgument(format!(
                "safetensors: entry '{name}': shape {dims:?} of {dtype_str} needs {expect_bytes} \
                 bytes but data_offsets span {got_bytes}"
            )));
        }
        for (s0, e0) in &ranges {
            if start < *e0 && *s0 < end {
                return Err(Error::InvalidArgument(format!(
                    "safetensors: entry '{name}' data range [{start}, {end}] overlaps a \
                     previously-seen tensor range"
                )));
            }
        }
        ranges.push((start, end));

        let storage = storage_from_le_bytes(dtype, &data[start..end])?;
        let tensor = Tensor::from_storage(storage, shape)?;
        tensors.push((name.clone(), tensor));
    }

    Ok(SafetensorsFile { tensors, metadata })
}

/// Serialize named tensors into safetensors bytes (little-endian data,
/// contiguous offsets, optional metadata map).
pub fn write_bytes(
    tensors: &[(String, Tensor)],
    metadata: Option<&serde_json::Map<String, serde_json::Value>>,
) -> Result<Vec<u8>> {
    // Contiguous data layout in insertion order.
    let mut data_bytes: Vec<u8> = Vec::new();
    let mut header_entries: BTreeMap<String, serde_json::Value> = BTreeMap::new();
    for (name, t) in tensors {
        if name.is_empty() || name == "__metadata__" {
            return Err(Error::InvalidArgument(
                "safetensors: tensor names must be non-empty and not '__metadata__'".into(),
            ));
        }
        let start = data_bytes.len();
        data_bytes.extend(le_bytes_of(t)?);
        let end = data_bytes.len();
        header_entries.insert(
            name.clone(),
            serde_json::json!({
                "dtype": dtype_name(t.dtype()),
                "shape": t.dims(),
                "data_offsets": [start, end],
            }),
        );
    }
    let mut header = serde_json::Map::new();
    if let Some(md) = metadata {
        header.insert(
            "__metadata__".to_string(),
            serde_json::Value::Object(md.clone()),
        );
    }
    for (k, v) in header_entries {
        header.insert(k, v);
    }
    let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header))
        .map_err(|e| Error::Serde(format!("safetensors: serializing header: {e}")))?;
    if header_bytes.len() > MAX_HEADER_BYTES {
        return Err(Error::InvalidArgument(format!(
            "safetensors: header grew past {MAX_HEADER_BYTES} bytes"
        )));
    }
    let mut out = Vec::with_capacity(8 + header_bytes.len() + data_bytes.len());
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    out.extend_from_slice(&data_bytes);
    Ok(out)
}

/// Write named tensors to a safetensors file on disk.
pub fn write_file(
    path: &str,
    tensors: &[(String, Tensor)],
    metadata: Option<&serde_json::Map<String, serde_json::Value>>,
) -> Result<()> {
    let bytes = write_bytes(tensors, metadata)?;
    std::fs::write(path, bytes).map_err(|e| Error::Io(format!("{path}: {e}")))
}

// ---------------------------------------------------------------------------
// Dtype / element plumbing
// ---------------------------------------------------------------------------

fn parse_dtype(s: &str, name: &str) -> Result<DType> {
    match s {
        "F64" => Ok(DType::F64),
        "F32" => Ok(DType::F32),
        "F16" => Ok(DType::F16),
        "BF16" => Ok(DType::Bf16),
        "I64" => Ok(DType::I64),
        "I32" => Ok(DType::I32),
        "I8" => Ok(DType::I8),
        "U8" => Ok(DType::U8),
        other => Err(Error::InvalidArgument(format!(
            "safetensors: tensor '{name}' has dtype '{other}', which T4 does not represent \
             (supported: F64, F32, F16, BF16, I64, I32, I8, U8)"
        ))),
    }
}

fn dtype_name(dt: DType) -> &'static str {
    match dt {
        DType::F64 => "F64",
        DType::F32 => "F32",
        DType::F16 => "F16",
        DType::Bf16 => "BF16",
        DType::I64 => "I64",
        DType::I32 => "I32",
        DType::I8 => "I8",
        DType::U8 => "U8",
    }
}

/// Build a storage from little-endian raw bytes (exact, width per dtype).
pub(crate) fn storage_from_le_bytes(dt: DType, bytes: &[u8]) -> Result<Storage> {
    let len = bytes.len();
    if !len.is_multiple_of(dt.size_bytes()) {
        return Err(Error::InvalidArgument(format!(
            "safetensors: byte length {len} is not a multiple of the {dt:?} element size"
        )));
    }
    Ok(match dt {
        DType::F64 => Storage::F64(
            bytes
                .chunks_exact(8)
                .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
                .collect(),
        ),
        DType::F32 => Storage::F32(
            bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect(),
        ),
        DType::F16 => Storage::F16(
            bytes
                .chunks_exact(2)
                .map(|c| t4_core::F16::from_bits(u16::from_le_bytes(c.try_into().unwrap())))
                .collect(),
        ),
        DType::Bf16 => Storage::Bf16(
            bytes
                .chunks_exact(2)
                .map(|c| t4_core::Bf16::from_bits(u16::from_le_bytes(c.try_into().unwrap())))
                .collect(),
        ),
        DType::I64 => Storage::I64(
            bytes
                .chunks_exact(8)
                .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                .collect(),
        ),
        DType::I32 => Storage::I32(
            bytes
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                .collect(),
        ),
        DType::I8 => Storage::I8(bytes.iter().map(|&b| b as i8).collect()),
        DType::U8 => Storage::U8(bytes.to_vec()),
    })
}

/// Little-endian bytes of a tensor's logical elements, in its own dtype.
///
/// The checkpoint boundary is the only place a device-resident tensor is
/// brought to the host: safetensors is a host byte format, so
/// [`Tensor::to_cpu`] downloads once here and the encoding below is exact
/// for every supported dtype. The header dtype always names the width of
/// the bytes emitted — nothing is widened through `f64` to fake another
/// width (an `F32` payload stays 4 bytes, an `I64` value keeps all 64 bits,
/// and F16/BF16 keep their raw bit patterns).
pub(crate) fn le_bytes_of(t: &Tensor) -> Result<Vec<u8>> {
    let dt = t.dtype();
    let numel = t.numel();
    let host = t.to_cpu()?;
    let mut out = Vec::with_capacity(numel * dt.size_bytes());
    match dt {
        DType::F64 => {
            let src = host.to_contiguous()?;
            for v in element_window(src.storage().as_f64_slice(), &src, dt)? {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        DType::F32 => {
            let src = host.to_contiguous()?;
            for v in element_window(src.storage().as_f32_slice(), &src, dt)? {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        DType::F16 => {
            let src = host.to_contiguous()?;
            for v in element_window(src.storage().as_f16_slice(), &src, dt)? {
                out.extend_from_slice(&v.to_bits().to_le_bytes());
            }
        }
        DType::Bf16 => {
            let src = host.to_contiguous()?;
            for v in element_window(src.storage().as_bf16_slice(), &src, dt)? {
                out.extend_from_slice(&v.to_bits().to_le_bytes());
            }
        }
        DType::I64 => {
            let src = host.to_contiguous()?;
            for v in element_window(src.storage().as_i64_slice(), &src, dt)? {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        DType::I32 => {
            let src = host.to_contiguous()?;
            for v in element_window(src.storage().as_i32_slice(), &src, dt)? {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        DType::I8 => {
            let src = host.to_contiguous()?;
            for v in element_window(src.storage().as_i8_slice(), &src, dt)? {
                out.push(*v as u8);
            }
        }
        DType::U8 => {
            let src = host.to_contiguous()?;
            for v in element_window(src.storage().as_u8_slice(), &src, dt)? {
                out.push(*v);
            }
        }
    }
    Ok(out)
}

/// The `numel` elements of a contiguous host tensor, sliced by offset.
fn element_window<'a, T>(slice: Option<&'a [T]>, t: &Tensor, dt: DType) -> Result<&'a [T]> {
    let start = t.offset();
    slice
        .and_then(|s| s.get(start..start + t.numel()))
        .ok_or_else(|| dtype_err(t, dt))
}

fn dtype_err(t: &Tensor, dt: DType) -> Error {
    Error::InvalidArgument(format!(
        "safetensors: storage/dtype inconsistency: tensor dtype {dt:?} but its storage holds \
         {:?} on {}",
        t.storage().dtype(),
        t.device()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp_dir(tag: &str) -> std::path::PathBuf {
        // Per-test directory: tests run in parallel threads and each one
        // removes its dir on exit — a shared dir races (observed once:
        // one test's remove_dir_all deleted the other's open file).
        let d = std::env::temp_dir().join(format!("t4-st-{}-{tag}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn f32s(vals: Vec<f64>, dims: Vec<usize>) -> Tensor {
        Tensor::from_f64s(vals, Shape::new(dims).unwrap(), DType::F32).unwrap()
    }

    // ---- golden bytes: parse a file crafted by hand --------------------------

    #[test]
    fn golden_hand_crafted_file() {
        // One tensor "a": F32 [2] = [1.0, 2.0]; header built by hand.
        let header = br#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#;
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(header);
        bytes.extend_from_slice(&1.0f32.to_le_bytes());
        bytes.extend_from_slice(&2.0f32.to_le_bytes());
        let file = read_bytes(&bytes).unwrap();
        assert_eq!(file.tensors.len(), 1);
        let (name, t) = &file.tensors[0];
        assert_eq!(name, "a");
        assert_eq!(t.dtype(), DType::F32);
        assert_eq!(t.dims(), &[2]);
        assert_eq!(t.to_f64s(), vec![1.0, 2.0]);
        assert!(file.metadata.is_none());
    }

    #[test]
    fn golden_with_metadata_and_two_tensors() {
        let header = br#"{"__metadata__":{"format":"pt"},"x":{"dtype":"F64","shape":[1],"data_offsets":[0,8]},"y":{"dtype":"I64","shape":[2],"data_offsets":[8,24]}}"#;
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(header);
        bytes.extend_from_slice(&(-0.5f64).to_le_bytes());
        bytes.extend_from_slice(&7i64.to_le_bytes());
        bytes.extend_from_slice(&(-9i64).to_le_bytes());
        let file = read_bytes(&bytes).unwrap();
        assert_eq!(file.metadata.as_ref().unwrap()["format"], "pt");
        assert_eq!(file.tensors.len(), 2);
        assert_eq!(file.tensors[0].0, "x");
        assert_eq!(file.tensors[0].1.to_f64s(), vec![-0.5]);
        assert_eq!(
            file.tensors[1].1.storage().get_i64(1),
            -9,
            "I64 exact through LE bytes"
        );
    }

    // ---- round-trip: every dtype ---------------------------------------------

    #[test]
    fn round_trip_every_dtype() {
        let dir = tmp_dir("all");
        let path = dir.join("all.safetensors");
        let tensors: Vec<(String, Tensor)> = vec![
            (
                "f64".into(),
                Tensor::from_f64s(
                    vec![1.5, -2.25, 0.0],
                    Shape::new(vec![3]).unwrap(),
                    DType::F64,
                )
                .unwrap(),
            ),
            (
                "f32".into(),
                Tensor::from_f64s(vec![0.25, -8.0], Shape::new(vec![2]).unwrap(), DType::F32)
                    .unwrap(),
            ),
            (
                "f16".into(),
                Tensor::from_f64s(
                    vec![1.5, -2.25, 0.0001],
                    Shape::new(vec![3]).unwrap(),
                    DType::F16,
                )
                .unwrap(),
            ),
            (
                "bf16".into(),
                Tensor::from_f64s(vec![3.75, -0.5], Shape::new(vec![2]).unwrap(), DType::Bf16)
                    .unwrap(),
            ),
            (
                "i64".into(),
                Tensor::from_f64s(
                    vec![i32::MAX as f64, i32::MIN as f64],
                    Shape::new(vec![2]).unwrap(),
                    DType::I64,
                )
                .unwrap(),
            ),
            (
                "i32".into(),
                Tensor::from_f64s(
                    vec![-2147483648.0, 2147483647.0],
                    Shape::new(vec![2]).unwrap(),
                    DType::I32,
                )
                .unwrap(),
            ),
            (
                "i8".into(),
                Tensor::from_f64s(vec![-128.0, 127.0], Shape::new(vec![2]).unwrap(), DType::I8)
                    .unwrap(),
            ),
            (
                "u8".into(),
                Tensor::from_f64s(vec![0.0, 255.0], Shape::new(vec![2]).unwrap(), DType::U8)
                    .unwrap(),
            ),
            (
                "mat".into(),
                Tensor::from_f64s(
                    (0..6).map(|i| i as f64 * 0.5 - 1.0).collect(),
                    Shape::new(vec![2, 3]).unwrap(),
                    DType::F32,
                )
                .unwrap(),
            ),
            (
                "scalar".into(),
                Tensor::from_f64s(vec![42.0], Shape::scalar(), DType::F32).unwrap(),
            ),
        ];
        let expected: Vec<(String, Vec<f64>, DType)> = tensors
            .iter()
            .map(|(n, t)| (n.clone(), t.to_f64s(), t.dtype()))
            .collect();
        write_file(path.to_str().unwrap(), &tensors, None).unwrap();
        let file = read_file(path.to_str().unwrap()).unwrap();
        assert_eq!(file.tensors.len(), expected.len());
        // Read order is the JSON key order (alphabetical with serde_json's
        // BTreeMap), so match by name, not position.
        let by_name: std::collections::HashMap<&str, &Tensor> =
            file.tensors.iter().map(|(n, t)| (n.as_str(), t)).collect();
        for (name, want_vals, want_dt) in &expected {
            let got = by_name
                .get(name.as_str())
                .unwrap_or_else(|| panic!("tensor {name} missing after round trip"));
            assert_eq!(got.dtype(), *want_dt, "dtype of {name}");
            assert_eq!(got.to_f64s(), *want_vals, "values of {name}");
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn metadata_round_trip_and_file_write_errors() {
        let dir = tmp_dir("meta");
        let path = dir.join("meta.safetensors");
        let tensors = vec![("a".to_string(), f32s(vec![1.0, 2.0], vec![2]))];
        let mut md = serde_json::Map::new();
        md.insert("format".into(), "pt".into());
        write_file(path.to_str().unwrap(), &tensors, Some(&md)).unwrap();
        let file = read_file(path.to_str().unwrap()).unwrap();
        assert_eq!(file.metadata.as_ref().unwrap()["format"], "pt");
        assert_eq!(file.tensors[0].1.to_f64s(), vec![1.0, 2.0]);

        // Reserved name rejected by the writer.
        let bad = vec![("__metadata__".to_string(), f32s(vec![1.0], vec![1]))];
        assert!(write_file(path.to_str().unwrap(), &bad, None).is_err());
        // Writing to an unwritable path is an Io error.
        assert!(write_file("/nonexistent/dir/x.safetensors", &tensors, None).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }

    // ---- error paths -----------------------------------------------------------

    fn with_header(header: &[u8], data: &[u8]) -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(header);
        bytes.extend_from_slice(data);
        bytes
    }

    #[test]
    fn malformed_files_error() {
        // Empty / too short.
        assert!(read_bytes(&[]).is_err());
        assert!(read_bytes(&[0, 0, 0, 0, 1]).is_err());
        // Zero-length header.
        assert!(read_bytes(&with_header(b"", b"")).is_err());
        // Header not JSON.
        assert!(read_bytes(&with_header(b"not json", b"")).is_err());
        // Header claims more bytes than exist.
        let mut truncated = with_header(
            br#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
            b"",
        );
        // lie about the header length: shrink it -> data section mismatch
        let bad_len = (1u64).to_le_bytes();
        truncated[0..8].copy_from_slice(&bad_len);
        assert!(read_bytes(&truncated).is_err());
        // Overhuge header length.
        let mut huge = Vec::new();
        huge.extend_from_slice(&u64::MAX.to_le_bytes());
        huge.extend_from_slice(b"{}");
        assert!(read_bytes(&huge).is_err());
    }

    #[test]
    fn entry_validation_errors() {
        let mk = |header: &[u8]| read_bytes(&with_header(header, &[0u8; 8]));

        // Unknown dtype.
        let e = mk(br#"{"a":{"dtype":"F8_E4M3","shape":[1],"data_offsets":[0,8]}}"#).unwrap_err();
        assert!(e.to_string().contains("F8_E4M3"));
        // BOOL (unrepresentable).
        assert!(mk(br#"{"a":{"dtype":"BOOL","shape":[1],"data_offsets":[0,1]}}"#).is_err());
        // Shape/bytes mismatch: F32 [3] needs 12 bytes, offsets span 8.
        let e = mk(br#"{"a":{"dtype":"F32","shape":[3],"data_offsets":[0,8]}}"#).unwrap_err();
        assert!(e.to_string().contains("needs 12"));
        // Out-of-bounds end.
        let e = mk(br#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,16]}}"#).unwrap_err();
        assert!(e.to_string().contains("only 8"));
        // Inverted offsets.
        assert!(mk(br#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[4,0]}}"#).is_err());
        // Overlapping tensors.
        let e = read_bytes(&with_header(
            br#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"b":{"dtype":"F32","shape":[2],"data_offsets":[4,12]}}"#,
            &[0u8; 12],
        ))
        .unwrap_err();
        assert!(e.to_string().contains("overlaps"));
        // Missing fields.
        assert!(mk(br#"{"a":{"shape":[2],"data_offsets":[0,8]}}"#).is_err());
        assert!(mk(br#"{"a":{"dtype":"F32","data_offsets":[0,8]}}"#).is_err());
        assert!(mk(br#"{"a":{"dtype":"F32","shape":[2]}}"#).is_err());
        assert!(mk(br#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,4,8]}}"#).is_err());
        // Entry not an object.
        assert!(mk(br#"{"a":42}"#).is_err());
        // Header not an object.
        assert!(mk(br#"[1,2]"#).is_err());
        // __metadata__ not an object.
        assert!(mk(br#"{"__metadata__":7}"#).is_err());
    }

    #[test]
    fn f16_bf16_bit_exact_round_trip() {
        // Values chosen to exercise mantissa/exponent patterns; the round
        // trip must preserve exactly what from_f64s stored (values are f16/
        // bf16-representable, so no quantization is involved).
        for (dt, vals) in [
            (DType::F16, vec![1.5, -2.25, 0.0, -0.0, 65504.0, 5.96e-8]),
            (DType::Bf16, vec![3.75, -0.5, 1.0e-30, 0.0, -0.0, 2.0]),
        ] {
            let t = Tensor::from_f64s(vals, Shape::new(vec![6]).unwrap(), dt).unwrap();
            let stored = t.to_f64s(); // after conversion into the dtype
            let bytes = write_bytes(&[("x".into(), t)], None).unwrap();
            let file = read_bytes(&bytes).unwrap();
            let got = &file.tensors[0].1;
            assert_eq!(got.dtype(), dt);
            for (i, v) in stored.iter().enumerate() {
                assert_eq!(&got.to_f64s()[i], v, "{dt:?} element {i} not bit-exact");
            }
        }
    }

    #[test]
    fn sharded_safety_no_trailing_slack_needed() {
        // A gap between tensor sections is accepted on read (liberal in what
        // we accept); the writer always emits contiguous sections.
        let bytes = with_header(
            br#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"b":{"dtype":"F32","shape":[1],"data_offsets":[8,12]}}"#,
            &[0u8; 12],
        );
        let file = read_bytes(&bytes).unwrap();
        assert_eq!(file.tensors.len(), 2);
    }

    // ---- device-backed storage (checkpoint boundary) -------------------------

    /// Hardware stand-in for the device-storage serialization path: it
    /// reports `Device::Cuda` and hands back the bytes a real buffer would
    /// download. A checkpoint save involves no kernel, so this drives the
    /// production `to_cpu` -> `le_bytes_of` path; the driver-backed variant
    /// is `tests/gpu/gpu_phase23.rs`.
    struct HostBackedDeviceBuffer {
        vals: Vec<f32>,
    }

    impl t4_tensor::DeviceBuffer for HostBackedDeviceBuffer {
        fn len(&self) -> usize {
            self.vals.len()
        }
        fn dtype(&self) -> DType {
            DType::F32
        }
        fn device(&self) -> t4_core::Device {
            t4_core::Device::Cuda { index: 0 }
        }
        fn download_f32(&self) -> Result<Vec<f32>> {
            Ok(self.vals.clone())
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    fn device_tensor(vals: Vec<f32>, dims: Vec<usize>) -> Tensor {
        let buf: std::sync::Arc<dyn t4_tensor::DeviceBuffer> =
            std::sync::Arc::new(HostBackedDeviceBuffer { vals });
        Tensor::from_cuda(buf, Shape::new(dims).unwrap()).unwrap()
    }

    #[test]
    fn device_tensor_is_downloaded_at_the_serialization_boundary() {
        let t = device_tensor(vec![0.5, -1.25, 3.0, 0.0, -0.0, 7.5], vec![2, 3]);
        assert_eq!(t.device(), t4_core::Device::Cuda { index: 0 });
        let bytes = write_bytes(&[("w".into(), t)], None).unwrap();
        let file = read_bytes(&bytes).unwrap();
        let (name, got) = &file.tensors[0];
        assert_eq!(name, "w");
        assert_eq!(got.dtype(), DType::F32, "the file dtype must stay F32");
        assert_eq!(got.dims(), &[2, 3]);
        assert_eq!(got.device(), t4_core::Device::Cpu);
        assert_eq!(got.to_f64s(), vec![0.5, -1.25, 3.0, 0.0, -0.0, 7.5]);
        assert!(
            got.to_f64s()[4].is_sign_negative(),
            "negative zero lost its sign"
        );
        let header_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
        assert_eq!(
            bytes.len(),
            8 + header_len + 6 * 4,
            "F32 payload must be 4 bytes per element, not an f64 widening"
        );
    }

    #[test]
    fn device_view_serializes_logical_order() {
        let t = device_tensor(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]);
        let view = t.transpose(0, 1).unwrap();
        assert_eq!(view.device(), t4_core::Device::Cuda { index: 0 });
        let file = read_bytes(&write_bytes(&[("v".into(), view)], None).unwrap()).unwrap();
        let got = &file.tensors[0].1;
        assert_eq!(got.dims(), &[3, 2]);
        assert_eq!(
            got.to_f64s(),
            vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0],
            "a strided device view must serialize its logical order"
        );
    }

    #[test]
    fn strided_host_tensor_writes_logical_values() {
        let t = f32s((0..6).map(|i| i as f64).collect(), vec![2, 3]);
        let view = t.transpose(0, 1).unwrap();
        let file = read_bytes(&write_bytes(&[("v".into(), view)], None).unwrap()).unwrap();
        assert_eq!(file.tensors[0].1.dims(), &[3, 2]);
        assert_eq!(
            file.tensors[0].1.to_f64s(),
            vec![0.0, 3.0, 1.0, 4.0, 2.0, 5.0]
        );
    }

    #[test]
    fn integer_and_float_payloads_keep_every_bit() {
        // i64 values above 2^53 are not representable in f64: widening
        // through f64 (the old path) silently changed them.
        let i64_vals = vec![
            i64::MAX,
            i64::MIN,
            (1i64 << 53) + 1,
            -((1i64 << 53) + 1),
            0,
            -1,
        ];
        let t = Tensor::from_storage(
            Storage::I64(i64_vals.clone()),
            Shape::new(vec![i64_vals.len()]).unwrap(),
        )
        .unwrap();
        let file = read_bytes(&write_bytes(&[("i".into(), t)], None).unwrap()).unwrap();
        let got = &file.tensors[0].1;
        assert_eq!(got.dtype(), DType::I64);
        assert_eq!(got.to_i64s(), i64_vals);

        // F16/BF16 raw bit patterns: NaN payloads, -0.0, subnormals, Inf.
        for (dt, bits) in [
            (DType::F16, vec![0x7C01u16, 0x8000, 0x0001, 0x3C00, 0xFC00]),
            (DType::Bf16, vec![0x7F81u16, 0x8000, 0x0001, 0x3F80, 0xFF80]),
        ] {
            let storage = match dt {
                DType::F16 => {
                    Storage::F16(bits.iter().map(|&b| t4_core::F16::from_bits(b)).collect())
                }
                DType::Bf16 => {
                    Storage::Bf16(bits.iter().map(|&b| t4_core::Bf16::from_bits(b)).collect())
                }
                _ => unreachable!(),
            };
            let t = Tensor::from_storage(storage, Shape::new(vec![bits.len()]).unwrap()).unwrap();
            let file = read_bytes(&write_bytes(&[("x".into(), t)], None).unwrap()).unwrap();
            let got = &file.tensors[0].1;
            assert_eq!(got.dtype(), dt);
            let got_bits: Vec<u16> = match got.storage() {
                Storage::F16(v) => v.iter().map(|x| x.to_bits()).collect(),
                Storage::Bf16(v) => v.iter().map(|x| x.to_bits()).collect(),
                _ => panic!("round trip changed the storage variant"),
            };
            assert_eq!(got_bits, bits, "{dt:?} bit patterns changed");
        }

        // I8 keeps its two's-complement bytes.
        let t = Tensor::from_storage(
            Storage::I8(vec![-128, -1, 0, 127]),
            Shape::new(vec![4]).unwrap(),
        )
        .unwrap();
        let file = read_bytes(&write_bytes(&[("b".into(), t)], None).unwrap()).unwrap();
        let got = &file.tensors[0].1;
        assert_eq!(got.dtype(), DType::I8);
        assert_eq!(got.to_i64s(), vec![-128, -1, 0, 127]);
    }
}

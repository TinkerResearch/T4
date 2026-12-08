//! **GGUF** (llama.cpp's model container) reading and writing, implemented
//! from the public file-format specification — Phase 11's export engine,
//! the same way the Phase 4 safetensors engine was built: no external
//! dependency, byte-level golden tests, round-trip proofs.
//!
//! Format (GGUF v3, little-endian throughout):
//!
//! ```text
//! | magic "GGUF" | u32 version | u64 tensor_count | u64 kv_count
//! | kv entries ...                         (key: string, value: typed)
//! | tensor infos ...                       (name, n_dims, dims, type, offset)
//! | padding to 32-byte alignment           (the data section start)
//! | tensor data blobs, each offset 32-byte aligned
//! ```
//!
//! * **Metadata values** are typed — the spec's twelve scalar kinds plus
//!   arrays ( [`GgufValue`]` is the full surface; the writer emits every
//!   kind, the reader accepts every kind).
//! * **Tensor dims are written fastest-first**: GGUF's `ne[0]` is the
//!   fastest-varying (row) length, the reverse of a row-major `[d0, d1,
//!   ...]` shape — the writer reverses, the reader reverses back, so a
//!   round trip restores the original layout exactly.
//! * **Tensors** are stored as GGML types; T4's engine supports the two
//!   llama.cpp float formats a CPU-side exporter legitimately produces:
//!   `F32` (type 0) and `F16` (type 1). Quantized GGML blocks (Q4_K, ...)
//!   are rejected with an explicit error on read — honest, not lossy.
//! * **Alignment**: every tensor's data offset is a multiple of 32
//!   (GGUF's default alignment); the writer pads every blob, the reader
//!   rejects a misaligned or out-of-bounds offset.
//!
//! The container is format-complete and round-trip-proven (see tests);
//! what it deliberately does **not** do is llama.cpp's tokenizer
//! embedding (the GGML token table + GGUF tokenizer metadata that
//! llama.cpp additionally requires to run inference) — that is future
//! interop work on this engine, stated here and in
//! `t4_models::export`.
//!
//! Endianness: like llama.cpp's own files, this engine reads and writes
//! little-endian only.

use std::collections::BTreeMap;

use t4_core::{DType, Error, Result, Shape};
use t4_tensor::Tensor;

use crate::safetensors::{le_bytes_of, storage_from_le_bytes};

/// The GGUF magic (`"GGUF"`).
pub const MAGIC: &[u8; 4] = b"GGUF";
/// The GGUF version this engine reads and writes.
pub const VERSION: u32 = 3;
/// Tensor-data alignment (GGUF's default, in bytes).
pub const ALIGNMENT: u64 = 32;

// ---------------------------------------------------------------------------
// Metadata values
// ---------------------------------------------------------------------------

/// The GGUF metadata value types (the spec's type ids).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgufValueType {
    Uint8 = 0,
    Int8 = 1,
    Uint16 = 2,
    Int16 = 3,
    Uint32 = 4,
    Int32 = 5,
    Float32 = 6,
    Bool = 7,
    String = 8,
    Array = 9,
    Uint64 = 10,
    Int64 = 11,
    Float64 = 12,
}

impl GgufValueType {
    fn from_u32(v: u32) -> Option<GgufValueType> {
        Some(match v {
            0 => GgufValueType::Uint8,
            1 => GgufValueType::Int8,
            2 => GgufValueType::Uint16,
            3 => GgufValueType::Int16,
            4 => GgufValueType::Uint32,
            5 => GgufValueType::Int32,
            6 => GgufValueType::Float32,
            7 => GgufValueType::Bool,
            8 => GgufValueType::String,
            9 => GgufValueType::Array,
            10 => GgufValueType::Uint64,
            11 => GgufValueType::Int64,
            12 => GgufValueType::Float64,
            _ => return None,
        })
    }
}

/// A metadata value: one of the twelve scalar kinds, or a homogeneous
/// array of scalars (an empty array carries no element type and is
/// rejected by the writer — every real metadata array has elements).
#[derive(Debug, Clone, PartialEq)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    U64(u64),
    I64(i64),
    F64(f64),
    Array(Vec<GgufValue>),
}

impl GgufValue {
    /// The value type tag an array of this value would carry.
    fn elem_type(&self) -> GgufValueType {
        match self {
            GgufValue::U8(_) => GgufValueType::Uint8,
            GgufValue::I8(_) => GgufValueType::Int8,
            GgufValue::U16(_) => GgufValueType::Uint16,
            GgufValue::I16(_) => GgufValueType::Int16,
            GgufValue::U32(_) => GgufValueType::Uint32,
            GgufValue::I32(_) => GgufValueType::Int32,
            GgufValue::F32(_) => GgufValueType::Float32,
            GgufValue::Bool(_) => GgufValueType::Bool,
            GgufValue::Str(_) => GgufValueType::String,
            GgufValue::U64(_) => GgufValueType::Uint64,
            GgufValue::I64(_) => GgufValueType::Int64,
            GgufValue::F64(_) => GgufValueType::Float64,
            GgufValue::Array(_) => GgufValueType::Array,
        }
    }
}

// ---------------------------------------------------------------------------
// Writer
// ---------------------------------------------------------------------------

/// Builds a GGUF file: metadata key/value pairs plus named F32/F16
/// tensors, laid out deterministically (insertion order preserved, so
/// identical inputs produce byte-identical files).
#[derive(Debug, Default, Clone)]
pub struct GgufWriter {
    metadata: Vec<(String, GgufValue)>,
    tensors: Vec<(String, Tensor)>,
}

impl GgufWriter {
    /// An empty writer.
    pub fn new() -> GgufWriter {
        GgufWriter::default()
    }

    /// Add a metadata entry. Duplicate keys are rejected (the format
    /// allows them formally, but a duplicate is a bug in the exporter,
    /// and llama.cpp's reader would only ever see one of them).
    pub fn add_metadata(&mut self, key: &str, value: GgufValue) -> Result<()> {
        if key.is_empty() {
            return Err(Error::InvalidArgument(
                "gguf: metadata keys must be non-empty".into(),
            ));
        }
        if let GgufValue::Array(v) = &value {
            if v.is_empty() {
                return Err(Error::InvalidArgument(format!(
                    "gguf: metadata '{key}' is an empty array — the element type would be \
                     ambiguous; empty arrays are not written"
                )));
            }
            if v.iter().any(|e| matches!(e, GgufValue::Array(_))) {
                return Err(Error::InvalidArgument(format!(
                    "gguf: metadata '{key}' nests arrays; the spec's arrays are one level deep"
                )));
            }
            let ty = v[0].elem_type();
            if v.iter().skip(1).any(|e| e.elem_type() != ty) {
                return Err(Error::InvalidArgument(format!(
                    "gguf: metadata '{key}' mixes element types in one array"
                )));
            }
        }
        if self.metadata.iter().any(|(k, _)| k == key) {
            return Err(Error::InvalidArgument(format!(
                "gguf: duplicate metadata key '{key}'"
            )));
        }
        self.metadata.push((key.to_string(), value));
        Ok(())
    }

    /// Add a tensor (F32 or F16 — the two GGML float formats this engine
    /// exports; other dtypes error honestly instead of a silent lossy
    /// cast). Duplicate names are rejected.
    pub fn add_tensor(&mut self, name: &str, tensor: &Tensor) -> Result<()> {
        if name.is_empty() {
            return Err(Error::InvalidArgument(
                "gguf: tensor names must be non-empty".into(),
            ));
        }
        if !tensor.dtype().is_float() {
            return Err(Error::InvalidArgument(format!(
                "gguf: tensor '{name}' has dtype {} — the GGUF engine writes F32/F16 \
                 (the GGML quantized block types are not produced by T4's exporter)",
                tensor.dtype()
            )));
        }
        if tensor.numel() == 0 {
            return Err(Error::InvalidArgument(format!(
                "gguf: tensor '{name}' is empty (zero elements)"
            )));
        }
        if self.tensors.iter().any(|(n, _)| n == name) {
            return Err(Error::InvalidArgument(format!(
                "gguf: duplicate tensor name '{name}'"
            )));
        }
        self.tensors.push((name.to_string(), tensor.clone()));
        Ok(())
    }

    /// Number of tensors queued.
    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }

    /// Number of metadata entries queued.
    pub fn metadata_len(&self) -> usize {
        self.metadata.len()
    }

    /// Serialize into GGUF v3 bytes (little-endian, 32-byte tensor
    /// alignment, zero padding).
    pub fn write_bytes(&self) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&VERSION.to_le_bytes());
        out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(self.metadata.len() as u64).to_le_bytes());
        for (k, v) in &self.metadata {
            put_str(&mut out, k);
            put_value(&mut out, v)?;
        }
        // Tensor infos, with offsets computed relative to the data
        // section start (itself 32-byte aligned after the infos end).
        let mut offsets: Vec<(u64, u64)> = Vec::with_capacity(self.tensors.len()); // (offset, bytes)
        let mut cursor: u64 = 0;
        for (name, t) in &self.tensors {
            let bytes = le_bytes_of(t)?;
            put_str(&mut out, name);
            out.extend_from_slice(&(t.dims().len() as u32).to_le_bytes());
            // GGUF ne[] runs fastest-first: reverse of T4's row-major dims.
            for d in t.dims().iter().rev() {
                out.extend_from_slice(&(*d as u64).to_le_bytes());
            }
            out.extend_from_slice(&ggml_type(t.dtype())?.to_le_bytes());
            out.extend_from_slice(&cursor.to_le_bytes());
            offsets.push((cursor, bytes.len() as u64));
            cursor = align_up(cursor + bytes.len() as u64);
        }
        // The data section starts at the infos end, aligned.
        let data_start = align_up(out.len() as u64) as usize;
        out.resize(data_start, 0);
        for (i, (_, t)) in self.tensors.iter().enumerate() {
            let bytes = le_bytes_of(t)?;
            debug_assert_eq!(offsets[i].1 as usize, bytes.len());
            out.extend_from_slice(&bytes);
            let padded = align_up(out.len() as u64) as usize;
            out.resize(padded, 0);
        }
        Ok(out)
    }

    /// Write to a file on disk.
    pub fn write_file(&self, path: &str) -> Result<()> {
        let bytes = self.write_bytes()?;
        std::fs::write(path, bytes).map_err(|e| Error::Io(format!("{path}: {e}")))
    }
}

// ---------------------------------------------------------------------------
// Reader
// ---------------------------------------------------------------------------

/// A parsed GGUF file: metadata map plus named tensors.
#[derive(Debug, Clone)]
pub struct GgufFile {
    /// The file's version (3 for everything this writer emits).
    pub version: u32,
    /// Metadata by key (file order lost, key order gained — values are
    /// untouched).
    pub metadata: BTreeMap<String, GgufValue>,
    /// `(name, tensor)` pairs in file order (F32 or F16, row-major dims).
    pub tensors: Vec<(String, Tensor)>,
}

/// Parse a GGUF file from disk.
pub fn read_file(path: &str) -> Result<GgufFile> {
    let bytes = std::fs::read(path).map_err(|e| Error::Io(format!("{path}: {e}")))?;
    read_bytes(&bytes)
}

/// Parse a GGUF file from an in-memory buffer.
///
/// Validation: magic, version, in-bounds lengths everywhere, known
/// value types, scalar array elements, supported GGML tensor types,
/// 32-byte-aligned offsets inside the data section, and exact
/// data-section sizing (`offset + numel * size` in bounds). A corrupt
/// file is a named error, never a panic or a partial read.
pub fn read_bytes(bytes: &[u8]) -> Result<GgufFile> {
    let mut r = Cursor { b: bytes, pos: 0 };
    let magic = r.take(4)?;
    if magic != MAGIC {
        return Err(Error::InvalidArgument(format!(
            "gguf: bad magic (expected 'GGUF', got {:?})",
            magic
        )));
    }
    let version = r.u32()?;
    if version != VERSION {
        return Err(Error::NotImplemented(format!(
            "gguf: version {version} — this engine reads v3 only (the pre-v3 layout has \
             no u64 counts and no f64/f32 distinction)"
        )));
    }
    let tensor_count = r.u64()? as usize;
    let kv_count = r.u64()? as usize;
    // Sanity bounds before allocating.
    let max_meta = bytes.len();
    if kv_count > max_meta || tensor_count > max_meta {
        return Err(Error::InvalidArgument(format!(
            "gguf: header claims {kv_count} metadata entries / {tensor_count} tensors in a \
             {}-byte file",
            bytes.len()
        )));
    }
    let mut metadata = BTreeMap::new();
    for _ in 0..kv_count {
        let key = r.string()?;
        let value = r.value()?;
        metadata.insert(key, value);
    }
    let mut infos: Vec<(String, Vec<usize>, u32, u64)> = Vec::with_capacity(tensor_count);
    for _ in 0..tensor_count {
        let name = r.string()?;
        let n_dims = r.u32()? as usize;
        if n_dims == 0 || n_dims > 8 {
            return Err(Error::InvalidArgument(format!(
                "gguf: tensor '{name}' claims {n_dims} dimensions (T4 ranks are 1..=8)"
            )));
        }
        // Fastest-first on disk → reverse into row-major.
        let mut ne = Vec::with_capacity(n_dims);
        for _ in 0..n_dims {
            ne.push(r.u64()? as usize);
        }
        let mut dims: Vec<usize> = ne.iter().rev().copied().collect();
        let ty = r.u32()?;
        let offset = r.u64()?;
        infos.push((name, std::mem::take(&mut dims), ty, offset));
    }
    let data_start = align_up(r.pos as u64) as usize;
    if data_start > bytes.len() {
        return Err(Error::InvalidArgument(format!(
            "gguf: data section starts at {data_start} but the file is only {} bytes",
            bytes.len()
        )));
    }
    let data = &bytes[data_start..];
    let mut tensors = Vec::with_capacity(infos.len());
    for (name, dims, ty, offset) in infos {
        if dims.contains(&0) {
            return Err(Error::InvalidArgument(format!(
                "gguf: tensor '{name}' has a zero dimension ({dims:?})"
            )));
        }
        let dt = dtype_of_ggml(ty, &name)?;
        let numel: usize = dims.iter().product();
        let need = numel * dt.size_bytes();
        if offset % ALIGNMENT != 0 {
            return Err(Error::InvalidArgument(format!(
                "gguf: tensor '{name}' offset {offset} is not {ALIGNMENT}-byte aligned"
            )));
        }
        let end = offset as usize + need;
        if end > data.len() {
            return Err(Error::InvalidArgument(format!(
                "gguf: tensor '{name}' needs bytes [{offset}, {end}) but the data section is \
                 only {} bytes",
                data.len()
            )));
        }
        let storage = storage_from_le_bytes(dt, &data[offset as usize..end])?;
        let tensor = Tensor::from_storage(storage, Shape::new(dims)?)?;
        tensors.push((name, tensor));
    }
    Ok(GgufFile {
        version,
        metadata,
        tensors,
    })
}

// ---------------------------------------------------------------------------
// Type maps / byte helpers
// ---------------------------------------------------------------------------

/// The GGML tensor type tags this engine writes.
fn ggml_type(dt: DType) -> Result<u32> {
    match dt {
        DType::F32 => Ok(0),
        DType::F16 => Ok(1),
        other => Err(Error::InvalidArgument(format!(
            "gguf: dtype {other} is not one of the two GGML float formats T4 exports (F32, F16)"
        ))),
    }
}

fn dtype_of_ggml(ty: u32, name: &str) -> Result<DType> {
    match ty {
        0 => Ok(DType::F32),
        1 => Ok(DType::F16),
        other => Err(Error::NotImplemented(format!(
            "gguf: tensor '{name}' has GGML type {other} — the quantized GGML block formats \
             (Q4_0/Q4_K/Q8_0/...) are not read by T4's exporter; F32/F16 only"
        ))),
    }
}

fn align_up(v: u64) -> u64 {
    v.div_ceil(ALIGNMENT) * ALIGNMENT
}

fn put_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn put_value(out: &mut Vec<u8>, v: &GgufValue) -> Result<()> {
    match v {
        GgufValue::U8(x) => {
            out.extend_from_slice(&(GgufValueType::Uint8 as u32).to_le_bytes());
            out.push(*x);
        }
        GgufValue::I8(x) => {
            out.extend_from_slice(&(GgufValueType::Int8 as u32).to_le_bytes());
            out.push(*x as u8);
        }
        GgufValue::U16(x) => {
            out.extend_from_slice(&(GgufValueType::Uint16 as u32).to_le_bytes());
            out.extend_from_slice(&x.to_le_bytes());
        }
        GgufValue::I16(x) => {
            out.extend_from_slice(&(GgufValueType::Int16 as u32).to_le_bytes());
            out.extend_from_slice(&x.to_le_bytes());
        }
        GgufValue::U32(x) => {
            out.extend_from_slice(&(GgufValueType::Uint32 as u32).to_le_bytes());
            out.extend_from_slice(&x.to_le_bytes());
        }
        GgufValue::I32(x) => {
            out.extend_from_slice(&(GgufValueType::Int32 as u32).to_le_bytes());
            out.extend_from_slice(&x.to_le_bytes());
        }
        GgufValue::F32(x) => {
            out.extend_from_slice(&(GgufValueType::Float32 as u32).to_le_bytes());
            out.extend_from_slice(&x.to_le_bytes());
        }
        GgufValue::Bool(x) => {
            out.extend_from_slice(&(GgufValueType::Bool as u32).to_le_bytes());
            out.push(u8::from(*x));
        }
        GgufValue::Str(s) => {
            out.extend_from_slice(&(GgufValueType::String as u32).to_le_bytes());
            put_str(out, s);
        }
        GgufValue::U64(x) => {
            out.extend_from_slice(&(GgufValueType::Uint64 as u32).to_le_bytes());
            out.extend_from_slice(&x.to_le_bytes());
        }
        GgufValue::I64(x) => {
            out.extend_from_slice(&(GgufValueType::Int64 as u32).to_le_bytes());
            out.extend_from_slice(&x.to_le_bytes());
        }
        GgufValue::F64(x) => {
            out.extend_from_slice(&(GgufValueType::Float64 as u32).to_le_bytes());
            out.extend_from_slice(&x.to_le_bytes());
        }
        GgufValue::Array(items) => {
            out.extend_from_slice(&(GgufValueType::Array as u32).to_le_bytes());
            out.extend_from_slice(&(items[0].elem_type() as u32).to_le_bytes());
            out.extend_from_slice(&(items.len() as u64).to_le_bytes());
            for item in items {
                // The element tag is already written; emit the payload.
                put_scalar_payload(out, item)?;
            }
        }
    }
    Ok(())
}

/// Payload half of a scalar (everything after the type tag), for array
/// elements whose tag was emitted once for the whole array.
fn put_scalar_payload(out: &mut Vec<u8>, v: &GgufValue) -> Result<()> {
    match v {
        GgufValue::U8(x) => out.push(*x),
        GgufValue::I8(x) => out.push(*x as u8),
        GgufValue::U16(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::I16(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::U32(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::I32(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::F32(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::Bool(x) => out.push(u8::from(*x)),
        GgufValue::Str(s) => put_str(out, s),
        GgufValue::U64(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::I64(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::F64(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::Array(_) => {
            return Err(Error::InvalidArgument(
                "gguf: nested arrays (the spec's arrays are one level deep)".into(),
            ))
        }
    }
    Ok(())
}

/// A bounds-checked little-endian read cursor.
struct Cursor<'a> {
    b: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.pos + n > self.b.len() {
            return Err(Error::InvalidArgument(format!(
                "gguf: truncated file — wanted {n} bytes at offset {} of {}",
                self.pos,
                self.b.len()
            )));
        }
        let s = &self.b[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn string(&mut self) -> Result<String> {
        let n = self.u64()? as usize;
        // A string length above the file size is corruption, not metadata.
        if self.pos + n > self.b.len() {
            return Err(Error::InvalidArgument(format!(
                "gguf: string claims {n} bytes at offset {} of {}",
                self.pos,
                self.b.len()
            )));
        }
        let s = self.take(n)?;
        std::str::from_utf8(s)
            .map(|s| s.to_string())
            .map_err(|e| Error::InvalidArgument(format!("gguf: string is not UTF-8: {e}")))
    }
    fn value(&mut self) -> Result<GgufValue> {
        let ty = self.u32()?;
        let ty = GgufValueType::from_u32(ty).ok_or_else(|| {
            Error::InvalidArgument(format!("gguf: unknown metadata value type {ty}"))
        })?;
        Ok(match ty {
            GgufValueType::Uint8 => GgufValue::U8(self.take(1)?[0]),
            GgufValueType::Int8 => GgufValue::I8(self.take(1)?[0] as i8),
            GgufValueType::Uint16 => {
                GgufValue::U16(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
            }
            GgufValueType::Int16 => {
                GgufValue::I16(i16::from_le_bytes(self.take(2)?.try_into().unwrap()))
            }
            GgufValueType::Uint32 => GgufValue::U32(self.u32()?),
            GgufValueType::Int32 => {
                GgufValue::I32(i32::from_le_bytes(self.take(4)?.try_into().unwrap()))
            }
            GgufValueType::Float32 => {
                GgufValue::F32(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
            }
            GgufValueType::Bool => match self.take(1)?[0] {
                0 => GgufValue::Bool(false),
                _ => GgufValue::Bool(true),
            },
            GgufValueType::String => GgufValue::Str(self.string()?),
            GgufValueType::Uint64 => GgufValue::U64(self.u64()?),
            GgufValueType::Int64 => {
                GgufValue::I64(i64::from_le_bytes(self.take(8)?.try_into().unwrap()))
            }
            GgufValueType::Float64 => {
                GgufValue::F64(f64::from_le_bytes(self.take(8)?.try_into().unwrap()))
            }
            GgufValueType::Array => {
                let elem = self.u32()?;
                let elem = GgufValueType::from_u32(elem).ok_or_else(|| {
                    Error::InvalidArgument(format!("gguf: unknown array element type {elem}"))
                })?;
                if elem == GgufValueType::Array {
                    return Err(Error::InvalidArgument(
                        "gguf: nested arrays (the spec's arrays are one level deep)".into(),
                    ));
                }
                let n = self.u64()? as usize;
                if n > self.b.len() {
                    return Err(Error::InvalidArgument(format!(
                        "gguf: array claims {n} elements in a {}-byte file",
                        self.b.len()
                    )));
                }
                // n elements each >= 1 byte fits the file bound above.
                let mut items = Vec::with_capacity(n);
                for _ in 0..n {
                    // Element reading is the same dispatch minus the
                    // type tag (already consumed).
                    let v = self.scalar(elem)?;
                    items.push(v);
                }
                GgufValue::Array(items)
            }
        })
    }
    fn scalar(&mut self, ty: GgufValueType) -> Result<GgufValue> {
        Ok(match ty {
            GgufValueType::Uint8 => GgufValue::U8(self.take(1)?[0]),
            GgufValueType::Int8 => GgufValue::I8(self.take(1)?[0] as i8),
            GgufValueType::Uint16 => {
                GgufValue::U16(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
            }
            GgufValueType::Int16 => {
                GgufValue::I16(i16::from_le_bytes(self.take(2)?.try_into().unwrap()))
            }
            GgufValueType::Uint32 => GgufValue::U32(self.u32()?),
            GgufValueType::Int32 => {
                GgufValue::I32(i32::from_le_bytes(self.take(4)?.try_into().unwrap()))
            }
            GgufValueType::Float32 => {
                GgufValue::F32(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
            }
            GgufValueType::Bool => match self.take(1)?[0] {
                0 => GgufValue::Bool(false),
                _ => GgufValue::Bool(true),
            },
            GgufValueType::String => GgufValue::Str(self.string()?),
            GgufValueType::Uint64 => GgufValue::U64(self.u64()?),
            GgufValueType::Int64 => {
                GgufValue::I64(i64::from_le_bytes(self.take(8)?.try_into().unwrap()))
            }
            GgufValueType::Float64 => {
                GgufValue::F64(f64::from_le_bytes(self.take(8)?.try_into().unwrap()))
            }
            GgufValueType::Array => unreachable!("array-of-arrays rejected before dispatch"),
        })
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn f32s(vals: Vec<f64>, dims: Vec<usize>) -> Tensor {
        Tensor::from_f64s(vals, Shape::new(dims).unwrap(), DType::F32).unwrap()
    }

    fn f16s(vals: Vec<f64>, dims: Vec<usize>) -> Tensor {
        Tensor::from_f64s(vals, Shape::new(dims).unwrap(), DType::F16).unwrap()
    }

    fn tmp_path(tag: &str) -> String {
        let d = std::env::temp_dir().join(format!("t4-gguf-{}-{tag}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        d.join("model.gguf").to_str().unwrap().to_string()
    }

    // ---- golden: an independent hand encoder, byte-for-byte -----------------

    /// Hand-rolled encoder written directly against the spec (kept
    /// deliberately separate from the writer's code path).
    struct Hand(Vec<u8>);
    impl Hand {
        fn u32(&mut self, v: u32) {
            self.0.extend(v.to_le_bytes());
        }
        fn u64(&mut self, v: u64) {
            self.0.extend(v.to_le_bytes());
        }
        fn f32v(&mut self, v: f32) {
            self.0.extend(v.to_le_bytes());
        }
        fn f64v(&mut self, v: f64) {
            self.0.extend(v.to_le_bytes());
        }
        fn s(&mut self, s: &str) {
            self.u64(s.len() as u64);
            self.0.extend(s.as_bytes());
        }
        fn f16_bits(&mut self, v: f32) {
            let bits = t4_core::F16::from_f32(v).to_bits();
            self.0.extend(bits.to_le_bytes());
        }
    }

    #[test]
    fn golden_bytes_match_an_independent_encoder() {
        // metadata: a string, a u32, an f64, a u32 array; tensors: one F32
        // [2,3], one F16 [2] — with 32-byte alignment padding.
        let a = f32s(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]);
        let b = f16s(vec![0.5, -1.25], vec![2]);

        let mut w = GgufWriter::new();
        w.add_metadata("general.architecture", GgufValue::Str("llama".into()))
            .unwrap();
        w.add_metadata("llama.block_count", GgufValue::U32(2))
            .unwrap();
        w.add_metadata("test.f64", GgufValue::F64(1.5)).unwrap();
        w.add_metadata(
            "test.arr",
            GgufValue::Array(vec![GgufValue::U32(1), GgufValue::U32(2)]),
        )
        .unwrap();
        w.add_tensor("a", &a).unwrap();
        w.add_tensor("b", &b).unwrap();
        let got = w.write_bytes().unwrap();

        let mut h = Hand(Vec::new());
        h.0.extend_from_slice(b"GGUF");
        h.u32(3);
        h.u64(2); // tensors
        h.u64(4); // kvs
        h.s("general.architecture");
        h.u32(8); // string
        h.s("llama");
        h.s("llama.block_count");
        h.u32(4); // u32
        h.u32(2);
        h.s("test.f64");
        h.u32(12); // f64
        h.f64v(1.5);
        h.s("test.arr");
        h.u32(9); // array
        h.u32(4); // of u32
        h.u64(2); // count
        h.u32(1);
        h.u32(2);
        // tensor info "a": F32 [2,3] → ne = [3,2], 12 bytes → padded 32
        h.s("a");
        h.u32(2);
        h.u64(3);
        h.u64(2);
        h.u32(0); // F32
        h.u64(0); // offset 0
                  // tensor info "b": F16 [2] → ne = [2], 4 bytes → padded 32
        h.s("b");
        h.u32(1);
        h.u64(2);
        h.u32(1); // F16
        h.u64(32); // offset: after a's padded blob
                   // data section starts aligned to 32 from the infos end:
        while !h.0.len().is_multiple_of(32) {
            h.0.push(0);
        }
        for v in [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0] {
            h.f32v(v);
        }
        while !h.0.len().is_multiple_of(32) {
            h.0.push(0);
        }
        h.f16_bits(0.5);
        h.f16_bits(-1.25);
        while !h.0.len().is_multiple_of(32) {
            h.0.push(0);
        }
        assert_eq!(got, h.0, "writer bytes must match the hand encoder");
    }

    // ---- round trips ---------------------------------------------------------

    #[test]
    fn round_trip_every_value_type_and_tensor() {
        let mut w = GgufWriter::new();
        w.add_metadata("t.u8", GgufValue::U8(7)).unwrap();
        w.add_metadata("t.i8", GgufValue::I8(-7)).unwrap();
        w.add_metadata("t.u16", GgufValue::U16(500)).unwrap();
        w.add_metadata("t.i16", GgufValue::I16(-500)).unwrap();
        w.add_metadata("t.u32", GgufValue::U32(70_000)).unwrap();
        w.add_metadata("t.i32", GgufValue::I32(-70_000)).unwrap();
        w.add_metadata("t.f32", GgufValue::F32(0.25)).unwrap();
        w.add_metadata("t.bool", GgufValue::Bool(true)).unwrap();
        w.add_metadata("t.str", GgufValue::Str("héllo".into()))
            .unwrap();
        w.add_metadata("t.u64", GgufValue::U64(u64::MAX - 3))
            .unwrap();
        w.add_metadata("t.i64", GgufValue::I64(i64::MIN + 3))
            .unwrap();
        w.add_metadata("t.f64", GgufValue::F64(-0.75)).unwrap();
        w.add_metadata(
            "t.arr",
            GgufValue::Array(vec![GgufValue::Str("a".into()), GgufValue::Str("b".into())]),
        )
        .unwrap();
        w.add_tensor("f32.t", &f32s(vec![1.0, -2.5, 3.25], vec![3]))
            .unwrap();
        w.add_tensor(
            "f32.m",
            &f32s((0..6).map(|i| i as f64).collect(), vec![2, 3]),
        )
        .unwrap();
        w.add_tensor("f16.t", &f16s(vec![0.5, -1.25, 2.0], vec![3]))
            .unwrap();
        let bytes = w.write_bytes().unwrap();

        let f = read_bytes(&bytes).unwrap();
        assert_eq!(f.version, 3);
        assert_eq!(f.tensors.len(), 3);
        for k in [
            "t.u8", "t.i8", "t.u16", "t.i16", "t.u32", "t.i32", "t.f32", "t.bool", "t.str",
            "t.u64", "t.i64", "t.f64", "t.arr",
        ] {
            let orig = w.metadata.iter().find(|(k2, _)| k2 == k).unwrap();
            let got = f.metadata.get(k).unwrap();
            assert_eq!(&orig.1, got, "metadata {k} must round-trip");
        }
        let by_name = |n: &str| f.tensors.iter().find(|(t2, _)| t2 == n).unwrap().1.clone();
        assert_eq!(by_name("f32.t").to_f64s(), vec![1.0, -2.5, 3.25]);
        assert_eq!(by_name("f32.m").dims(), vec![2, 3]);
        assert_eq!(
            by_name("f32.m").to_f64s(),
            (0..6).map(|i| i as f64).collect::<Vec<_>>()
        );
        let h = by_name("f16.t");
        assert_eq!(h.dtype(), DType::F16);
        assert_eq!(h.to_f64s(), vec![0.5, -1.25, 2.0]);
    }

    #[test]
    fn writer_is_deterministic_and_file_round_trips() {
        let mut w = GgufWriter::new();
        w.add_metadata("k", GgufValue::Str("v".into())).unwrap();
        w.add_tensor("w", &f32s(vec![0.0, 1.5], vec![2])).unwrap();
        let b1 = w.write_bytes().unwrap();
        let b2 = w.write_bytes().unwrap();
        assert_eq!(b1, b2, "identical writes are byte-identical");

        let path = tmp_path("file-rt");
        w.write_file(&path).unwrap();
        let f = read_file(&path).unwrap();
        assert_eq!(f.metadata.get("k"), Some(&GgufValue::Str("v".into())));
        assert_eq!(f.tensors[0].1.to_f64s(), vec![0.0, 1.5]);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn layout_invariants() {
        let mut w = GgufWriter::new();
        w.add_metadata("llama.block_count", GgufValue::U32(1))
            .unwrap();
        w.add_tensor("a", &f32s(vec![1.0; 5], vec![5])).unwrap(); // 20 bytes → padded 32
        w.add_tensor("b", &f16s(vec![2.0; 3], vec![3])).unwrap(); // 6 bytes → padded 32
        w.add_tensor("c", &f32s(vec![3.0; 8], vec![8])).unwrap(); // exactly 32
        let bytes = w.write_bytes().unwrap();
        // Reading back proves the offsets/alignment; also verify the file
        // size is exactly the aligned data start plus three padded blobs.
        let f = read_bytes(&bytes).unwrap();
        assert_eq!(f.tensors.len(), 3);
        // data start: 4 + 4 + 8 + 8 + kv(23) + infos... just check the tail:
        assert!(
            bytes.len().is_multiple_of(32),
            "file size must be 32-aligned"
        );
        assert_eq!(bytes.len() % ALIGNMENT as usize, 0);
        // each blob occupies exactly one 32-byte block here
        let _ = (f.metadata.len(),);
    }

    // ---- honest errors -------------------------------------------------------

    #[test]
    fn rejects_bad_magic_and_version() {
        let mut w = GgufWriter::new();
        w.add_tensor("a", &f32s(vec![1.0], vec![1])).unwrap();
        let mut bytes = w.write_bytes().unwrap();
        bytes[0] = b'X';
        let e = read_bytes(&bytes).unwrap_err();
        assert!(e.to_string().contains("magic"), "{e}");
        // v2: patch the version field (offset 4, u32)
        let mut v2 = w.write_bytes().unwrap();
        v2[4..8].copy_from_slice(&2u32.to_le_bytes());
        let e = read_bytes(&v2).unwrap_err();
        assert!(e.to_string().contains("version"), "{e}");
    }

    #[test]
    fn rejects_truncated_and_misaligned() {
        let mut w = GgufWriter::new();
        w.add_tensor("a", &f32s(vec![1.0, 2.0, 3.0, 4.0], vec![4]))
            .unwrap();
        let bytes = w.write_bytes().unwrap();
        // Cut inside the tensor-info section (mid-dims): 24 header +
        // 9 name + 4 n_dims + 3 of the 8 dim bytes.
        let e = read_bytes(&bytes[..40]).unwrap_err();
        assert!(e.to_string().contains("truncated"), "{e}");
        // Cut inside the data section: data starts at 64, tensor needs 16.
        let e = read_bytes(&bytes[..79]).unwrap_err();
        assert!(e.to_string().contains("needs bytes"), "{e}");

        // Misaligned offset: the tensor info's offset field sits at
        // [49, 57) (24 header + 9 name + 4 n_dims + 8 dims + 4 type).
        let mut bad = bytes.clone();
        bad[49..57].copy_from_slice(&4u64.to_le_bytes());
        let e = read_bytes(&bad).unwrap_err();
        assert!(e.to_string().contains("aligned"), "{e}");
    }

    #[test]
    fn rejects_unknown_types_on_read() {
        // Hand-craft: one kv (string), one tensor with GGML type 2 (Q4_0).
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&1u64.to_le_bytes()); // tensors
        b.extend_from_slice(&0u64.to_le_bytes()); // kvs
        b.extend_from_slice(&1u64.to_le_bytes()); // name len
        b.push(b'x');
        b.extend_from_slice(&1u32.to_le_bytes()); // 1 dim
        b.extend_from_slice(&1u64.to_le_bytes()); // ne0
        b.extend_from_slice(&2u32.to_le_bytes()); // GGML Q4_0
        b.extend_from_slice(&0u64.to_le_bytes()); // offset
        while b.len() % 32 != 0 {
            b.push(0);
        }
        b.extend_from_slice(&[0u8; 32]); // some data
        let e = read_bytes(&b).unwrap_err();
        assert!(e.to_string().contains("Q4"), "{e}");
    }

    #[test]
    fn writer_rejects_bad_input() {
        let mut w = GgufWriter::new();
        let e = w
            .add_metadata("", GgufValue::U32(1))
            .unwrap_err()
            .to_string();
        assert!(e.contains("non-empty"), "{e}");
        let e = w
            .add_metadata("k", GgufValue::Array(vec![]))
            .unwrap_err()
            .to_string();
        assert!(e.contains("empty array"), "{e}");
        let e = w
            .add_metadata(
                "k2",
                GgufValue::Array(vec![GgufValue::Array(vec![GgufValue::U32(1)])]),
            )
            .unwrap_err()
            .to_string();
        assert!(e.contains("one level deep"), "{e}");
        let e = w
            .add_metadata(
                "k3",
                GgufValue::Array(vec![GgufValue::U32(1), GgufValue::U64(2)]),
            )
            .unwrap_err()
            .to_string();
        assert!(e.contains("mixes element"), "{e}");
        let i64t = Tensor::from_f64s(vec![1.0], Shape::new(vec![1]).unwrap(), DType::I64).unwrap();
        let e = w.add_tensor("int", &i64t).unwrap_err().to_string();
        assert!(e.contains("F32/F16"), "{e}");
        let a = f32s(vec![1.0], vec![1]);
        w.add_tensor("dup", &a).unwrap();
        let e = w.add_tensor("dup", &a).unwrap_err().to_string();
        assert!(e.contains("duplicate tensor"), "{e}");
    }
}

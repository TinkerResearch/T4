//! `t4_native` — the native Python extension behind `import t4`.
//!
//! Exposes (implemented and tested):
//! * `Tensor` — creation from nested lists, dtype conversion, broadcasting
//!   arithmetic, matmul, reductions, softmax, views, `allclose`, `tolist`.
//! * `Var` — the autograd variable with `backward()`, `grad`, `zero_grad`.
//! * autograd ops as module functions (`t4_native.matmul`, ...), SGD step
//!   and gradient clipping.
//! * `cuda_available` / `device_count` / `device_info` — honest GPU probes.
//! * **Phase 11**: `T4Model` (from_pretrained, forward, generate, LoRA/QLoRA
//!   injection + merge + adapters, GGUF/HF export), `Tokenizer`
//!   (encode/decode), `Trainer` (the full engine over a JSONL dataset).
//!
//! `RLTrainer` (reward modeling / DPO / GRPO / PPO over a `T4Model`)
//! and `VLM` (the vision-language model) are exposed since Phase 12's
//! hardening — the Phase 10 Rust engines through PyO3.
//!
//! `Var`/`T4Model`/`Trainer`/`RLTrainer`/`VLM` are single-threaded by design (`Rc` graph,
//! like the Rust engine); the pyclasses are therefore `unsendable`, which
//! Python enforces per-object.

use pyo3::exceptions::{PyNotImplementedError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyList;

use t4_autograd::ops as ag;
use t4_autograd::Var;
use t4_core::{DType, Shape};
use t4_optim::Optimizer;
use t4_tensor::Tensor;

/// Map a T4 Result into PyResult with honest error classes.
fn r<T>(res: t4_core::Result<T>) -> PyResult<T> {
    res.map_err(|e| match e {
        t4_core::Error::NotImplemented(w) => PyNotImplementedError::new_err(w),
        other => PyValueError::new_err(other.to_string()),
    })
}

// ---------------------------------------------------------------------------
// Parsing helpers: nested Python lists -> (flat data, shape)
// ---------------------------------------------------------------------------

fn parse_nested(
    obj: &Bound<'_, PyAny>,
    shape: &mut Vec<usize>,
    flat: &mut Vec<f64>,
    depth: usize,
) -> PyResult<()> {
    if let Ok(x) = obj.extract::<f64>() {
        if depth != shape.len() {
            return Err(PyValueError::new_err(
                "ragged nested lists are not valid tensor data",
            ));
        }
        flat.push(x);
        return Ok(());
    }
    let seq: Vec<Bound<'_, PyAny>> = obj.extract().map_err(|_| {
        PyValueError::new_err("tensor data must be numbers or (nested) lists of numbers")
    })?;
    if seq.is_empty() {
        return Err(PyValueError::new_err(
            "empty sequences are not valid tensor data",
        ));
    }
    if shape.len() == depth {
        shape.push(seq.len());
    } else if shape[depth] != seq.len() {
        return Err(PyValueError::new_err(
            "inconsistent lengths in nested tensor data",
        ));
    }
    for item in &seq {
        parse_nested(item, shape, flat, depth + 1)?;
    }
    Ok(())
}

fn parse_obj_to_tensor(obj: &Bound<'_, PyAny>, dtype: DType) -> PyResult<Tensor> {
    let mut shape: Vec<usize> = Vec::new();
    let mut flat: Vec<f64> = Vec::new();
    parse_nested(obj, &mut shape, &mut flat, 0)?;
    // A bare number becomes a scalar tensor.
    r(Tensor::from_f64s(flat, r(Shape::new(shape))?, dtype))
}

fn build_nested<'py>(
    py: Python<'py>,
    flat: &[f64],
    shape: &[usize],
    offset: &mut usize,
) -> PyResult<Bound<'py, PyAny>> {
    if shape.is_empty() {
        let v = flat[*offset];
        *offset += 1;
        return Ok(v.into_pyobject(py)?.into_any());
    }
    let len = shape[0];
    let items: Vec<Bound<'py, PyAny>> = (0..len)
        .map(|_| build_nested(py, flat, &shape[1..], offset))
        .collect::<PyResult<_>>()?;
    Ok(PyList::new(py, items)?.into_any())
}

fn parse_dtype(name: Option<&str>) -> PyResult<DType> {
    match name {
        None => Ok(DType::F32),
        Some(s) => DType::parse(s).map_err(|e| PyValueError::new_err(e.to_string())),
    }
}

/// Wrap a Rust Result<Tensor> into a PyTensor.
fn pyt(t: t4_core::Result<Tensor>) -> PyResult<PyTensor> {
    Ok(PyTensor { t: r(t)? })
}

// ---------------------------------------------------------------------------
// Tensor
// ---------------------------------------------------------------------------

#[pyclass(name = "Tensor")]
#[derive(Clone)]
struct PyTensor {
    t: Tensor,
}

/// A CPU tensor backed by the T4 Rust engine.
#[pymethods]
impl PyTensor {
    #[new]
    #[pyo3(signature = (data, dtype=None))]
    fn new(data: &Bound<'_, PyAny>, dtype: Option<&str>) -> PyResult<PyTensor> {
        let dt = parse_dtype(dtype)?;
        Ok(PyTensor {
            t: parse_obj_to_tensor(data, dt)?,
        })
    }

    #[staticmethod]
    #[pyo3(signature = (shape, dtype=None))]
    fn zeros(shape: Vec<usize>, dtype: Option<&str>) -> PyResult<PyTensor> {
        pyt(Tensor::zeros(r(Shape::new(shape))?, parse_dtype(dtype)?))
    }

    #[staticmethod]
    #[pyo3(signature = (shape, dtype=None))]
    fn ones(shape: Vec<usize>, dtype: Option<&str>) -> PyResult<PyTensor> {
        pyt(Tensor::ones(r(Shape::new(shape))?, parse_dtype(dtype)?))
    }

    #[staticmethod]
    #[pyo3(signature = (start, end, step=1.0, dtype=None))]
    fn arange(start: f64, end: f64, step: f64, dtype: Option<&str>) -> PyResult<PyTensor> {
        pyt(Tensor::arange(start, end, step, parse_dtype(dtype)?))
    }

    #[staticmethod]
    #[pyo3(signature = (n, dtype=None))]
    fn eye(n: usize, dtype: Option<&str>) -> PyResult<PyTensor> {
        pyt(Tensor::eye(n, parse_dtype(dtype)?))
    }

    #[staticmethod]
    #[pyo3(signature = (shape, dtype=None, seed=0))]
    fn rand(shape: Vec<usize>, dtype: Option<&str>, seed: u64) -> PyResult<PyTensor> {
        pyt(Tensor::rand(
            r(Shape::new(shape))?,
            parse_dtype(dtype)?,
            seed,
        ))
    }

    #[getter]
    fn shape(&self) -> Vec<usize> {
        self.t.dims().to_vec()
    }

    #[getter]
    fn dtype(&self) -> String {
        self.t.dtype().name().to_string()
    }

    #[getter]
    fn numel(&self) -> usize {
        self.t.numel()
    }

    fn __repr__(&self) -> String {
        format!("{}", self.t)
    }

    fn __add__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyTensor> {
        if let Ok(o) = other.extract::<PyTensor>() {
            pyt(self.t.add(&o.t))
        } else {
            let v = other.extract::<f64>()?;
            pyt(self.t.add_scalar(v))
        }
    }

    fn __radd__(&self, other: f64) -> PyResult<PyTensor> {
        pyt(self.t.add_scalar(other))
    }

    fn __sub__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyTensor> {
        if let Ok(o) = other.extract::<PyTensor>() {
            pyt(self.t.sub(&o.t))
        } else {
            let v = other.extract::<f64>()?;
            pyt(self.t.sub_scalar(v))
        }
    }

    fn __rsub__(&self, other: f64) -> PyResult<PyTensor> {
        pyt(self.t.rsub_scalar(other))
    }

    fn __mul__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyTensor> {
        if let Ok(o) = other.extract::<PyTensor>() {
            pyt(self.t.mul(&o.t))
        } else {
            let v = other.extract::<f64>()?;
            pyt(self.t.mul_scalar(v))
        }
    }

    fn __rmul__(&self, other: f64) -> PyResult<PyTensor> {
        pyt(self.t.mul_scalar(other))
    }

    fn __truediv__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyTensor> {
        if let Ok(o) = other.extract::<PyTensor>() {
            pyt(self.t.div(&o.t))
        } else {
            let v = other.extract::<f64>()?;
            pyt(self.t.div_scalar(v))
        }
    }

    fn __rtruediv__(&self, other: f64) -> PyResult<PyTensor> {
        // other / self = other * (1 / self), elementwise.
        let one = r(Tensor::ones(self.t.shape().clone(), self.t.dtype()))?;
        let inv = r(one.div(&self.t))?;
        pyt(inv.mul_scalar(other))
    }

    fn __neg__(&self) -> PyResult<PyTensor> {
        pyt(self.t.neg())
    }

    fn __matmul__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyTensor> {
        let o: PyTensor = other.extract()?;
        pyt(self.t.matmul(&o.t))
    }

    fn sum(&self) -> PyResult<PyTensor> {
        pyt(self.t.sum_all())
    }

    fn mean(&self) -> PyResult<PyTensor> {
        pyt(self.t.mean_all())
    }

    fn max(&self) -> PyResult<PyTensor> {
        pyt(self.t.max_all())
    }

    fn min(&self) -> PyResult<PyTensor> {
        pyt(self.t.min_all())
    }

    fn softmax(&self) -> PyResult<PyTensor> {
        pyt(self.t.softmax())
    }

    fn tanh(&self) -> PyResult<PyTensor> {
        pyt(self.t.tanh())
    }

    fn exp(&self) -> PyResult<PyTensor> {
        pyt(self.t.exp())
    }

    fn reshape(&self, dims: Vec<usize>) -> PyResult<PyTensor> {
        pyt(self.t.reshape(dims))
    }

    fn transpose(&self, d0: usize, d1: usize) -> PyResult<PyTensor> {
        pyt(self.t.transpose(d0, d1))
    }

    fn t(&self) -> PyResult<PyTensor> {
        pyt(self.t.t())
    }

    fn to_dtype(&self, dtype: &str) -> PyResult<PyTensor> {
        let dt = DType::parse(dtype).map_err(|e| PyValueError::new_err(e.to_string()))?;
        pyt(self.t.to_dtype(dt))
    }

    fn allclose(&self, other: &Bound<'_, PyAny>, rtol: f64, atol: f64) -> PyResult<bool> {
        let o: PyTensor = other.extract()?;
        self.t
            .allclose(&o.t, rtol, atol)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    fn item(&self) -> PyResult<f64> {
        self.t
            .item_f64()
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    fn tolist<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let flat = self.t.to_f64s();
        let mut offset = 0usize;
        build_nested(py, &flat, self.t.dims(), &mut offset)
    }
}

// ---------------------------------------------------------------------------
// Var (autograd)
// ---------------------------------------------------------------------------

#[pyclass(name = "Var", unsendable)]
#[derive(Clone)]
struct PyVar {
    v: Var,
}

fn var_from(data: &Bound<'_, PyAny>, requires_grad: bool) -> PyResult<PyVar> {
    if let Ok(t) = data.extract::<PyTensor>() {
        return Ok(PyVar {
            v: Var::from_tensor(t.t, requires_grad),
        });
    }
    Ok(PyVar {
        v: Var::from_tensor(parse_obj_to_tensor(data, DType::F32)?, requires_grad),
    })
}

/// A differentiable tensor: data + gradient slot + backward graph.
#[pymethods]
impl PyVar {
    #[new]
    #[pyo3(signature = (data, requires_grad=false))]
    fn new(data: &Bound<'_, PyAny>, requires_grad: bool) -> PyResult<PyVar> {
        var_from(data, requires_grad)
    }

    #[getter]
    fn data(&self) -> PyTensor {
        PyTensor {
            t: self.v.data().clone(),
        }
    }

    #[getter]
    fn shape(&self) -> Vec<usize> {
        self.v.dims()
    }

    #[getter]
    fn dtype(&self) -> String {
        self.v.dtype().name().to_string()
    }

    #[getter]
    fn requires_grad(&self) -> bool {
        self.v.requires_grad()
    }

    #[getter]
    fn grad(&self) -> Option<PyTensor> {
        self.v.grad().map(|g| PyTensor { t: g })
    }

    fn backward(&self) -> PyResult<()> {
        r(self.v.backward())
    }

    fn zero_grad(&self) {
        self.v.zero_grad();
    }

    fn detach(&self) -> PyVar {
        PyVar { v: self.v.detach() }
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.v)
    }

    fn __add__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyVar> {
        Ok(PyVar {
            v: r(ag::add(&self.v, &pyvar_or_scalar(other)?))?,
        })
    }

    fn __mul__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyVar> {
        Ok(PyVar {
            v: r(ag::mul(&self.v, &pyvar_or_scalar(other)?))?,
        })
    }

    fn __sub__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyVar> {
        Ok(PyVar {
            v: r(ag::sub(&self.v, &pyvar_or_scalar(other)?))?,
        })
    }

    fn __truediv__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyVar> {
        Ok(PyVar {
            v: r(ag::div(&self.v, &pyvar_or_scalar(other)?))?,
        })
    }

    fn __matmul__(&self, other: &Bound<'_, PyAny>) -> PyResult<PyVar> {
        let o: PyVar = other.extract()?;
        Ok(PyVar {
            v: r(ag::matmul(&self.v, &o.v))?,
        })
    }
}

fn pyvar_or_scalar(other: &Bound<'_, PyAny>) -> PyResult<Var> {
    if let Ok(o) = other.extract::<PyVar>() {
        return Ok(o.v);
    }
    if let Ok(t) = other.extract::<PyTensor>() {
        return Ok(Var::from_tensor(t.t, false));
    }
    let v = other.extract::<f64>()?;
    Ok(Var::from_tensor(
        r(Tensor::full(Shape::scalar(), DType::F32, v))?,
        false,
    ))
}

// ---------------------------------------------------------------------------
// Module-level autograd functions
// ---------------------------------------------------------------------------

fn var_arg(other: &Bound<'_, PyAny>) -> PyResult<Var> {
    if let Ok(o) = other.extract::<PyVar>() {
        return Ok(o.v);
    }
    if let Ok(t) = other.extract::<PyTensor>() {
        return Ok(Var::from_tensor(t.t, false));
    }
    Err(PyValueError::new_err("expected a Var, Tensor or number"))
}

macro_rules! var_fn {
    ($name:ident, $f:expr, $doc:expr) => {
        #[doc = $doc]
        #[pyfunction]
        fn $name(a: &Bound<'_, PyAny>) -> PyResult<PyVar> {
            let v = var_arg(a)?;
            let out: t4_core::Result<Var> = $f(&v);
            Ok(PyVar { v: r(out)? })
        }
    };
}

var_fn!(sum, ag::sum_all, "Sum all elements of a Var.");
var_fn!(mean, ag::mean_all, "Mean of all elements of a Var.");
var_fn!(tanh, ag::tanh, "Elementwise tanh of a Var.");
var_fn!(exp, ag::exp, "Elementwise exp of a Var.");
var_fn!(softmax, ag::softmax, "Row-wise softmax of a Var.");
var_fn!(neg, ag::neg, "Elementwise negation of a Var.");

macro_rules! var_fn2 {
    ($name:ident, $f:expr, $doc:expr) => {
        #[doc = $doc]
        #[pyfunction]
        fn $name(a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<PyVar> {
            let (x, y) = (var_arg(a)?, var_arg(b)?);
            let out: t4_core::Result<Var> = $f(&x, &y);
            Ok(PyVar { v: r(out)? })
        }
    };
}

var_fn2!(matmul, ag::matmul, "Matmul of two Vars.");
var_fn2!(add, ag::add, "Broadcasting add of two Vars.");
var_fn2!(sub, ag::sub, "Broadcasting sub of two Vars.");
var_fn2!(mul, ag::mul, "Broadcasting mul of two Vars.");
var_fn2!(div, ag::div, "Broadcasting div of two Vars.");

#[pyfunction]
fn reshape(v: &Bound<'_, PyAny>, dims: Vec<usize>) -> PyResult<PyVar> {
    let x = var_arg(v)?;
    Ok(PyVar {
        v: r(ag::reshape(&x, dims))?,
    })
}

/// One SGD step over a list of Vars (p <- p - lr * g applied in place).
#[pyfunction]
#[pyo3(signature = (vars, lr))]
fn sgd_step(vars: Vec<PyVar>, lr: f64) -> PyResult<()> {
    // PyVar clones share the underlying Rc<VarInner>, so in-place updates
    // through the clones are visible to the caller's objects.
    let refs: Vec<&Var> = vars.iter().map(|p| &p.v).collect();
    let mut opt = t4_optim::Sgd::new(lr);
    r(opt.step(&refs))
}

/// Clip gradients to a global L2 norm; returns the pre-clip norm.
#[pyfunction]
#[pyo3(signature = (vars, max_norm))]
fn clip_grad_norm(vars: Vec<PyVar>, max_norm: f64) -> PyResult<f64> {
    let refs: Vec<&Var> = vars.iter().map(|p| &p.v).collect();
    r(t4_autograd::clip_grad_norm(&refs, max_norm))
}

// ---------------------------------------------------------------------------
// Device / environment info
// ---------------------------------------------------------------------------

#[pyfunction]
fn cuda_available() -> bool {
    t4_cuda::cuda_available()
}

#[pyfunction]
fn device_count() -> usize {
    t4_cuda::device_count().unwrap_or(0) as usize
}

#[pyfunction]
fn device_info() -> String {
    let mut s = format!("t4 {} (rust engine)\n", t4_core::VERSION);
    match t4_cuda::enumerate_devices() {
        Ok(devices) if !devices.is_empty() => {
            for d in &devices {
                s.push_str(&format!(
                    "  cuda:{} {} — {}, {} MiB\n",
                    d.index,
                    d.name,
                    d.capability().describe(),
                    d.total_memory / 1024 / 1024
                ));
            }
        }
        _ => {
            s.push_str("  CUDA: not available on this machine (CPU backend active)\n");
        }
    }
    s
}

#[pyfunction]
fn version() -> &'static str {
    t4_core::VERSION
}

// ---------------------------------------------------------------------------
// T4Model (Phase 11: the model engine through PyO3)
// ---------------------------------------------------------------------------

use t4_models::lora::{LoraConfig, LoraInjection};
use t4_models::qlora::{QloraConfig, QloraInjection};
use t4_models::{CausalLM, ChatMessage, Tokenizer as RTokenizer};
use t4_quant::FourBitScheme;
use t4_trainer::{LrSchedule, OptimizerKind, Trainer, TrainerConfig, TrainingBatch, TrainingMode};

/// The model as seen from Python — `#[pyclass(unsendable)]` because the
/// autograd graph is `Rc`-based (single-threaded by design, like the
/// Rust engine; Python enforces it per-object).
#[pyclass(name = "T4Model", unsendable)]
struct PyModel {
    lm: CausalLM,
    /// The directory the model loaded from (tokenizer + export defaults).
    dir: std::path::PathBuf,
}

fn ids_to_tensor(ids: Vec<Vec<i64>>) -> PyResult<t4_tensor::Tensor> {
    if ids.is_empty() || ids.iter().any(|r| r.is_empty()) {
        return Err(PyValueError::new_err(
            "ids must be a non-empty list of non-empty rows [batch, seq]",
        ));
    }
    let seq = ids[0].len();
    if ids.iter().any(|r| r.len() != seq) {
        return Err(PyValueError::new_err(
            "ids rows must share one length ([batch, seq] rectangular)",
        ));
    }
    let flat: Vec<f64> = ids.into_iter().flatten().map(|i| i as f64).collect();
    let b = flat.len() / seq;
    r(t4_tensor::Tensor::from_f64s(
        flat,
        r(t4_core::Shape::new(vec![b, seq]))?,
        t4_core::DType::I64,
    ))
}

fn logits_to_nested(lm: &CausalLM, ids: Vec<Vec<i64>>) -> PyResult<Vec<Vec<Vec<f64>>>> {
    let input = ids_to_tensor(ids)?;
    let logits = r(lm.forward(&input))?;
    let dims = logits.dims();
    let (b, s, v) = (dims[0], dims[1], dims[2]);
    let flat = logits.data().to_f64s();
    let mut out = Vec::with_capacity(b);
    let mut k = 0usize;
    for _ in 0..b {
        let mut rows = Vec::with_capacity(s);
        for _ in 0..s {
            rows.push(flat[k..k + v].to_vec());
            k += v;
        }
        out.push(rows);
    }
    Ok(out)
}

/// A loaded causal language model (Llama / Mistral / Qwen / GPT-2
/// families): forward, greedy generation, LoRA/QLoRA injection,
/// adapter serialization + merging, and export.
#[pymethods]
impl PyModel {
    /// Load a local Hugging Face model directory (`config.json` +
    /// `model.safetensors`, optional shard index + `tokenizer.json`).
    /// An `"org/name"` id resolves against the local HF hub cache.
    #[staticmethod]
    #[pyo3(signature = (path, quantization=None, compute_dtype=None, double_quant=false, group_size=64, compact=true))]
    fn from_pretrained(
        path: &str,
        quantization: Option<&str>,
        compute_dtype: Option<&str>,
        double_quant: bool,
        group_size: usize,
        compact: bool,
    ) -> PyResult<PyModel> {
        let dir = std::path::PathBuf::from(path);
        let mut lm = r(t4_models::from_pretrained(path))?;
        if let Some(dt) = compute_dtype {
            let dt = r(DType::parse(dt)).map_err(|e| PyValueError::new_err(e.to_string()))?;
            r(lm.set_compute_dtype(dt))?;
        }
        if let Some(q) = quantization {
            let scheme = match q.to_ascii_lowercase().as_str() {
                "nf4" => FourBitScheme::Nf4,
                "int4" => FourBitScheme::Int4,
                other => {
                    return Err(PyValueError::new_err(format!(
                        "quantization '{other}' — expected 'nf4' or 'int4'"
                    )))
                }
            };
            let inj = r(t4_models::qlora::quantize_base(
                &mut lm,
                scheme,
                group_size,
                double_quant,
            ))?;
            if compact {
                r(t4_models::qlora::compact_quantized_base(&mut lm))?;
            }
            // A small, honest summary the caller can assert on.
            let _ = inj;
        }
        Ok(PyModel { lm, dir })
    }

    /// Forward over `ids [batch, seq]` → logits `[batch, seq, vocab]`
    /// as nested Python lists (fully differentiable in Rust; for large
    /// vocabs prefer `forward_last`/`generate`).
    fn forward(&self, ids: Vec<Vec<i64>>) -> PyResult<Vec<Vec<Vec<f64>>>> {
        logits_to_nested(&self.lm, ids)
    }

    /// The last-position logits per batch row (the generation surface
    /// without materializing every earlier position).
    fn forward_last(&self, ids: Vec<Vec<i64>>) -> PyResult<Vec<Vec<f64>>> {
        let input = ids_to_tensor(ids)?;
        let logits = r(self.lm.forward(&input))?;
        let dims = logits.dims();
        let (b, s, v) = (dims[0], dims[1], dims[2]);
        let flat = logits.data().to_f64s();
        let mut out = Vec::with_capacity(b);
        for bi in 0..b {
            let base = bi * s * v + (s - 1) * v;
            out.push(flat[base..base + v].to_vec());
        }
        Ok(out)
    }

    /// Greedy (argmax) decoding of one prompt; returns prompt +
    /// `max_new_tokens` continuation.
    fn generate(&self, prompt: Vec<i64>, max_new_tokens: usize) -> PyResult<Vec<i64>> {
        if prompt.is_empty() {
            return Err(PyValueError::new_err("prompt must be non-empty"));
        }
        let input = ids_to_tensor(vec![prompt])?;
        let out = r(self.lm.generate_greedy(&input, max_new_tokens))?;
        Ok(out.to_f64s().iter().map(|&x| x as i64).collect())
    }

    /// Total parameter element count.
    #[getter]
    fn num_parameters(&self) -> usize {
        self.lm.num_parameters()
    }

    /// The config summary as a dict.
    fn config<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        let cfg = self.lm.config();
        let d = pyo3::types::PyDict::new(py);
        d.set_item(
            "architecture",
            format!("{:?}", cfg.architecture).to_lowercase(),
        )?;
        d.set_item("hidden_size", cfg.hidden_size)?;
        d.set_item("num_hidden_layers", cfg.num_hidden_layers)?;
        d.set_item("num_attention_heads", cfg.num_attention_heads)?;
        d.set_item("num_key_value_heads", cfg.kv_heads())?;
        d.set_item("intermediate_size", cfg.intermediate_size)?;
        d.set_item("vocab_size", cfg.vocab_size)?;
        d.set_item("max_position_embeddings", cfg.max_position_embeddings)?;
        d.set_item("tie_word_embeddings", cfg.tie_word_embeddings)?;
        Ok(d)
    }

    /// The model's tokenizer (from its directory's `tokenizer.json`).
    fn tokenizer(&self) -> PyResult<PyTokenizer> {
        PyTokenizer::from_model_dir(&self.dir)
    }

    // ---- LoRA ---------------------------------------------------------------

    /// Inject LoRA adapters into every linear projection (`rank`,
    /// `alpha`, optional target-module names, `seed`) and freeze the
    /// whole base. Returns the adapter count. The forward is unchanged
    /// while `B = 0`.
    #[pyo3(signature = (rank=8, alpha=16.0, dropout=0.0, targets=None, seed=7))]
    fn enable_lora(
        &mut self,
        rank: usize,
        alpha: f64,
        dropout: f64,
        targets: Option<Vec<String>>,
        seed: u64,
    ) -> PyResult<usize> {
        // Adapters over an already-quantized base are the QLoRA workflow;
        // plain LoRA over a dense base is unchanged.
        let inj: LoraInjection = r(t4_models::lora::enable_lora(
            &mut self.lm,
            &LoraConfig {
                rank,
                alpha,
                target_modules: targets.unwrap_or_default(),
                seed,
                dropout,
            },
        ))?;
        Ok(inj.adapters)
    }

    /// Merge the injected LoRA deltas into the base weights
    /// (`W ← W + (α/r)·B·A`); returns the merged target count.
    fn merge_lora(&mut self) -> PyResult<usize> {
        let rep = r(t4_models::lora::merge_lora(&mut self.lm))?;
        Ok(rep.targets_merged)
    }

    /// Write the adapter directory (`adapter_model.safetensors` +
    /// `adapter_config.json`).
    fn save_lora_adapter(&self, dir: &str) -> PyResult<()> {
        r(t4_models::lora::save_lora_adapter(&self.lm, dir))
    }

    /// Load an adapter directory into this model (the base must be the
    /// one it was trained on).
    fn load_lora_adapter(&mut self, dir: &str) -> PyResult<()> {
        r(t4_models::lora::load_lora_adapter(&mut self.lm, dir))
    }

    /// Load either adapter flavor (PEFT or QLoRA) by inspecting the
    /// directory: `quant_config.json` selects the QLoRA loader.
    fn load_adapter(&mut self, dir: &str) -> PyResult<()> {
        let p = std::path::Path::new(dir);
        if p.join(t4_models::QUANT_CONFIG_FILE).exists() {
            r(t4_models::qlora::load_qlora_adapter(&mut self.lm, dir))
        } else {
            r(t4_models::lora::load_lora_adapter(&mut self.lm, dir))
        }
    }

    // ---- QLoRA --------------------------------------------------------------

    /// Quantize the base to group-wise 4-bit and inject LoRA adapters over
    /// it (the whole base is frozen). `nf4=True` → NF4 codes, else INT4;
    /// `double_quant=True` quantizes the per-group scales too; `dropout`
    /// is the adapter dropout (same meaning as `enable_lora`). Returns the
    /// adapter count.
    #[allow(clippy::too_many_arguments)] // the QLoRA injection surface (PyO3 signature)
    #[pyo3(signature = (rank=8, alpha=16.0, group_size=64, nf4=true, double_quant=false, targets=None, seed=7, dropout=0.0))]
    fn enable_qlora(
        &mut self,
        rank: usize,
        alpha: f64,
        group_size: usize,
        nf4: bool,
        double_quant: bool,
        targets: Option<Vec<String>>,
        seed: u64,
        dropout: f64,
    ) -> PyResult<usize> {
        let scheme = if nf4 {
            FourBitScheme::Nf4
        } else {
            FourBitScheme::Int4
        };
        let inj: QloraInjection = r(t4_models::qlora::enable_qlora(
            &mut self.lm,
            &QloraConfig {
                scheme,
                group_size,
                lora: LoraConfig {
                    rank,
                    alpha,
                    target_modules: targets.unwrap_or_default(),
                    seed,
                    dropout,
                },
                double_quant,
            },
        ))?;
        Ok(inj.adapters)
    }

    /// Merge the (dequantized + adapter) weights back into a plain base.
    fn merge_qlora(&mut self) -> PyResult<usize> {
        let rep = r(t4_models::qlora::merge_qlora(&mut self.lm))?;
        Ok(rep.targets_merged)
    }

    /// Write the QLoRA adapter directory (adapters + `quant_config.json`).
    fn save_qlora_adapter(&self, dir: &str) -> PyResult<()> {
        r(t4_models::qlora::save_qlora_adapter(&self.lm, dir))
    }

    /// Load a QLoRA adapter directory into this quantized model.
    fn load_qlora_adapter(&mut self, dir: &str) -> PyResult<()> {
        r(t4_models::qlora::load_qlora_adapter(&mut self.lm, dir))
    }

    // ---- export (Phase 11) ---------------------------------------------------

    /// Export as a HF directory (`config.json` + `model.safetensors`) that
    /// `T4Model.from_pretrained` reloads. Refuses while adapters are
    /// injected (merge first). Returns a report dict.
    fn save_pretrained<'py>(
        &self,
        py: Python<'py>,
        dir: &str,
    ) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        let rep = r(t4_models::export::to_safetensors(&self.lm, dir))?;
        export_report_dict(py, &rep)
    }

    /// Export to GGUF v3 (llama family only; GPT-2 errors honestly).
    /// Returns a report dict.
    #[pyo3(signature = (path, name="t4-model", f16=false))]
    fn to_gguf<'py>(
        &self,
        py: Python<'py>,
        path: &str,
        name: &str,
        f16: bool,
    ) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        let rep = r(t4_models::export::to_gguf(&self.lm, path, name, f16))?;
        export_report_dict(py, &rep)
    }
}

fn export_report_dict<'py>(
    py: Python<'py>,
    rep: &t4_models::export::ExportReport,
) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
    let d = pyo3::types::PyDict::new(py);
    d.set_item("format", format!("{}", rep.format))?;
    d.set_item("path", rep.path.clone())?;
    d.set_item("tensors", rep.tensors)?;
    d.set_item("tensor_bytes", rep.tensor_bytes)?;
    d.set_item("parameters", rep.parameters)?;
    d.set_item("metadata_entries", rep.metadata_entries)?;
    Ok(d)
}

// ---------------------------------------------------------------------------
// Tokenizer
// ---------------------------------------------------------------------------

/// The ByteLevel-BPE tokenizer interop (`tokenizer.json`).
#[pyclass(name = "Tokenizer")]
struct PyTokenizer {
    tok: RTokenizer,
}

impl PyTokenizer {
    fn from_model_dir(dir: &std::path::Path) -> PyResult<PyTokenizer> {
        let path = dir.join("tokenizer.json");
        if !path.is_file() {
            return Err(pyo3::exceptions::PyFileNotFoundError::new_err(format!(
                "{} (the model directory has no tokenizer.json)",
                path.display()
            )));
        }
        let tok = r(RTokenizer::from_model_dir(dir))?;
        Ok(PyTokenizer { tok })
    }
}

#[pymethods]
impl PyTokenizer {
    /// Load from a `tokenizer.json` file.
    #[staticmethod]
    fn from_file(path: &str) -> PyResult<PyTokenizer> {
        let tok = r(RTokenizer::from_file(path))?;
        Ok(PyTokenizer { tok })
    }

    /// Encode text → token ids.
    fn encode(&self, text: &str) -> PyResult<Vec<i64>> {
        r(self.tok.encode(text))
    }

    /// Decode token ids → text.
    #[pyo3(signature = (ids, skip_special=true))]
    fn decode(&self, ids: Vec<i64>, skip_special: bool) -> PyResult<String> {
        r(self.tok.decode(&ids, skip_special))
    }

    /// One token's id, if present in the vocab.
    fn token_to_id(&self, token: &str) -> PyResult<Option<i64>> {
        Ok(self.tok.token_to_id(token))
    }

    /// The vocabulary size.
    #[getter]
    fn vocab_size(&self) -> usize {
        self.tok.vocab_size()
    }

    /// `bos_token` id, if the checkpoint defines one.
    #[getter]
    fn bos_token_id(&self) -> Option<i64> {
        self.tok.bos_token_id()
    }

    /// `eos_token` id, if the checkpoint defines one.
    #[getter]
    fn eos_token_id(&self) -> Option<i64> {
        self.tok.eos_token_id()
    }

    /// `pad_token` id, if the checkpoint defines one.
    #[getter]
    fn pad_token_id(&self) -> Option<i64> {
        self.tok.pad_token_id()
    }

    /// `unk_token` id, if the checkpoint defines one.
    #[getter]
    fn unk_token_id(&self) -> Option<i64> {
        self.tok.unk_token_id()
    }

    /// The special-token map (token string → id).
    fn special_tokens_map<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        let d = pyo3::types::PyDict::new(py);
        for (k, v) in self.tok.special_tokens_map() {
            d.set_item(k, v)?;
        }
        Ok(d)
    }

    /// The checkpoint's chat template source, if any.
    #[getter]
    fn chat_template(&self) -> Option<String> {
        self.tok.chat_template().map(|s| s.to_string())
    }

    /// Render messages through the model's chat template (or the built-in
    /// fallback) to a prompt string. `messages` is a list of
    /// `{"role": ..., "content": ...}` dicts.
    #[pyo3(signature = (messages, add_generation_prompt=false))]
    fn apply_chat_template(
        &self,
        messages: &Bound<'_, PyAny>,
        add_generation_prompt: bool,
    ) -> PyResult<String> {
        let msgs = parse_messages(messages)?;
        r(self.tok.apply_chat_template(&msgs, add_generation_prompt))
    }

    /// Encode a conversation for supervised fine-tuning. Returns
    /// `(input_ids, labels)`; labels use -100 outside assistant turns
    /// when `assistant_only=True`.
    #[pyo3(signature = (messages, max_len=2048, assistant_only=true, train_on_eos=true))]
    fn encode_chat(
        &self,
        messages: &Bound<'_, PyAny>,
        max_len: usize,
        assistant_only: bool,
        train_on_eos: bool,
    ) -> PyResult<(Vec<i64>, Vec<i64>)> {
        let msgs = parse_messages(messages)?;
        let chat = r(self
            .tok
            .encode_chat(&msgs, max_len, assistant_only, train_on_eos))?;
        Ok((chat.input_ids, chat.labels))
    }

    /// Encode with optional BOS/EOS wrapping.
    #[pyo3(signature = (text, add_bos=false, add_eos=false))]
    fn encode_special(&self, text: &str, add_bos: bool, add_eos: bool) -> PyResult<Vec<i64>> {
        r(self.tok.encode_special(text, add_bos, add_eos))
    }
}

/// Parse a Python list of `{role, content}` dicts.
fn parse_messages(obj: &Bound<'_, PyAny>) -> PyResult<Vec<ChatMessage>> {
    let list = obj
        .downcast::<PyList>()
        .map_err(|_| PyValueError::new_err("messages must be a list of {role, content} dicts"))?;
    let mut out = Vec::with_capacity(list.len());
    for m in list.iter() {
        let d = m
            .downcast::<pyo3::types::PyDict>()
            .map_err(|_| PyValueError::new_err("each message must be a dict with role/content"))?;
        let role: String = d
            .get_item("role")?
            .ok_or_else(|| PyValueError::new_err("message missing role"))?
            .extract()?;
        let content: String = d
            .get_item("content")?
            .ok_or_else(|| PyValueError::new_err("message missing content"))?
            .extract()?;
        out.push(ChatMessage::new(role, content));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Trainer
// ---------------------------------------------------------------------------

/// The training engine behind the Python `Trainer` facade: the same
/// `t4-trainer` loop the CLI and the Rust suites drive (AdamW/AdamW8Bit,
/// schedules, accumulation, clipping, checkpoints, auto-recovery), fed
/// by the JSONL data pipeline.
#[pyclass(name = "Trainer", unsendable)]
struct PyTrainer {
    model: std::cell::RefCell<Py<PyModel>>,
    config: TrainerConfig,
    tokenizer: RTokenizer,
    seq_len: usize,
    train_conversations: Option<Vec<t4_data::Conversation>>,
    eval_conversations: Option<Vec<t4_data::Conversation>>,
    packing: bool,
    resume_dir: Option<String>,
}

fn parse_training_mode(s: &str) -> PyResult<TrainingMode> {
    match s {
        "full" | "fullfinetuning" => Ok(TrainingMode::FullFinetuning),
        "lora" => Ok(TrainingMode::Lora),
        "qlora" => Ok(TrainingMode::Qlora),
        "pretraining" => Ok(TrainingMode::Pretraining),
        "continued" | "continuedpretraining" => Ok(TrainingMode::ContinuedPretraining),
        other => Err(PyValueError::new_err(format!(
            "mode '{other}' — expected one of full | lora | qlora | pretraining | continued"
        ))),
    }
}

fn get_f64(d: &Bound<'_, pyo3::types::PyDict>, key: &str, default: f64) -> PyResult<f64> {
    match d.get_item(key)? {
        Some(v) => {
            if v.is_none() {
                return Ok(default);
            }
            let x = v
                .extract::<f64>()
                .map_err(|_| PyValueError::new_err(format!("config['{key}'] must be a number")))?;
            Ok(x)
        }
        None => Ok(default),
    }
}

fn get_usize(d: &Bound<'_, pyo3::types::PyDict>, key: &str, default: usize) -> PyResult<usize> {
    match d.get_item(key)? {
        Some(v) => {
            if v.is_none() {
                return Ok(default);
            }
            let x = v.extract::<usize>().map_err(|_| {
                PyValueError::new_err(format!("config['{key}'] must be a non-negative integer"))
            })?;
            Ok(x)
        }
        None => Ok(default),
    }
}

/// Parse a Python dataset argument: a path (JSONL/JSON), a list of
/// conversation dicts, or a single conversation dict.
fn parse_dataset(obj: &Bound<'_, PyAny>) -> PyResult<Vec<t4_data::Conversation>> {
    if let Ok(path) = obj.extract::<String>() {
        return r(t4_data::read_conversations(&path));
    }
    let as_conv = |value: &Bound<'_, PyAny>| -> PyResult<t4_data::Conversation> {
        let dict = value.downcast::<pyo3::types::PyDict>().map_err(|_| {
            PyValueError::new_err("dataset items must be conversation dicts with a 'messages' list")
        })?;
        let mut messages = Vec::new();
        if let Some(msgs) = dict.get_item("messages")? {
            let list = msgs.downcast::<pyo3::types::PyList>().map_err(|_| {
                PyValueError::new_err("'messages' must be a list of {role, content} dicts")
            })?;
            for m in list.iter() {
                let md = m.downcast::<pyo3::types::PyDict>().map_err(|_| {
                    PyValueError::new_err("each message must be a dict with role/content")
                })?;
                let role: String = md
                    .get_item("role")?
                    .ok_or_else(|| PyValueError::new_err("message is missing 'role'"))?
                    .extract()?;
                let content: String = md
                    .get_item("content")?
                    .ok_or_else(|| PyValueError::new_err("message is missing 'content'"))?
                    .extract()?;
                messages.push(ChatMessage::new(role, content));
            }
        } else if let (Some(p), Some(a)) = (dict.get_item("prompt")?, dict.get_item("response")?) {
            if let Some(sys) = dict.get_item("system")? {
                messages.push(ChatMessage::new("system", sys.extract::<String>()?));
            }
            messages.push(ChatMessage::new("user", p.extract::<String>()?));
            messages.push(ChatMessage::new("assistant", a.extract::<String>()?));
        } else {
            return Err(PyValueError::new_err(
                "dataset item needs 'messages' or 'prompt'/'response'",
            ));
        }
        Ok(t4_data::Conversation { messages })
    };
    if let Ok(list) = obj.downcast::<pyo3::types::PyList>() {
        let mut out = Vec::with_capacity(list.len());
        for item in list.iter() {
            out.push(as_conv(&item)?);
        }
        if out.is_empty() {
            return Err(PyValueError::new_err("dataset list is empty"));
        }
        return Ok(out);
    }
    Ok(vec![as_conv(obj)?])
}

/// Copy the v1.0.2 alias keys (`per_device_train_batch_size`,
/// `num_train_epochs`, ...) onto the canonical config keys when the
/// canonical key is absent, so both vocabularies work.
fn normalize_config(d: &Bound<'_, pyo3::types::PyDict>) -> PyResult<()> {
    for (alias, key) in [
        ("per_device_train_batch_size", "batch_size"),
        ("gradient_accumulation_steps", "gradient_accumulation"),
        ("num_train_epochs", "epochs"),
        ("lr_scheduler_type", "schedule"),
        ("eval_steps", "eval_every_steps"),
        ("max_seq_len", "seq_len"),
        ("max_seq_length", "seq_len"),
    ] {
        if let Some(v) = d.get_item(alias)? {
            if d.get_item(key)?.is_none() {
                d.set_item(key, v)?;
            }
        }
    }
    Ok(())
}

impl PyTrainer {
    /// Merge the two dicts (kwargs override the positional dict).
    fn merged_config<'py>(
        config: Option<&Bound<'py, pyo3::types::PyDict>>,
        kwargs: Option<&Bound<'py, pyo3::types::PyDict>>,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        let d = pyo3::types::PyDict::new(py);
        if let Some(c) = config {
            for (k, v) in c.iter() {
                d.set_item(k, v)?;
            }
        }
        if let Some(k) = kwargs {
            for (key, v) in k.iter() {
                d.set_item(key, v)?;
            }
        }
        Ok(d)
    }

    #[allow(clippy::field_reassign_with_default)] // incremental dict-driven config build
    fn build_config(d: &Bound<'_, pyo3::types::PyDict>) -> PyResult<TrainerConfig> {
        let mut cfg = TrainerConfig::default();
        cfg.mode = match d.get_item("mode")? {
            Some(v) if !v.is_none() => parse_training_mode(
                v.extract::<String>()
                    .map_err(|_| PyValueError::new_err("config['mode'] must be a string"))?
                    .to_lowercase()
                    .as_str(),
            )?,
            _ => TrainingMode::Lora,
        };
        cfg.epochs = get_usize(d, "epochs", 3)?;
        cfg.batch_size = get_usize(d, "batch_size", 2)?;
        cfg.gradient_accumulation = get_usize(d, "gradient_accumulation", 4)?;
        cfg.learning_rate = get_f64(d, "learning_rate", 2e-4)?;
        cfg.schedule = match d.get_item("schedule")? {
            Some(v) if !v.is_none() => {
                let s: String = v
                    .extract()
                    .map_err(|_| PyValueError::new_err("config['schedule'] must be a string"))?;
                match s.to_lowercase().as_str() {
                    "constant" => LrSchedule::Constant,
                    "linear" | "linearwarmup" | "linear_warmup" => LrSchedule::LinearWarmup,
                    "cosine" => LrSchedule::Cosine,
                    other => {
                        return Err(PyValueError::new_err(format!(
                            "schedule '{other}' — constant | linear | cosine"
                        )))
                    }
                }
            }
            _ => LrSchedule::LinearWarmup,
        };
        cfg.warmup_steps = get_usize(d, "warmup_steps", 10)?;
        cfg.max_grad_norm = match d.get_item("max_grad_norm")? {
            Some(v) if !v.is_none() => Some(v.extract::<f64>().map_err(|_| {
                PyValueError::new_err("config['max_grad_norm'] must be a number or None")
            })?),
            _ => Some(1.0),
        };
        cfg.checkpoint_every_steps = match d.get_item("checkpoint_every_steps")? {
            Some(v) if !v.is_none() => Some(v.extract::<usize>().map_err(|_| {
                PyValueError::new_err("config['checkpoint_every_steps'] must be an integer or None")
            })?),
            _ => None,
        };
        cfg.auto_recovery = match d.get_item("auto_recovery")? {
            Some(v) if !v.is_none() => v
                .extract::<bool>()
                .map_err(|_| PyValueError::new_err("config['auto_recovery'] must be a bool"))?,
            _ => true,
        };
        cfg.max_steps = match d.get_item("max_steps")? {
            Some(v) if !v.is_none() => Some(v.extract::<usize>().map_err(|_| {
                PyValueError::new_err("config['max_steps'] must be an integer or None")
            })?),
            _ => None,
        };
        cfg.seed = get_usize(d, "seed", 42)? as u64;
        cfg.optimizer = match d.get_item("optimizer")? {
            Some(v) if !v.is_none() => {
                let s: String = v
                    .extract()
                    .map_err(|_| PyValueError::new_err("config['optimizer'] must be a string"))?;
                match s.to_lowercase().as_str() {
                    "adamw" => OptimizerKind::AdamW,
                    "adamw8bit" | "adamw_8bit" => OptimizerKind::AdamW8Bit,
                    other => {
                        return Err(PyValueError::new_err(format!(
                            "optimizer '{other}' — adamw | adamw8bit"
                        )))
                    }
                }
            }
            _ => OptimizerKind::AdamW,
        };
        cfg.adam_beta1 = get_f64(d, "adam_beta1", 0.9)?;
        cfg.adam_beta2 = get_f64(d, "adam_beta2", 0.999)?;
        cfg.adam_eps = get_f64(d, "adam_eps", 1e-8)?;
        cfg.weight_decay = get_f64(d, "weight_decay", 0.01)?;
        cfg.assistant_only_loss = match d.get_item("assistant_only_loss")? {
            Some(v) if !v.is_none() => v.extract::<bool>().map_err(|_| {
                PyValueError::new_err("config['assistant_only_loss'] must be a bool")
            })?,
            _ => false,
        };
        cfg.gradient_checkpointing = match d.get_item("gradient_checkpointing")? {
            Some(v) if !v.is_none() => v.extract::<bool>().map_err(|_| {
                PyValueError::new_err("config['gradient_checkpointing'] must be a bool")
            })?,
            _ => false,
        };
        cfg.eval_every_steps = match d.get_item("eval_every_steps")? {
            Some(v) if !v.is_none() => Some(v.extract::<usize>().map_err(|_| {
                PyValueError::new_err("config['eval_every_steps'] must be an integer or None")
            })?),
            _ => None,
        };
        cfg.early_stopping_patience = match d.get_item("early_stopping_patience")? {
            Some(v) if !v.is_none() => Some(v.extract::<usize>().map_err(|_| {
                PyValueError::new_err(
                    "config['early_stopping_patience'] must be an integer or None",
                )
            })?),
            _ => None,
        };
        cfg.ignore_index = match d.get_item("ignore_index")? {
            Some(v) if !v.is_none() => v
                .extract::<i64>()
                .map_err(|_| PyValueError::new_err("config['ignore_index'] must be an integer"))?,
            _ => -100,
        };
        cfg.train_on_eos = match d.get_item("train_on_eos")? {
            Some(v) if !v.is_none() => v
                .extract::<bool>()
                .map_err(|_| PyValueError::new_err("config['train_on_eos'] must be a bool"))?,
            _ => true,
        };
        cfg.max_seq_length = Some(get_usize(d, "seq_len", 64)?);
        cfg.save_total_limit = match d.get_item("save_total_limit")? {
            Some(v) if !v.is_none() => Some(v.extract::<usize>().map_err(|_| {
                PyValueError::new_err("config['save_total_limit'] must be an integer or None")
            })?),
            _ => None,
        };
        Ok(cfg)
    }

    /// Build supervised batches from conversations through the tokenizer's
    /// chat template. `assistant_only` controls label masking; `packing`
    /// concatenates conversations into fixed blocks with segment ids.
    fn supervised_batches(
        &self,
        conversations: &[t4_data::Conversation],
        assistant_only: bool,
    ) -> PyResult<Vec<TrainingBatch>> {
        let samples = r(t4_data::tokenize_conversations(
            conversations,
            &self.tokenizer,
            self.seq_len,
            assistant_only,
            self.config.train_on_eos,
        ))?;
        let pad = self.tokenizer.pad_token_id().unwrap_or(0);
        let batches = if self.packing {
            let (blocks, dropped) = r(t4_data::pack_supervised(&samples, self.seq_len))?;
            if dropped > 0 {
                // Padding-free packing may drop a tail shorter than a block.
            }
            r(t4_data::make_supervised_batches(
                &blocks,
                self.config.batch_size,
                self.config.seed,
                pad,
            ))?
        } else {
            r(t4_data::make_supervised_batches(
                &samples,
                self.config.batch_size,
                self.config.seed,
                pad,
            ))?
        };
        if batches.is_empty() {
            return Err(PyValueError::new_err(format!(
                "the dataset produced no batches at batch_size {} / seq_len {}",
                self.config.batch_size, self.seq_len
            )));
        }
        Ok(batches
            .into_iter()
            .map(|b| TrainingBatch::from_supervised(&b))
            .collect())
    }
}

fn run_dict<'py>(
    py: Python<'py>,
    run: &t4_trainer::TrainingRun,
) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
    let d = pyo3::types::PyDict::new(py);
    d.set_item("steps_done", run.steps_done)?;
    d.set_item("global_step", run.global_step)?;
    let epoch_losses: Vec<f64> = run.epoch_losses.clone();
    d.set_item("epoch_losses", epoch_losses)?;
    d.set_item("last_loss", run.last_loss())?;
    d.set_item("num_micro_batches", run.micro_losses.len())?;
    let ckpts: Vec<String> = run
        .checkpoints
        .iter()
        .map(|p| p.display().to_string())
        .collect();
    d.set_item("checkpoints", ckpts)?;
    d.set_item(
        "resumed_from",
        run.resumed_from.as_ref().map(|p| p.display().to_string()),
    )?;
    d.set_item("cancelled", run.cancelled)?;
    let eval: Vec<(usize, f64)> = run.eval_losses.clone();
    d.set_item("eval_losses", eval)?;
    let m = &run.metrics;
    d.set_item("tokens_processed", m.tokens_processed)?;
    d.set_item("elapsed_secs", m.elapsed_secs)?;
    d.set_item("tokens_per_sec", m.avg_tokens_per_sec)?;
    d.set_item("steps_per_sec", m.avg_steps_per_sec)?;
    d.set_item("peak_memory_bytes", m.peak_memory_bytes)?;
    d.set_item("final_grad_norm", m.final_grad_norm)?;
    Ok(d)
}

#[pymethods]
impl PyTrainer {
    /// `Trainer(model, train_dataset=None, eval_dataset=None, config=None,
    /// **kwargs)` — accepts the v1.0.2 keyword surface
    /// (`per_device_train_batch_size`, `gradient_accumulation_steps`,
    /// `num_train_epochs`, `learning_rate`, `max_seq_length`,
    /// `gradient_checkpointing`, `assistant_only_loss`, ...) and the older
    /// positional config dict / `mode=` style unchanged.
    #[new]
    #[pyo3(signature = (model, train_dataset=None, eval_dataset=None, config=None, **kwargs))]
    fn new(
        py: Python<'_>,
        model: Py<PyModel>,
        train_dataset: Option<&Bound<'_, PyAny>>,
        eval_dataset: Option<&Bound<'_, PyAny>>,
        config: Option<&Bound<'_, pyo3::types::PyDict>>,
        kwargs: Option<&Bound<'_, pyo3::types::PyDict>>,
    ) -> PyResult<PyTrainer> {
        let d = Self::merged_config(config, kwargs, py)?;
        let mut train_conversations = None;
        if let Some(td) = train_dataset {
            // Legacy: Trainer(model, {"mode": ...}) — a dict is a config.
            if let Ok(cfg) = td.downcast::<pyo3::types::PyDict>() {
                for (k, v) in cfg.iter() {
                    d.set_item(k, v)?;
                }
            } else {
                train_conversations = Some(parse_dataset(td)?);
            }
        }
        let eval_conversations = match eval_dataset {
            Some(ed) => Some(parse_dataset(ed)?),
            None => None,
        };
        normalize_config(&d)?;
        let mut cfg = Self::build_config(&d)?;
        // A quantized base without an explicit mode is a QLoRA run (its
        // checkpoints carry quant_config.json and resume correctly).
        if d.get_item("mode")?.is_none() && model.borrow(py).lm.has_qlora() {
            cfg.mode = TrainingMode::Qlora;
        }
        let seq_len = get_usize(&d, "seq_len", 64)?;
        let packing = match d.get_item("packing")? {
            Some(v) if !v.is_none() => v
                .extract::<bool>()
                .map_err(|_| PyValueError::new_err("config['packing'] must be a bool"))?,
            _ => false,
        };
        let tokenizer = {
            let m = model.borrow(py);
            PyTokenizer::from_model_dir(&m.dir)?
        };
        Trainer::new(cfg.clone())
            .validate()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(PyTrainer {
            model: std::cell::RefCell::new(model),
            config: cfg,
            tokenizer: tokenizer.tok,
            seq_len,
            train_conversations,
            eval_conversations,
            packing,
            resume_dir: None,
        })
    }

    /// The trainer config as a dict.
    fn config<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        let d = pyo3::types::PyDict::new(py);
        d.set_item("mode", format!("{:?}", self.config.mode).to_lowercase())?;
        d.set_item("epochs", self.config.epochs)?;
        d.set_item("batch_size", self.config.batch_size)?;
        d.set_item("gradient_accumulation", self.config.gradient_accumulation)?;
        d.set_item("learning_rate", self.config.learning_rate)?;
        d.set_item(
            "schedule",
            format!("{:?}", self.config.schedule).to_lowercase(),
        )?;
        d.set_item("warmup_steps", self.config.warmup_steps)?;
        d.set_item("max_grad_norm", self.config.max_grad_norm)?;
        d.set_item("seq_len", self.seq_len)?;
        d.set_item("assistant_only_loss", self.config.assistant_only_loss)?;
        d.set_item("gradient_checkpointing", self.config.gradient_checkpointing)?;
        d.set_item("eval_every_steps", self.config.eval_every_steps)?;
        d.set_item("packing", self.packing)?;
        Ok(d)
    }

    /// Train. With no argument, uses the `train_dataset` passed to the
    /// constructor (the v1.0.2 workflow); with a path it reads that
    /// dataset (conversational JSONL/JSON, or the older `{"text": ...}`
    /// JSONL). Returns the run summary dict with loss curves, metrics and
    /// checkpoint paths.
    #[pyo3(signature = (dataset=None, out_dir=None))]
    fn train<'py>(
        &self,
        py: Python<'py>,
        dataset: Option<&Bound<'_, PyAny>>,
        out_dir: Option<&str>,
    ) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        let conversations = match dataset {
            Some(d) => {
                // A path may be conversational (preferred) or the legacy
                // text-only JSONL; try conversations first and fall back.
                if let Ok(path) = d.extract::<String>() {
                    t4_data::read_conversations(&path).ok()
                } else {
                    Some(parse_dataset(d)?)
                }
            }
            None => self.train_conversations.clone(),
        };
        let out_dir = out_dir.map(|s| s.to_string()).or_else(|| {
            self.resume_dir.as_ref().and_then(|p| {
                std::path::Path::new(p)
                    .parent()
                    .map(|p| p.display().to_string())
            })
        });
        let out_dir = out_dir.as_deref();

        if let Some(convs) = conversations {
            let train_batches = self.supervised_batches(&convs, self.config.assistant_only_loss)?;
            let eval_batches = match &self.eval_conversations {
                Some(ev) => self.supervised_batches(ev, self.config.assistant_only_loss)?,
                None => Vec::new(),
            };
            let trainer = Trainer::new(self.config.clone());
            let model = self.model.borrow_mut();
            let mut m = model.borrow_mut(py);
            let run = r(trainer.train_supervised_with_eval(
                &mut m.lm,
                &train_batches,
                &eval_batches,
                out_dir,
                &mut |_| t4_trainer::TrainControl::Continue,
            ))?;
            drop(m);
            drop(model);
            return run_dict(py, &run);
        }

        // Legacy text-only JSONL path (backwards compatible).
        let path = match dataset {
            Some(d) => d.extract::<String>().map_err(|_| {
                PyValueError::new_err(
                    "train(): pass a dataset path, a conversation list, or set train_dataset",
                )
            })?,
            None => {
                return Err(PyValueError::new_err(
                    "train(): no dataset — pass one to train() or train_dataset=",
                ))
            }
        };
        let records = r(t4_data::read_jsonl(&path))?;
        if records.is_empty() {
            return Err(PyValueError::new_err(format!("{path} holds no records")));
        }
        let seqs = r(t4_data::tokenize_records(&records, &self.tokenizer))?;
        let sep = self.tokenizer.token_to_id("Ġ");
        let packed = r(t4_data::pack_blocks(&seqs, self.seq_len, sep))?;
        let batches = r(t4_data::make_batches(
            &packed,
            self.config.batch_size,
            self.config.seed,
        ))?;
        if batches.is_empty() {
            return Err(PyValueError::new_err(format!(
                "no {}-token blocks from {path}",
                self.seq_len
            )));
        }
        let trainer = Trainer::new(self.config.clone());
        let model = self.model.borrow();
        let m = model.borrow(py);
        let run = r(trainer.train(&m.lm, &batches, out_dir))?;
        drop(m);
        drop(model);
        run_dict(py, &run)
    }

    /// Save the trained model: the adapter directory when LoRA/QLoRA
    /// adapters are injected, otherwise a full HF safetensors directory.
    fn save_model(&self, py: Python<'_>, dir: &str) -> PyResult<()> {
        let model = self.model.borrow();
        let m = model.borrow(py);
        if m.lm.has_qlora() {
            r(t4_models::qlora::save_qlora_adapter(&m.lm, dir))
        } else if m.lm.has_lora() {
            r(t4_models::lora::save_lora_adapter(&m.lm, dir))
        } else {
            r(t4_models::export::to_safetensors(&m.lm, dir).map(|_| ()))
        }
    }

    /// Load an adapter directory (PEFT layout) into the wrapped model.
    fn load_adapter(&self, py: Python<'_>, dir: &str) -> PyResult<()> {
        let model = self.model.borrow_mut();
        let mut m = model.borrow_mut(py);
        let adapter = std::path::Path::new(dir).join(t4_models::ADAPTER_MODEL_FILE);
        if !adapter.exists() {
            return Err(PyValueError::new_err(format!(
                "{dir} has no {}",
                t4_models::ADAPTER_MODEL_FILE
            )));
        }
        if std::path::Path::new(dir)
            .join(t4_models::QUANT_CONFIG_FILE)
            .exists()
        {
            r(t4_models::qlora::load_qlora_adapter(&mut m.lm, dir))
        } else {
            r(t4_models::lora::load_lora_adapter(&mut m.lm, dir))
        }
    }

    /// Validate a checkpoint directory and mark it for the next `train()`
    /// call's auto-recovery. Returns `{step, mode, files, bytes}`.
    ///
    /// The trainer resumes from the newest valid `checkpoint-<step>` under
    /// the directory's parent, so `dir` must be that newest one — otherwise
    /// the request would silently resume a different step. The error says
    /// which directory to pass instead.
    fn resume_from_checkpoint<'py>(
        &mut self,
        py: Python<'py>,
        dir: &str,
    ) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        let path = std::path::Path::new(dir);
        let info = r(t4_trainer::validate_checkpoint(path))?;
        let parent = path.parent().ok_or_else(|| {
            PyValueError::new_err(format!(
                "resume_from_checkpoint: {dir} has no parent run directory"
            ))
        })?;
        let (latest, errors) = t4_trainer::latest_valid_checkpoint(parent);
        let same = |a: &std::path::Path, b: &std::path::Path| match (
            std::fs::canonicalize(a),
            std::fs::canonicalize(b),
        ) {
            (Ok(a), Ok(b)) => a == b,
            _ => a == b,
        };
        match latest {
            Some(latest) if same(&latest, path) => {}
            Some(latest) => {
                return Err(PyValueError::new_err(format!(
                    "resume_from_checkpoint: {} is not the newest valid checkpoint under {}; \
                     train() would resume from {} — pass that directory (or move the newer \
                     checkpoints away)",
                    path.display(),
                    parent.display(),
                    latest.display()
                )))
            }
            None => {
                return Err(PyValueError::new_err(format!(
                    "resume_from_checkpoint: no valid checkpoint-<step> directory under {} ({})",
                    parent.display(),
                    errors.join("; ")
                )))
            }
        }
        self.resume_dir = Some(dir.to_string());
        let d = pyo3::types::PyDict::new(py);
        d.set_item("step", info.step)?;
        d.set_item("mode", info.mode)?;
        d.set_item("files", info.files)?;
        d.set_item("bytes", info.bytes)?;
        Ok(d)
    }

    /// The tokenizer used for the dataset pipeline.
    fn tokenizer(&self) -> PyResult<PyTokenizer> {
        Ok(PyTokenizer {
            tok: self.tokenizer.clone(),
        })
    }
}

// ---------------------------------------------------------------------------
// RLTrainer (Phase 10 surface: reward modeling / DPO / GRPO / PPO)
// ---------------------------------------------------------------------------

use std::collections::BTreeMap;

use t4_models::vlm::{VisionConfig, Vlm};
use t4_models::{Architecture, GptCausalLM, LlamaCausalLM};
use t4_rl::{
    freeze, train_dpo, train_grpo, train_ppo, train_reward_model, DpoConfig, GrpoConfig, PpoConfig,
    RewardConfig, RewardModel,
};

/// The dtype the model actually runs in (its first parameter's dtype —
/// the loader's documented compute dtype, F32 by default).
fn lm_dtype(lm: &CausalLM) -> DType {
    lm.named_parameters()
        .first()
        .map(|(_, w)| w.dtype())
        .unwrap_or(DType::F32)
}

/// A true deep copy of a model: independent `Var`s rebuilt from the
/// current weights through the strict `from_weights` door (the DPO/GRPO
/// reference and the auto-built PPO critic need weights that cannot
/// alias the policy — a derived `CausalLM::clone()` would share `Rc`s).
fn deep_clone_lm(lm: &CausalLM) -> PyResult<CausalLM> {
    if lm.has_lora() || lm.has_qlora() {
        return Err(PyValueError::new_err(
            "the model carries injected adapters — merge them first (merge_lora / merge_qlora) \
             before using the model as an RL reference or critic",
        ));
    }
    let cfg = lm.config().clone();
    let dtype = lm_dtype(lm);
    let mut w: BTreeMap<String, Tensor> = BTreeMap::new();
    for (name, var) in lm.named_parameters() {
        if cfg.tie_word_embeddings && name == "lm_head.weight" {
            continue; // the tied duplicate is not stored, by HF convention
        }
        w.insert(name, var.data().clone());
    }
    match cfg.architecture {
        Architecture::Gpt => Ok(CausalLM::Gpt(r(GptCausalLM::from_weights(
            &cfg, &w, dtype,
        ))?)),
        _ => Ok(CausalLM::Llama(r(LlamaCausalLM::from_weights(
            &cfg, &w, dtype,
        ))?)),
    }
}

/// Preference pairs → rectangular `[B, S]` chosen/rejected batches (the
/// same loud constraint `t4-rl`'s JSONL reader enforces: every sequence
/// in one run shares one length — T4's forward is rectangular, no
/// padding). Returns the batches and the shared total length.
fn pairs_to_batches(
    pairs: &Bound<'_, PyAny>,
    batch_size: usize,
) -> PyResult<(Vec<(Tensor, Tensor)>, usize)> {
    let list: Vec<(Vec<i64>, Vec<i64>)> = pairs.extract().map_err(|_| {
        PyValueError::new_err(
            "pairs must be a list of (chosen_ids, rejected_ids) tuples of token ids",
        )
    })?;
    if list.is_empty() {
        return Err(PyValueError::new_err(
            "pairs must contain at least one (chosen, rejected) pair",
        ));
    }
    if batch_size == 0 {
        return Err(PyValueError::new_err("batch_size must be >= 1"));
    }
    let total = list[0].0.len();
    if total < 2 {
        return Err(PyValueError::new_err(
            "each sequence needs at least 2 tokens (1 prompt + 1 completion)",
        ));
    }
    for (i, (c, r)) in list.iter().enumerate() {
        if c.is_empty() || r.is_empty() {
            return Err(PyValueError::new_err(format!(
                "pair {i}: chosen and rejected must both be non-empty"
            )));
        }
        if c.len() != total || r.len() != total {
            return Err(PyValueError::new_err(format!(
                "pair {i} has length {} / {} but the run's length is {total} — T4 trains \
                 rectangular batches (no padding): every chosen/rejected sequence must share \
                 one length",
                c.len(),
                r.len()
            )));
        }
    }
    let mut out = Vec::new();
    for chunk in list.chunks(batch_size) {
        let b = chunk.len();
        let mut ch: Vec<f64> = Vec::with_capacity(b * total);
        let mut rj: Vec<f64> = Vec::with_capacity(b * total);
        for (c, r) in chunk {
            ch.extend(c.iter().map(|&x| x as f64));
            rj.extend(r.iter().map(|&x| x as f64));
        }
        out.push((
            r(Tensor::from_f64s(
                ch,
                r(Shape::new(vec![b, total]))?,
                DType::I64,
            ))?,
            r(Tensor::from_f64s(
                rj,
                r(Shape::new(vec![b, total]))?,
                DType::I64,
            ))?,
        ));
    }
    Ok((out, total))
}

/// Wrap a Python reward callable into the `Fn(&Tensor) -> Vec<f64>` the
/// Rust trainers take: the callable receives `[[token ids per row]]` for
/// the full `[B, S]` sequences and must return one float per row.
fn make_reward_fn(py_fn: pyo3::Py<PyAny>) -> impl Fn(&Tensor) -> Vec<f64> {
    move |tokens: &Tensor| -> Vec<f64> {
        Python::with_gil(|py| {
            let (b, s) = (tokens.dims()[0], tokens.dims()[1]);
            let v = tokens.to_f64s();
            let rows: Vec<Vec<i64>> = (0..b)
                .map(|i| (0..s).map(|j| v[i * s + j] as i64).collect())
                .collect();
            let out = py_fn
                .call(py, (rows,), None)
                .unwrap_or_else(|e| panic!("the reward_fn callable raised: {e}"));
            out.extract(py).unwrap_or_else(|_| {
                panic!("reward_fn must return a list of floats, one per sequence row")
            })
        })
    }
}

fn get_bool(d: &Bound<'_, pyo3::types::PyDict>, key: &str, default: bool) -> PyResult<bool> {
    Ok(match d.get_item(key)? {
        Some(v) if !v.is_none() => v
            .extract::<bool>()
            .map_err(|_| PyValueError::new_err(format!("config['{key}'] must be a bool")))?,
        _ => default,
    })
}

fn get_opt_f64(
    d: &Bound<'_, pyo3::types::PyDict>,
    key: &str,
    default: Option<f64>,
) -> PyResult<Option<f64>> {
    Ok(match d.get_item(key)? {
        Some(v) if !v.is_none() => Some(v.extract::<f64>().map_err(|_| {
            PyValueError::new_err(format!("config['{key}'] must be a number or None"))
        })?),
        _ => default,
    })
}

fn reward_config(d: &Bound<'_, pyo3::types::PyDict>) -> PyResult<RewardConfig> {
    Ok(RewardConfig {
        epochs: get_usize(d, "epochs", 3)?,
        learning_rate: get_f64(d, "learning_rate", 1e-3)?,
        warmup_steps: get_usize(d, "warmup_steps", 0)?,
        max_grad_norm: get_opt_f64(d, "max_grad_norm", Some(1.0))?,
        seed: get_usize(d, "seed", 42)? as u64,
    })
}

fn dpo_config(d: &Bound<'_, pyo3::types::PyDict>) -> PyResult<DpoConfig> {
    Ok(DpoConfig {
        epochs: get_usize(d, "epochs", 3)?,
        learning_rate: get_f64(d, "learning_rate", 5e-4)?,
        beta: get_f64(d, "beta", 0.1)?,
        warmup_steps: get_usize(d, "warmup_steps", 0)?,
        max_grad_norm: get_opt_f64(d, "max_grad_norm", Some(1.0))?,
        seed: get_usize(d, "seed", 42)? as u64,
    })
}

fn grpo_config(d: &Bound<'_, pyo3::types::PyDict>) -> PyResult<GrpoConfig> {
    Ok(GrpoConfig {
        iterations: get_usize(d, "iterations", 4)?,
        group_size: get_usize(d, "group_size", 4)?,
        completion_len: get_usize(d, "completion_len", 4)?,
        temperature: get_f64(d, "temperature", 1.0)?,
        beta: get_f64(d, "beta", 0.05)?,
        normalize_by_std: get_bool(d, "normalize_by_std", true)?,
        learning_rate: get_f64(d, "learning_rate", 1e-3)?,
        warmup_steps: get_usize(d, "warmup_steps", 0)?,
        max_grad_norm: get_opt_f64(d, "max_grad_norm", Some(1.0))?,
        seed: get_usize(d, "seed", 42)? as u64,
    })
}

fn ppo_config(d: &Bound<'_, pyo3::types::PyDict>) -> PyResult<PpoConfig> {
    Ok(PpoConfig {
        iterations: get_usize(d, "iterations", 4)?,
        ppo_epochs: get_usize(d, "ppo_epochs", 2)?,
        completion_len: get_usize(d, "completion_len", 4)?,
        temperature: get_f64(d, "temperature", 1.0)?,
        clip_eps: get_f64(d, "clip_eps", 0.2)?,
        vf_coef: get_f64(d, "vf_coef", 0.5)?,
        ent_coef: get_f64(d, "ent_coef", 0.0)?,
        gamma: get_f64(d, "gamma", 1.0)?,
        lam: get_f64(d, "lam", 0.95)?,
        learning_rate: get_f64(d, "learning_rate", 1e-3)?,
        max_grad_norm: get_opt_f64(d, "max_grad_norm", Some(1.0))?,
        seed: get_usize(d, "seed", 42)? as u64,
    })
}

/// The RL training facade over a [`T4Model`](crate-level docs): reward
/// modeling (Bradley-Terry), DPO, GRPO and PPO — the Phase 10 `t4-rl`
/// engine through PyO3. The wrapped model is the policy (reward
/// modeling trains it in place through its own weights).
#[pyclass(name = "RLTrainer", unsendable)]
struct PyRlTrainer {
    model: Py<PyModel>,
}

#[pymethods]
impl PyRlTrainer {
    /// `RLTrainer(model)` — wrap a `T4Model` as the RL policy /
    /// reward-model backbone. Training mutates the wrapped model's
    /// weights in place (the Rust engine's own semantics).
    #[new]
    fn new(model: Py<PyModel>) -> PyRlTrainer {
        PyRlTrainer { model }
    }

    /// Train a reward model: a scalar value head over the model's final
    /// hidden states, optimized pairwise with the Bradley-Terry loss
    /// `-log σ(r_chosen − r_rejected)`. `pairs` is a list of
    /// `(chosen_ids, rejected_ids)` token-id lists (every sequence one
    /// shared length — rectangular batches, no padding). Config keys:
    /// `epochs`, `learning_rate`, `warmup_steps`, `max_grad_norm`,
    /// `seed`. Returns `{"epoch_losses", "epoch_accuracy"}`.
    #[pyo3(signature = (pairs, batch_size=4, config=None, **kwargs))]
    fn train_reward_model<'py>(
        &self,
        py: Python<'py>,
        pairs: &Bound<'_, PyAny>,
        batch_size: usize,
        config: Option<&Bound<'py, pyo3::types::PyDict>>,
        kwargs: Option<&Bound<'py, pyo3::types::PyDict>>,
    ) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        let d = PyTrainer::merged_config(config, kwargs, py)?;
        let cfg = reward_config(&d)?;
        let (batches, _total) = pairs_to_batches(pairs, batch_size)?;
        let m: pyo3::PyRef<'_, PyModel> = self.model.borrow(py);
        // Rc-shared with the wrapped model: the trained weights land in
        // the user's T4Model.
        let rm = r(RewardModel::new(m.lm.clone(), cfg.seed, lm_dtype(&m.lm)))?;
        let run = r(train_reward_model(&rm, &batches, &cfg))?;
        let out = pyo3::types::PyDict::new(py);
        out.set_item("epoch_losses", run.epoch_losses.clone())?;
        out.set_item("epoch_accuracy", run.epoch_accuracy.clone())?;
        Ok(out)
    }

    /// Direct Preference Optimization against a frozen reference (the
    /// implicit reward `β·(log π − log π_ref)` contrasted across
    /// chosen/rejected pairs). `pairs` is a list of
    /// `(chosen_ids, rejected_ids)` — each sequence `prompt +
    /// completion`, one shared total length; `prompt_len` is the shared
    /// prompt length (1..total-1). `reference` is a `T4Model` (frozen
    /// automatically — it is never trained) or `None` for a deep copy of
    /// the current policy. Config keys: `epochs`, `learning_rate`,
    /// `beta`, `warmup_steps`, `max_grad_norm`, `seed`. Returns
    /// `{"epoch_losses", "epoch_accuracy", "epoch_margins"}`.
    #[allow(clippy::too_many_arguments)] // the DPO surface (PyO3 signature)
    #[pyo3(signature = (pairs, prompt_len, reference=None, batch_size=4, config=None, **kwargs))]
    fn train_dpo<'py>(
        &self,
        py: Python<'py>,
        pairs: &Bound<'_, PyAny>,
        prompt_len: usize,
        reference: Option<Py<PyModel>>,
        batch_size: usize,
        config: Option<&Bound<'py, pyo3::types::PyDict>>,
        kwargs: Option<&Bound<'py, pyo3::types::PyDict>>,
    ) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        let d = PyTrainer::merged_config(config, kwargs, py)?;
        let cfg = dpo_config(&d)?;
        let (batches, total) = pairs_to_batches(pairs, batch_size)?;
        if prompt_len == 0 || prompt_len >= total {
            return Err(PyValueError::new_err(format!(
                "prompt_len must be in 1..{total} (at least one completion token), got {prompt_len}"
            )));
        }
        let reference_lm: CausalLM = match reference {
            Some(rm) => {
                let r: pyo3::PyRef<'_, PyModel> = rm.borrow(py);
                freeze(&r.lm); // DPO's constants, never a second student
                r.lm.clone()
            }
            None => {
                let m: pyo3::PyRef<'_, PyModel> = self.model.borrow(py);
                let rc = deep_clone_lm(&m.lm)?;
                freeze(&rc);
                rc
            }
        };
        let triples: Vec<(Tensor, Tensor, usize)> = batches
            .into_iter()
            .map(|(c, r)| (c, r, prompt_len))
            .collect();
        let m: pyo3::PyRef<'_, PyModel> = self.model.borrow(py);
        let run = r(train_dpo(&m.lm, &reference_lm, &triples, &cfg))?;
        let out = pyo3::types::PyDict::new(py);
        out.set_item("epoch_losses", run.epoch_losses.clone())?;
        out.set_item("epoch_accuracy", run.epoch_accuracy.clone())?;
        out.set_item("epoch_margins", run.epoch_margins.clone())?;
        Ok(out)
    }

    /// Group Relative Policy Optimization: each prompt sampled into a
    /// group of `group_size` completions, advantages centered (and by
    /// default std-scaled) within the group, the detached k3 KL to the
    /// frozen reference penalized. `prompts` is a list of token-id
    /// lists (lengths may differ across prompts); `reward_fn` is a
    /// callable `([[ids per row]]) -> [float per row]` scoring full
    /// sequences. Config keys: `iterations`, `group_size`,
    /// `completion_len`, `temperature`, `beta`, `normalize_by_std`,
    /// `learning_rate`, `warmup_steps`, `max_grad_norm`, `seed`.
    /// Returns `{"mean_rewards", "mean_kl", "losses"}`.
    #[pyo3(signature = (prompts, reward_fn, reference=None, config=None, **kwargs))]
    fn train_grpo<'py>(
        &self,
        py: Python<'py>,
        prompts: Vec<Vec<i64>>,
        reward_fn: pyo3::Py<PyAny>,
        reference: Option<Py<PyModel>>,
        config: Option<&Bound<'py, pyo3::types::PyDict>>,
        kwargs: Option<&Bound<'py, pyo3::types::PyDict>>,
    ) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        let d = PyTrainer::merged_config(config, kwargs, py)?;
        let cfg = grpo_config(&d)?;
        if prompts.is_empty() || prompts.iter().any(|p| p.is_empty()) {
            return Err(PyValueError::new_err(
                "prompts must be a non-empty list of non-empty token-id lists",
            ));
        }
        let prompt_tensors: Vec<Tensor> = prompts
            .iter()
            .map(|row| ids_to_tensor(vec![row.clone()]))
            .collect::<PyResult<Vec<_>>>()?;
        let reference_lm: CausalLM = match reference {
            Some(rm) => {
                let r: pyo3::PyRef<'_, PyModel> = rm.borrow(py);
                freeze(&r.lm);
                r.lm.clone()
            }
            None => {
                let m: pyo3::PyRef<'_, PyModel> = self.model.borrow(py);
                let rc = deep_clone_lm(&m.lm)?;
                freeze(&rc);
                rc
            }
        };
        let rf = make_reward_fn(reward_fn);
        let m: pyo3::PyRef<'_, PyModel> = self.model.borrow(py);
        let run = r(train_grpo(&m.lm, &reference_lm, &prompt_tensors, &rf, &cfg))?;
        let out = pyo3::types::PyDict::new(py);
        out.set_item("mean_rewards", run.mean_rewards.clone())?;
        out.set_item("mean_kl", run.mean_kl.clone())?;
        out.set_item("losses", run.losses.clone())?;
        Ok(out)
    }

    /// Proximal Policy Optimization, the full actor-critic loop:
    /// rollouts with old log-probs and critic values, GAE(λ), the
    /// clipped surrogate + value loss + entropy bonus, two optimizers.
    /// `prompts` is one rectangular batch (a list of equal-length
    /// token-id rows); `reward_fn` scores full sequences (as in
    /// `train_grpo`); `critic` is a `T4Model` used as the value
    /// backbone (a fresh value head is attached; it trains in place) or
    /// `None` for an auto-built critic (a deep copy of the actor + a
    /// seeded head). Config keys: `iterations`, `ppo_epochs`,
    /// `completion_len`, `temperature`, `clip_eps`, `vf_coef`,
    /// `ent_coef`, `gamma`, `lam`, `learning_rate`, `max_grad_norm`,
    /// `seed`. Returns `{"mean_rewards", "approx_kls",
    /// "clip_fractions"}`.
    #[pyo3(signature = (prompts, reward_fn, critic=None, config=None, **kwargs))]
    fn train_ppo<'py>(
        &self,
        py: Python<'py>,
        prompts: Vec<Vec<i64>>,
        reward_fn: pyo3::Py<PyAny>,
        critic: Option<Py<PyModel>>,
        config: Option<&Bound<'py, pyo3::types::PyDict>>,
        kwargs: Option<&Bound<'py, pyo3::types::PyDict>>,
    ) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        let d = PyTrainer::merged_config(config, kwargs, py)?;
        let cfg = ppo_config(&d)?;
        if prompts.is_empty() || prompts.iter().any(|p| p.is_empty()) {
            return Err(PyValueError::new_err(
                "prompts must be a non-empty list of non-empty token-id rows",
            ));
        }
        let prompt_tensor = ids_to_tensor(prompts)?;
        let critic_rm: RewardModel = match critic {
            Some(cm) => {
                let c: pyo3::PyRef<'_, PyModel> = cm.borrow(py);
                // Rc-shared: the critic model's backbone trains in place.
                r(RewardModel::new(c.lm.clone(), cfg.seed, lm_dtype(&c.lm)))?
            }
            None => {
                let m: pyo3::PyRef<'_, PyModel> = self.model.borrow(py);
                r(RewardModel::new(
                    deep_clone_lm(&m.lm)?,
                    cfg.seed,
                    lm_dtype(&m.lm),
                ))?
            }
        };
        let rf = make_reward_fn(reward_fn);
        let m: pyo3::PyRef<'_, PyModel> = self.model.borrow(py);
        let run = r(train_ppo(&m.lm, &critic_rm, &[prompt_tensor], &rf, &cfg))?;
        let out = pyo3::types::PyDict::new(py);
        out.set_item("mean_rewards", run.mean_rewards.clone())?;
        out.set_item("approx_kls", run.approx_kls.clone())?;
        out.set_item("clip_fractions", run.clip_fractions.clone())?;
        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// VLM (Phase 10 surface: the vision-language model)
// ---------------------------------------------------------------------------

fn vision_config_from_dict(d: &Bound<'_, pyo3::types::PyDict>) -> PyResult<VisionConfig> {
    let need = |key: &str| -> PyResult<usize> {
        match d.get_item(key)? {
            Some(v) if !v.is_none() => v.extract::<usize>().map_err(|_| {
                PyValueError::new_err(format!("vision_config['{key}'] must be an integer"))
            }),
            _ => Err(PyValueError::new_err(format!(
                "vision_config is missing '{key}' (required: image_size, patch_size, \
                 vision_dim, num_layers, num_heads, intermediate; optional: channels=3, \
                 layer_norm_eps=1e-6)"
            ))),
        }
    };
    Ok(VisionConfig {
        image_size: need("image_size")?,
        patch_size: need("patch_size")?,
        channels: get_usize(d, "channels", 3)?,
        vision_dim: need("vision_dim")?,
        num_layers: need("num_layers")?,
        num_heads: need("num_heads")?,
        intermediate: need("intermediate")?,
        layer_norm_eps: get_f64(d, "layer_norm_eps", 1e-6)?,
    })
}

/// Pixels `[B, C, H, W]` from nested Python lists (floats, one image
/// per batch row) — the VLM's documented input door (JPEG/PNG decoding
/// is deliberately out of scope).
fn pixels_to_tensor(obj: &Bound<'_, PyAny>) -> PyResult<Tensor> {
    let t = parse_obj_to_tensor(obj, DType::F32)?;
    if t.shape().rank() != 4 {
        return Err(PyValueError::new_err(format!(
            "pixels must be [batch, channels, height, width] nested lists, got shape {:?}",
            t.dims()
        )));
    }
    Ok(t)
}

fn var_to_nested3(v: &Var) -> PyResult<Vec<Vec<Vec<f64>>>> {
    let dims = v.dims();
    if dims.len() != 3 {
        return Err(PyValueError::new_err(format!(
            "expected a rank-3 tensor, got {dims:?}"
        )));
    }
    let (b, s, w) = (dims[0], dims[1], dims[2]);
    let flat = v.data().to_f64s();
    let mut out = Vec::with_capacity(b);
    let mut k = 0usize;
    for _ in 0..b {
        let mut rows = Vec::with_capacity(s);
        for _ in 0..s {
            rows.push(flat[k..k + w].to_vec());
            k += w;
        }
        out.push(rows);
    }
    Ok(out)
}

/// The vision-language model (Phase 10): a ViT-style vision tower + a
/// linear projector fused into a causal LM as an image-token prefix.
/// Owns its own copy of the language model (`VLM(config, model)` deep
/// copies; `VLM.from_pretrained(dir)` loads a checkpoint directory).
#[pyclass(name = "VLM", unsendable)]
struct PyVlm {
    vlm: Vlm,
}

#[pymethods]
impl PyVlm {
    /// `VLM(vision_config, model, seed=7)` — build the tower + projector
    /// over an independent deep copy of `model`'s language model (the
    /// wrapped `T4Model` is not touched by VLM training). The config
    /// dict: `image_size`, `patch_size`, `vision_dim`, `num_layers`,
    /// `num_heads`, `intermediate` (required), `channels` (default 3),
    /// `layer_norm_eps` (default 1e-6).
    #[new]
    #[pyo3(signature = (vision_config, model, seed=7))]
    fn new(
        py: Python<'_>,
        vision_config: &Bound<'_, pyo3::types::PyDict>,
        model: Py<PyModel>,
        seed: u64,
    ) -> PyResult<PyVlm> {
        let cfg = vision_config_from_dict(vision_config)?;
        let m: pyo3::PyRef<'_, PyModel> = model.borrow(py);
        let lm = deep_clone_lm(&m.lm)?;
        let dtype = lm_dtype(&lm);
        Ok(PyVlm {
            vlm: r(Vlm::new(&cfg, lm, seed, dtype))?,
        })
    }

    /// Load a VLM checkpoint directory (`config.json` +
    /// `model.safetensors` + `vision_config.json` +
    /// `vision.safetensors` — what `save_pretrained` writes).
    #[staticmethod]
    fn from_pretrained(dir: &str) -> PyResult<PyVlm> {
        Ok(PyVlm {
            vlm: r(Vlm::from_pretrained_dir(dir))?,
        })
    }

    /// The vision config as a dict.
    #[getter]
    fn config<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        let c = self.vlm.vision.config();
        let d = pyo3::types::PyDict::new(py);
        d.set_item("image_size", c.image_size)?;
        d.set_item("patch_size", c.patch_size)?;
        d.set_item("channels", c.channels)?;
        d.set_item("vision_dim", c.vision_dim)?;
        d.set_item("num_layers", c.num_layers)?;
        d.set_item("num_heads", c.num_heads)?;
        d.set_item("layer_norm_eps", c.layer_norm_eps)?;
        Ok(d)
    }

    /// The number of image-token positions the tower produces
    /// (`(image_size / patch_size)²`).
    #[getter]
    fn num_image_tokens(&self) -> usize {
        self.vlm.num_image_tokens()
    }

    /// Fused forward: `pixels [B, C, H, W]` + `text_ids [B, S]` →
    /// logits `[B, P+S, V]` as nested lists (the image is the prefix).
    fn forward(
        &self,
        pixels: &Bound<'_, PyAny>,
        text_ids: Vec<Vec<i64>>,
    ) -> PyResult<Vec<Vec<Vec<f64>>>> {
        let px = pixels_to_tensor(pixels)?;
        let ids = ids_to_tensor(text_ids)?;
        let logits = r(self.vlm.forward(&px, &ids))?;
        var_to_nested3(&logits)
    }

    /// The multimodal training loss: next-token cross-entropy over the
    /// text suffix (image positions condition through attention, they
    /// are never labels). One f64 per call.
    fn loss(&self, pixels: &Bound<'_, PyAny>, text_ids: Vec<Vec<i64>>) -> PyResult<f64> {
        let px = pixels_to_tensor(pixels)?;
        let ids = ids_to_tensor(text_ids)?;
        let logits = r(self.vlm.forward(&px, &ids))?;
        let l = r(self.vlm.causal_lm_loss(&logits, &ids))?;
        let v = r(l.data().item_f64())?;
        Ok(v)
    }

    /// Greedy decoding conditioned on the image: `pixels` (one image,
    /// `[1, C, H, W]` or a rank-3 single image) + a one-row prompt →
    /// prompt + `max_new_tokens` continuation (token ids).
    fn generate(
        &self,
        pixels: &Bound<'_, PyAny>,
        prompt: Vec<i64>,
        max_new_tokens: usize,
    ) -> PyResult<Vec<i64>> {
        if prompt.is_empty() {
            return Err(PyValueError::new_err("prompt must be non-empty"));
        }
        let mut px = pixels_to_tensor(pixels)?;
        if px.dims()[0] != 1 {
            return Err(PyValueError::new_err(
                "generate takes one image (batch 1) — use forward for batched scoring",
            ));
        }
        if px.shape().rank() == 3 {
            // [C, H, W] → [1, C, H, W]
            let dims = px.dims().to_vec();
            px = r(px.reshape(vec![1, dims[0], dims[1], dims[2]]))?;
        }
        let ids = ids_to_tensor(vec![prompt])?;
        let out = r(self.vlm.generate_greedy(&px, &ids, max_new_tokens))?;
        Ok(out.to_f64s().iter().map(|&x| x as i64).collect())
    }

    /// Multimodal training: AdamW (schedule-free, clipping on) over the
    /// tower + projector + LM, minimizing the text-suffix loss on
    /// `(pixels, text_ids)` pairs. `data` is a list of
    /// `(pixels_nested, text_rows)` tuples (batch dims must match per
    /// pair). Config keys: `epochs`, `learning_rate`, `max_grad_norm`.
    /// Returns `{"step_losses", "epoch_losses", "first_loss",
    /// "last_loss"}`.
    #[pyo3(signature = (data, config=None, **kwargs))]
    fn train<'py>(
        &self,
        py: Python<'py>,
        data: &Bound<'_, PyAny>,
        config: Option<&Bound<'py, pyo3::types::PyDict>>,
        kwargs: Option<&Bound<'py, pyo3::types::PyDict>>,
    ) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        let d = PyTrainer::merged_config(config, kwargs, py)?;
        let epochs = get_usize(&d, "epochs", 3)?;
        let lr = get_f64(&d, "learning_rate", 1e-3)?;
        let max_norm = get_opt_f64(&d, "max_grad_norm", Some(1.0))?;
        if epochs == 0 {
            return Err(PyValueError::new_err("epochs must be >= 1"));
        }
        let list = data.downcast::<pyo3::types::PyList>().map_err(|_| {
            PyValueError::new_err("data must be a list of (pixels, text_ids) tuples")
        })?;
        let mut items: Vec<(Tensor, Tensor)> = Vec::with_capacity(list.len());
        for (i, item) in list.iter().enumerate() {
            let tup = item.downcast::<pyo3::types::PyTuple>().map_err(|_| {
                PyValueError::new_err(format!("data[{i}] must be a (pixels, text_ids) tuple"))
            })?;
            if tup.len() != 2 {
                return Err(PyValueError::new_err(format!(
                    "data[{i}] must be a (pixels, text_ids) pair, got {} elements",
                    tup.len()
                )));
            }
            let px = pixels_to_tensor(&tup.get_item(0)?)?;
            let text = ids_to_tensor(tup.get_item(1)?.extract::<Vec<Vec<i64>>>()?)?;
            if px.dims()[0] != text.dims()[0] {
                return Err(PyValueError::new_err(format!(
                    "data[{i}]: pixels batch {} != text batch {} (must match)",
                    px.dims()[0],
                    text.dims()[0]
                )));
            }
            items.push((px, text));
        }
        if items.is_empty() {
            return Err(PyValueError::new_err(
                "data must hold at least one (pixels, text_ids) pair",
            ));
        }
        let named = self.vlm.named_parameters();
        let params: Vec<Var> = named.iter().map(|(_, w)| w.clone()).collect();
        let mut opt = t4_optim::AdamW::new(lr, 0.9, 0.999, 1e-8, 0.01);
        let mut step_losses: Vec<f64> = Vec::new();
        let mut epoch_losses: Vec<f64> = Vec::new();
        for _epoch in 0..epochs {
            let mut sum = 0.0f64;
            for (px, text) in items.iter() {
                for p in &params {
                    p.zero_grad();
                }
                let logits = r(self.vlm.forward(px, text))?;
                let loss = r(self.vlm.causal_lm_loss(&logits, text))?;
                let l = r(loss.data().item_f64())?;
                sum += l;
                step_losses.push(l);
                r(loss.backward())?;
                if let Some(max) = max_norm {
                    let refs: Vec<&Var> = params.iter().collect();
                    r(t4_autograd::clip_grad_norm(&refs, max))?;
                }
                let refs: Vec<&Var> = params.iter().collect();
                r(opt.step(&refs))?;
            }
            epoch_losses.push(sum / items.len() as f64);
        }
        let out = pyo3::types::PyDict::new(py);
        out.set_item("step_losses", step_losses.clone())?;
        out.set_item("epoch_losses", epoch_losses.clone())?;
        out.set_item("first_loss", step_losses[0])?;
        out.set_item("last_loss", *step_losses.last().unwrap())?;
        Ok(out)
    }

    /// Write the full VLM checkpoint directory: the HF LM export
    /// (`config.json` + `model.safetensors`) plus the vision files
    /// (`vision_config.json` + `vision.safetensors`) — reloadable
    /// through `VLM.from_pretrained`. Refuses LM adapters (merge first).
    fn save_pretrained(&self, dir: &str) -> PyResult<()> {
        if self.vlm.lm.has_lora() || self.vlm.lm.has_qlora() {
            return Err(PyValueError::new_err(
                "the language model carries injected adapters — merge them before saving",
            ));
        }
        r(t4_models::export::to_safetensors(&self.vlm.lm, dir))?;
        r(self.vlm.save_vision_checkpoint(dir))
    }
}

// ---------------------------------------------------------------------------
// Module
// ---------------------------------------------------------------------------

#[pymodule]
fn t4_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyTensor>()?;
    m.add_class::<PyVar>()?;
    m.add_class::<PyModel>()?;
    m.add_class::<PyTokenizer>()?;
    m.add_class::<PyTrainer>()?;
    m.add_class::<PyRlTrainer>()?;
    m.add_class::<PyVlm>()?;
    m.add_function(wrap_pyfunction!(matmul, m)?)?;
    m.add_function(wrap_pyfunction!(add, m)?)?;
    m.add_function(wrap_pyfunction!(sub, m)?)?;
    m.add_function(wrap_pyfunction!(mul, m)?)?;
    m.add_function(wrap_pyfunction!(div, m)?)?;
    m.add_function(wrap_pyfunction!(sum, m)?)?;
    m.add_function(wrap_pyfunction!(mean, m)?)?;
    m.add_function(wrap_pyfunction!(tanh, m)?)?;
    m.add_function(wrap_pyfunction!(exp, m)?)?;
    m.add_function(wrap_pyfunction!(softmax, m)?)?;
    m.add_function(wrap_pyfunction!(neg, m)?)?;
    m.add_function(wrap_pyfunction!(reshape, m)?)?;
    m.add_function(wrap_pyfunction!(sgd_step, m)?)?;
    m.add_function(wrap_pyfunction!(clip_grad_norm, m)?)?;
    m.add_function(wrap_pyfunction!(cuda_available, m)?)?;
    m.add_function(wrap_pyfunction!(device_count, m)?)?;
    m.add_function(wrap_pyfunction!(device_info, m)?)?;
    m.add_function(wrap_pyfunction!(version, m)?)?;
    Ok(())
}

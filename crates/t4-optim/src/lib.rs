//! `t4-optim` — optimizers over [`t4_autograd::Var`] parameters.
//!
//! **SGD, AdamW and 8-bit AdamW are implemented and tested** (SGD powers
//! the Phase 2 integration tests; AdamW is the Phase 5 training engine's
//! optimizer — bias-corrected, decoupled weight decay, F64 moments,
//! name-keyed state export/import for checkpoints; **Phase 7 adds
//! [`AdamW8Bit`**: the same update math with block-wise INT8-quantized
//! moment state**, the memory-reduced path of quantized training).
//! Adafactor remains an explicit `NotImplemented` error — no fake state,
//! no pretend convergence.

use std::collections::HashMap;

use t4_autograd::Var;
use t4_core::{DType, Error, Result, Shape};
use t4_tensor::Tensor;

/// A parameter update rule over gradient-bearing vars.
pub trait Optimizer {
    /// Display name (used in logs / configs).
    fn name(&self) -> &str;

    /// Apply one update to every parameter that has a gradient.
    /// Parameters without gradients are skipped (reported as a no-op, not
    /// an error: layers without inputs in this step legitimately lack
    /// grads).
    fn step(&mut self, params: &[&Var]) -> Result<()>;
}

/// Plain stochastic gradient descent: `p <- p - lr * g`.
#[derive(Debug, Clone)]
pub struct Sgd {
    pub lr: f64,
}

impl Sgd {
    pub fn new(lr: f64) -> Sgd {
        Sgd { lr }
    }
}

impl Default for Sgd {
    fn default() -> Self {
        Sgd::new(1e-2)
    }
}

impl Optimizer for Sgd {
    fn name(&self) -> &str {
        "sgd"
    }

    fn step(&mut self, params: &[&Var]) -> Result<()> {
        if self.lr.is_nan() || self.lr < 0.0 {
            return Err(Error::InvalidArgument(format!(
                "Sgd: invalid learning rate {}",
                self.lr
            )));
        }
        for p in params {
            let Some(g) = p.grad() else { continue };
            let delta = g.mul_scalar(-self.lr)?;
            let new = p.data().add(&delta)?;
            p.set_data(new)?;
        }
        Ok(())
    }
}

/// Per-parameter Adam moments (kept in widened F64 regardless of the
/// parameter's storage dtype — see ARCHITECTURE.md).
#[derive(Debug, Clone)]
struct AdamState {
    /// Update count for *this parameter* (params without grads do not age —
    /// PyTorch semantics).
    t: u64,
    m: Vec<f64>,
    v: Vec<f64>,
    /// Element count the moments were built for (shape-change guard).
    numel: usize,
}

/// Per-parameter Adam moments for a **device-resident** parameter: the
/// same F32 math the fused `t4_adamw_f32` kernel runs, kept on the GPU so
/// the optimizer state never leaves the device between steps.
#[derive(Debug, Clone)]
struct DeviceAdamState {
    t: u64,
    m: Tensor,
    v: Tensor,
}

/// AdamW (decoupled weight decay), Phase 5 — implemented from the
/// reference recipe (Loshchilov & Hutter 2019, as PyTorch/HF ship it):
///
/// ```text
/// m  <- β1·m + (1-β1)·g          (first moment)
/// v  <- β2·v + (1-β2)·g²         (second moment)
/// m̂  =  m / (1-β1^t)             (bias correction)
/// v̂  =  v / (1-β2^t)
/// p  <- p·(1 - lr·wd) - lr·m̂ / (√v̂ + ε)
/// ```
///
/// * Moments are F64; the update reads/writes the parameter in its own
///   dtype (mixed-precision-safe: F32 leaves stay F32).
/// * Parameters without gradients are skipped entirely (their `t` does not
///   advance) — exactly the reference behavior.
/// * State is keyed by [`Var::id`] (stable within a process). For
///   checkpoints use [`AdamW::export_state`] / [`AdamW::import_state`],
///   which key by **parameter name** so a fresh process (new ids) restores
///   exactly.
#[derive(Debug, Clone)]
pub struct AdamW {
    pub lr: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub eps: f64,
    pub weight_decay: f64,
    state: HashMap<usize, AdamState>,
    device_state: HashMap<usize, DeviceAdamState>,
}

impl AdamW {
    /// Build from hyperparameters (HF `Trainer` defaults: 0.9, 0.999,
    /// 1e-8, 0.01).
    pub fn new(lr: f64, beta1: f64, beta2: f64, eps: f64, weight_decay: f64) -> AdamW {
        AdamW {
            lr,
            beta1,
            beta2,
            eps,
            weight_decay,
            state: HashMap::new(),
            device_state: HashMap::new(),
        }
    }

    /// HF-default hyperparameters at the given learning rate.
    pub fn with_lr(lr: f64) -> AdamW {
        AdamW::new(lr, 0.9, 0.999, 1e-8, 0.01)
    }

    /// Override the learning rate (LR schedulers call this every step).
    pub fn set_lr(&mut self, lr: f64) {
        self.lr = lr;
    }

    /// Number of parameters carrying optimizer state.
    pub fn state_len(&self) -> usize {
        self.state.len() + self.device_state.len()
    }

    /// Number of parameters whose Adam moments live on a CUDA device.
    pub fn device_state_len(&self) -> usize {
        self.device_state.len()
    }

    fn validate(&self) -> Result<()> {
        if !(self.lr.is_finite() && self.lr > 0.0) {
            return Err(Error::InvalidArgument(format!(
                "AdamW: invalid learning rate {}",
                self.lr
            )));
        }
        if !(0.0..1.0).contains(&self.beta1) || !(0.0..1.0).contains(&self.beta2) {
            return Err(Error::InvalidArgument(format!(
                "AdamW: betas must be in (0, 1), got ({}, {})",
                self.beta1, self.beta2
            )));
        }
        if !(self.eps.is_finite() && self.eps > 0.0) {
            return Err(Error::InvalidArgument(format!(
                "AdamW: invalid eps {}",
                self.eps
            )));
        }
        if !(self.weight_decay.is_finite() && self.weight_decay >= 0.0) {
            return Err(Error::InvalidArgument(format!(
                "AdamW: invalid weight_decay {}",
                self.weight_decay
            )));
        }
        Ok(())
    }

    /// Fused device update: the parameter, gradient and both moments stay
    /// on the GPU for the whole step (the kernel returns the updated
    /// parameter buffer, which becomes the Var's new data).
    fn step_device(&mut self, p: &Var, g: &Tensor) -> Result<()> {
        let numel = p.numel();
        if g.numel() != numel {
            return Err(Error::ShapeMismatch {
                expected: p.dims(),
                actual: g.dims().to_vec(),
                context: "AdamW: gradient shape differs from parameter".into(),
            });
        }
        let device = p.data().device();
        let shape = Shape::new(p.dims())?;
        let lr = self.lr as f32;
        let (beta1, beta2, eps, wd) = (
            self.beta1 as f32,
            self.beta2 as f32,
            self.eps as f32,
            self.weight_decay as f32,
        );
        let entry = match self.device_state.get_mut(&p.id()) {
            Some(st) => st,
            None => {
                let zeros = || Tensor::zeros_on(device, shape.clone(), DType::F32);
                self.device_state.insert(
                    p.id(),
                    DeviceAdamState {
                        t: 0,
                        m: zeros()?,
                        v: zeros()?,
                    },
                );
                self.device_state
                    .get_mut(&p.id())
                    .expect("just inserted device state")
            }
        };
        entry.t += 1;
        let hp = t4_tensor::AdamwParams {
            lr,
            beta1,
            beta2,
            eps,
            weight_decay: wd,
            step: entry.t,
        };
        let backend = t4_tensor::device_backend()?;
        let pd = p.data().to_contiguous()?;
        let gd = g.to_contiguous()?;
        let new_buf = backend.adamw(
            &pd.device_view()?,
            &gd.device_view()?,
            entry.m.device_view()?.buf,
            entry.v.device_view()?.buf,
            &hp,
            numel,
        )?;
        let new = Tensor::from_cuda(new_buf, shape)?;
        p.set_data(new)
    }

    /// Export the optimizer state keyed by **parameter name** (for
    /// checkpoints): for each named parameter with state, three tensors —
    /// `m.<name>` (F64), `v.<name>` (F64), `t.<name>` (I64 scalar).
    ///
    /// The trainer maps ids → names at save time and names → ids at
    /// restore time, so a resumed run (fresh Vars, fresh ids) rebuilds the
    /// exact state.
    pub fn export_state(&self, params: &[(&str, &Var)]) -> Result<Vec<(String, Tensor)>> {
        let mut out = Vec::new();
        for (name, p) in params {
            if let Some(st) = self.device_state.get(&p.id()) {
                let dims = st.m.numel();
                out.push((
                    format!("m.{name}"),
                    Tensor::from_f64s(st.m.to_f64s(), Shape::new(vec![dims])?, DType::F64)?,
                ));
                out.push((
                    format!("v.{name}"),
                    Tensor::from_f64s(st.v.to_f64s(), Shape::new(vec![dims])?, DType::F64)?,
                ));
                out.push((
                    format!("t.{name}"),
                    Tensor::from_f64s(vec![st.t as f64], Shape::new(vec![1])?, DType::I64)?,
                ));
                continue;
            }
            let Some(st) = self.state.get(&p.id()) else {
                continue; // never-updated parameter: nothing to save
            };
            let dims = st.m.len();
            out.push((
                format!("m.{name}"),
                Tensor::from_f64s(st.m.clone(), Shape::new(vec![dims])?, DType::F64)?,
            ));
            out.push((
                format!("v.{name}"),
                Tensor::from_f64s(st.v.clone(), Shape::new(vec![dims])?, DType::F64)?,
            ));
            out.push((
                format!("t.{name}"),
                Tensor::from_f64s(vec![st.t as f64], Shape::new(vec![1])?, DType::I64)?,
            ));
        }
        Ok(out)
    }

    /// Restore state written by [`AdamW::export_state`] into this
    /// optimizer, re-keying the name-keyed entries onto the (possibly
    /// fresh) Vars given. Unknown names in the entries are an error (a
    /// checkpoint that does not match the model is a wrong checkpoint);
    /// a named parameter with no saved entry simply stays uninitialized.
    pub fn import_state(
        &mut self,
        params: &[(&str, &Var)],
        entries: &[(String, Tensor)],
    ) -> Result<()> {
        let by_name: HashMap<&str, &Var> = params.iter().map(|(n, p)| (*n, *p)).collect();
        let mut restored = 0usize;
        for (key, tensor) in entries {
            let Some(kind) = key.strip_prefix("m.") else {
                continue;
            };
            // This entry is "m.<name>"; find v./t. siblings.
            let name = kind;
            let Some(var) = by_name.get(name).copied() else {
                return Err(Error::InvalidArgument(format!(
                    "AdamW::import_state: checkpoint has state for '{name}' which this model \
                     does not expose — checkpoint/model mismatch"
                )));
            };
            let m = tensor.to_f64s();
            let v = entries
                .iter()
                .find(|(k, _)| k == &format!("v.{name}"))
                .map(|(_, t)| t.to_f64s())
                .ok_or_else(|| {
                    Error::InvalidArgument(format!(
                        "AdamW::import_state: 'm.{name}' present but 'v.{name}' is missing"
                    ))
                })?;
            let t = entries
                .iter()
                .find(|(k, _)| k == &format!("t.{name}"))
                .map(|(_, t)| t.to_f64s()[0] as u64)
                .ok_or_else(|| {
                    Error::InvalidArgument(format!(
                        "AdamW::import_state: 't.{name}' missing (step count)"
                    ))
                })?;
            let numel = var.numel();
            if m.len() != numel || v.len() != numel || t == 0 {
                return Err(Error::InvalidArgument(format!(
                    "AdamW::import_state: state for '{name}' does not match its parameter \
                     ({} moments vs {numel} elements, t={t})",
                    m.len()
                )));
            }
            if var.data().is_cuda() {
                let shape = Shape::new(var.dims())?;
                let device = var.data().device();
                let mt = Tensor::from_f64s(m, shape.clone(), DType::F32)?.to_device(device)?;
                let vt = Tensor::from_f64s(v, shape, DType::F32)?.to_device(device)?;
                self.device_state
                    .insert(var.id(), DeviceAdamState { t, m: mt, v: vt });
            } else {
                self.state.insert(var.id(), AdamState { t, m, v, numel });
            }
            restored += 1;
        }
        let _ = restored;
        Ok(())
    }
}

impl Optimizer for AdamW {
    fn name(&self) -> &str {
        "adamw"
    }

    fn step(&mut self, params: &[&Var]) -> Result<()> {
        self.validate()?;
        for p in params {
            let Some(g) = p.grad() else { continue };
            if !p.dtype().is_float() {
                return Err(Error::UnsupportedDtype {
                    dtype: p.dtype(),
                    context: "AdamW: parameters must be a float dtype".into(),
                });
            }
            if p.data().is_cuda() {
                self.step_device(p, &g)?;
                continue;
            }
            let gv = g.to_contiguous()?.to_f64s();
            let pv = p.data().to_contiguous()?.to_f64s();
            let numel = pv.len();
            if gv.len() != numel {
                return Err(Error::ShapeMismatch {
                    expected: p.dims(),
                    actual: g.dims().to_vec(),
                    context: "AdamW: gradient shape differs from parameter".into(),
                });
            }

            let st = self.state.entry(p.id()).or_insert(AdamState {
                t: 0,
                m: vec![0.0; numel],
                v: vec![0.0; numel],
                numel,
            });
            if st.numel != numel {
                return Err(Error::InvalidArgument(format!(
                    "AdamW: parameter changed shape ({} -> {numel}) mid-run",
                    st.numel
                )));
            }
            st.t += 1;
            let t = st.t;

            let bc1 = 1.0 - self.beta1.powi(t as i32);
            let bc2 = 1.0 - self.beta2.powi(t as i32);
            let mut new = vec![0.0f64; numel];
            for i in 0..numel {
                let gi = gv[i];
                st.m[i] = self.beta1 * st.m[i] + (1.0 - self.beta1) * gi;
                st.v[i] = self.beta2 * st.v[i] + (1.0 - self.beta2) * gi * gi;
                let m_hat = st.m[i] / bc1;
                let v_hat = st.v[i] / bc2;
                // Decoupled weight decay first, then the adaptive step.
                let decayed = pv[i] * (1.0 - self.lr * self.weight_decay);
                new[i] = decayed - self.lr * m_hat / (v_hat.sqrt() + self.eps);
            }
            let dims = p.dims();
            let dt = p.dtype();
            p.set_data(Tensor::from_f64s(new, Shape::new(dims)?, dt)?)?;
        }
        Ok(())
    }
}

/// The Adam-family optimizer surface the training engine drives (Phase 7):
/// an LR override for the scheduler and **name-keyed** state export/import
/// so checkpoints restore into a fresh process exactly. Implemented by
/// [`AdamW`] (F64 moments) and [`AdamW8Bit`] (INT8-quantized moments).
pub trait AdamLike: Optimizer {
    /// Construct with the full hyperparameter set (the trainer's shared
    /// constructor; both implementations take the same five arguments).
    fn new(lr: f64, beta1: f64, beta2: f64, eps: f64, weight_decay: f64) -> Self;

    /// The current learning rate (read back for state serialization).
    fn lr(&self) -> f64;

    /// Override the learning rate (LR schedulers call this every step).
    fn set_lr(&mut self, lr: f64);

    /// Export per-parameter state keyed by **parameter name** (see
    /// [`AdamW::export_state`] for the entry format both implementations
    /// share).
    fn export_state(&self, params: &[(&str, &Var)]) -> Result<Vec<(String, Tensor)>>;

    /// Restore state written by `export_state` onto the (possibly fresh)
    /// vars given.
    fn import_state(&mut self, params: &[(&str, &Var)], entries: &[(String, Tensor)])
        -> Result<()>;
}

impl AdamLike for AdamW {
    fn new(lr: f64, beta1: f64, beta2: f64, eps: f64, weight_decay: f64) -> AdamW {
        AdamW::new(lr, beta1, beta2, eps, weight_decay)
    }
    fn lr(&self) -> f64 {
        self.lr
    }
    fn set_lr(&mut self, lr: f64) {
        AdamW::set_lr(self, lr)
    }
    fn export_state(&self, params: &[(&str, &Var)]) -> Result<Vec<(String, Tensor)>> {
        AdamW::export_state(self, params)
    }
    fn import_state(
        &mut self,
        params: &[(&str, &Var)],
        entries: &[(String, Tensor)],
    ) -> Result<()> {
        AdamW::import_state(self, params, entries)
    }
}

/// Adafactor. Not part of the Phase 5 acceptance (AdamW is) — kept as an
/// explicit honest error until it lands.
pub struct Adafactor;

impl Optimizer for Adafactor {
    fn name(&self) -> &str {
        "adafactor"
    }

    fn step(&mut self, _params: &[&Var]) -> Result<()> {
        Err(Error::NotImplemented(
            "Adafactor optimizer (deferred: the Phase 5 acceptance ships AdamW; see \
             ROADMAP.md Phase 5 notes)"
                .into(),
        ))
    }
}

// ---------------------------------------------------------------------------
// 8-bit AdamW (Phase 7)
// ---------------------------------------------------------------------------

/// The INT8 state block size (the reference 8-bit optimizers' 2048).
const ADAM8_BLOCK: usize = 2048;

/// Per-parameter 8-bit Adam state: the two moment vectors quantized to
/// INT8 with one absmax scale per 2048-element **block**.
#[derive(Debug, Clone)]
struct Adam8BitState {
    t: u64,
    numel: usize,
    q_m: Vec<i8>,
    s_m: Vec<f64>,
    q_v: Vec<i8>,
    s_v: Vec<f64>,
}

/// Quantize a moment vector block-wise into INT8 codes + scales.
fn quantize_blocks(vals: &[f64]) -> (Vec<i8>, Vec<f64>) {
    let nblocks = vals.len().div_ceil(ADAM8_BLOCK).max(1);
    let mut q = vec![0i8; vals.len()];
    let mut s = vec![0.0f64; nblocks];
    for (b, scale_slot) in s.iter_mut().enumerate() {
        let start = b * ADAM8_BLOCK;
        let end = (start + ADAM8_BLOCK).min(vals.len());
        if start >= end {
            break;
        }
        let amax = vals[start..end].iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let scale = if amax == 0.0 { 0.0 } else { amax / 127.0 };
        *scale_slot = scale;
        for i in start..end {
            let code = if scale == 0.0 {
                0.0
            } else {
                (vals[i] / scale).round().clamp(-127.0, 127.0)
            };
            q[i] = code as i8;
        }
    }
    (q, s)
}

/// Dequantize a block-wise INT8 state vector back to f64.
fn dequantize_blocks(q: &[i8], s: &[f64]) -> Vec<f64> {
    q.iter()
        .enumerate()
        .map(|(i, &c)| c as f64 * s[(i / ADAM8_BLOCK).min(s.len().saturating_sub(1))])
        .collect()
}

/// **8-bit AdamW** (Phase 7): the exact [`AdamW`] update recipe with the
/// two moment vectors held as block-wise INT8 (`quantize`'s engine, one
/// absmax scale per 2048-element block — the reference 8-bit optimizer's
/// layout). Every step dequantizes the state to f64, runs the full-precision
/// update, then re-quantizes — deterministic, so identical runs are
/// bit-identical and checkpoint restore is exact (the export carries the
/// dequantized moments; re-quantizing them reproduces the same codes, as
/// each block's amax code is ±127 by construction).
///
/// In memory the state costs 2 bytes + 16 per 2048 elements per parameter
/// (vs 16 bytes per element for F64 moments) — the point: quantized
/// training's memory floor. The first step (state all-zero) is *bit*
/// identical to AdamW's.
#[derive(Debug, Clone)]
pub struct AdamW8Bit {
    pub lr: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub eps: f64,
    pub weight_decay: f64,
    state: HashMap<usize, Adam8BitState>,
}

impl AdamW8Bit {
    /// Build from hyperparameters (same defaults as [`AdamW::new`]).
    pub fn new(lr: f64, beta1: f64, beta2: f64, eps: f64, weight_decay: f64) -> AdamW8Bit {
        AdamW8Bit {
            lr,
            beta1,
            beta2,
            eps,
            weight_decay,
            state: HashMap::new(),
        }
    }

    /// HF-default hyperparameters at the given learning rate.
    pub fn with_lr(lr: f64) -> AdamW8Bit {
        AdamW8Bit::new(lr, 0.9, 0.999, 1e-8, 0.01)
    }

    /// Number of parameters carrying optimizer state.
    pub fn state_len(&self) -> usize {
        self.state.len()
    }

    /// The in-memory state footprint in bytes (both INT8 moment vectors +
    /// the f64 block scales) — 2 bytes + 16 per block per element.
    pub fn state_footprint_bytes(&self) -> usize {
        self.state
            .values()
            .map(|st| st.q_m.len() * 2 + st.s_m.len() * 8 + st.s_v.len() * 8)
            .sum()
    }

    fn validate(&self) -> Result<()> {
        if !(self.lr.is_finite() && self.lr > 0.0) {
            return Err(Error::InvalidArgument(format!(
                "AdamW8Bit: invalid learning rate {}",
                self.lr
            )));
        }
        if !(0.0..1.0).contains(&self.beta1) || !(0.0..1.0).contains(&self.beta2) {
            return Err(Error::InvalidArgument(format!(
                "AdamW8Bit: betas must be in (0, 1), got ({}, {})",
                self.beta1, self.beta2
            )));
        }
        if !(self.eps.is_finite() && self.eps > 0.0) {
            return Err(Error::InvalidArgument(format!(
                "AdamW8Bit: invalid eps {}",
                self.eps
            )));
        }
        if !(self.weight_decay.is_finite() && self.weight_decay >= 0.0) {
            return Err(Error::InvalidArgument(format!(
                "AdamW8Bit: invalid weight_decay {}",
                self.weight_decay
            )));
        }
        Ok(())
    }

    fn fresh_state(numel: usize) -> Adam8BitState {
        Adam8BitState {
            t: 0,
            numel,
            q_m: vec![0; numel],
            s_m: vec![0.0; numel.div_ceil(ADAM8_BLOCK).max(1)],
            q_v: vec![0; numel],
            s_v: vec![0.0; numel.div_ceil(ADAM8_BLOCK).max(1)],
        }
    }
}

impl Optimizer for AdamW8Bit {
    fn name(&self) -> &str {
        "adamw_8bit"
    }

    fn step(&mut self, params: &[&Var]) -> Result<()> {
        self.validate()?;
        for p in params {
            let Some(g) = p.grad() else { continue };
            if !p.dtype().is_float() {
                return Err(Error::UnsupportedDtype {
                    dtype: p.dtype(),
                    context: "AdamW8Bit: parameters must be a float dtype".into(),
                });
            }
            if p.data().is_cuda() {
                return Err(Error::NotImplemented(
                    "AdamW8Bit has no device implementation yet: its block-wise INT8 moment \
                     state is a host-side quantization path. Use OptimizerKind::AdamW for \
                     CUDA training (fused t4_adamw_f32 with device-resident F32 moments)"
                        .into(),
                ));
            }
            let gv = g.to_contiguous()?.to_f64s();
            let pv = p.data().to_contiguous()?.to_f64s();
            let numel = pv.len();
            if gv.len() != numel {
                return Err(Error::ShapeMismatch {
                    expected: p.dims(),
                    actual: g.dims().to_vec(),
                    context: "AdamW8Bit: gradient shape differs from parameter".into(),
                });
            }

            let st = self
                .state
                .entry(p.id())
                .or_insert_with(|| AdamW8Bit::fresh_state(numel));
            if st.numel != numel {
                return Err(Error::InvalidArgument(format!(
                    "AdamW8Bit: parameter changed shape ({} -> {numel}) mid-run",
                    st.numel
                )));
            }
            st.t += 1;
            let t = st.t;

            // Dequantize the state, run the exact AdamW update in f64 ...
            let mut m = dequantize_blocks(&st.q_m, &st.s_m);
            let mut v = dequantize_blocks(&st.q_v, &st.s_v);
            let bc1 = 1.0 - self.beta1.powi(t as i32);
            let bc2 = 1.0 - self.beta2.powi(t as i32);
            let mut new = vec![0.0f64; numel];
            for i in 0..numel {
                let gi = gv[i];
                m[i] = self.beta1 * m[i] + (1.0 - self.beta1) * gi;
                v[i] = self.beta2 * v[i] + (1.0 - self.beta2) * gi * gi;
                let m_hat = m[i] / bc1;
                let v_hat = v[i] / bc2;
                let decayed = pv[i] * (1.0 - self.lr * self.weight_decay);
                new[i] = decayed - self.lr * m_hat / (v_hat.sqrt() + self.eps);
            }
            let dims = p.dims();
            let dt = p.dtype();
            p.set_data(Tensor::from_f64s(new, Shape::new(dims)?, dt)?)?;

            // ... then re-quantize the state (deterministic).
            let (q_m, s_m) = quantize_blocks(&m);
            let (q_v, s_v) = quantize_blocks(&v);
            st.q_m = q_m;
            st.s_m = s_m;
            st.q_v = q_v;
            st.s_v = s_v;
        }
        Ok(())
    }
}

impl AdamLike for AdamW8Bit {
    fn new(lr: f64, beta1: f64, beta2: f64, eps: f64, weight_decay: f64) -> AdamW8Bit {
        AdamW8Bit::new(lr, beta1, beta2, eps, weight_decay)
    }

    fn lr(&self) -> f64 {
        self.lr
    }

    fn set_lr(&mut self, lr: f64) {
        self.lr = lr;
    }

    fn export_state(&self, params: &[(&str, &Var)]) -> Result<Vec<(String, Tensor)>> {
        // The checkpoint carries the **dequantized** F64 moments (the same
        // `m./v./t.` entry format AdamW writes, so the trainer's save path
        // is shared). Import re-quantizes; since every block's amax code is
        // ±127 by construction, the re-quantized codes are the ones that
        // were exported — restore is exact.
        let mut out = Vec::new();
        for (name, p) in params {
            let Some(st) = self.state.get(&p.id()) else {
                continue;
            };
            let m = dequantize_blocks(&st.q_m, &st.s_m);
            let v = dequantize_blocks(&st.q_v, &st.s_v);
            let dims = m.len();
            out.push((
                format!("m.{name}"),
                Tensor::from_f64s(m, Shape::new(vec![dims])?, DType::F64)?,
            ));
            out.push((
                format!("v.{name}"),
                Tensor::from_f64s(v, Shape::new(vec![dims])?, DType::F64)?,
            ));
            out.push((
                format!("t.{name}"),
                Tensor::from_f64s(vec![st.t as f64], Shape::new(vec![1])?, DType::I64)?,
            ));
        }
        Ok(out)
    }

    fn import_state(
        &mut self,
        params: &[(&str, &Var)],
        entries: &[(String, Tensor)],
    ) -> Result<()> {
        let by_name: HashMap<&str, &Var> = params.iter().map(|(n, p)| (*n, *p)).collect();
        for (key, tensor) in entries {
            let Some(name) = key.strip_prefix("m.") else {
                continue;
            };
            let var = by_name.get(name).copied().ok_or_else(|| {
                Error::InvalidArgument(format!(
                    "AdamW8Bit::import_state: checkpoint has state for '{name}' which this \
                     model does not expose — checkpoint/model mismatch"
                ))
            })?;
            let m = tensor.to_f64s();
            let v = entries
                .iter()
                .find(|(k, _)| k == &format!("v.{name}"))
                .map(|(_, t)| t.to_f64s())
                .ok_or_else(|| {
                    Error::InvalidArgument(format!(
                        "AdamW8Bit::import_state: 'm.{name}' present but 'v.{name}' is missing"
                    ))
                })?;
            let t = entries
                .iter()
                .find(|(k, _)| k == &format!("t.{name}"))
                .map(|(_, t)| t.to_f64s()[0] as u64)
                .ok_or_else(|| {
                    Error::InvalidArgument(format!(
                        "AdamW8Bit::import_state: 't.{name}' missing (step count)"
                    ))
                })?;
            let numel = var.numel();
            if m.len() != numel || v.len() != numel || t == 0 {
                return Err(Error::InvalidArgument(format!(
                    "AdamW8Bit::import_state: state for '{name}' does not match its parameter \
                     ({} moments vs {numel} elements, t={t})",
                    m.len()
                )));
            }
            let (q_m, s_m) = quantize_blocks(&m);
            let (q_v, s_v) = quantize_blocks(&v);
            self.state.insert(
                var.id(),
                Adam8BitState {
                    t,
                    numel,
                    q_m,
                    s_m,
                    q_v,
                    s_v,
                },
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use t4_autograd::ops::{mul, sum_all};

    fn var(data: Vec<f64>) -> Var {
        let n = data.len();
        Var::from_tensor(
            Tensor::from_f64s(data, Shape::new(vec![n]).unwrap(), DType::F64).unwrap(),
            true,
        )
    }

    fn quadratic_loss(x: &Var) -> Result<Var> {
        sum_all(&mul(x, x)?)
    }

    #[test]
    fn sgd_descends_quadratic() -> Result<()> {
        // minimize x^2 starting at 4 with lr 0.25.
        let x = var(vec![4.0]);
        let mut opt = Sgd::new(0.25);
        for _ in 0..20 {
            let loss = quadratic_loss(&x)?;
            loss.backward()?;
            opt.step(&[&x])?;
            x.zero_grad();
        }
        assert!(x.data().item_f64().unwrap().abs() < 0.2);
        Ok(())
    }

    #[test]
    fn sgd_skips_gradless_params() -> Result<()> {
        let x = var(vec![1.0]);
        let mut opt = Sgd::new(0.1);
        opt.step(&[&x]).unwrap(); // no grad: untouched
        assert_eq!(x.data().item_f64().unwrap(), 1.0);
        Ok(())
    }

    #[test]
    fn sgd_rejects_bad_lr() -> Result<()> {
        let x = var(vec![1.0]);
        let mut opt = Sgd::new(-1.0);
        let loss = quadratic_loss(&x).unwrap();
        loss.backward().unwrap();
        assert!(opt.step(&[&x]).is_err());
        Ok(())
    }

    #[test]
    fn adamw_descends_quadratic() -> Result<()> {
        // minimize x^2 from 4 — AdamW's normalized steps converge fast, then
        // oscillate around the optimum with decaying amplitude (the classic
        // Adam sign-flip dance; 16x down here is decisive).
        let x = var(vec![4.0]);
        let mut opt = AdamW::with_lr(0.05);
        for _ in 0..120 {
            let loss = quadratic_loss(&x)?;
            loss.backward()?;
            opt.step(&[&x])?;
            x.zero_grad();
        }
        let final_v = x.data().item_f64().unwrap();
        assert!(final_v.abs() < 0.5, "AdamW did not descend: {final_v}");
        let final_loss = quadratic_loss(&x)?.data().item_f64().unwrap();
        assert!(final_loss < 0.25, "loss did not fall 64x: {final_loss}");
        Ok(())
    }

    #[test]
    fn adamw_first_step_matches_hand_computed() -> Result<()> {
        // x = 4, loss x^2, g = 8. First AdamW step (bias-corrected t=1):
        //   m̂ = g, v̂ = g²  => update = x(1-lr·wd) - lr·g/(|g|+eps)
        let x = var(vec![4.0]);
        let lr = 1e-2;
        let wd = 0.1;
        let eps = 1e-8;
        let mut opt = AdamW::new(lr, 0.9, 0.999, eps, wd);
        let loss = quadratic_loss(&x)?;
        loss.backward()?;
        opt.step(&[&x])?;
        let g = 8.0f64;
        let want = 4.0 * (1.0 - lr * wd) - lr * g / (g.abs() + eps);
        let got = x.data().item_f64().unwrap();
        assert!((got - want).abs() < 1e-12, "got {got}, want {want}");
        Ok(())
    }

    #[test]
    fn adamw_decoupled_weight_decay_applies_with_zero_grad() -> Result<()> {
        // g = 0 => adaptive term is 0 but the decoupled decay still shrinks
        // the parameter (the defining difference vs. L2-in-loss Adam).
        // sum(x - x) is a real graph whose gradient on x is exactly zero.
        let x = var(vec![2.0]);
        let lr = 0.1;
        let wd = 0.5;
        let mut opt = AdamW::new(lr, 0.9, 0.999, 1e-8, wd);
        let loss = sum_all(&t4_autograd::ops::sub(&x, &x)?)?;
        loss.backward()?; // grad on x = 0
        assert!(x.grad().is_some());
        opt.step(&[&x])?;
        let got = x.data().item_f64().unwrap();
        let want = 2.0 * (1.0 - lr * wd);
        assert!((got - want).abs() < 1e-12, "got {got}, want {want}");
        Ok(())
    }

    #[test]
    fn adamw_preserves_f32_dtype() -> Result<()> {
        let x = Var::from_tensor(
            Tensor::from_f64s(vec![3.0], Shape::new(vec![1]).unwrap(), DType::F32).unwrap(),
            true,
        );
        let mut opt = AdamW::with_lr(1e-2);
        let loss = quadratic_loss(&x)?;
        loss.backward()?;
        opt.step(&[&x])?;
        assert_eq!(x.dtype(), DType::F32);
        assert!(x.data().item_f64().unwrap() < 3.0);
        assert_eq!(opt.state_len(), 1);
        Ok(())
    }

    #[test]
    fn adamw_rejects_bad_hyperparams() -> Result<()> {
        let x = var(vec![1.0]);
        let loss = quadratic_loss(&x)?;
        loss.backward()?;
        for bad in [
            AdamW::new(0.0, 0.9, 0.999, 1e-8, 0.0),
            AdamW::new(1e-3, 1.0, 0.999, 1e-8, 0.0),
            AdamW::new(1e-3, 0.9, 1.0, 1e-8, 0.0),
            AdamW::new(1e-3, 0.9, 0.999, 0.0, 0.0),
            AdamW::new(1e-3, 0.9, 0.999, 1e-8, -0.1),
        ] {
            let mut opt = bad;
            assert!(opt.step(&[&x]).is_err(), "accepted bad hyperparams");
        }
        Ok(())
    }

    #[test]
    fn adamw_state_export_import_rekeys_by_name() -> Result<()> {
        // Run 3 steps on vars A; export by name; import into a FRESH
        // optimizer + fresh vars (new ids, same names); the next step must
        // land on exactly the values the original run would have.
        let mk = || var(vec![2.0]);
        let (a1, b1) = (mk(), var(vec![-1.5]));

        let mut opt = AdamW::with_lr(0.01);
        for _ in 0..3 {
            for p in [&a1, &b1] {
                let loss = quadratic_loss(p)?;
                loss.backward()?;
            }
            opt.step(&[&a1, &b1])?;
            for p in [&a1, &b1] {
                p.zero_grad();
            }
        }
        let exported = opt.export_state(&[("a", &a1), ("b", &b1)])?;
        assert_eq!(exported.len(), 6); // m/v/t per param

        // Fresh process simulation.
        let (a2, b2) = (mk(), var(vec![-1.5]));
        // put the trained weights in:
        a2.set_data(a1.data().clone())?;
        b2.set_data(b1.data().clone())?;
        let mut opt2 = AdamW::with_lr(0.01);
        opt2.import_state(&[("a", &a2), ("b", &b2)], &exported)?;

        // One more step on both runs; results must agree bit-for-bit.
        let step_once = |opt: &mut AdamW, params: &[&Var]| -> Result<()> {
            for p in params {
                let loss = quadratic_loss(p)?;
                loss.backward()?;
            }
            opt.step(params)?;
            for p in params {
                p.zero_grad();
            }
            Ok(())
        };
        step_once(&mut opt, &[&a1, &b1])?;
        step_once(&mut opt2, &[&a2, &b2])?;
        assert_eq!(a1.data().to_f64s(), a2.data().to_f64s());
        assert_eq!(b1.data().to_f64s(), b2.data().to_f64s());
        Ok(())
    }

    #[test]
    fn adamw_import_rejects_unknown_name() -> Result<()> {
        let x = var(vec![1.0]);
        let mut opt = AdamW::with_lr(0.01);
        let entries = vec![(
            "m.unknown.weight".to_string(),
            Tensor::from_f64s(vec![0.0], Shape::new(vec![1]).unwrap(), DType::F64).unwrap(),
        )];
        let err = opt.import_state(&[("x", &x)], &entries).unwrap_err();
        assert!(err.to_string().contains("unknown.weight"));
        Ok(())
    }

    #[test]
    fn future_optimizers_are_explicit() -> Result<()> {
        // Adafactor stays the honest deferral; AdamW8Bit is real now (Phase
        // 7) — it steps.
        let x = var(vec![1.0]);
        let mut d = Adafactor;
        let msg = d.step(&[&x]).unwrap_err().to_string();
        assert!(msg.contains("not implemented"));
        let mut b = AdamW8Bit::with_lr(1e-2);
        assert!(b.step(&[&x]).is_ok());
        Ok(())
    }

    /// One AdamW-family step on a fixed 3-element quadratic; the resulting
    /// parameters are the comparison surface (identical while the state is
    /// still zero).
    fn one_step(opt: &mut dyn Optimizer) -> Vec<f64> {
        let x = var(vec![4.0, -1.5, 0.25]);
        let loss = quadratic_loss(&x).unwrap();
        loss.backward().unwrap();
        opt.step(&[&x]).unwrap();
        let out = x.data().to_f64s();
        out
    }

    #[test]
    fn adamw8bit_first_step_matches_adamw_bit_exactly() {
        // The 8-bit state starts at zero, so the *first* update runs the
        // same f64 arithmetic as AdamW — identical parameters, bit for bit.
        let a = one_step(&mut AdamW::new(1e-2, 0.9, 0.999, 1e-8, 0.1));
        let b = one_step(&mut AdamW8Bit::new(1e-2, 0.9, 0.999, 1e-8, 0.1));
        assert_eq!(a, b);
    }

    #[test]
    fn adamw8bit_descends_quadratic_close_to_adamw() -> Result<()> {
        // Longer run: the quantized moments track AdamW within the INT8
        // state noise (each update re-derives from ~0.4%-accurate moments).
        let mk = || var(vec![4.0, -1.5, 0.25]);
        let (xa, xb) = (mk(), mk());
        let mut oa = AdamW::with_lr(0.05);
        let mut ob = AdamW8Bit::with_lr(0.05);
        for _ in 0..120 {
            for (opt, x) in [
                (&mut oa as &mut dyn Optimizer, &xa),
                (&mut ob as &mut dyn Optimizer, &xb),
            ] {
                let loss = quadratic_loss(x)?;
                loss.backward()?;
                opt.step(&[x])?;
                x.zero_grad();
            }
        }
        let (a, b) = (xa.data().to_f64s(), xb.data().to_f64s());
        for (va, vb) in a.iter().zip(b.iter()) {
            assert!((va - vb).abs() < 0.05 * (1.0 + va.abs()), "{va} vs {vb}");
        }
        assert!(
            b.iter().all(|v| v.abs() < 0.6),
            "8-bit run did not descend: {b:?}"
        );
        Ok(())
    }

    #[test]
    fn adamw8bit_state_footprint_is_the_point() -> Result<()> {
        // 2048-element parameter: both moments cost 2 bytes per element +
        // 16 bytes of scales — vs 16 bytes/element of F64 moments.
        let x = Var::from_tensor(
            Tensor::from_f64s(vec![0.5; 2048], Shape::new(vec![2048]).unwrap(), DType::F64)
                .unwrap(),
            true,
        );
        let mut opt = AdamW8Bit::with_lr(1e-2);
        let loss = quadratic_loss(&x)?;
        loss.backward()?;
        opt.step(&[&x])?;
        assert_eq!(opt.state_len(), 1);
        // 2*2048 bytes of codes + one block's two f64 scales * 8 bytes.
        assert_eq!(opt.state_footprint_bytes(), 2 * 2048 + 2 * 8);
        assert!(opt.state_footprint_bytes() < 2048 * 16 / 7);
        Ok(())
    }

    #[test]
    fn adamw8bit_export_import_roundtrips_exactly() -> Result<()> {
        // Export carries the dequantized moments; import re-quantizes to the
        // same codes (each block's amax code is ±127), so the *next* step
        // after restore is bit-identical to the uninterrupted run.
        let mk = || var(vec![2.0, -1.5, 0.75, 0.1]);
        let (a1, b1) = (mk(), mk());
        let mut opt = AdamW8Bit::with_lr(0.01);
        for _ in 0..3 {
            for p in [&a1, &b1] {
                let loss = quadratic_loss(p)?;
                loss.backward()?;
            }
            opt.step(&[&a1, &b1])?;
            for p in [&a1, &b1] {
                p.zero_grad();
            }
        }
        let exported = opt.export_state(&[("a", &a1), ("b", &b1)])?;
        assert_eq!(exported.len(), 6);

        // Fresh process simulation.
        let (a2, b2) = (mk(), mk());
        a2.set_data(a1.data().clone())?;
        b2.set_data(b1.data().clone())?;
        let mut opt2 = AdamW8Bit::with_lr(0.01);
        opt2.import_state(&[("a", &a2), ("b", &b2)], &exported)?;

        let step_once = |opt: &mut AdamW8Bit, params: &[&Var]| -> Result<()> {
            for p in params {
                let loss = quadratic_loss(p)?;
                loss.backward()?;
            }
            opt.step(params)?;
            for p in params {
                p.zero_grad();
            }
            Ok(())
        };
        step_once(&mut opt, &[&a1, &b1])?;
        step_once(&mut opt2, &[&a2, &b2])?;
        assert_eq!(a1.data().to_f64s(), a2.data().to_f64s());
        assert_eq!(b1.data().to_f64s(), b2.data().to_f64s());
        Ok(())
    }

    #[test]
    fn adamw8bit_rejects_bad_hyperparams() -> Result<()> {
        let x = var(vec![1.0]);
        let loss = quadratic_loss(&x)?;
        loss.backward()?;
        for mut bad in [
            AdamW8Bit::new(0.0, 0.9, 0.999, 1e-8, 0.0),
            AdamW8Bit::new(1e-3, 1.0, 0.999, 1e-8, 0.0),
            AdamW8Bit::new(1e-3, 0.9, 1.0, 1e-8, 0.0),
            AdamW8Bit::new(1e-3, 0.9, 0.999, 0.0, 0.0),
            AdamW8Bit::new(1e-3, 0.9, 0.999, 1e-8, -0.1),
        ] {
            assert!(bad.step(&[&x]).is_err(), "accepted bad hyperparams");
        }
        Ok(())
    }
}

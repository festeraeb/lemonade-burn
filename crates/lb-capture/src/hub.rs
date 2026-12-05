//! Value captures: a request names layers, taps and token positions; forward passes hand the
//! hub the values at those points; the hub thins them as they arrive and writes one
//! safetensors file when the request ends.
//!
//! How a forward pass uses it:
//!
//! ```text
//! if hub.on() {                       // one atomic load; false unless a request armed a capture
//!     if hub.want(layer, Tap::LOut) { hub.put(layer, Tap::LOut, pos0, dim, rows); }
//! }
//! ...                                 // end of a pass that will not be re-run:
//! hub.commit();                       // or hub.rollback() when the pass is abandoned
//! ```
//!
//! Rows are staged per pass because a device pass can be abandoned and run again on the host;
//! only committed rows reach the file. `finish` commits whatever is still staged.

use crate::st::{self, Tensor};
use crate::tap::Tap;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;

/// Which token positions of the chosen scope are kept.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Positions {
    /// Every position.
    All,
    /// Every k-th position, counted from the first position of the scope.
    Every(u32),
    /// The last k positions.
    Last(u32),
    /// One row: the mean over the positions.
    Mean,
}

/// Which part of the request positions are taken from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Scope {
    Prompt,
    Generated,
    #[default]
    All,
}

/// What one request asks to capture. In a request body:
/// `{"layers": [4, 8], "taps": ["l_out", "ffn_out"], "positions": {"every": 16}, "scope": "generated"}`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Spec {
    /// Layers to tap; empty means every layer.
    #[serde(default)]
    pub layers: Vec<u32>,
    pub taps: Vec<Tap>,
    pub positions: Positions,
    #[serde(default)]
    pub scope: Scope,
    /// Free text copied into the file's metadata.
    #[serde(default)]
    pub tag: Option<String>,
}

impl Spec {
    fn check(&self) -> Result<(), String> {
        if self.taps.is_empty() {
            return Err("capture names no taps".into());
        }
        match self.positions {
            Positions::Every(0) => return Err("positions every 0 keeps nothing; use a step of 1 or more".into()),
            Positions::Last(0) => return Err("positions last 0 keeps nothing; use 1 or more".into()),
            Positions::Mean if self.taps.contains(&Tap::MoeTopk) => {
                return Err("positions mean does not apply to ffn_moe_topk (expert ids have no mean)".into())
            }
            _ => {}
        }
        Ok(())
    }

    /// Rows kept out of `rows` positions in scope.
    pub fn rows_kept(&self, rows: u64) -> u64 {
        match self.positions {
            Positions::All => rows,
            Positions::Every(k) => rows.div_ceil(k.max(1) as u64),
            Positions::Last(k) => rows.min(k as u64),
            Positions::Mean => rows.min(1),
        }
    }

    /// Upper bound on the values this capture stores, for the size guard before a run:
    /// `n_layer` layers in the model, `width(tap)` values per row, `rows` positions in scope.
    pub fn estimate(&self, n_layer: u32, rows: u64, width: impl Fn(Tap) -> u64) -> u64 {
        let layers = if self.layers.is_empty() { n_layer as u64 } else { self.layers.len() as u64 };
        let per_row: u64 = self.taps.iter().map(|&t| width(t)).sum();
        layers.saturating_mul(per_row).saturating_mul(self.rows_kept(rows))
    }
}

/// What `finish` wrote.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Written {
    pub path: PathBuf,
    pub n_tokens: usize,
    pub tensors: Vec<(String, Vec<usize>)>,
    pub bytes: u64,
}

#[derive(Clone, Debug)]
enum Vals {
    F(Vec<f32>),
    U(Vec<u32>),
}

impl Vals {
    fn len(&self) -> usize {
        match self {
            Vals::F(v) => v.len(),
            Vals::U(v) => v.len(),
        }
    }

    fn row(&self, i: usize, dim: usize) -> Vals {
        match self {
            Vals::F(v) => Vals::F(v[i * dim..(i + 1) * dim].to_vec()),
            Vals::U(v) => Vals::U(v[i * dim..(i + 1) * dim].to_vec()),
        }
    }
}

struct Staged {
    layer: u32,
    tap: Tap,
    pos0: u32,
    dim: usize,
    vals: Vals,
}

#[derive(Default)]
struct Kept {
    dim: usize,
    rows: BTreeMap<u32, Vals>,
    sum: Vec<f64>,
    seen: BTreeSet<u32>,
}

struct Run {
    spec: Spec,
    n_prompt: u32,
    staged: Vec<Staged>,
    kept: BTreeMap<(Tap, u32), Kept>,
    derived: BTreeSet<Tap>,
    values: u64,
    fault: Option<String>,
}

/// The sizes of the model a hub belongs to: what a row of each tap holds, and how many layers
/// there are. Used to refuse a request before it runs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Shape {
    pub n_layer: u32,
    pub n_embd: u32,
    /// 0 for a dense model.
    pub n_expert: u32,
    pub top_k: u32,
}

impl Shape {
    pub fn width(&self, tap: Tap) -> u64 {
        (match tap {
            Tap::LOut | Tap::FfnInp | Tap::AttnOut | Tap::FfnOut => self.n_embd,
            Tap::MoeLogits => self.n_expert,
            Tap::MoeTopk | Tap::MoeWeights => self.top_k,
        }) as u64
    }
}

struct Cfg {
    dir: Option<PathBuf>,
    max_values: u64,
    model_id: String,
    arch: String,
    shape: Shape,
    scrape_dir: Option<PathBuf>,
}

/// One per loaded model. See the module text for how a forward pass uses it.
pub struct Hub {
    armed: AtomicBool,
    cfg: Mutex<Cfg>,
    run: Mutex<Option<Run>>,
    seq: AtomicU64,
}

/// Default size guard: 2^26 values (256 MB of f32).
pub const DEFAULT_MAX_VALUES: u64 = 1 << 26;

impl Hub {
    pub fn new(dir: Option<PathBuf>, max_values: u64, model_id: &str, arch: &str) -> Self {
        Self {
            armed: AtomicBool::new(false),
            cfg: Mutex::new(Cfg { dir, max_values, model_id: model_id.into(), arch: arch.into(), shape: Shape::default(), scrape_dir: None }),
            run: Mutex::new(None),
            seq: AtomicU64::new(0),
        }
    }

    /// `LB_CAPTURE_DIR` switches captures on; `LB_CAPTURE_MAX_VALUES` replaces the size guard.
    pub fn from_env(model_id: &str, arch: &str) -> Self {
        let max = std::env::var("LB_CAPTURE_MAX_VALUES").ok().and_then(|v| v.parse().ok()).unwrap_or(DEFAULT_MAX_VALUES);
        Self::new(std::env::var_os("LB_CAPTURE_DIR").map(PathBuf::from), max, model_id, arch)
    }

    /// Called by the model the hub is attached to: its name, family and sizes, and where its
    /// routing scrape writes (a capture must not share that directory).
    pub fn set_model(&self, model_id: &str, arch: &str, shape: Shape, scrape_dir: Option<PathBuf>) {
        let mut c = self.cfg.lock().unwrap();
        c.model_id = model_id.into();
        c.arch = arch.into();
        c.shape = shape;
        c.scrape_dir = scrape_dir;
    }

    pub fn shape(&self) -> Shape {
        self.cfg.lock().unwrap().shape
    }

    /// Would this capture be accepted for a request of `n_prompt` prompt tokens and at most
    /// `max_new` generated ones? Checks the spec against the model's sizes and the size guard
    /// without arming anything; returns the estimated number of values.
    pub fn check(&self, spec: &Spec, n_prompt: u32, max_new: u32) -> Result<u64, String> {
        spec.check()?;
        let (shape, max, on) = {
            let c = self.cfg.lock().unwrap();
            (c.shape, c.max_values, c.dir.is_some())
        };
        if !on {
            return Err("captures are off on this server: start it with LB_CAPTURE_DIR set".into());
        }
        if let Some(l) = spec.layers.iter().find(|&&l| l >= shape.n_layer) {
            return Err(format!("layer {l} does not exist: this model has layers 0..{}", shape.n_layer.saturating_sub(1)));
        }
        if let Some(t) = spec.taps.iter().find(|&&t| shape.width(t) == 0) {
            return Err(format!("this model has no {} (it is not a mixture-of-experts model)", t.name()));
        }
        let rows = match spec.scope {
            Scope::Prompt => n_prompt as u64,
            Scope::Generated => max_new as u64,
            Scope::All => n_prompt as u64 + max_new as u64,
        };
        let est = spec.estimate(shape.n_layer, rows, |t| shape.width(t));
        if est > max {
            return Err(format!(
                "this capture would store about {est} values, over the limit of {max} (LB_CAPTURE_MAX_VALUES); \
                 ask for fewer layers or taps, or thin the positions"
            ));
        }
        Ok(est)
    }

    /// `check`, then arm, for the request about to run.
    pub fn arm_request(&self, spec: Spec, n_prompt: u32, max_new: u32) -> Result<(), String> {
        let est = self.check(&spec, n_prompt, max_new)?;
        let scrape = self.cfg.lock().unwrap().scrape_dir.clone();
        self.arm(spec, n_prompt, est, scrape.as_deref())
    }

    pub fn dir(&self) -> Option<PathBuf> {
        self.cfg.lock().unwrap().dir.clone()
    }

    pub fn set_dir(&self, dir: Option<PathBuf>) {
        self.cfg.lock().unwrap().dir = dir;
    }

    pub fn max_values(&self) -> u64 {
        self.cfg.lock().unwrap().max_values
    }

    pub fn set_max_values(&self, n: u64) {
        self.cfg.lock().unwrap().max_values = n;
    }

    /// True while a request has a capture armed. This is the only cost when captures are off.
    #[inline]
    pub fn on(&self) -> bool {
        self.armed.load(Ordering::Relaxed)
    }

    /// Arm a capture for the request about to run. `n_prompt` is the number of prompt tokens
    /// (positions below it are the prompt); `estimate` is `Spec::estimate` for this model and
    /// request; `scrape_dir` is where the routing scrape writes, which a capture must not share
    /// (the scrape puller moves every file out of that directory).
    pub fn arm(&self, spec: Spec, n_prompt: u32, estimate: u64, scrape_dir: Option<&Path>) -> Result<(), String> {
        spec.check()?;
        let cfg = self.cfg.lock().unwrap();
        let dir = cfg.dir.as_deref().ok_or("captures are off on this server: start it with LB_CAPTURE_DIR set")?;
        if let Some(s) = scrape_dir {
            let same = match (dir.canonicalize(), s.canonicalize()) {
                (Ok(a), Ok(b)) => a == b,
                _ => dir == s,
            };
            if same {
                return Err("LB_CAPTURE_DIR is the routing scrape directory; give captures their own".into());
            }
        }
        if estimate > cfg.max_values {
            return Err(format!(
                "this capture would store about {estimate} values, over the limit of {} (LB_CAPTURE_MAX_VALUES); \
                 ask for fewer layers or taps, or thin the positions",
                cfg.max_values
            ));
        }
        let mut run = self.run.lock().unwrap();
        if run.is_some() {
            return Err("a capture is already armed".into());
        }
        *run = Some(Run { spec, n_prompt, staged: Vec::new(), kept: BTreeMap::new(), derived: BTreeSet::new(), values: 0, fault: None });
        self.armed.store(true, Ordering::Relaxed);
        Ok(())
    }

    /// Drop an armed capture without writing anything.
    pub fn disarm(&self) {
        self.armed.store(false, Ordering::Relaxed);
        *self.run.lock().unwrap() = None;
    }

    /// Does the armed capture ask for this point? False when nothing is armed.
    pub fn want(&self, layer: u32, tap: Tap) -> bool {
        if !self.on() {
            return false;
        }
        match &*self.run.lock().unwrap() {
            Some(r) => r.spec.taps.contains(&tap) && (r.spec.layers.is_empty() || r.spec.layers.contains(&layer)),
            None => false,
        }
    }

    /// Does the armed capture ask for any tap of this layer?
    pub fn want_layer(&self, layer: u32) -> bool {
        if !self.on() {
            return false;
        }
        match &*self.run.lock().unwrap() {
            Some(r) => r.spec.layers.is_empty() || r.spec.layers.contains(&layer),
            None => false,
        }
    }

    /// Hand in `rows.len() / dim` consecutive token rows starting at position `pos0`.
    pub fn put(&self, layer: u32, tap: Tap, pos0: u32, dim: usize, rows: &[f32]) {
        self.stage(layer, tap, pos0, dim, Vals::F(rows.to_vec()));
    }

    /// Hand in the routing of one token: the selected experts and their weights.
    pub fn routes(&self, layer: u32, pos: u32, ids: &[u32], weights: &[f32]) {
        self.stage(layer, Tap::MoeTopk, pos, ids.len(), Vals::U(ids.to_vec()));
        self.stage(layer, Tap::MoeWeights, pos, weights.len(), Vals::F(weights.to_vec()));
    }

    fn stage(&self, layer: u32, tap: Tap, pos0: u32, dim: usize, vals: Vals) {
        if dim == 0 || !self.want(layer, tap) {
            return;
        }
        if let Some(r) = &mut *self.run.lock().unwrap() {
            if vals.len() % dim != 0 {
                r.fault.get_or_insert(format!("{}: {} values is not a whole number of rows of {dim}", tap.key(layer), vals.len()));
                return;
            }
            r.staged.push(Staged { layer, tap, pos0, dim, vals });
        }
    }

    /// Record that a tap's values were computed from other taps on the host (a device path that
    /// never holds the mixer or FFN output by itself derives it by subtraction).
    pub fn mark_derived(&self, tap: Tap) {
        if let Some(r) = &mut *self.run.lock().unwrap() {
            r.derived.insert(tap);
        }
    }

    /// The pass that staged rows is final: keep them.
    pub fn commit(&self) {
        let max = self.max_values();
        if let Some(r) = &mut *self.run.lock().unwrap() {
            r.commit(max);
        }
    }

    /// The pass that staged rows was abandoned (it will be run again): forget them.
    pub fn rollback(&self) {
        if let Some(r) = &mut *self.run.lock().unwrap() {
            r.staged.clear();
        }
    }

    /// End the armed capture and write its file. `prompt` and `generated` are the request's
    /// token ids. `Ok(None)` when nothing was armed. An armed capture that collected nothing is
    /// an error: it means the path that ran has no taps for what was asked.
    pub fn finish(&self, prompt: &[u32], generated: &[u32]) -> Result<Option<Written>, String> {
        let max = self.max_values();
        let run = self.run.lock().unwrap().take();
        self.armed.store(false, Ordering::Relaxed);
        let Some(mut r) = run else { return Ok(None) };
        r.commit(max);
        if let Some(f) = r.fault {
            return Err(f);
        }
        if r.kept.is_empty() {
            return Err("the capture collected no rows: the path that ran has no taps for the layers and taps asked for".into());
        }
        let (dir, model_id, arch) = {
            let c = self.cfg.lock().unwrap();
            (c.dir.clone().ok_or("captures were switched off while this one ran")?, c.model_id.clone(), c.arch.clone())
        };
        let epoch = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs();
        let seq = self.seq.fetch_add(1, Ordering::Relaxed);
        let request_id = format!("cap-{epoch}-{seq}");
        let (tensors, meta) = r.tensors(prompt, generated, &model_id, &arch, &request_id);
        std::fs::create_dir_all(&dir).map_err(|e| format!("creating {}: {e}", dir.display()))?;
        let path = dir.join(format!("{request_id}.safetensors"));
        let bytes = st::write(&path, &tensors, &meta)?;
        Ok(Some(Written {
            path,
            n_tokens: prompt.len() + generated.len(),
            tensors: tensors.iter().map(|t| (t.name.clone(), t.shape.clone())).collect(),
            bytes,
        }))
    }
}

impl Run {
    fn commit(&mut self, max_values: u64) {
        let (scope, n_prompt) = (self.spec.scope, self.n_prompt);
        let start = if scope == Scope::Generated { n_prompt } else { 0 };
        for s in std::mem::take(&mut self.staged) {
            let n = s.vals.len() / s.dim;
            let k = self.kept.entry((s.tap, s.layer)).or_default();
            if k.dim == 0 {
                k.dim = s.dim;
            } else if k.dim != s.dim {
                self.fault.get_or_insert(format!("{}: rows of {} and of {} values", s.tap.key(s.layer), k.dim, s.dim));
                continue;
            }
            for i in 0..n {
                let pos = s.pos0 + i as u32;
                let in_scope = match scope {
                    Scope::Prompt => pos < n_prompt,
                    Scope::Generated => pos >= n_prompt,
                    Scope::All => true,
                };
                if !in_scope {
                    continue;
                }
                match self.spec.positions {
                    Positions::Mean => {
                        // A position handed in twice (a pass run again) counts once.
                        if !k.seen.insert(pos) {
                            continue;
                        }
                        if k.sum.is_empty() {
                            k.sum = vec![0.0; s.dim];
                            self.values += s.dim as u64;
                        }
                        if let Vals::F(v) = &s.vals {
                            for (a, b) in k.sum.iter_mut().zip(&v[i * s.dim..(i + 1) * s.dim]) {
                                *a += *b as f64;
                            }
                        }
                    }
                    Positions::All | Positions::Every(_) | Positions::Last(_) => {
                        if let Positions::Every(step) = self.spec.positions {
                            if (pos - start) % step != 0 {
                                continue;
                            }
                        }
                        if k.rows.insert(pos, s.vals.row(i, s.dim)).is_none() {
                            self.values += s.dim as u64;
                        }
                        if let Positions::Last(keep) = self.spec.positions {
                            while k.rows.len() > keep as usize {
                                k.rows.pop_first();
                                self.values -= s.dim as u64;
                            }
                        }
                    }
                }
            }
        }
        if self.values > max_values {
            self.fault.get_or_insert(format!(
                "the capture grew past the limit of {max_values} values (LB_CAPTURE_MAX_VALUES); nothing was written"
            ));
            self.kept.clear();
            self.values = 0;
        }
    }

    fn tensors(&self, prompt: &[u32], generated: &[u32], model_id: &str, arch: &str, request_id: &str) -> (Vec<Tensor>, Vec<(String, String)>) {
        let mean = self.spec.positions == Positions::Mean;
        let mut out = vec![Tensor::u32("token_ids", vec![prompt.len() + generated.len()], prompt.iter().chain(generated).copied().collect())];
        let mut rows_meta = serde_json::Map::new();
        // One shared `positions` tensor when every tap kept the same positions (the usual case).
        let pos_of = |k: &Kept| -> Vec<u32> { if mean { k.seen.iter().copied().collect() } else { k.rows.keys().copied().collect() } };
        let first = self.kept.values().next().map(pos_of).unwrap_or_default();
        let shared = self.kept.values().all(|k| pos_of(k) == first);
        if shared {
            out.push(Tensor::u32("positions", vec![first.len()], first));
        }
        for ((tap, layer), k) in &self.kept {
            let name = tap.key(*layer);
            let positions = pos_of(k);
            rows_meta.insert(name.clone(), serde_json::json!(positions.len()));
            if !shared {
                out.push(Tensor::u32(format!("positions/{name}"), vec![positions.len()], positions.clone()));
            }
            if mean {
                let n = k.seen.len().max(1) as f64;
                out.push(Tensor::f32(name, vec![1, k.dim], k.sum.iter().map(|s| (s / n) as f32).collect()));
                continue;
            }
            let p = k.rows.len();
            let is_u = matches!(k.rows.values().next(), Some(Vals::U(_)));
            if is_u {
                let mut d = Vec::with_capacity(p * k.dim);
                for v in k.rows.values() {
                    if let Vals::U(v) = v {
                        d.extend_from_slice(v);
                    }
                }
                out.push(Tensor::u32(name, vec![p, k.dim], d));
            } else {
                let mut d = Vec::with_capacity(p * k.dim);
                for v in k.rows.values() {
                    if let Vals::F(v) = v {
                        d.extend_from_slice(v);
                    }
                }
                out.push(Tensor::f32(name, vec![p, k.dim], d));
            }
        }
        let meta = vec![
            ("schema".to_string(), "lb-capture/1".to_string()),
            ("model_id".to_string(), model_id.to_string()),
            ("arch".to_string(), arch.to_string()),
            ("request_id".to_string(), request_id.to_string()),
            ("n_prompt".to_string(), self.n_prompt.to_string()),
            ("n_tokens".to_string(), (prompt.len() + generated.len()).to_string()),
            ("positions".to_string(), js(&self.spec.positions)),
            ("scope".to_string(), js(&self.spec.scope)),
            ("rows".to_string(), serde_json::Value::Object(rows_meta).to_string()),
            ("derived".to_string(), self.derived.iter().map(|t| t.name()).collect::<Vec<_>>().join(",")),
            ("tag".to_string(), self.spec.tag.clone().unwrap_or_default()),
            ("engine".to_string(), format!("lemonade-burn {}", env!("CARGO_PKG_VERSION"))),
        ];
        (out, meta)
    }
}

/// JSON text of the small enums that go into the metadata.
fn js<T: Serialize>(v: &T) -> String {
    serde_json::to_string(v).unwrap_or_default()
}

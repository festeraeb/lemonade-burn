//! `/v1/tunables`: every knob the engine reads, with its current value, and a way to change
//! the live ones without a restart.
//!
//! An agent tuning the engine reads `GET /v1/tunables` (one entry per knob: `name`, `value`,
//! `type`, `range` or `choices`, `scope` = `live` or `restart`, `source` = the flag or
//! environment variable that sets it at start, `description`) and posts `{"name": value, ...}`
//! to `POST /v1/tunables`. A post is all-or-nothing: every key is checked first, and one
//! unknown key, one restart-only knob or one value out of range refuses the whole post with
//! the reason, so a half-applied change can never be mistaken for a measurement.
//!
//! Live knobs take effect at the next forward pass (the model reads them at the top of every
//! pass, see `lb_lfm2::knobs`), so a change posted during a request applies from the next
//! token on; between requests it applies to the whole next request.

use lb_lfm2::knobs::Knobs;
use lb_lfm2::moe::{MissPolicy, Scraper};
use serde_json::{json, Map, Value};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

/// Where the live knobs are read from and written to.
#[derive(Default)]
pub struct LiveTargets {
    /// LFM2 only: the model's live settings.
    pub knobs: Option<Arc<Knobs>>,
    /// LFM2 only: the routing scraper.
    pub scraper: Option<Arc<Scraper>>,
    /// Value captures (`lb_capture`), when the server has a hub.
    pub capture: Option<Arc<lb_capture::Hub>>,
    /// Server: `max_tokens` when a request gives none.
    pub default_max_tokens: Arc<AtomicUsize>,
    /// Server: the context the model was loaded with (the ceiling for `default_max_tokens`).
    pub ctx: usize,
}

/// A knob that is set once at start: listed so an agent sees the whole picture, refused on a
/// post with the exact flag or variable to use instead.
#[derive(Clone, Debug)]
pub struct Fixed {
    pub name: &'static str,
    pub value: Value,
    pub ty: &'static str,
    pub source: &'static str,
    pub description: &'static str,
}

/// Why a post was refused: the whole post is dropped, this names the first offending key.
#[derive(Debug, PartialEq, Eq)]
pub enum Refusal {
    /// Not a knob at all.
    Unknown(String),
    /// A knob, but restart-only: the message says how to set it.
    RestartOnly { name: String, how: String },
    /// A live knob given a value it cannot take.
    Invalid { name: String, why: String },
}

impl Refusal {
    pub fn message(&self) -> String {
        match self {
            Self::Unknown(n) => format!("{n:?} is not a tunable (GET /v1/tunables lists them)"),
            Self::RestartOnly { name, how } => format!("{name} is restart-only: {how}; nothing was changed"),
            Self::Invalid { name, why } => format!("{name}: {why}; nothing was changed"),
        }
    }

    /// 400 for a bad request, 409 for a knob that exists but cannot move live.
    pub fn status(&self) -> u16 {
        match self {
            Self::RestartOnly { .. } => 409,
            _ => 400,
        }
    }
}

pub struct Tunables {
    live: LiveTargets,
    fixed: Vec<Fixed>,
}

/// One validated, not yet applied change.
enum Change {
    MissPolicy(MissPolicy),
    HostRepack(bool),
    BatchMiss(bool),
    DeviceDecode(bool),
    DdHostMoe(bool),
    DdRouterSeq(bool),
    DdFast(bool),
    DdGraph(bool),
    CpuMiss(bool),
    CpuI8(bool),
    E2Spec(bool),
    E2Fuse(bool),
    E2Flush(u32),
    PredTheta(u32),
    PredMinMiss(u32),
    ScrapeDir(Option<PathBuf>),
    ScrapeModelId(String),
    ScrapeClassId(String),
    CaptureMaxValues(u64),
    DefaultMaxTokens(usize),
}

impl Tunables {
    pub fn new(live: LiveTargets, fixed: Vec<Fixed>) -> Self {
        Self { live, fixed }
    }

    /// The restart-only knobs as the server started: CLI flags and the environment variables
    /// the kernels read. `env` is read here so the listing shows what the process actually saw.
    #[allow(clippy::too_many_arguments)]
    pub fn fixed_from_start(
        model: &str,
        gpu: bool,
        gpu_budget_mb: usize,
        gpu_dense_mb: usize,
        placement_from_scrapes: Option<&str>,
        ctx: usize,
        threads: usize,
        model_id: &str,
    ) -> Vec<Fixed> {
        let env = |k: &str| std::env::var(k).ok().map(Value::from).unwrap_or(Value::Null);
        let env_flag = |k: &str| Value::from(std::env::var_os(k).is_some());
        vec![
            Fixed { name: "model", value: json!(model), ty: "path", source: "--model", description: "the GGUF (LFM2) or converted BitNet directory being served" },
            Fixed { name: "model_id", value: json!(model_id), ty: "string", source: "--model-id", description: "the id /v1/models reports" },
            Fixed { name: "gpu", value: json!(gpu), ty: "bool", source: "--gpu", description: "resident experts and dense weights on the device (needs the gpu/cuda feature)" },
            Fixed { name: "gpu_budget_mb", value: json!(gpu_budget_mb), ty: "int", source: "--gpu-budget-mb", description: "device bytes for resident experts (MB); the placement is planned and uploaded at load" },
            Fixed { name: "gpu_dense_mb", value: json!(gpu_dense_mb), ty: "int", source: "--gpu-dense-mb", description: "device bytes for the dense weights (MB): conv/attention projections, leading dense FFNs, the tied head" },
            Fixed { name: "placement_from_scrapes", value: placement_from_scrapes.map(Value::from).unwrap_or(Value::Null), ty: "path", source: "--placement-from-scrapes", description: "directory of NautiBurn scrape files the residency plan is built from" },
            Fixed { name: "ctx", value: json!(ctx), ty: "int", source: "--ctx", description: "max prompt + generated tokens" },
            Fixed { name: "threads", value: json!(threads), ty: "int", source: "--threads / LB_THREADS / RAYON_NUM_THREADS", description: "rayon compute threads (the global pool is built once)" },
            Fixed { name: "cuda_device", value: env("LB_CUDA_DEVICE"), ty: "int", source: "LB_CUDA_DEVICE", description: "CUDA device index (driver order) for the cubecl-cuda runtime; unset = wgpu" },
            Fixed { name: "wgpu_device", value: env("LB_WGPU_DEVICE"), ty: "string", source: "LB_WGPU_DEVICE", description: "wgpu adapter, e.g. discrete:0 (its order is not nvidia-smi's)" },
            Fixed { name: "no_register", value: env_flag("LB_NO_REGISTER"), ty: "bool", source: "LB_NO_REGISTER", description: "skip page-locking the GGUF mapping (misses then repack on the host from the pinned pool)" },
            Fixed { name: "pinned_pool_mb", value: env("LB_PINNED_POOL_MB"), ty: "int", source: "LB_PINNED_POOL_MB", description: "page-locked staging pool cap for host repacks (default 256)" },
            Fixed { name: "no_pinned", value: env_flag("LB_NO_PINNED"), ty: "bool", source: "LB_NO_PINNED", description: "no pinned staging pool: host repacks upload from pageable memory" },
            Fixed { name: "q4_cube", value: env("LB_Q4_CUBE"), ty: "int", source: "LB_Q4_CUBE", description: "units per cube for the Q4_0 matvec kernels (default: two planes)" },
            Fixed { name: "q4_rows", value: env("LB_Q4_ROWS"), ty: "int", source: "LB_Q4_ROWS", description: "output rows per plane in the Q4_0 kernels: 4 (unset), 8, or 1 for the one-row kernels; 4 and 8 need plane ops" },
            Fixed { name: "q4_xshared", value: env_flag("LB_Q4_XSHARED"), ty: "bool", source: "LB_Q4_XSHARED", description: "rows kernels stage the activation row in shared memory (one input row, up to q4_xshared_max_cols)" },
            Fixed { name: "q4_xshared_max_cols", value: env("LB_Q4_XSHARED_MAX_COLS"), ty: "int", source: "LB_Q4_XSHARED_MAX_COLS", description: "widest matrix whose activation row goes to shared memory (default 4096 columns = 16 KB)" },
            Fixed { name: "no_plane", value: env_flag("LB_NO_PLANE"), ty: "bool", source: "LB_NO_PLANE", description: "reduce with a shared-memory tree instead of plane_sum" },
            Fixed { name: "expert_layers", value: env("LB_EXPERT_LAYERS"), ty: "bool", source: "LB_EXPERT_LAYERS (unset: follows LB_DEVICE_DECODE, which is on unless 0)", description: "upload a MoE layer whose experts are all planned resident as one stacked buffer per projection (per-expert views into it); the device-resident decode needs it" },
            Fixed { name: "conv_block", value: env_flag("LB_CONV_BLOCK"), ty: "bool", source: "LB_CONV_BLOCK", description: "whole short-conv blocks resident on the device (off by default; measured slower)" },
            Fixed { name: "repack_scalar", value: env_flag("LB_REPACK_SCALAR"), ty: "bool", source: "LB_REPACK_SCALAR", description: "host repack with the scalar loop instead of SSSE3" },
            Fixed { name: "no_batch_miss_at_start", value: env_flag("LB_NO_BATCH_MISS"), ty: "bool", source: "LB_NO_BATCH_MISS", description: "the start value of the live knob batch_miss" },
            Fixed { name: "host_repack_at_start", value: env_flag("LB_HOST_REPACK"), ty: "bool", source: "LB_HOST_REPACK", description: "the start value of the live knob host_repack" },
            Fixed { name: "kernel", value: env("LB_KERNEL"), ty: "string", source: "LB_KERNEL", description: "BitNet only: ternary kernel (avx2, avx512, ...)" },
            Fixed { name: "tasks_per_thread", value: env("LB_TASKS_PER_THREAD"), ty: "int", source: "LB_TASKS_PER_THREAD", description: "BitNet only: row-chunk tasks per thread (default 8)" },
            Fixed { name: "numa", value: env("LB_NUMA"), ty: "string", source: "LB_NUMA / LB_NUMA_SHARE", description: "BitNet only: two-socket split, e.g. 0-19;20-39" },
        ]
    }

    fn live_entries(&self) -> Vec<Value> {
        let mut v = Vec::new();
        if let Some(k) = &self.live.knobs {
            v.push(json!({"name": "miss_policy", "value": k.miss_policy().name(), "type": "enum", "choices": ["cpu", "on-demand"], "scope": "live", "source": "--miss-policy",
                "description": "an expert the router asked for that is not resident: run it on the CPU, or copy it to the device for this call"}));
            v.push(json!({"name": "host_repack", "value": k.host_repack(), "type": "bool", "scope": "live", "source": "LB_HOST_REPACK",
                "description": "repack a miss's Q4_0 blocks on the host (pinned pool) instead of on the device from the page-locked mapping; no effect without the cuda runtime and a registered mapping"}));
            v.push(json!({"name": "batch_miss", "value": k.batch_miss(), "type": "bool", "scope": "live", "source": "LB_NO_BATCH_MISS (inverted)",
                "description": "upload a miss's three matrices in three device calls (one create, one allocation, one repack) instead of twelve; cuda + registered mapping only"}));
            v.push(json!({"name": "device_decode", "value": k.device_decode(), "type": "bool", "scope": "live", "source": "LB_DEVICE_DECODE",
                "description": "run a decode token device-resident (one upload, one read-back) when every dense matrix, the head and every MoE layer (as a stacked layer) is resident; otherwise the token takes the old path"}));
            v.push(json!({"name": "dd_host_moe", "value": k.dd_host_moe(), "type": "bool", "scope": "live", "source": "LB_DD_HOST_MOE",
                "description": "inside a device-resident token, run a MoE layer that is not resident on the host path (one sync for that layer) instead of giving the whole token to the old path"}));
            v.push(json!({"name": "dd_router_seq", "value": k.dd_router_seq(), "type": "bool", "scope": "live", "source": "LB_DD_ROUTER_SEQ",
                "description": "device router logits as one sequential dot per expert (the host's summation order) instead of a plane reduce; slower, for parity checks"}));
            v.push(json!({"name": "dd_fast", "value": k.dd_fast(), "type": "bool", "scope": "live", "source": "LB_DD_FAST",
                "description": "device decode: the router spread over one cube per expert and the expert-sum order worked out once per cube; bit-identical logits, fewer device microseconds a token"}));
            v.push(json!({"name": "cpu_miss", "value": k.cpu_miss(), "type": "bool", "scope": "live", "source": "LB_CPU_MISS",
                "description": "E2 expert cache: compute a cache miss on the CPU from the host GGUF bytes instead of copying the expert to the card (a miss is copied in on its LB_CPU_MISS_ADMIT-th miss, 2 by default); exact f32 SIMD kernel unless cpu_i8"}));
            v.push(json!({"name": "e2_spec", "value": k.e2_spec(), "type": "bool", "scope": "live", "source": "LB_E2_SPEC",
                "description": "E2 expert cache: launch a MoE layer's experts from a device-side slot table right after the router so the card runs the hits while the host reads the routes; bit-identical logits; ignored with the look-ahead on"}));
            v.push(json!({"name": "e2_fuse", "value": k.e2_fuse(), "type": "bool", "scope": "live", "source": "LB_E2_FUSE", "default": true,
                "description": "E2 expert cache: fold a MoE layer's expert sum into the next pre-norm's launch (one launch fewer a layer); bit-identical logits"}));
            v.push(json!({"name": "e2_flush", "value": k.e2_flush(), "type": "int", "range": [0, 64], "scope": "live", "source": "LB_E2_FLUSH", "default": 1,
                "description": "E2 expert cache: hand queued launches to the device thread after every Nth launch group (0 = only at the routes read, 1 = after every group); bit-identical logits; the per-sync cost falls from ~0.21 to ~0.1 ms a layer"}));
            v.push(json!({"name": "pred_theta", "value": (k.pred_theta() * 1000.0).round() as u32, "type": "int", "range": [0, 1000], "scope": "live", "source": "LB_PRED_THETA", "default": 400,
                "description": "next-expert predictor (LB_PRED=1): prefetch a guessed expert when its modelled probability of being routed is at least this many thousandths; higher = fewer, surer copies"}));
            v.push(json!({"name": "pred_min_miss", "value": k.pred_min_miss(), "type": "int", "range": [0, 1000], "scope": "live", "source": "LB_PRED_MIN_MISS", "default": 6,
                "description": "next-expert predictor (LB_PRED=1): guess and prefetch only while the moving average of demand misses a token is at least this many (0 = always); keeps a cache that holds nearly every expert from paying for the residual read"}));
            v.push(json!({"name": "cpu_i8", "value": k.cpu_i8(), "type": "bool", "scope": "live", "source": "LB_CPU_I8",
                "description": "CPU experts use the int8-activation kernel (faster on some CPUs, rounds activations to 8 bits: 98.0 % top-1 against all-resident on LFM2.5, so off by default)"}));
            v.push(json!({"name": "dd_graph", "value": k.dd_graph(), "type": "bool", "scope": "live", "source": "LB_DD_GRAPH",
                "description": "device decode: replay a token as one captured CUDA graph (cuda runtime, all layers resident); bit-identical logits; measured no faster on a P100 (the token is device bound)"}));
        }
        if let Some(s) = &self.live.scraper {
            v.push(json!({"name": "scrape_dir", "value": s.dir().map(|p| p.to_string_lossy().into_owned()), "type": "path|null", "scope": "live", "source": "NAUTIBURN_SCRAPE_DIR",
                "description": "where NautiBurn routing scrape files go, one per request; null switches recording off"}));
            v.push(json!({"name": "scrape_model_id", "value": s.model_id(), "type": "string", "scope": "live", "source": "NAUTIBURN_MODEL_ID", "description": "model_id written into scrape files"}));
            v.push(json!({"name": "scrape_class_id", "value": s.class_id(), "type": "string", "scope": "live", "source": "NAUTIBURN_CLASS_ID", "description": "class_id written into scrape files"}));
        }
        if let Some(h) = &self.live.capture {
            v.push(json!({"name": "capture_max_values", "value": h.max_values(), "type": "int", "range": [1, u32::MAX], "scope": "live", "source": "LB_CAPTURE_MAX_VALUES",
                "default": lb_capture::hub::DEFAULT_MAX_VALUES,
                "description": "largest value capture one request may ask for, in stored values (4 bytes each); a bigger request is refused before it runs"}));
        }
        v.push(json!({"name": "default_max_tokens", "value": self.live.default_max_tokens.load(Ordering::Relaxed), "type": "int", "range": [1, self.live.ctx], "scope": "live", "source": "--default-max-tokens",
            "description": "max_tokens for a request that gives none"}));
        v
    }

    /// Every knob, live ones first.
    pub fn describe(&self) -> Value {
        let mut all = self.live_entries();
        for f in &self.fixed {
            all.push(json!({"name": f.name, "value": f.value, "type": f.ty, "scope": "restart", "source": f.source, "description": f.description}));
        }
        json!({"schema": "lemonade-burn.tunables.v1", "tunables": all})
    }

    fn validate(&self, name: &str, value: &Value) -> Result<Change, Refusal> {
        let invalid = |why: String| Refusal::Invalid { name: name.to_string(), why };
        let as_bool = |v: &Value| v.as_bool().ok_or_else(|| invalid(format!("expected true or false, got {v}")));
        let as_str = |v: &Value| v.as_str().map(str::to_string).ok_or_else(|| invalid(format!("expected a string, got {v}")));
        let knobs = self.live.knobs.as_ref();
        let scraper = self.live.scraper.as_ref();
        let not_lfm2 = || Refusal::RestartOnly { name: name.to_string(), how: "only an LFM2 (GGUF) model has this knob".to_string() };
        match name {
            "miss_policy" => {
                knobs.ok_or_else(not_lfm2)?;
                let s = as_str(value)?;
                MissPolicy::parse(&s).map(Change::MissPolicy).map_err(invalid)
            }
            "host_repack" => {
                knobs.ok_or_else(not_lfm2)?;
                as_bool(value).map(Change::HostRepack)
            }
            "batch_miss" => {
                knobs.ok_or_else(not_lfm2)?;
                as_bool(value).map(Change::BatchMiss)
            }
            "device_decode" => {
                knobs.ok_or_else(not_lfm2)?;
                as_bool(value).map(Change::DeviceDecode)
            }
            "dd_host_moe" => {
                knobs.ok_or_else(not_lfm2)?;
                as_bool(value).map(Change::DdHostMoe)
            }
            "dd_router_seq" => {
                knobs.ok_or_else(not_lfm2)?;
                as_bool(value).map(Change::DdRouterSeq)
            }
            "dd_fast" => {
                knobs.ok_or_else(not_lfm2)?;
                as_bool(value).map(Change::DdFast)
            }
            "dd_graph" => {
                knobs.ok_or_else(not_lfm2)?;
                as_bool(value).map(Change::DdGraph)
            }
            "cpu_miss" => {
                knobs.ok_or_else(not_lfm2)?;
                as_bool(value).map(Change::CpuMiss)
            }
            "e2_spec" => {
                knobs.ok_or_else(not_lfm2)?;
                as_bool(value).map(Change::E2Spec)
            }
            "e2_fuse" => {
                knobs.ok_or_else(not_lfm2)?;
                as_bool(value).map(Change::E2Fuse)
            }
            "e2_flush" => {
                knobs.ok_or_else(not_lfm2)?;
                let n = value.as_u64().filter(|n| *n <= 64).ok_or_else(|| invalid(format!("expected an integer 0..=64, got {value}")))?;
                Ok(Change::E2Flush(n as u32))
            }
            "pred_theta" => {
                knobs.ok_or_else(not_lfm2)?;
                let n = value.as_u64().filter(|n| *n <= 1000).ok_or_else(|| invalid(format!("expected an integer 0..=1000, got {value}")))?;
                Ok(Change::PredTheta(n as u32))
            }
            "pred_min_miss" => {
                knobs.ok_or_else(not_lfm2)?;
                let n = value.as_u64().filter(|n| *n <= 1000).ok_or_else(|| invalid(format!("expected an integer 0..=1000, got {value}")))?;
                Ok(Change::PredMinMiss(n as u32))
            }
            "cpu_i8" => {
                knobs.ok_or_else(not_lfm2)?;
                as_bool(value).map(Change::CpuI8)
            }
            "scrape_dir" => {
                scraper.ok_or_else(not_lfm2)?;
                match value {
                    Value::Null => Ok(Change::ScrapeDir(None)),
                    Value::String(s) if !s.is_empty() => Ok(Change::ScrapeDir(Some(PathBuf::from(s)))),
                    v => Err(invalid(format!("expected a directory path or null, got {v}"))),
                }
            }
            "scrape_model_id" => {
                scraper.ok_or_else(not_lfm2)?;
                as_str(value).map(Change::ScrapeModelId)
            }
            "scrape_class_id" => {
                scraper.ok_or_else(not_lfm2)?;
                as_str(value).map(Change::ScrapeClassId)
            }
            "capture_max_values" => {
                if self.live.capture.is_none() {
                    return Err(invalid("this server has no capture hub".to_string()));
                }
                let n = value.as_u64().filter(|n| *n >= 1 && *n <= u32::MAX as u64).ok_or_else(|| invalid(format!("expected an integer 1..={}, got {value}", u32::MAX)))?;
                Ok(Change::CaptureMaxValues(n))
            }
            "default_max_tokens" => {
                let n = value.as_u64().ok_or_else(|| invalid(format!("expected a positive integer, got {value}")))? as usize;
                if n == 0 || n > self.live.ctx {
                    return Err(invalid(format!("must be in 1..={} (the context), got {n}", self.live.ctx)));
                }
                Ok(Change::DefaultMaxTokens(n))
            }
            other => match self.fixed.iter().find(|f| f.name == other) {
                Some(f) => Err(Refusal::RestartOnly { name: other.to_string(), how: format!("restart the server with {}", f.source) }),
                None => Err(Refusal::Unknown(other.to_string())),
            },
        }
    }

    /// Apply `req` (`{"name": value, ...}`) all at once. On `Err` nothing was changed. On
    /// `Ok` the returned object holds the names that changed with their new values.
    pub fn apply(&self, req: &Map<String, Value>) -> Result<Value, Refusal> {
        let mut changes = Vec::with_capacity(req.len());
        for (name, value) in req {
            changes.push((name.clone(), self.validate(name, value)?));
        }
        let mut applied = Map::new();
        for (name, c) in changes {
            let now = match c {
                Change::MissPolicy(p) => {
                    self.live.knobs.as_ref().expect("validated").set_miss_policy(p);
                    json!(p.name())
                }
                Change::HostRepack(b) => {
                    self.live.knobs.as_ref().expect("validated").set_host_repack(b);
                    json!(b)
                }
                Change::BatchMiss(b) => {
                    self.live.knobs.as_ref().expect("validated").set_batch_miss(b);
                    json!(b)
                }
                Change::DeviceDecode(b) => {
                    self.live.knobs.as_ref().expect("validated").set_device_decode(b);
                    json!(b)
                }
                Change::DdHostMoe(b) => {
                    self.live.knobs.as_ref().expect("validated").set_dd_host_moe(b);
                    json!(b)
                }
                Change::DdRouterSeq(b) => {
                    self.live.knobs.as_ref().expect("validated").set_dd_router_seq(b);
                    json!(b)
                }
                Change::DdFast(b) => {
                    self.live.knobs.as_ref().expect("validated").set_dd_fast(b);
                    json!(b)
                }
                Change::DdGraph(b) => {
                    self.live.knobs.as_ref().expect("validated").set_dd_graph(b);
                    json!(b)
                }
                Change::CpuMiss(b) => {
                    self.live.knobs.as_ref().expect("validated").set_cpu_miss(b);
                    json!(b)
                }
                Change::E2Spec(b) => {
                    self.live.knobs.as_ref().expect("validated").set_e2_spec(b);
                    json!(b)
                }
                Change::E2Fuse(b) => {
                    self.live.knobs.as_ref().expect("validated").set_e2_fuse(b);
                    json!(b)
                }
                Change::E2Flush(n) => {
                    self.live.knobs.as_ref().expect("validated").set_e2_flush(n);
                    json!(n)
                }
                Change::PredTheta(n) => {
                    self.live.knobs.as_ref().expect("validated").set_pred_theta_milli(n);
                    json!(n)
                }
                Change::PredMinMiss(n) => {
                    self.live.knobs.as_ref().expect("validated").set_pred_min_miss(n);
                    json!(n)
                }
                Change::CpuI8(b) => {
                    self.live.knobs.as_ref().expect("validated").set_cpu_i8(b);
                    json!(b)
                }
                Change::ScrapeDir(d) => {
                    let s = self.live.scraper.as_ref().expect("validated");
                    s.set_dir(d);
                    json!(s.dir().map(|p| p.to_string_lossy().into_owned()))
                }
                Change::ScrapeModelId(id) => {
                    self.live.scraper.as_ref().expect("validated").set_model_id(id.clone());
                    json!(id)
                }
                Change::ScrapeClassId(id) => {
                    self.live.scraper.as_ref().expect("validated").set_class_id(id.clone());
                    json!(id)
                }
                Change::CaptureMaxValues(n) => {
                    self.live.capture.as_ref().expect("validated").set_max_values(n);
                    json!(n)
                }
                Change::DefaultMaxTokens(n) => {
                    self.live.default_max_tokens.store(n, Ordering::Relaxed);
                    json!(n)
                }
            };
            applied.insert(name, now);
        }
        Ok(json!({"applied": applied, "applies": "from the next forward pass"}))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lfm2_tunables() -> (Tunables, Arc<Knobs>, Arc<Scraper>) {
        let knobs = Arc::new(Knobs::default());
        let scraper = Arc::new(Scraper::new(None, "m".into(), "c".into()));
        let live = LiveTargets { knobs: Some(knobs.clone()), scraper: Some(scraper.clone()), capture: None, default_max_tokens: Arc::new(AtomicUsize::new(512)), ctx: 2048 };
        let fixed = Tunables::fixed_from_start("/m/x.gguf", true, 14500, 900, Some("/s"), 2048, 80, "x");
        (Tunables::new(live, fixed), knobs, scraper)
    }

    fn entry<'a>(d: &'a Value, name: &str) -> &'a Value {
        d["tunables"].as_array().unwrap().iter().find(|e| e["name"] == name).unwrap_or_else(|| panic!("{name} missing"))
    }

    #[test]
    fn describe_lists_every_knob_with_its_scope_and_source() {
        let (t, _, _) = lfm2_tunables();
        let d = t.describe();
        assert_eq!(d["schema"], "lemonade-burn.tunables.v1");
        for e in d["tunables"].as_array().unwrap() {
            for k in ["name", "value", "type", "scope", "source", "description"] {
                assert!(e.get(k).is_some(), "{} lacks {k}", e["name"]);
            }
            assert!(e["scope"] == "live" || e["scope"] == "restart", "{}", e["name"]);
        }
        // defaults, untouched: the engine behaves as before anything is posted
        assert_eq!(entry(&d, "miss_policy")["value"], "cpu");
        assert_eq!(entry(&d, "batch_miss")["value"], true);
        assert_eq!(entry(&d, "scrape_dir")["value"], Value::Null);
        assert_eq!(entry(&d, "default_max_tokens")["value"], 512);
        assert_eq!(entry(&d, "gpu_budget_mb")["value"], 14500);
        assert_eq!(entry(&d, "gpu_budget_mb")["scope"], "restart");
        assert_eq!(entry(&d, "threads")["value"], 80);
        if std::env::var_os("LB_DEVICE_DECODE").is_none() {
            assert_eq!(entry(&d, "device_decode")["value"], true, "on unless LB_DEVICE_DECODE=0");
        }
        for live in ["miss_policy", "host_repack", "batch_miss", "device_decode", "dd_host_moe", "dd_router_seq", "dd_fast", "dd_graph", "cpu_miss", "cpu_i8", "e2_spec", "e2_fuse", "e2_flush", "scrape_dir", "scrape_model_id", "scrape_class_id", "default_max_tokens"] {
            assert_eq!(entry(&d, live)["scope"], "live", "{live}");
        }
        for fixed in ["model", "gpu", "gpu_dense_mb", "placement_from_scrapes", "ctx", "cuda_device", "wgpu_device", "no_register", "pinned_pool_mb", "q4_cube", "q4_rows", "q4_xshared", "q4_xshared_max_cols", "expert_layers", "conv_block"] {
            assert_eq!(entry(&d, fixed)["scope"], "restart", "{fixed}");
        }
    }

    #[test]
    fn live_knobs_change_and_show_the_new_value() {
        let (t, knobs, scraper) = lfm2_tunables();
        let req: Map<String, Value> = serde_json::from_value(json!({
            "miss_policy": "on-demand", "host_repack": true, "batch_miss": false, "device_decode": true, "dd_host_moe": true,
            "scrape_dir": "/tmp/scr", "scrape_class_id": "live-test", "default_max_tokens": 64
        }))
        .unwrap();
        let r = t.apply(&req).expect("all live");
        assert_eq!(r["applied"]["miss_policy"], "on-demand");
        assert_eq!(r["applied"]["batch_miss"], false);
        assert_eq!(knobs.miss_policy(), MissPolicy::OnDemand);
        assert!(knobs.host_repack());
        assert!(!knobs.batch_miss());
        assert!(knobs.device_decode() && knobs.dd_host_moe());
        assert_eq!(scraper.dir(), Some(PathBuf::from("/tmp/scr")));
        assert_eq!(scraper.class_id(), "live-test");
        let d = t.describe();
        assert_eq!(entry(&d, "miss_policy")["value"], "on-demand");
        assert_eq!(entry(&d, "scrape_dir")["value"], "/tmp/scr");
        assert_eq!(entry(&d, "default_max_tokens")["value"], 64);
        // and back off
        let req: Map<String, Value> = serde_json::from_value(json!({"scrape_dir": null, "miss_policy": "cpu"})).unwrap();
        t.apply(&req).unwrap();
        assert_eq!(scraper.dir(), None);
        assert_eq!(knobs.miss_policy(), MissPolicy::Cpu);
    }

    #[test]
    fn restart_only_is_refused_and_nothing_in_the_post_is_applied() {
        let (t, knobs, _) = lfm2_tunables();
        let req: Map<String, Value> = serde_json::from_value(json!({"miss_policy": "on-demand", "gpu_budget_mb": 3200})).unwrap();
        let e = t.apply(&req).unwrap_err();
        assert_eq!(e, Refusal::RestartOnly { name: "gpu_budget_mb".into(), how: "restart the server with --gpu-budget-mb".into() });
        assert_eq!(e.status(), 409);
        assert!(e.message().contains("--gpu-budget-mb"), "{}", e.message());
        // the live key in the same post did not move either
        assert_eq!(knobs.miss_policy(), MissPolicy::Cpu);
    }

    #[test]
    fn bad_values_and_unknown_keys_are_refused() {
        let (t, knobs, _) = lfm2_tunables();
        for (req, status) in [
            (json!({"miss_policy": "sometimes"}), 400),
            (json!({"host_repack": "yes"}), 400),
            (json!({"device_decode": 1}), 400),
            (json!({"default_max_tokens": 0}), 400),
            (json!({"default_max_tokens": 4096}), 400),
            (json!({"scrape_dir": 7}), 400),
            (json!({"nonsense": 1}), 400),
        ] {
            let req: Map<String, Value> = serde_json::from_value(req).unwrap();
            let e = t.apply(&req).unwrap_err();
            assert_eq!(e.status(), status, "{e:?}");
        }
        assert_eq!(knobs.miss_policy(), MissPolicy::Cpu);
        assert!(knobs.batch_miss());
    }

    #[test]
    fn a_model_without_experts_only_has_the_server_knobs() {
        let live = LiveTargets { knobs: None, scraper: None, capture: None, default_max_tokens: Arc::new(AtomicUsize::new(512)), ctx: 4096 };
        let t = Tunables::new(live, Tunables::fixed_from_start("/m/bitnet", false, 0, 0, None, 4096, 8, "bitnet"));
        let d = t.describe();
        let live: Vec<&str> = d["tunables"].as_array().unwrap().iter().filter(|e| e["scope"] == "live").map(|e| e["name"].as_str().unwrap()).collect();
        assert_eq!(live, vec!["default_max_tokens"]);
        let req: Map<String, Value> = serde_json::from_value(json!({"miss_policy": "cpu"})).unwrap();
        assert_eq!(t.apply(&req).unwrap_err().status(), 409);
        let req: Map<String, Value> = serde_json::from_value(json!({"default_max_tokens": 1000})).unwrap();
        t.apply(&req).unwrap();
        assert_eq!(t.live.default_max_tokens.load(Ordering::Relaxed), 1000);
    }

    #[test]
    fn capture_limit_is_a_live_knob_when_there_is_a_hub() {
        let hub = Arc::new(lb_capture::Hub::new(None, 100, "m", "a"));
        let live = LiveTargets { knobs: None, scraper: None, capture: Some(hub.clone()), default_max_tokens: Arc::new(AtomicUsize::new(512)), ctx: 4096 };
        let t = Tunables::new(live, vec![]);
        let d = t.describe();
        let e = d["tunables"].as_array().unwrap().iter().find(|e| e["name"] == "capture_max_values").expect("listed").clone();
        assert_eq!((e["value"].as_u64(), e["scope"].as_str()), (Some(100), Some("live")));
        let req: Map<String, Value> = serde_json::from_value(json!({"capture_max_values": 5000})).unwrap();
        t.apply(&req).unwrap();
        assert_eq!(hub.max_values(), 5000);
        let bad: Map<String, Value> = serde_json::from_value(json!({"capture_max_values": 0})).unwrap();
        assert!(t.apply(&bad).is_err());
        assert_eq!(hub.max_values(), 5000);
    }
}

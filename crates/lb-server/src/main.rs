//! lemonade-burn-server: OpenAI-compatible server for the Burn + ternary BitNet runtime.
//!
//! Endpoints: `GET /health`, `GET /v1/models`, `POST /v1/chat/completions` (blocking and
//! SSE; with OpenAI function tools for qwen4exp and nemochonk files, see `chat_template.rs` and
//! `tool_calls.rs`), `POST /v1/completions` (blocking and SSE), `GET /api/v1/topology` (single-node
//! description, so the lemonade bridge's topology proxy has something to return),
//! `GET /v1/placement` (where expert calls went), `GET`/`POST /v1/tunables` (every knob the
//! engine reads; the live ones change without a restart, see `tunables.rs`).
//!
//! The model runs on one dedicated worker thread (it uses the rayon pool internally);
//! requests are served in arrival order. A client disconnect stops its generation.
//!
//! Launch from the lemonade bridge with a command template such as
//! `exec lemonade-burn-server --model {model} --port {port}`.

use anyhow::Result;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use burn::tensor::Device;
use clap::Parser;
use futures_util::stream::{self, Stream};
use lb_model::sample::{Sampler, SamplingParams};
use lb_model::text::{ChatMessage, ChatStyle, StreamDecoder, TextCodec};
use lb_model::BitNet;
use burn::tensor::Tensor;
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::convert::Infallible;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc as std_mpsc;
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc;

pub const RUNTIME_NAME: &str = "lemonade-burn";

mod learned;
#[cfg(feature = "qwen")]
mod qwen;
#[cfg(feature = "embed")]
mod embed;
#[cfg(feature = "inkling2")]
mod inkling2;
mod pictures;
#[cfg(feature = "qwen4")]
mod qwen4;
#[cfg(feature = "deepseek4")]
mod deepseek4;
#[cfg(feature = "glimmer-cuda")]
mod glimmer;
#[cfg(feature = "nanochonk")]
mod nanochonk;
pub mod chat_template;
pub mod glimmer_chat;
pub mod kept;
pub mod saved;
pub mod tool_calls;
pub mod tunables;
use chat_template::ChatTemplate;
use tool_calls::{tag_prefix_len, ToolCall, ToolSplit};
use tunables::{LiveTargets, Tunables};

#[derive(Parser, Debug, Clone)]
#[command(name = "lemonade-burn-server")]
struct Args {
    /// Model: a converted BitNet directory (lb-convert output) or an LFM2 / LFM2-MoE `.gguf`
    /// file (with `tokenizer.json` beside it).
    #[arg(long)]
    model: PathBuf,
    /// LFM2 only: directory of NautiBurn scrape files to plan the expert placement from.
    #[arg(long)]
    placement_from_scrapes: Option<PathBuf>,
    /// LFM2 only (qwen4exp: MB of experts on each card, never more than what is free; default: all that is free, or 9000 where the driver does not say): GPU byte budget for resident experts (MB); 0 = all experts on the CPU.
    #[arg(long, default_value_t = 0)]
    gpu_budget_mb: usize,
    /// LFM2 only (and qwen4exp: run the whole forward on the card, LB_WGPU_DEVICE / LB_CUDA_DEVICE): upload the planned residents to the GPU named by LB_WGPU_DEVICE and run
    /// them there (needs the `gpu` feature).
    #[arg(long, default_value_t = false)]
    gpu: bool,
    /// LFM2 only, with `--gpu-budget-mb`: plan the experts as whole MoE layers in layer order
    /// (`Placement::whole_layers`) instead of from scrapes: the residency a device-resident
    /// decode can use on a card too small for every expert.
    #[arg(long, default_value_t = false)]
    whole_layers: bool,
    /// LFM2 only: what to do with an expert the router asked for that is not resident.
    /// `cpu` runs it on the CPU reference path; `on-demand` copies it to the device and
    /// runs it there, which measured 45.2 ms against about 4 ms a call on the 24B.
    #[arg(long, default_value = "cpu")]
    miss_policy: String,
    /// LFM2 only, with `--gpu`: byte budget (MB) for resident *dense* weights — the
    /// short-conv projections, attention q/k/v/o and the leading dense FFNs. These run for
    /// every token, so there is nothing to plan: give it enough and all of them go over
    /// (424 MB on the 24B). 0 = leave the dense side on the CPU.
    #[arg(long, default_value_t = 0)]
    gpu_dense_mb: usize,
    /// LFM2 only, work-to-weights: a placement file (`lb_expert_host::placement`) naming the
    /// expert hosts and which `(layer, expert)` each holds. Experts placed on a host are computed
    /// there; the file is re-read when it changes; a host that is down or late falls back to this
    /// process's own expert paths. With `--gpu` every MoE layer then runs through the host side of
    /// the device decode (one read and one upload a layer).
    #[arg(long, env = "LB_W2W_PLACEMENT")]
    w2w_placement: Option<PathBuf>,
    /// qwen4exp and nemochonk: the picture part of the model (a GGUF `mmproj` file, qwen3vl_merger or pixtral). Chat requests may then carry PNG and JPEG pictures
    /// as `image_url` parts with a `data:` URL. It runs on the model's card (LB_VISION_CUDA_DEVICE=N another one, =cpu the processors; see
    /// docs/QWEN4-PICTURES.md for the memory it needs).
    #[arg(long, env = "LB_MMPROJ")]
    mmproj: Option<PathBuf>,
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    #[arg(long, default_value_t = 8000)]
    port: u16,
    /// Model id reported by /v1/models (default: model directory name).
    #[arg(long)]
    model_id: Option<String>,
    /// Max context (prompt + generated) tokens.
    #[arg(long, default_value_t = 4096)]
    ctx: usize,
    /// Compute threads (default: rayon default = logical CPUs, or RAYON_NUM_THREADS).
    #[arg(long, env = "LB_THREADS")]
    threads: Option<usize>,
    /// Default max_tokens when a request gives none.
    #[arg(long, default_value_t = 512)]
    default_max_tokens: usize,
}

struct Job {
    prompt: Vec<u32>,
    /// The pictures of the prompt; their cells in `prompt` have ids no tokenizer knows.
    looks: Vec<pictures::Placed>,
    max_tokens: usize,
    params: SamplingParams,
    stop: Vec<String>,
    /// A value capture to arm for this request (`lb_capture`).
    capture: Option<lb_capture::Spec>,
    /// Which tokens may come next, where the chat format leaves only some (Muse Glimmer).
    guide: Option<glimmer_chat::Guide>,
    /// How long the reply may think.
    thought: Option<ThoughtCap>,
    tx: mpsc::UnboundedSender<Gen>,
    /// The request as it was received, for its request record (`None`: not an HTTP chat or completion request).
    asked: Option<Arc<Received>>,
    /// How the request went so far; the model thread fills it in, the record is written from it however the request ends.
    told: std::sync::Mutex<lb_capture::scrape::Told>,
}

/// The limit of a reply's thought (`reasoning_budget`, or the server's own `LB_THINK_MAX`).
#[derive(Clone, Debug, PartialEq)]
struct ThoughtCap {
    most: usize,
    /// The prompt has opened the thought; otherwise the reply opens it itself, or does not think.
    opened: bool,
    /// What ends it when the limit is reached ([`TextCodec::end_thought`]).
    close: Vec<u32>,
}

/// The most tokens a reply may think: what the request says; without a word from it the server's limit (`LB_THINK_MAX`), and then a quarter
/// of the reply's room is kept for the answer. A reply that spends all its tokens on thinking answers nothing.
fn thought_limit(asked: Option<i64>, servers: Option<usize>, max_tokens: usize) -> Option<usize> {
    match asked {
        Some(n) if n > 0 => Some(n as usize),
        // "as long as it likes" (-1)
        Some(_) => None,
        None => servers.filter(|&n| n > 0).map(|n| n.min(max_tokens - max_tokens / 4)),
    }
}

/// A request as the HTTP layer received it (`keep_asked`), before anything read it.
pub struct Received {
    at: f64,
    endpoint: String,
    user_agent: Option<String>,
    remote: Option<String>,
    headers: std::collections::BTreeMap<String, String>,
    body: axum::body::Bytes,
}

/// Keeps the request as it was received (body, caller, a few headers) for the request record NautiBurn files beside the
/// routing scrapes. The handler gets the same body back; a body over the handler's own limit is still refused by the handler.
async fn keep_asked(req: axum::extract::Request, next: axum::middleware::Next) -> Response {
    let (mut parts, body) = req.into_parts();
    let at = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0);
    let bytes = match axum::body::to_bytes(body, 64 << 20).await {
        Ok(b) => b,
        Err(e) => return err(StatusCode::PAYLOAD_TOO_LARGE, format!("request body: {e}")),
    };
    let head = |name: &str| parts.headers.get(name).and_then(|v| v.to_str().ok()).map(String::from);
    let headers = parts
        .headers
        .iter()
        .filter(|(k, _)| {
            let k = k.as_str();
            (k.starts_with("x-") || matches!(k, "forwarded" | "origin" | "referer" | "host")) && !lb_capture::scrape::secret_header(k)
        })
        .filter_map(|(k, v)| Some((k.as_str().to_string(), v.to_str().ok()?.to_string())))
        .collect();
    let remote = parts.extensions.get::<axum::extract::ConnectInfo<std::net::SocketAddr>>().map(|c| c.0.ip().to_string());
    let received = Received { at, endpoint: parts.uri.path().to_string(), user_agent: head("user-agent"), remote, headers, body: bytes.clone() };
    parts.extensions.insert(Arc::new(received));
    next.run(axum::extract::Request::from_parts(parts, axum::body::Body::from(bytes))).await
}

#[derive(Debug)]
enum Gen {
    Text(String),
    Done {
        finish_reason: &'static str,
        prompt_tokens: usize,
        cached_tokens: usize,
        completion_tokens: usize,
        prefill_s: f64,
        decode_s: f64,
        /// What the request took from the saved reads on disk (`saved.rs`).
        saved: saved::Used,
        /// The capture file written for this request, or why none was; `None` when none was asked for.
        capture: Option<Result<lb_capture::Written, String>>,
    },
    Error(String),
}

struct AppState {
    model_id: String,
    ctx: usize,
    /// Live (`/v1/tunables`): `max_tokens` for a request that gives none.
    default_max_tokens: Arc<AtomicUsize>,
    codec: Arc<TextCodec>,
    /// The model file's own chat template (qwen4exp): it writes the prompt of a request with tools, tool calls or tool results.
    /// `None`: the family has none here, or the file's template could not be compiled; such requests are then refused.
    template: Option<Arc<ChatTemplate>>,
    /// The picture part of the model (`--mmproj`); without it a request with a picture is refused.
    eyes: Option<Arc<dyn pictures::Eyes>>,
    jobs: std_mpsc::Sender<Job>,
    started: u64,
    kernel: &'static str,
    threads: usize,
    /// LFM2 only: the live expert-placement counters, shared with the model thread.
    placement: Option<Arc<lb_lfm2::moe::PlacementStats>>,
    /// LFM2 only, work-to-weights: the remote tier (hosts, hops, fallbacks), when one is attached.
    w2w: Option<Arc<lb_lfm2::remote::RemoteTier>>,
    /// LFM2 only: the forward-pass time split, shared with the model thread.
    timings: Option<Arc<lb_lfm2::model::Timings>>,
    /// Value captures (`lb_capture`): requests are checked against it here and armed on it by the model thread.
    capture: Arc<lb_capture::Hub>,
    /// Set by the model thread once the loaded decoder has taken the hub (it has capture taps).
    capture_ok: Arc<std::sync::atomic::AtomicBool>,
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// A decoder the server can host: prefill/decode with its own cache.
pub trait Decoder: Send + 'static {
    type Cache;
    fn new_cache(&self) -> Self::Cache;
    /// Logits `[1, vocab]` for the last of `tokens`, run at positions `cache.len..`.
    fn forward(&self, tokens: &[u32], cache: &mut Self::Cache, all_logits: bool) -> Tensor<2>;
    /// The logits as a host vector (what the server's sampler needs); decoders that already hold them as one skip the tensor round trip.
    fn forward_vec(&self, tokens: &[u32], cache: &mut Self::Cache, all_logits: bool) -> Vec<f32> {
        self.forward(tokens, cache, all_logits).into_data().try_to_vec::<f32>().expect("logits")
    }
    /// Greedy next token without moving the logits to the host, for decoders that can do it (the model then ran the tokens: `Some`);
    /// `None` = not supported and nothing was run.
    fn forward_argmax(&self, _tokens: &[u32], _cache: &mut Self::Cache) -> Option<u32> {
        None
    }
    fn max_context(&self) -> usize;
    fn bos(&self) -> u32;
    fn kernel_name(&self) -> &'static str;
    /// Called when a request finished normally (scrape flush, profiling); default nothing.
    /// `generated` is every token the request emitted.
    fn after_request(&self, _prompt: &[u32], _generated: &[u32]) {}
    /// Called after every request however it ended (client gone, error, panic): drop any
    /// per-request state so it cannot leak into the next request. A no-op after a normal
    /// finish, which already consumed it.
    fn discard_request(&self) {}
    /// After a pass that failed: make the card usable again (memory kept for later given back, half-written state cleared). No cache made before
    /// may be used after it; checkpoints may.
    fn recover(&self) {}
    /// The routing scraper of this decoder, when it has one: the request record is written beside its scrape files.
    fn scraper(&self) -> Option<&lb_capture::scrape::Scraper> {
        None
    }
    /// Take the hub that requests arm value captures on; the decoder's forward passes then hand it the tapped values of an armed
    /// request and tell it the model's sizes. False: this decoder has no capture taps (a capture request is refused).
    fn attach_capture(&mut self, _hub: Arc<lb_capture::Hub>) -> bool {
        false
    }
    /// A state the sequence can later be rewound to (prompt-prefix reuse). `None`: not supported.
    type Checkpoint: Send;
    /// `base`: an earlier checkpoint of the same sequence; what the two have in common may be shared instead of copied again.
    fn checkpoint(&self, _cache: &mut Self::Cache, _base: Option<&Self::Checkpoint>) -> Option<Self::Checkpoint> {
        None
    }
    /// Can this decoder forget the end of a sequence ([`Decoder::cut`])? Then the next request goes on from the very token where it parts from
    /// the last one, and no checkpoints are kept.
    fn cuts(&self) -> bool {
        false
    }
    /// Forget everything after the first `n` tokens of the sequence in `cache`.
    fn cut(&self, _cache: &mut Self::Cache, _n: usize) {}
    /// Rewind `cache` to `cp`. False: the cache can no longer be used.
    fn rewind(&self, _cache: &mut Self::Cache, _cp: &Self::Checkpoint) -> bool {
        false
    }
    /// Host bytes a checkpoint holds (0: next to nothing). The checkpoints of a conversation are kept within `LB_PROMPT_CACHE_MB`.
    fn checkpoint_bytes(&self, _cp: &Self::Checkpoint) -> usize {
        0
    }
    /// The same, piece by piece, for checkpoints that share memory: (an address that is the piece's own, its bytes).
    fn checkpoint_pieces(&self, cp: &Self::Checkpoint) -> Vec<(usize, usize)> {
        vec![(cp as *const Self::Checkpoint as usize, self.checkpoint_bytes(cp))]
    }
    /// Tokens between the checkpoints kept on the way through a prompt of which `rest` tokens are to be read (`None`: only near its end). For a
    /// decoder whose checkpoints are cheap: another question about the same long text then goes on from the last one before it parts.
    fn checkpoint_step(&self, _rest: usize) -> Option<usize> {
        None
    }
    /// Is a checkpoint the whole state, so that [`Decoder::rewind`] can put it into a new cache, after other conversations have run? Then
    /// conversations are kept in host memory when another one takes the card (`kept.rs`).
    fn whole_checkpoints(&self) -> bool {
        false
    }
    /// Saved reads on disk (`saved.rs`). What identifies the weights and the layout of a written state: a state is loaded only
    /// by a decoder whose identity is the same string. `None`: this decoder cannot write its state, so it has no saved reads.
    fn state_identity(&self) -> Option<String> {
        None
    }
    /// Write a checkpoint in a form another process, card or node can load; `enc` = how the K/V part is stored (f32, f16, q8).
    /// `Ok(false)`: not supported.
    fn save_checkpoint(&self, _cp: &Self::Checkpoint, _w: &mut dyn std::io::Write, _enc: &str) -> std::io::Result<bool> {
        Ok(false)
    }
    /// Read what [`Decoder::save_checkpoint`] wrote for a sequence of exactly `tokens`. `None`: unreadable, or it does not fit
    /// this decoder (context too small).
    fn load_checkpoint(&self, _r: &mut dyn std::io::Read, _tokens: &[u32]) -> Option<Self::Checkpoint> {
        None
    }
}

impl Decoder for BitNet {
    type Cache = lb_model::model::KvCache;
    type Checkpoint = ();
    fn new_cache(&self) -> Self::Cache {
        BitNet::new_cache(self)
    }
    fn forward(&self, tokens: &[u32], cache: &mut Self::Cache, all_logits: bool) -> Tensor<2> {
        BitNet::forward(self, tokens, cache, all_logits)
    }
    fn max_context(&self) -> usize {
        self.cfg.max_position_embeddings
    }
    fn bos(&self) -> u32 {
        self.cfg.bos_token_id
    }
    fn kernel_name(&self) -> &'static str {
        lb_ternary::Kernel::detect().name()
    }
}

impl Decoder for lb_lfm2::Lfm2 {
    type Cache = lb_lfm2::Cache;
    type Checkpoint = lb_lfm2::prefix::Checkpoint;
    fn new_cache(&self) -> Self::Cache {
        lb_lfm2::Lfm2::new_cache(self)
    }
    fn checkpoint(&self, cache: &mut Self::Cache, _base: Option<&Self::Checkpoint>) -> Option<Self::Checkpoint> {
        match lb_lfm2::Lfm2::checkpoint(self, cache) {
            Ok(cp) => Some(cp),
            Err(e) => {
                eprintln!("lb-server: prompt cache checkpoint failed ({e}); this turn will not be reusable");
                None
            }
        }
    }
    fn rewind(&self, cache: &mut Self::Cache, cp: &Self::Checkpoint) -> bool {
        match lb_lfm2::Lfm2::rewind(self, cache, cp) {
            Ok(()) => true,
            Err(e) => {
                eprintln!("lb-server: prompt cache rewind failed ({e}); running the whole prompt");
                false
            }
        }
    }
    fn forward(&self, tokens: &[u32], cache: &mut Self::Cache, all_logits: bool) -> Tensor<2> {
        lb_lfm2::Lfm2::forward(self, tokens, cache, all_logits)
    }
    fn max_context(&self) -> usize {
        self.cfg().n_ctx
    }
    fn bos(&self) -> u32 {
        self.cfg().bos
    }
    fn kernel_name(&self) -> &'static str {
        if self.store.n_resident() > 0 {
            "lfm2 q4_0 (resident experts on GPU, rest CPU)"
        } else {
            "lfm2 q4_0 (CPU)"
        }
    }
    fn after_request(&self, prompt: &[u32], generated: &[u32]) {
        // prefill and decode routes go to separate files, each labelled with its own phase
        if let Err(e) = self.scraper.flush_request(prompt, generated) {
            eprintln!("scrape flush failed: {e}");
        }
    }
    fn discard_request(&self) {
        self.scraper.take();
    }
    fn scraper(&self) -> Option<&lb_capture::scrape::Scraper> {
        Some(&self.scraper)
    }
    fn attach_capture(&mut self, hub: Arc<lb_capture::Hub>) -> bool {
        self.attach_hub(hub);
        true
    }
}

/// The last conversation's state, kept between requests so a prompt that starts the same way
/// runs only its new part (`LB_PROMPT_CACHE=0` turns this off).
struct Session<D: Decoder> {
    cache: D::Cache,
    /// Every token run through `cache`, in order (prompt and answer tokens).
    seq: Vec<u32>,
    /// Checkpoints at earlier positions of `seq`, ascending (one per prompt end).
    cps: kept::Checkpoints<D::Checkpoint>,
    /// How many tokens of `seq` were the last prompt.
    asked: usize,
}

/// Checkpoints kept per conversation (the oldest go first).
const MAX_CHECKPOINTS: usize = 16;

/// Host memory the checkpoints may hold, of the conversation on the card and of those kept beside it together (`LB_PROMPT_CACHE_MB`;
/// default: a sixteenth of the machine's memory, at most 8192). A decoder whose checkpoint is the whole sequence state (qwen4exp on a
/// card) needs 41 kB a token and about 65 MB a checkpoint.
fn prompt_cache_bytes() -> usize {
    static B: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *B.get_or_init(|| {
        let default = || {
            let kb = std::fs::read_to_string("/proc/meminfo").ok().and_then(|t| t.lines().find_map(|l| l.strip_prefix("MemTotal:")?.split_whitespace().next()?.parse::<usize>().ok()));
            kb.map_or(8192, |kb| (kb >> 14).clamp(512, 8192))
        };
        std::env::var("LB_PROMPT_CACHE_MB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or_else(default) << 20
    })
}

fn prompt_cache_on() -> bool {
    std::env::var("LB_PROMPT_CACHE").map(|v| v != "0").unwrap_or(true)
}

/// Tokens before the prompt's end where an extra checkpoint is kept (`LB_PROMPT_CACHE_TAIL`, default 32; 0 = none).
fn prompt_cache_tail() -> usize {
    std::env::var("LB_PROMPT_CACHE_TAIL").ok().and_then(|v| v.parse().ok()).unwrap_or(32)
}

/// Run a short throwaway sequence before the first request, so one-time costs (device kernels
/// are compiled on first use) are paid at start-up and not inside the first user's wait.
/// `LB_WARMUP` = prompt tokens to run (default 96; 0 = off).
fn warm_up<D: Decoder>(model: &D) {
    let n: usize = std::env::var("LB_WARMUP").ok().and_then(|v| v.parse().ok()).unwrap_or(96);
    if n == 0 {
        return;
    }
    let t = Instant::now();
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let n = n.min(model.max_context().saturating_sub(4)).max(2);
        let toks = vec![model.bos(); n];
        let mut cache = model.new_cache();
        let cut = n - (n / 3).max(1);
        model.forward(&toks[..cut], &mut cache, false);
        let _ = model.checkpoint(&mut cache, None);
        model.forward(&toks[cut..], &mut cache, false);
        for _ in 0..2 {
            model.forward(&[model.bos()], &mut cache, false);
        }
    }));
    match res {
        Ok(()) => eprintln!("lemonade-burn-server: warm-up of {n} tokens took {:.1}s", t.elapsed().as_secs_f64()),
        Err(_) => eprintln!("lemonade-burn-server: warm-up failed (ignored); the first request pays the one-time costs"),
    }
}

fn worker<D: Decoder>(mut model: D, codec: Arc<TextCodec>, rx: std_mpsc::Receiver<Job>, hub: Arc<lb_capture::Hub>, capture_ok: Arc<std::sync::atomic::AtomicBool>) {
    let mut session: Option<Session<D>> = None;
    let mut shelf: kept::Shelf<D::Checkpoint> = Default::default();
    capture_ok.store(model.attach_capture(hub.clone()), Ordering::Release);
    // saved reads on disk: only for a decoder that can write its state, and only when LB_SAVED_READS_DIR names a folder
    let store = if prompt_cache_on() { saved::Store::from_env(model.state_identity()) } else { None };
    learned::loaded();
    warm_up(&model);
    // the warm-up's routes are not a request's: without this they were written into the first request's scrape files
    // (measured on c1: a 22-token prompt's prefill file held 1672 rows, 836 of them the warm-up's)
    model.discard_request();
    READY.store(true, Ordering::Release);
    while let Ok(mut job) = rx.recv() {
        // the session is taken out for the job: a panic mid-pass leaves none behind
        // a capture request runs its whole prompt: positions answered from the kept session would never reach the taps
        let prev = if prompt_cache_on() && job.capture.is_none() { session.take() } else { None };
        session = None;
        let t_job = Instant::now();
        let res = guarded(&model, || run_job(&model, &codec, &job, prev, &mut shelf, &hub, store.as_ref().filter(|_| job.capture.is_none())));
        hub.disarm(); // a no-op after a normal finish; a request that ended early must not leave a capture armed
        // The request record: what was asked and how it went, beside the scrape files of this request. Written however the
        // request ended. The scrape ids are taken every time, so one request's files never count for the next.
        if let Some(s) = model.scraper() {
            let scrapes = s.take_written();
            if let (Some(r), true) = (job.asked.take(), s.requests_on()) {
                let told = job.told.lock().unwrap_or_else(|e| e.into_inner()).clone();
                if let Err(e) = write_request_record(s, &codec, &r, &job.prompt, told, &scrapes) {
                    eprintln!("lb-server: request record not written: {e}");
                }
            }
        }
        if std::env::var("LB_TRACE_REQ").is_ok() {
            eprintln!("lb-server: job of {} prompt tokens took {:.0} ms in the model thread", job.prompt.len(), t_job.elapsed().as_secs_f64() * 1e3);
        }
        match res {
            Ok(s) => {
                session = s;
                set_fault(None);
                let t = job.told.lock().unwrap_or_else(|e| e.into_inner());
                learned::request(job.prompt.len().saturating_sub(t.n_cached_tokens), t.ms_prompt, t.n_answer_tokens, t.ms_answer);
            }
            Err(e) => {
                // before the client hears of it, so that `/health` never says ok in between
                set_fault(Some("a request failed; checking whether the model still answers".into()));
                learned::failed(&panic_text(&*e));
                let _ = job.tx.send(Gen::Error(format!("generation panicked: {}", panic_text(&*e))));
                let now = still_works(&model, job.prompt.len());
                model.discard_request();
                eprintln!("lb-server: a request failed; the model {}", now.as_ref().map_or_else(|e| format!("cannot answer any more: {e}"), |_| "still answers".into()));
                set_fault(now.err());
            }
        }
    }
}

/// The request record of a job that ended: the request as received, the prompt as the model read it (its tokens put back
/// into text), how it went, and the ids of its scrape files. `None`: request records are off.
fn write_request_record(s: &lb_capture::scrape::Scraper, codec: &TextCodec, r: &Received, prompt: &[u32], mut told: lb_capture::scrape::Told, scrapes: &[String]) -> std::io::Result<Option<std::path::PathBuf>> {
    let asked = lb_capture::scrape::Asked {
        received_unix: r.at,
        endpoint: r.endpoint.clone(),
        user_agent: r.user_agent.clone(),
        remote: r.remote.clone(),
        headers: r.headers.clone(),
        body: String::from_utf8_lossy(&r.body).into_owned(),
        prompt: codec.tok.decode(prompt, false).unwrap_or_default(),
    };
    told.n_prompt_tokens = prompt.len();
    s.write_request(&asked, &told, scrapes)
}

/// After a request that panicked: whether the model still answers. A pass as long as the request's prompt (at most a large batch) on a new
/// sequence, after [`Decoder::recover`]; what it says when it fails.
fn still_works<D: Decoder>(model: &D, n: usize) -> Result<(), String> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        model.recover();
        let toks = vec![model.bos(); n.min(2048).min(model.max_context().saturating_sub(1)).max(1)];
        model.forward_vec(&toks, &mut model.new_cache(), false);
    }))
    .map_err(|e| panic_text(&*e))
}

fn panic_text(e: &(dyn std::any::Any + Send)) -> String {
    e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default()
}

/// What `/health` answers: the status and its word.
fn health_state(ready: bool, fault: Option<&str>) -> (StatusCode, &'static str) {
    match (ready, fault) {
        (false, _) => (StatusCode::SERVICE_UNAVAILABLE, "loading"),
        (true, Some(_)) => (StatusCode::SERVICE_UNAVAILABLE, "error"),
        (true, None) => (StatusCode::OK, "ok"),
    }
}

/// Run one job's work; whatever happens (return, early return, panic) the decoder's
/// per-request state is discarded afterwards. A panic is returned, not propagated.
fn guarded<D: Decoder, T>(model: &D, work: impl FnOnce() -> T) -> std::thread::Result<T> {
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(work));
    model.discard_request();
    res
}

fn run_job<D: Decoder>(model: &D, codec: &TextCodec, job: &Job, mut prev: Option<Session<D>>, shelf: &mut kept::Shelf<D::Checkpoint>, hub: &lb_capture::Hub, store: Option<&saved::Store>) -> Option<Session<D>> {
    if let Some(spec) = &job.capture {
        if let Err(e) = hub.arm_request(spec.clone(), job.prompt.len() as u32, job.max_tokens as u32) {
            let _ = job.tx.send(Gen::Error(format!("capture: {e}")));
            return prev;
        }
    }
    let mut sampler = Sampler::new(job.params.clone());
    let t0 = Instant::now();
    let cache_on = prompt_cache_on();
    let tail = prompt_cache_tail();
    // whether conversations are kept in host memory beside the one on the card
    let keeps = cache_on && job.capture.is_none() && model.whole_checkpoints();
    // reuse the state of the conversation on the card for the part of the prompt it shares
    let mut reused: Option<(D::Cache, Vec<u32>, kept::Checkpoints<D::Checkpoint>)> = None;
    // tokens this prompt shares with a conversation in memory (where it parts from it)
    let mut shared = prev.as_ref().map_or(0, |s| lb_lfm2::prefix::common_prefix(&s.seq, &job.prompt));
    let here = prev.as_ref().and_then(|s| {
        let pos: Vec<usize> = s.cps.iter().map(|(p, _)| *p).collect();
        lb_lfm2::prefix::reuse_point(&pos, s.seq.len(), job.prompt.len(), shared)
    });
    // ... or that of a kept one, when it covers more
    let mut found = None;
    if keeps {
        let next_turn = |s: &Session<D>| kept::next_turn(shared, s.asked, tail);
        let (f, also) = shelf.find(&job.prompt, here.map_or(0, |h| h.0));
        found = f.map(|f| shelf.take(f, &job.prompt, tail));
        // this request is not the next turn of the conversation on the card: that one is kept before its state is overwritten
        if let Some(s) = prev.as_mut().filter(|s| s.asked >= kept::MIN_KEEP && !next_turn(s)) {
            // with its answer, when that is long enough to be worth a state of its own
            if s.seq.len() >= s.cps.last().map_or(0, |c| c.0) + kept::MIN_KEEP {
                if let Some(cp) = model.checkpoint(&mut s.cache, s.cps.last().map(|c| &*c.1)) {
                    s.cps.push((s.seq.len(), std::rc::Rc::new(cp)));
                }
            }
            shelf.put(model.checkpoint_step(0).is_some(), kept::Kept { toks: s.seq.clone(), asked: s.asked, cps: s.cps.clone() });
            shelf.trim(prompt_cache_bytes(), found.as_deref().unwrap_or(&[]), |c| model.checkpoint_pieces(c));
        }
        shared = shared.max(also);
    }
    if let Some(cps) = found {
        let t = Instant::now();
        let mut cache = model.new_cache();
        let (at, cp) = cps.last().expect("a found state");
        let at = *at;
        if model.rewind(&mut cache, cp) {
            eprintln!("lb-server: a kept conversation goes on: {at} of {} prompt tokens put back in {:.0} ms, {} more kept", job.prompt.len(), t.elapsed().as_secs_f64() * 1e3, shelf.len());
            reused = Some((cache, job.prompt[..at].to_vec(), cps));
        }
    } else if let Some(mut s) = prev.take_if(|_| model.cuts()) {
        // at least one token is left to run: its logits give the first word
        let at = shared.min(job.prompt.len() - 1);
        if at > 0 {
            model.cut(&mut s.cache, at);
            s.seq.truncate(at);
            reused = Some((s.cache, s.seq, Vec::new()));
        }
    } else if let Some(mut s) = prev {
        match here {
            Some((_, None)) => reused = Some((s.cache, s.seq, s.cps)),
            Some((at, Some(i))) => {
                if model.rewind(&mut s.cache, &s.cps[i].1) {
                    s.seq.truncate(at);
                    s.cps.truncate(i + 1);
                    reused = Some((s.cache, s.seq, s.cps));
                }
            }
            None => {}
        }
    }
    let (mut cache, mut seq, mut cps) = reused.unwrap_or_else(|| (model.new_cache(), Vec::new(), Vec::new()));
    // The disk tier under it: a saved read that covers more of this prompt than memory does, when loading it beats reading.
    let mut used = saved::Used::default();
    if let Some(st) = store {
        if let Some(f) = st.find(&job.prompt, seq.len()).filter(|f| st.worth_loading(f.n - seq.len(), f.bytes)) {
            let got = st.load(&f, &job.prompt, |r, toks| {
                let cp = model.load_checkpoint(r, toks)?;
                let mut c2 = model.new_cache();
                model.rewind(&mut c2, &cp).then_some((c2, cp))
            });
            if let Some(((c2, cp), load_s)) = got {
                cache = c2;
                seq = job.prompt[..f.n].to_vec();
                cps = vec![(f.n, std::rc::Rc::new(cp))];
                used.loaded_tokens = f.n;
                used.load_s = load_s;
            }
        }
    }
    let cached_tokens = seq.len();
    // the pictures the kept state does not cover go through the picture part first
    for (_, l) in job.looks.iter().filter(|(end, _)| *end > cached_tokens) {
        if let Err(e) = l.see() {
            let _ = job.tx.send(Gen::Error(format!("picture: {e}")));
            return Some(Session { cache, asked: seq.len(), seq, cps });
        }
    }
    // The end of a chat prompt (the assistant header, a closed reasoning block) is often not
    // repeated verbatim in the next turn's history, so a checkpoint is also kept a little before
    // the end: the prompt runs in two passes, all but the last `tail` tokens, then the tail.
    let rest = job.prompt.len() - cached_tokens;
    let budget = prompt_cache_bytes();
    let least = if keeps { kept::MIN_KEEP } else { 1 };
    let mut keep = |cache: &mut D::Cache, seq: &Vec<u32>, cps: &mut kept::Checkpoints<D::Checkpoint>| {
        if cache_on && seq.len() >= least && cps.last().is_none_or(|(p, _)| *p < seq.len()) {
            if let Some(cp) = model.checkpoint(cache, cps.last().map(|c| &*c.1)) {
                cps.push((seq.len(), std::rc::Rc::new(cp)));
                // over the budget the other conversations go first, then the oldest states of this one
                while (shelf.trim(budget, cps, |c| model.checkpoint_pieces(c)) > budget || cps.len() > MAX_CHECKPOINTS) && cps.len() > 1 {
                    cps.remove(0);
                }
            }
        }
    };
    // Where the read stops to keep a state. Without saved reads: once, `tail` tokens before the end (as before). With them, also
    // where this prompt parts from one read earlier (the conversation in memory, or a saved read): the next prompt will
    // probably part there too, and a state kept there is what it can start from. And resume points through a long read.
    let cut = (cache_on && tail > 0 && rest > 2 * tail && !model.cuts()).then(|| job.prompt.len() - tail);
    let stops: Vec<(usize, bool)> = match store {
        Some(st) if cache_on => {
            if rest >= 2 * st.min_tokens {
                shared = shared.max(st.longest_shared_start(&job.prompt, 8));
            }
            saved::stops(cached_tokens, job.prompt.len(), cut, shared, st.resume_step(), st.min_tokens)
        }
        // (kept in memory, every one of them)
        _ if keeps => saved::stops(cached_tokens, job.prompt.len(), cut, shared, model.checkpoint_step(rest), kept::MIN_SHARED).into_iter().map(|(p, _)| (p, false)).collect(),
        _ => cut.map(|c| vec![(c, false)]).unwrap_or_default(),
    };
    let mut read_s = 0.0f64;
    // positions whose state goes to disk once the answer is out, and resume points already written during this read
    let mut to_save: Vec<usize> = Vec::new();
    let mut resume_points: Vec<usize> = Vec::new();
    for &(stop, resume_only) in &stops {
        let from = seq.len();
        let t = Instant::now();
        model.forward(&job.prompt[from..stop], &mut cache, false);
        read_s += t.elapsed().as_secs_f64();
        seq.extend_from_slice(&job.prompt[from..stop]);
        if resume_only {
            // a resume point of a long read is written now (a restart during the read is what it is for) and not kept in memory
            if let (Some(st), Some(cp)) = (store, model.checkpoint(&mut cache, cps.last().map(|c| &*c.1))) {
                match st.save(&seq, |w, enc| model.save_checkpoint(&cp, w, enc)) {
                    Ok(Some((_, bytes))) => {
                        eprintln!("lb-server: resume point at {} of {} prompt tokens saved ({:.0} MB)", seq.len(), job.prompt.len(), bytes as f64 / 1e6);
                        resume_points.push(seq.len());
                    }
                    Ok(None) => {}
                    Err(e) => eprintln!("lb-server: resume point not saved: {e}"),
                }
            }
        } else {
            keep(&mut cache, &seq, &mut cps);
            to_save.push(seq.len());
        }
    }
    let done = seq.len();
    let greedy = job.params.temperature <= 0.0;
    let mut guide = job.guide.clone();
    // run `toks` and pick the token after them, among `among` where the chat format leaves only some
    let mut pick = |toks: &[u32], cache: &mut D::Cache, among: Option<Vec<u32>>| -> u32 {
        if let Some(ids) = among {
            let logits = model.forward_vec(toks, cache, false);
            let some: Vec<f32> = ids.iter().map(|&i| logits.get(i as usize).copied().unwrap_or(f32::NEG_INFINITY)).collect();
            return ids[sampler.sample(&some) as usize];
        }
        let first = if greedy { model.forward_argmax(toks, cache) } else { None };
        first.unwrap_or_else(|| sampler.sample(&model.forward_vec(toks, cache, false)))
    };
    let t_last = Instant::now();
    let mut next = pick(&job.prompt[done..], &mut cache, guide.as_ref().and_then(|g| g.choices()));
    read_s += t_last.elapsed().as_secs_f64();
    seq.extend_from_slice(&job.prompt[done..]);
    let prefill_s = t0.elapsed().as_secs_f64();
    if let Some(st) = store {
        st.note_read(rest, read_s);
    }
    // for the request record: the prompt is read; the answer is filled in wherever the request ends
    let tell = |answer: &str, n: usize, finish: &str, decode: Option<Instant>| {
        let mut t = job.told.lock().unwrap_or_else(|e| e.into_inner());
        t.n_cached_tokens = cached_tokens;
        t.ms_prompt = Some(prefill_s * 1e3);
        t.answer = answer.to_string();
        t.n_answer_tokens = n;
        t.finish = finish.to_string();
        t.ms_answer = decode.map(|d| d.elapsed().as_secs_f64() * 1e3);
    };
    tell("", 0, "unfinished", None);
    let mut dec = StreamDecoder::new();
    let mut text = String::new();
    let mut sent = 0usize; // bytes of `text` already sent
    let mut n = 0;
    let mut generated: Vec<u32> = Vec::new();
    let t1 = Instant::now();
    let mut finish = "length";
    let max_stop = job.stop.iter().map(|s| s.len()).max().unwrap_or(0);
    // tokens of the reply the model has not seen yet: those the chat format fixes are written without a pass and run together with the next
    let mut unseen: Vec<u32> = Vec::new();
    // the limit of the thought, until the thought is over; and the tokens that end it, once the limit is reached
    let mut cap = job.thought.as_ref();
    let mut close: std::collections::VecDeque<u32> = Default::default();
    while n < job.max_tokens {
        if codec.is_stop(next) || guide.as_ref().is_some_and(|g| g.over()) {
            finish = "stop";
            break;
        }
        n += 1;
        generated.push(next);
        match dec.push(codec, next) {
            Ok(piece) => text.push_str(&piece),
            Err(e) => {
                let _ = job.tx.send(Gen::Error(e.to_string()));
                tell(&text, n, "unfinished", Some(t1));
                return Some(Session { cache, seq, cps, asked: job.prompt.len() });
            }
        }
        if let Some(pos) = job.stop.iter().filter_map(|s| text.find(s.as_str())).min() {
            text.truncate(pos);
            if text.len() > sent {
                let _ = job.tx.send(Gen::Text(text[sent..].to_string()));
            }
            sent = text.len();
            finish = "stop";
            break;
        }
        // hold back enough text that a stop string split across tokens is not leaked
        let mut safe = text.len().saturating_sub(max_stop.saturating_sub(1));
        while !text.is_char_boundary(safe) {
            safe -= 1;
        }
        if safe > sent {
            if job.tx.send(Gen::Text(text[sent..safe].to_string())).is_err() {
                tell(&text, n, "unfinished", Some(t1));
                return Some(Session { cache, seq, cps, asked: job.prompt.len() }); // client went away
            }
            sent = safe;
        }
        if n >= job.max_tokens {
            break;
        }
        if n == 1 {
            // the state after the prompt, now that the first word is out
            keep(&mut cache, &seq, &mut cps);
        }
        unseen.push(next);
        if let Some(c) = cap {
            let said = text.trim_start();
            if said.contains("</think>") || !c.opened && !said.is_empty() && !said.starts_with("<think>") && !"<think>".starts_with(said) {
                cap = None;
            } else if n >= c.most && (c.opened || said.starts_with("<think>")) {
                close = c.close.iter().copied().collect();
                cap = None;
            }
        }
        if let Some(t) = close.pop_front() {
            next = t;
            continue;
        }
        if let Some(g) = guide.as_mut() {
            g.took(next);
            if g.over() {
                continue;
            }
            if let Some(t) = g.fixed() {
                next = t;
                continue;
            }
        }
        next = pick(&unseen, &mut cache, guide.as_ref().and_then(|g| g.choices()));
        seq.append(&mut unseen);
    }
    if text.len() > sent {
        let _ = job.tx.send(Gen::Text(text[sent..].to_string()));
    }
    if seq.len() == job.prompt.len() {
        keep(&mut cache, &seq, &mut cps); // an answer of one token at most
    }
    model.after_request(&job.prompt, &generated);
    tell(&text, n, finish, Some(t1));
    let capture = job.capture.as_ref().map(|_| match hub.finish(&job.prompt, &generated) {
        Ok(Some(w)) => Ok(w),
        Ok(None) => Err("no capture was armed when the request ended".to_string()),
        Err(e) => Err(e),
    });
    let _ = job.tx.send(Gen::Done {
        finish_reason: finish,
        prompt_tokens: job.prompt.len(),
        cached_tokens,
        completion_tokens: n,
        prefill_s,
        decode_s: t1.elapsed().as_secs_f64(),
        saved: used,
        capture,
    });
    // The answer is out: now write the states kept during the read (the client does not wait for the disk).
    if let Some(st) = store {
        let mut longest = 0usize;
        for p in to_save {
            // a state is worth a file when it covers at least `min_tokens` more than the longest state of this prompt already saved
            let on_disk = st.find(&job.prompt[..(p + 1).min(job.prompt.len())], 0).map(|f| f.n).unwrap_or(0);
            if on_disk == p {
                longest = longest.max(p);
                continue;
            }
            if p < on_disk + st.min_tokens {
                continue;
            }
            let Some((_, cp)) = cps.iter().find(|(q, _)| *q == p) else { continue };
            let t = Instant::now();
            match st.save(&job.prompt[..p], |w, enc| model.save_checkpoint(cp, w, enc)) {
                Ok(Some((path, bytes))) => {
                    longest = longest.max(p);
                    eprintln!("lb-server: saved read of {p} tokens, {:.0} MB in {:.2}s: {}", bytes as f64 / 1e6, t.elapsed().as_secs_f64(), path.display());
                }
                Ok(None) => {}
                Err(e) => eprintln!("lb-server: saved read of {p} tokens not written: {e}"),
            }
        }
        // a longer state of this prompt is on disk: its resume points have done their work
        for p in resume_points.into_iter().filter(|p| *p < longest) {
            st.remove(&job.prompt[..p]);
        }
    }
    Some(Session { cache, seq, cps, asked: job.prompt.len() })
}

#[derive(Deserialize, Default)]
struct ChatReq {
    #[serde(default)]
    model: Option<String>,
    /// Capture internal values of this request to a file (`lb_capture::Spec`): `{"layers": [..], "taps": ["l_out", ..],
    /// "positions": "all" | "mean" | {"every": k} | {"last": k}, "scope": "prompt" | "generated" | "all"}`. The reply's
    /// `lb_capture` names the file. Needs a server started with `LB_CAPTURE_DIR`.
    #[serde(default)]
    capture: Option<lb_capture::Spec>,
    /// Kept with the key order of the request (a `serde_json::Value` would sort the keys): the chat template writes tool call
    /// arguments in the order they were sent.
    #[serde(default)]
    messages: Vec<minijinja::Value>,
    /// OpenAI function tools (qwen4exp, nemochonk and inkling2_loop files; other families do not read them). The model file's chat template lists them in the
    /// prompt, key order as sent, and the reply's tool calls come back as `tool_calls`.
    #[serde(default)]
    tools: Option<minijinja::Value>,
    /// "auto" (default), "none" (the tools are not listed), "required" or `{"type": "function", "function": {"name": ..}}` (the
    /// prompt opens the call; thinking must be off). See `ChatTemplate::chat_prompt`.
    #[serde(default)]
    tool_choice: Option<Value>,
    /// false: at most one tool call in a reply (Muse Glimmer; default true, as OpenAI's).
    #[serde(default)]
    parallel_tool_calls: Option<bool>,
    #[serde(default)]
    prompt: Option<Value>,
    #[serde(default)]
    stream: bool,
    #[serde(default, alias = "max_completion_tokens")]
    max_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stop: Option<Value>,
    /// Template switches. `{"enable_thinking": false}` closes the reasoning block before the
    /// answer (an empty `<think></think>` after the assistant header), which is what
    /// llama-server's `--reasoning-budget 0` amounts to for a thinking template (LFM2.5's opens
    /// `<think>` itself). Absent or true: the prompt is unchanged.
    #[serde(default)]
    chat_template_kwargs: Option<Value>,
    /// Also accepted at the top level (llama.cpp / vLLM style): `enable_thinking`, `reasoning_budget` (0 = off, -1 = no limit, else the most
    /// tokens of thought: then the thought is ended and the answer begins; also `thinking_budget`, `thinking_token_budget`), `reasoning_effort`
    /// ("none"/"off" = off, any other value = on).
    #[serde(default)]
    enable_thinking: Option<bool>,
    #[serde(default, alias = "thinking_budget", alias = "thinking_token_budget", alias = "thinking_budget_tokens")]
    reasoning_budget: Option<i64>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    /// The pictures of the prompt, once the chat route has put them into it.
    #[serde(skip)]
    looks: Vec<pictures::Placed>,
}

/// Whether a Qwen3.x chat request wants the model to think: `chat_template_kwargs.enable_thinking`, then the top-level `enable_thinking`,
/// `reasoning_budget` (kwargs first), `reasoning_effort`; absent all, the server default, which is OFF (`LB_THINKING=on` flips it).
fn thinking_on(req: &ChatReq) -> bool {
    let k = req.chat_template_kwargs.as_ref();
    if let Some(b) = k.and_then(|k| k.get("enable_thinking")).and_then(Value::as_bool).or(req.enable_thinking) {
        return b;
    }
    if let Some(n) = budget(req) {
        return n != 0;
    }
    if let Some(e) = k.and_then(|k| k.get("reasoning_effort")).and_then(Value::as_str).map(str::to_string).or_else(|| req.reasoning_effort.clone()) {
        return !matches!(e.to_ascii_lowercase().as_str(), "none" | "off");
    }
    std::env::var("LB_THINKING").map(|v| matches!(v.to_ascii_lowercase().as_str(), "on" | "1" | "true" | "yes")).unwrap_or(false)
}

/// `reasoning_budget` as the request says it, `chat_template_kwargs` first.
fn budget(req: &ChatReq) -> Option<i64> {
    let k = req.chat_template_kwargs.as_ref();
    k.and_then(|k| k.get("reasoning_budget").or_else(|| k.get("thinking_budget"))).and_then(Value::as_i64).or(req.reasoning_budget)
}

/// `reasoning_effort` as the request says it, `chat_template_kwargs` first.
fn effort_word(req: &ChatReq) -> Option<String> {
    let k = req.chat_template_kwargs.as_ref().and_then(|k| k.get("reasoning_effort")).and_then(Value::as_str);
    k.or(req.reasoning_effort.as_deref()).map(str::to_ascii_lowercase)
}

/// The prompt of a chat with Inkling 2 and the reader of its tool calls; `None`: another model. (A build without the model's crate cannot load
/// it either.)
fn inkling2_prompt(st: &AppState, req: &ChatReq, think: bool) -> Option<Result<(String, Option<ToolSplit>), String>> {
    if st.codec.style != ChatStyle::Inkling2 {
        return None;
    }
    #[cfg(feature = "inkling2")]
    return Some(inkling2::prompt(&req.messages, req.tools.as_ref(), req.tool_choice.as_ref(), think, effort_word(req).as_deref()));
    #[cfg(not(feature = "inkling2"))]
    {
        let _ = (req, think);
        None
    }
}

/// The reasoning effort of a request in the words of the Mistral v15 template (low, high, max), `chat_template_kwargs` first; `None` (the
/// template's default, high) for anything else. "medium" and "minimal" of the OpenAI API are read as high and low.
fn effort(req: &ChatReq) -> Option<String> {
    match effort_word(req)?.as_str() {
        "low" | "minimal" => Some("low".into()),
        "high" | "medium" => Some("high".into()),
        "max" | "xhigh" => Some("max".into()),
        _ => None,
    }
}

/// Splits a Qwen3.x reply into `reasoning_content` and `content`. With the reasoning block open in the prompt (`<think>\n`) the reply starts in
/// reasoning and the first `</think>` ends it; with it closed the reply is content (a reply that opens its own `<think>` first is still split).
/// Tags may arrive split across stream chunks, so a possible tag prefix is held back until it resolves.
struct ThinkSplit {
    in_reasoning: bool,
    started: bool,
    /// Whitespace right after `</think>` is dropped, even when it arrives in a later chunk.
    lead_trim: bool,
    buf: String,
}

impl ThinkSplit {
    fn new(in_reasoning: bool) -> Self {
        Self { in_reasoning, started: in_reasoning, lead_trim: false, buf: String::new() }
    }
    /// Feed text; returns `(reasoning, content)` ready to send. `last` flushes what is held back.
    fn push(&mut self, t: &str, last: bool) -> (String, String) {
        self.buf.push_str(t);
        let (mut r, mut c) = (String::new(), String::new());
        loop {
            if self.in_reasoning {
                if let Some(i) = self.buf.find("</think>") {
                    r.push_str(&self.buf[..i]);
                    let rest = self.buf[i + 8..].trim_start().to_string();
                    self.buf = rest;
                    self.in_reasoning = false;
                    self.started = true;
                    self.lead_trim = true;
                    continue;
                }
                let hold = if last { 0 } else { tag_prefix_len(&self.buf, "</think>") };
                let cut = self.buf.len() - hold;
                r.push_str(&self.buf[..cut]);
                self.buf.drain(..cut);
            } else if !self.started {
                // content mode, nothing sent yet: a leading `<think>` opens a reasoning block
                let trimmed = self.buf.trim_start();
                if trimmed.starts_with("<think>") {
                    let rest = trimmed[7..].trim_start_matches('\n').to_string();
                    self.buf = rest;
                    self.in_reasoning = true;
                    self.started = true;
                    continue;
                }
                if !last && !trimmed.is_empty() && "<think>".starts_with(trimmed) {
                    break;
                }
                if !last && trimmed.is_empty() {
                    break;
                }
                self.started = true;
                continue;
            } else {
                if self.lead_trim {
                    let rest = self.buf.trim_start().to_string();
                    self.buf = rest;
                    if !self.buf.is_empty() {
                        self.lead_trim = false;
                    }
                }
                c.push_str(&self.buf);
                self.buf.clear();
            }
            break;
        }
        (r, c)
    }
}

fn err(status: StatusCode, msg: impl Into<String>) -> Response {
    (status, Json(json!({"error": {"message": msg.into(), "type": "invalid_request_error"}}))).into_response()
}

fn message_text(content: &Value) -> String {
    match content {
        Value::String(s) => s.clone(),
        // OpenAI content parts: concatenate the text parts
        Value::Array(parts) => parts.iter().filter_map(|p| p.get("text").and_then(Value::as_str)).collect::<Vec<_>>().join(""),
        _ => String::new(),
    }
}

impl AppState {
    fn submit(&self, req: &ChatReq, prompt: Vec<u32>, guide: Option<glimmer_chat::Guide>, opened: Option<bool>, asked: Option<Arc<Received>>) -> Result<(mpsc::UnboundedReceiver<Gen>, usize), Response> {
        // no record of a request with pictures: it would hold the pictures, and the ids of their cells are no text
        let asked = asked.filter(|_| req.looks.is_empty());
        if prompt.len() >= self.ctx {
            return Err(err(StatusCode::BAD_REQUEST, format!("prompt has {} tokens; context is {}", prompt.len(), self.ctx)));
        }
        let max_tokens = req.max_tokens.unwrap_or_else(|| self.default_max_tokens.load(Ordering::Relaxed)).min(self.ctx - prompt.len());
        let stop = match &req.stop {
            Some(Value::String(s)) => vec![s.clone()],
            Some(Value::Array(a)) => a.iter().filter_map(|v| v.as_str().map(String::from)).collect(),
            _ => vec![],
        };
        let params = SamplingParams {
            temperature: req.temperature.unwrap_or(0.0),
            top_p: req.top_p.unwrap_or(1.0),
            top_k: req.top_k.unwrap_or(0),
            seed: req.seed.unwrap_or_else(|| now() ^ 0x9e37_79b9),
        };
        if let Some(spec) = &req.capture {
            if !req.looks.is_empty() {
                return Err(err(StatusCode::BAD_REQUEST, "capture: not with pictures in the request"));
            }
            if !self.capture_ok.load(Ordering::Acquire) {
                return Err(err(StatusCode::BAD_REQUEST, "capture: the loaded model family has no capture taps in this build"));
            }
            if let Err(e) = self.capture.check(spec, prompt.len() as u32, max_tokens as u32) {
                return Err(err(StatusCode::BAD_REQUEST, format!("capture: {e}")));
            }
        }
        let servers = std::env::var("LB_THINK_MAX").ok().and_then(|v| v.parse().ok());
        let thought = opened.zip(thought_limit(budget(req), servers, max_tokens)).and_then(|(opened, most)| Some(ThoughtCap { most, opened, close: self.codec.end_thought()? }));
        let (tx, rx) = mpsc::unbounded_channel();
        let n = prompt.len();
        self.jobs
            .send(Job { prompt, looks: req.looks.clone(), max_tokens, params, stop, capture: req.capture.clone(), guide, thought, tx, asked, told: std::sync::Mutex::new(lb_capture::scrape::Told { finish: "unfinished".into(), ..Default::default() }) })
            .map_err(|_| err(StatusCode::SERVICE_UNAVAILABLE, "model worker stopped"))?;
        Ok((rx, n))
    }
}

/// Whether a chat request needs the model file's template: it has tools, asks for a tool call, or carries tool calls or tool
/// results from earlier turns. Without any of these (an empty `tools` list is none) the prompt is written as it always was.
fn uses_tools(req: &ChatReq, plain: &[Value]) -> bool {
    req.tools.as_ref().is_some_and(|t| t.len() != Some(0))
        || req.tool_choice.as_ref().is_some_and(|c| !c.is_null() && c != "auto" && c != "none")
        || plain.iter().any(|m| m.get("role").and_then(Value::as_str) == Some("tool") || m.get("tool_calls").is_some_and(|c| !c.is_null()))
}

/// The prompt of a request with tools ([`uses_tools`]) and the reader of its reply's tool calls (`None`: the reply is not searched,
/// there are no tools or `tool_choice` is "none").
fn tool_prompt(tmpl: &ChatTemplate, req: &ChatReq, think: bool, pictures: bool) -> Result<(String, Option<ToolSplit>), String> {
    let effort = effort(req);
    let p = tmpl.chat_prompt_effort(&req.messages, req.tools.as_ref(), req.tool_choice.as_ref(), think, effort.as_deref(), pictures)?;
    let split = p.tools_on.then(|| {
        let mut sp = if tmpl.is_mistral() { ToolSplit::mistral() } else { ToolSplit::new(req.tools.as_ref().and_then(|t| serde_json::to_value(t).ok()).as_ref()) };
        // a call the prompt already opened: the reply goes on inside it
        if let Some(f) = &p.forced {
            sp.push(f, false);
        }
        sp
    });
    Ok((p.text, split))
}

/// The pictures of a request, decoded and resized off the threads that serve the sockets.
async fn take_pictures(st: &AppState, messages: &[Value]) -> Result<Vec<Arc<dyn pictures::Look>>, String> {
    let urls = pictures::urls(messages)?;
    if urls.is_empty() {
        return Ok(Vec::new());
    }
    let Some(eyes) = st.eyes.clone() else {
        return Err("this server reads no pictures: the loaded model has no picture part (start it with --mmproj FILE)".into());
    };
    if urls.len() > eyes.most() {
        return Err(format!("{} pictures in one request; at most {} are taken", urls.len(), eyes.most()));
    }
    let files = urls.into_iter().map(|u| pictures::file_of(u, eyes.max_bytes())).collect::<Result<Vec<_>, _>>()?;
    tokio::task::spawn_blocking(move || files.iter().map(|f| eyes.take(f)).collect()).await.map_err(|e| format!("the picture cannot be read: {e}"))?
}

async fn chat(State(st): State<Arc<AppState>>, received: Option<axum::Extension<Arc<Received>>>, Json(mut req): Json<ChatReq>) -> Response {
    let asked = received.map(|r| r.0);
    // the messages as plain JSON (key order does not matter for role and content)
    let plain: Vec<Value> = req.messages.iter().map(|m| serde_json::to_value(m).unwrap_or(Value::Null)).collect();
    let msgs: Vec<ChatMessage> = plain
        .iter()
        .map(|m| ChatMessage { role: m.get("role").and_then(Value::as_str).unwrap_or("user").to_string(), content: message_text(m.get("content").unwrap_or(&Value::Null)) })
        .collect();
    if msgs.is_empty() {
        return err(StatusCode::BAD_REQUEST, "messages must not be empty");
    }
    // (the other families leave a picture out of the prompt, as before)
    let looks = match if matches!(st.codec.style, ChatStyle::Qwen4 | ChatStyle::MistralV15) { take_pictures(&st, &plain).await } else { Ok(Vec::new()) } {
        Ok(l) => l,
        Err(e) => return err(StatusCode::BAD_REQUEST, e),
    };
    if st.codec.style == ChatStyle::Glimmer {
        let Some(tmpl) = st.template.as_ref() else {
            return err(StatusCode::NOT_IMPLEMENTED, "the model file has no chat template (tokenizer.chat_template) the server could compile, and this family has no other prompt");
        };
        let effort = effort_word(&req);
        let ask = glimmer_chat::Ask {
            messages: &req.messages,
            tools: req.tools.as_ref(),
            tool_choice: req.tool_choice.as_ref(),
            parallel: req.parallel_tool_calls != Some(false),
            think: thinking_on(&req),
            effort: effort.as_deref(),
        };
        return match glimmer_chat::ready(tmpl, &st.codec, &ask) {
            Ok(r) => respond(st, req, r.prompt, true, Split::Turns(r.reader), Some(r.guide), asked).await,
            Err(e) => err(StatusCode::BAD_REQUEST, e),
        };
    }
    let qwen35 = matches!(st.codec.style, ChatStyle::Qwen35 | ChatStyle::Qwen4 | ChatStyle::Inkling2 | ChatStyle::MistralV15);
    // Qwen3.x: thinking is off unless the request (or LB_THINKING=on) turns it on, the prompt then ends `<think>\n\n</think>\n\n`; other families keep
    // the old rule (only an explicit enable_thinking=false closes the block).
    let think = if qwen35 { Some(thinking_on(&req)) } else { None };
    let no_think = match think {
        Some(t) => !t,
        None => req.chat_template_kwargs.as_ref().and_then(|k| k.get("enable_thinking")).and_then(Value::as_bool) == Some(false),
    };
    let t_enc = std::time::Instant::now();
    // qwen4exp with tools, tool calls or tool results: the model file's own template writes the prompt; Mistral v15: always; Inkling 2: always,
    // in its Rust port. Anything else: as before.
    let mut tools = None;
    let mistral = st.codec.style == ChatStyle::MistralV15;
    // (and with pictures the file's template too: it knows how one is written)
    let enc_res = if mistral || st.codec.style == ChatStyle::Qwen4 && (uses_tools(&req, &plain) || !looks.is_empty()) {
        let Some(tmpl) = st.template.as_ref() else {
            let what = if mistral { "a chat prompt needs" } else if looks.is_empty() { "tools need" } else { "pictures need" };
            return err(StatusCode::NOT_IMPLEMENTED, format!("{what} the model file's chat template (tokenizer.chat_template), and this file has none the server could compile"));
        };
        match tool_prompt(tmpl, &req, !no_think, !looks.is_empty()) {
            Ok((text, split)) => {
                tools = split;
                st.codec.tok.encode(text.as_str(), false).map(|e| e.get_ids().to_vec()).map_err(|e| anyhow::anyhow!("encode: {e}"))
            }
            Err(e) => return err(StatusCode::BAD_REQUEST, e),
        }
    } else if let Some(p) = inkling2_prompt(&st, &req, !no_think) {
        match p {
            Ok((text, split)) => {
                tools = split;
                st.codec.tok.encode(text.as_str(), false).map(|e| e.get_ids().to_vec()).map_err(|e| anyhow::anyhow!("encode: {e}"))
            }
            Err(e) => return err(StatusCode::BAD_REQUEST, e),
        }
    } else {
        st.codec.encode_chat_suffix(&msgs, if no_think { "<think></think>" } else { "" })
    };
    if std::env::var("LB_TRACE_REQ").is_ok() {
        eprintln!("lb-server: tokenisation of the chat prompt took {:.0} ms", t_enc.elapsed().as_secs_f64() * 1e3);
    }
    let mut prompt = match enc_res {
        Ok(p) => p,
        Err(e) => return err(StatusCode::BAD_REQUEST, e.to_string()),
    };
    if let (false, Some(eyes)) = (looks.is_empty(), &st.eyes) {
        (prompt, req.looks) = match pictures::place(&prompt, eyes.pad(), looks) {
            Ok(p) => p,
            Err(e) => return err(StatusCode::BAD_REQUEST, e),
        };
    }
    // Inkling 2 and Mistral v15 open their reasoning block themselves, so the reply starts outside one
    let opened = think.map(|t| t && !matches!(st.codec.style, ChatStyle::Inkling2 | ChatStyle::MistralV15));
    respond(st, req, prompt, true, Split::Tags { think: opened.map(ThinkSplit::new), tools }, None, asked).await
}

async fn completions(State(st): State<Arc<AppState>>, received: Option<axum::Extension<Arc<Received>>>, Json(req): Json<ChatReq>) -> Response {
    let asked = received.map(|r| r.0);
    let text = match &req.prompt {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(a)) if a.len() == 1 => a[0].as_str().unwrap_or("").to_string(),
        _ => return err(StatusCode::BAD_REQUEST, "prompt must be a string"),
    };
    let prompt = match st.codec.encode(&text) {
        Ok(p) => p,
        Err(e) => return err(StatusCode::BAD_REQUEST, e.to_string()),
    };
    respond(st, req, prompt, false, Split::Tags { think: None, tools: None }, None, asked).await
}

/// One tool call as OpenAI clients read it. `id` is the reply's id without its prefix plus the call's number: unique for this
/// server run, so a tool result can name its call. `index` is set in stream chunks only.
fn tool_call_json(reply_id: &str, n: usize, call: &ToolCall, stream: bool) -> Value {
    let mut v = json!({"id": format!("call_{}{n:02}", reply_id.trim_start_matches("chatcmpl-")), "type": "function", "function": {"name": call.name, "arguments": call.arguments}});
    if stream {
        v["index"] = json!(n);
    }
    v
}

/// The reason a reply ended, as the client sees it: a reply that ended by itself and carries tool calls says "tool_calls".
fn finish_for(finish_reason: &'static str, n_calls: usize) -> &'static str {
    if n_calls > 0 && finish_reason == "stop" {
        "tool_calls"
    } else {
        finish_reason
    }
}

/// How a reply is taken apart into reasoning, content and tool calls while it arrives.
enum Split {
    /// `<think>` blocks (`think`; the splitter knows whether the reply starts inside one), then `<tool_call>` blocks in the content (chat
    /// requests with tools).
    Tags { think: Option<ThinkSplit>, tools: Option<ToolSplit> },
    /// Muse Glimmer's messages.
    Turns(glimmer_chat::Reader),
}

impl Split {
    /// Reply text to reasoning and content ready to send and the calls it completes; `last` gives out what is held back.
    fn push(&mut self, t: &str, last: bool) -> (String, String, Vec<ToolCall>) {
        match self {
            Split::Turns(r) => r.push(t, last),
            Split::Tags { think, tools } => {
                let (reasoning, content) = match think.as_mut() {
                    Some(sp) => sp.push(t, last),
                    None => (String::new(), t.to_string()),
                };
                let (content, calls) = match tools.as_mut() {
                    Some(ts) => ts.push(&content, last),
                    None => (content, Vec::new()),
                };
                (reasoning, content, calls)
            }
        }
    }
}

async fn respond(st: Arc<AppState>, req: ChatReq, prompt: Vec<u32>, chat: bool, mut split: Split, guide: Option<glimmer_chat::Guide>, asked: Option<Arc<Received>>) -> Response {
    let opened = match &split {
        Split::Tags { think: Some(t), .. } => Some(t.in_reasoning),
        _ => None,
    };
    let (mut rx, _n) = match st.submit(&req, prompt, guide, opened, asked) {
        Ok(v) => v,
        Err(r) => return r,
    };
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let id = format!("{}-{:x}{:04x}", if chat { "chatcmpl" } else { "cmpl" }, now(), SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed));
    let created = now();
    // echo the caller's model name (Lemonade routes by its own id) when given
    let model = req.model.clone().filter(|m| !m.is_empty()).unwrap_or_else(|| st.model_id.clone());
    if !req.stream {
        let mut text = String::new();
        let mut reasoning = String::new();
        let mut calls: Vec<ToolCall> = Vec::new();
        let mut take = |t: &str, last: bool, text: &mut String, reasoning: &mut String, calls: &mut Vec<ToolCall>| {
            let (r, c, mut k) = split.push(t, last);
            reasoning.push_str(&r);
            text.push_str(&c);
            calls.append(&mut k);
        };
        loop {
            match rx.recv().await {
                Some(Gen::Text(t)) => take(&t, false, &mut text, &mut reasoning, &mut calls),
                Some(Gen::Done { finish_reason, prompt_tokens, cached_tokens, completion_tokens, prefill_s, decode_s, saved, capture }) => {
                    take("", true, &mut text, &mut reasoning, &mut calls);
                    let choice = if chat {
                        // as OpenAI: no text beside the calls is `content: null`
                        let mut msg = json!({"role": "assistant", "content": if calls.is_empty() || !text.is_empty() { json!(text) } else { Value::Null }});
                        if !reasoning.is_empty() {
                            msg["reasoning_content"] = json!(reasoning);
                        }
                        if !calls.is_empty() {
                            msg["tool_calls"] = calls.iter().enumerate().map(|(n, c)| tool_call_json(&id, n, c, false)).collect();
                        }
                        json!({"index": 0, "message": msg, "finish_reason": finish_for(finish_reason, calls.len())})
                    } else {
                        json!({"index": 0, "text": text, "finish_reason": finish_reason})
                    };
                    let mut body = json!({
                        "id": id, "object": if chat {"chat.completion"} else {"text_completion"}, "created": created, "model": model,
                        "choices": [choice],
                        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens, "total_tokens": prompt_tokens + completion_tokens,
                                  "prompt_tokens_details": {"cached_tokens": cached_tokens}},
                        "timings": {"prompt_s": prefill_s, "predicted_s": decode_s, "cache_n": cached_tokens, "prompt_n": prompt_tokens - cached_tokens,
                                    "prompt_per_second": (prompt_tokens - cached_tokens) as f64 / prefill_s.max(1e-9),
                                    "predicted_per_second": completion_tokens as f64 / decode_s.max(1e-9),
                                    "saved_read_n": saved.loaded_tokens, "saved_read_load_s": saved.load_s}
                    });
                    if let Some(c) = &capture {
                        body["lb_capture"] = capture_json(c);
                    }
                    return Json(body).into_response();
                }
                Some(Gen::Error(e)) => return err(StatusCode::INTERNAL_SERVER_ERROR, e),
                None => return err(StatusCode::INTERNAL_SERVER_ERROR, "worker dropped request"),
            }
        }
    }
    let first = if chat {
        Some(json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model, "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": null}]}))
    } else {
        None
    };
    let s = stream_events(rx, first, id, created, model, chat, split);
    Sse::new(s).keep_alive(KeepAlive::default()).into_response()
}

/// The splitter of a streamed reply and the number of tool calls sent so far.
struct StreamSplit {
    split: Split,
    n_calls: usize,
}

impl StreamSplit {
    /// Reply text to the deltas it completes, in order: reasoning, content, then each finished tool call whole (`delta.tool_calls`
    /// with its `index`, id, name and arguments in one chunk).
    fn deltas(&mut self, t: &str, last: bool, reply_id: &str) -> Vec<Value> {
        let mut out = Vec::new();
        let (reasoning, content, calls) = self.split.push(t, last);
        if !reasoning.is_empty() {
            out.push(json!({"reasoning_content": reasoning}));
        }
        if !content.is_empty() {
            out.push(json!({"content": content}));
        }
        for c in &calls {
            out.push(json!({"tool_calls": [tool_call_json(reply_id, self.n_calls, c, true)]}));
            self.n_calls += 1;
        }
        out
    }
}

fn stream_events(
    rx: mpsc::UnboundedReceiver<Gen>,
    first: Option<Value>,
    id: String,
    created: u64,
    model: String,
    chat: bool,
    split: Split,
) -> impl Stream<Item = Result<Event, Infallible>> {
    let reply_id = id.clone();
    let chunk = move |delta: Value, finish: Value| -> Value {
        if chat {
            json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})
        } else {
            json!({"id": id, "object": "text_completion", "created": created, "model": model, "choices": [{"index": 0, "text": delta.get("content").cloned().unwrap_or(json!("")), "finish_reason": finish}]})
        }
    };
    let queue: VecDeque<Event> = first.map(|f| Event::default().data(f.to_string())).into_iter().collect();
    let split = StreamSplit { split, n_calls: 0 };
    // state: receiver (None once finished), queued events, chunk builder, the reply splitter
    stream::unfold((Some(rx), queue, chunk, split, reply_id), |(mut rx, mut queue, chunk, mut split, reply_id)| async move {
        loop {
            if let Some(ev) = queue.pop_front() {
                return Some((Ok(ev), (rx, queue, chunk, split, reply_id)));
            }
            let r = rx.as_mut()?;
            match r.recv().await {
                Some(Gen::Text(t)) => {
                    for d in split.deltas(&t, false, &reply_id) {
                        queue.push_back(Event::default().data(chunk(d, Value::Null).to_string()));
                    }
                }
                Some(Gen::Done { finish_reason, prompt_tokens, cached_tokens, completion_tokens, capture, .. }) => {
                    for d in split.deltas("", true, &reply_id) {
                        queue.push_back(Event::default().data(chunk(d, Value::Null).to_string()));
                    }
                    let mut last = chunk(json!({}), json!(finish_for(finish_reason, split.n_calls)));
                    last["usage"] = json!({"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens, "total_tokens": prompt_tokens + completion_tokens,
                                           "prompt_tokens_details": {"cached_tokens": cached_tokens}});
                    if let Some(c) = &capture {
                        last["lb_capture"] = capture_json(c);
                    }
                    queue.push_back(Event::default().data(last.to_string()));
                    queue.push_back(Event::default().data("[DONE]"));
                    rx = None;
                }
                Some(Gen::Error(e)) => {
                    queue.push_back(Event::default().data(json!({"error": {"message": e}}).to_string()));
                    queue.push_back(Event::default().data("[DONE]"));
                    rx = None;
                }
                None => return None,
            }
        }
    })
}

/// What a reply says about its capture: the file and what is in it, or why there is none.
fn capture_json(c: &Result<lb_capture::Written, String>) -> Value {
    match c {
        Ok(w) => json!({
            "path": w.path, "n_tokens": w.n_tokens, "bytes": w.bytes,
            "tensors": w.tensors.iter().map(|(name, shape)| json!({"name": name, "shape": shape})).collect::<Vec<_>>()
        }),
        Err(e) => json!({"error": e}),
    }
}

#[derive(Deserialize)]
struct CaptureReq {
    /// The text to run (tokenised as a plain completion prompt); or give `token_ids`.
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    token_ids: Option<Vec<u32>>,
    capture: lb_capture::Spec,
}

/// `POST /v1/capture`: run a text (or token ids) through the model without generating anything and write the asked-for internal
/// values to a capture file. The reply names the file. One text per call; calls queue behind other requests.
async fn capture(State(st): State<Arc<AppState>>, Json(req): Json<CaptureReq>) -> Response {
    let prompt = match (&req.token_ids, &req.text) {
        (Some(ids), None) if !ids.is_empty() => ids.clone(),
        (None, Some(t)) => match st.codec.encode(t) {
            Ok(p) => p,
            Err(e) => return err(StatusCode::BAD_REQUEST, e.to_string()),
        },
        _ => return err(StatusCode::BAD_REQUEST, "give exactly one of `text` or `token_ids` (not empty)"),
    };
    if req.capture.scope == lb_capture::Scope::Generated {
        return err(StatusCode::BAD_REQUEST, "capture: /v1/capture generates nothing, so scope \"generated\" would be empty; use \"prompt\" or \"all\"");
    }
    let creq = ChatReq { max_tokens: Some(0), capture: Some(req.capture), ..Default::default() };
    let (mut rx, _) = match st.submit(&creq, prompt, None, None, None) {
        Ok(v) => v,
        Err(r) => return r,
    };
    loop {
        match rx.recv().await {
            Some(Gen::Text(_)) => {}
            Some(Gen::Done { prompt_tokens, prefill_s, capture, .. }) => {
                return match capture {
                    Some(Ok(w)) => Json(json!({"object": "lb.capture", "model": st.model_id, "prompt_tokens": prompt_tokens, "prompt_s": prefill_s, "lb_capture": capture_json(&Ok(w))})).into_response(),
                    Some(Err(e)) => err(StatusCode::INTERNAL_SERVER_ERROR, format!("capture: {e}")),
                    None => err(StatusCode::INTERNAL_SERVER_ERROR, "capture: the request ran without one"),
                };
            }
            Some(Gen::Error(e)) => return err(StatusCode::INTERNAL_SERVER_ERROR, e),
            None => return err(StatusCode::INTERNAL_SERVER_ERROR, "worker dropped request"),
        }
    }
}

async fn models(State(st): State<Arc<AppState>>) -> Response {
    if !READY.load(Ordering::Acquire) {
        return (StatusCode::SERVICE_UNAVAILABLE, Json(json!({"error": {"message": "model is warming up", "type": "loading"}}))).into_response();
    }
    Json(json!({"object": "list", "data": [{
        "id": st.model_id, "object": "model", "created": st.started, "owned_by": RUNTIME_NAME,
        "context_length": st.ctx,
        // as llama-server says it: "multimodal" for a model that reads pictures
        "capabilities": if st.eyes.is_some() { json!(["completion", "multimodal"]) } else { json!(["completion"]) },
        "modalities": {"vision": st.eyes.is_some()},
        "lb_capture": st.capture.dir().is_some() && st.capture_ok.load(Ordering::Acquire)
    }]})).into_response()
}

/// False from process start until the model thread has finished its warm-up: the HTTP server is up long before (it starts while the model
/// thread is still running the warm-up sequence), and a request that arrives meanwhile queues behind the warm-up, so `/health` says `loading`
/// (503) until the model can answer at full speed.
static READY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Why the model cannot answer, from the check after a request that failed; `None` again after the next one that works.
static FAULT: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);

/// What a user of the loaded model should know about it in this engine (`/health`, `note`).
static NOTE: std::sync::OnceLock<String> = std::sync::OnceLock::new();

fn set_fault(f: Option<String>) {
    *FAULT.lock().unwrap_or_else(|e| e.into_inner()) = f;
}

async fn health(State(st): State<Arc<AppState>>) -> Response {
    let fault = FAULT.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let (code, word) = health_state(READY.load(Ordering::Acquire), fault.as_deref());
    if code != StatusCode::OK {
        let detail = if word == "loading" { "warming up".to_string() } else { fault.unwrap_or_default() };
        return (code, Json(json!({"status": word, "runtime": RUNTIME_NAME, "model": st.model_id, "detail": detail}))).into_response();
    }
    let mut v = json!({"status": "ok", "runtime": RUNTIME_NAME, "version": env!("CARGO_PKG_VERSION"), "model": st.model_id, "model_loaded": st.model_id, "modalities": {"vision": st.eyes.is_some()}});
    if let Some(n) = NOTE.get() {
        v["note"] = json!(n);
    }
    Json(v).into_response()
}

/// Where the expert calls went since start: how many the GPU residents caught, how many
/// fell through to the CPU, and the wall time each side cost. Cumulative, not per request.
async fn placement_stats(State(st): State<Arc<AppState>>) -> Json<Value> {
    let Some(s) = st.placement.as_ref() else {
        return Json(json!({"placement": "none (not an LFM2 model)"}));
    };
    let t = s.snapshot();
    let mut v = json!({
        "schema": "lemonade-burn.placement.v1",
        "gpu_hits": t.gpu_hits, "cpu_calls": t.cpu_calls, "on_demand": t.on_demand,
        "gpu_hit_rate": t.hit_rate,
        "gpu_s": t.gpu_s, "cpu_s": t.cpu_s, "on_demand_s": t.on_demand_s
    });
    // work-to-weights: hops, fallbacks and host state, when a remote tier is attached
    if let Some(rt) = st.w2w.as_ref() {
        v["w2w"] = rt.status();
    }
    // decode hit / miss / prefetch counters per target-layer type (lb-lfm2 `stage.rs`)
    v["stage"] = s.stage.snapshot();
    // Where a forward pass went, so "what is left to optimise" is read off the server
    // instead of inferred from the token rate.
    if let Some(tm) = st.timings.as_ref() {
        let r2 = |x: f64| (x * 100.0).round() / 100.0;
        for (prefix, s) in [("all", tm.snapshot()), ("decode", tm.decode())] {
            v[format!("{prefix}_passes")] = json!(s.passes);
            v[format!("{prefix}_forward_ms")] = json!(r2(s.forward_ms));
            v[format!("{prefix}_matmul_ms")] = json!(r2(s.matmul_ms));
            v[format!("{prefix}_other_ms")] = json!(r2(s.other_ms));
        }
        // device-resident decode: tokens that took it, their mean ms, and declined ones
        let o = Ordering::Relaxed;
        let n = tm.dd_tokens.load(o);
        v["device_decode_tokens"] = json!(n);
        v["device_decode_ms"] = json!(if n > 0 { r2(tm.dd_ns.load(o) as f64 / 1e6 / n as f64) } else { 0.0 });
        v["device_decode_fallbacks"] = json!(tm.dd_fallbacks.load(o));
    }
    Json(v)
}

async fn get_tunables(State(t): State<Arc<Tunables>>) -> Json<Value> {
    Json(t.describe())
}

/// Change live knobs: `{"name": value, ...}`. All or nothing; a restart-only knob answers
/// 409 with the flag to use, a bad value or unknown name 400, and in either case nothing moved.
async fn post_tunables(State(t): State<Arc<Tunables>>, Json(req): Json<Value>) -> Response {
    let Some(map) = req.as_object() else {
        return err(StatusCode::BAD_REQUEST, "body must be an object of {\"name\": value}");
    };
    if map.is_empty() {
        return err(StatusCode::BAD_REQUEST, "nothing to change (GET /v1/tunables lists the knobs)");
    }
    match t.apply(map) {
        Ok(v) => Json(v).into_response(),
        Err(r) => (StatusCode::from_u16(r.status()).unwrap_or(StatusCode::BAD_REQUEST), Json(json!({"error": {"message": r.message(), "type": "tunable_error"}}))).into_response(),
    }
}

/// The `/v1/tunables` routes, with their own state so they can be served (and tested) apart.
fn tunables_router(t: Arc<Tunables>) -> Router {
    Router::new().route("/v1/tunables", get(get_tunables).post(post_tunables)).with_state(t)
}

async fn topology(State(st): State<Arc<AppState>>) -> Json<Value> {
    Json(json!({
        "schema": "lemonade-burn.topology.v1",
        "runtime": RUNTIME_NAME,
        "nodes": [{"name": "local", "kind": "cpu", "kernel": st.kernel, "threads": st.threads, "layers": "all"}]
    }))
}

/// The libdevice folder shipped with the engine: `cuda-path/` beside the binary, or beside its `bin/` folder
/// (the `<bundle>/{bin,lib,cuda-path}` layout). NVRTC needs `nvvm/libdevice/libdevice.10.bc` to compile any
/// kernel that calls `exp`, and CubeCL only looks at `CUDA_PATH` or a system toolkit, so a host with just the
/// NVIDIA driver could not run the engine without this.
fn bundled_cuda_path(exe: &std::path::Path) -> Option<std::path::PathBuf> {
    let dir = exe.parent()?;
    let mut candidates = vec![dir.join("cuda-path")];
    if let Some(up) = dir.parent() {
        candidates.push(up.join("cuda-path"));
    }
    candidates.into_iter().find(|c| c.join("nvvm/libdevice/libdevice.10.bc").is_file())
}

fn main() -> Result<()> {
    // before any thread starts: an explicit CUDA_PATH wins, then the bundle's own libdevice, then CubeCL's defaults
    if std::env::var_os("CUDA_PATH").is_none() {
        if let Some(p) = std::env::current_exe().ok().and_then(|e| bundled_cuda_path(&e)) {
            std::env::set_var("CUDA_PATH", p);
        }
    }
    if std::env::args().any(|a| a == "--print-card-profile") {
        #[cfg(feature = "gpu")]
        print!("{}", lb_lfm2::card_profile_report());
        #[cfg(not(feature = "gpu"))]
        println!("--print-card-profile needs a build with the gpu feature");
        return Ok(());
    }
    let args = Args::parse();
    if let Some(t) = args.threads {
        rayon::ThreadPoolBuilder::new().num_threads(t).build_global()?;
    }
    let t0 = Instant::now();
    let dev = Device::flex();
    let is_gguf = args.model.extension().map(|e| e.eq_ignore_ascii_case("gguf")).unwrap_or(false);
    // an embedding model (gemma-embedding) gets its own small server: /v1/embeddings, no chat
    #[cfg(feature = "embed")]
    if is_gguf && embed::is_embedding_gguf(&args.model) {
        return embed::serve(&args.model, args.model_id.clone(), &args.host, args.port);
    }
    learned::begin(&args.model, args.ctx, &format!("--gpu={} --gpu-budget-mb={} --whole-layers={}{}", args.gpu, args.gpu_budget_mb, args.whole_layers, if args.mmproj.is_some() { " --mmproj" } else { "" }));
    let (jtx, jrx) = std_mpsc::channel::<Job>();
    let default_max_tokens = Arc::new(AtomicUsize::new(args.default_max_tokens));
    // value captures: off unless LB_CAPTURE_DIR is set; the model thread hands the hub to the decoder
    let hub = Arc::new(lb_capture::Hub::from_env("", ""));
    let capture_ok = Arc::new(std::sync::atomic::AtomicBool::new(false));
    type Loaded = (Arc<TextCodec>, usize, String, &'static str, Option<Arc<lb_lfm2::moe::PlacementStats>>, Option<Arc<lb_lfm2::model::Timings>>, LiveTargets);
    let mut w2w: Option<Arc<lb_lfm2::remote::RemoteTier>> = None;
    // the chat template of the model file, for requests with tools (qwen4exp)
    #[allow(unused_mut)]
    let mut template: Option<Arc<ChatTemplate>> = None;
    // the picture part (qwen4exp or nemochonk with --mmproj)
    #[allow(unused_mut)]
    let mut eyes: Option<Arc<dyn pictures::Eyes>> = None;
    #[cfg(feature = "qwen")]
    let is_qwen = is_gguf && qwen::is_qwen(&args.model);
    #[cfg(not(feature = "qwen"))]
    let is_qwen = false;
    #[cfg(feature = "qwen4")]
    let is_qwen4 = is_gguf && qwen4::is_qwen4(&args.model);
    #[cfg(not(feature = "qwen4"))]
    let is_qwen4 = false;
        #[cfg(feature = "inkling2")]
    let is_inkling2 = is_gguf && inkling2::is_inkling2(&args.model);
    #[cfg(not(feature = "inkling2"))]
    let is_inkling2 = false;
    #[cfg(feature = "deepseek4")]
    let is_deepseek4 = is_gguf && deepseek4::is_deepseek4(&args.model);
    #[cfg(not(feature = "deepseek4"))]
    let is_deepseek4 = false;
    #[cfg(feature = "glimmer-cuda")]
    let is_glimmer = is_gguf && glimmer::is_glimmer(&args.model);
    #[cfg(not(feature = "glimmer-cuda"))]
    let is_glimmer = false;
    #[cfg(feature = "nanochonk")]
    let is_nanochonk = is_gguf && nanochonk::is_nanochonk(&args.model);
    #[cfg(not(feature = "nanochonk"))]
    let is_nanochonk = false;
    anyhow::ensure!(args.mmproj.is_none() || is_qwen4 || is_nanochonk, "--mmproj: only the qwen4exp and nemochonk families read pictures (and the server must be built with them)");
    let (codec, ctx, model_id, kernel, placement, timings, live): Loaded = if is_glimmer {
        #[cfg(feature = "glimmer-cuda")]
        {
            // loaded on the model thread: cubecl gives every OS thread its own stream
            let (ltx, lrx) = std_mpsc::channel();
            let (path, ctx_arg) = (args.model.clone(), args.ctx);
            let (whub, wok) = (hub.clone(), capture_ok.clone());
            std::thread::Builder::new().name("lb-model".into()).spawn(move || match glimmer::load(&path, ctx_arg) {
                Ok((model, codec, ctx, chat_template)) => {
                    let _ = ltx.send(Ok((codec.clone(), ctx, chat_template)));
                    worker(model, codec, jrx, whub, wok)
                }
                Err(e) => {
                    let _ = ltx.send(Err(e.to_string()));
                }
            })?;
            let (codec, ctx, chat_template): (Arc<TextCodec>, usize, String) = lrx.recv()?.map_err(|e| anyhow::anyhow!("muse-glimmer load: {e}"))?;
            template = Some(Arc::new(ChatTemplate::new(&chat_template).map_err(|e| anyhow::anyhow!("the file's chat template: {e}"))?));
            let model_id = args.model_id.clone().unwrap_or_else(|| args.model.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "muse-glimmer".into()));
            let live = LiveTargets { knobs: None, scraper: None, capture: Some(hub.clone()), default_max_tokens: default_max_tokens.clone(), ctx };
            (codec, ctx, model_id, glimmer::KERNEL, None, None, live)
        }
        #[cfg(not(feature = "glimmer-cuda"))]
        unreachable!()
    } else if is_nanochonk {
        #[cfg(feature = "nanochonk")]
        {
            // loaded on the model thread, which alone uses it
            let (ltx, lrx) = std_mpsc::channel();
            let (path, mmproj, ctx_arg) = (args.model.clone(), args.mmproj.clone(), args.ctx);
            let (whub, wok) = (hub.clone(), capture_ok.clone());
            std::thread::Builder::new().name("lb-model".into()).spawn(move || match nanochonk::load(&path, mmproj.as_deref(), ctx_arg) {
                Ok(l) => {
                    let _ = ltx.send(Ok((l.codec.clone(), l.ctx, l.template, l.family, l.kernel, l.eyes)));
                    worker(l.model, l.codec, jrx, whub, wok)
                }
                Err(e) => {
                    let _ = ltx.send(Err(e.to_string()));
                }
            })?;
            let (codec, ctx, source, family, kernel, seeing) = lrx.recv()?.map_err(|e: String| anyhow::anyhow!("nemochonk load: {e}"))?;
            template = nanochonk::compile_template(source.as_deref(), family).map(Arc::new);
            eyes = seeing;
            if ctx > 2048 {
                let _ = NOTE.set("past 2048 tokens the attention layers choose their cells with the model's indexer, which has not been compared with a reference yet (docs/NANOCHONK.md)".into());
            }
            let model_id = args.model_id.clone().unwrap_or_else(|| args.model.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "nemochonk".into()));
            let live = LiveTargets { knobs: None, scraper: None, capture: Some(hub.clone()), default_max_tokens: default_max_tokens.clone(), ctx };
            (codec, ctx, model_id, kernel, None, None, live)
        }
        #[cfg(not(feature = "nanochonk"))]
        unreachable!()
    } else if is_inkling2 {
        #[cfg(feature = "inkling2")]
        {
            // loaded on the model thread: cubecl gives every OS thread its own stream
            let (ltx, lrx) = std_mpsc::channel();
            let (path, ctx_arg) = (args.model.clone(), args.ctx);
            let budget_mb = if args.gpu_budget_mb > 0 { args.gpu_budget_mb as usize } else { 15000 };
            let (whub, wok) = (hub.clone(), capture_ok.clone());
            std::thread::Builder::new().name("lb-model".into()).spawn(move || match inkling2::load(&path, ctx_arg, budget_mb) {
                Ok((model, codec, ctx)) => {
                    let _ = ltx.send(Ok((codec.clone(), ctx)));
                    worker(model, codec, jrx, whub, wok)
                }
                Err(e) => {
                    let _ = ltx.send(Err(e.to_string()));
                }
            })?;
            let (codec, ctx): (Arc<TextCodec>, usize) = lrx.recv()?.map_err(|e| anyhow::anyhow!("inkling2 load: {e}"))?;
            let model_id = args.model_id.clone().unwrap_or_else(|| args.model.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "inkling2".into()));
            let live = LiveTargets { knobs: None, scraper: None, capture: Some(hub.clone()), default_max_tokens: default_max_tokens.clone(), ctx };
            (codec, ctx, model_id, inkling2::KERNEL, None, None, live)
        }
        #[cfg(not(feature = "inkling2"))]
        unreachable!()
    } else if is_deepseek4 {
        #[cfg(feature = "deepseek4")]
        {
            let (ltx, lrx) = std_mpsc::channel();
            let (path, ctx_arg) = (args.model.clone(), args.ctx);
            let (gpu_flag, budget_mb) = (args.gpu, args.gpu_budget_mb as usize);
            let (whub, wok) = (hub.clone(), capture_ok.clone());
            std::thread::Builder::new().name("lb-model".into()).spawn(move || match deepseek4::load(&path, ctx_arg, gpu_flag, budget_mb) {
                Ok((model, codec, ctx)) => {
                    let _ = ltx.send(Ok((codec.clone(), ctx)));
                    worker(model, codec, jrx, whub, wok)
                }
                Err(e) => {
                    let _ = ltx.send(Err(e.to_string()));
                }
            })?;
            let (codec, ctx): (Arc<TextCodec>, usize) = lrx.recv()?.map_err(|e| anyhow::anyhow!("deepseek41 load: {e}"))?;
            let model_id = args.model_id.clone().unwrap_or_else(|| args.model.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "deepseek41".into()));
            let kernel: &'static str = if gpu_flag {
                "deepseek41 multi-GPU CubeCL (batched MoE + lookahead + host Engram)"
            } else {
                "deepseek41 CPU reference (f32 activations, mmap weights)"
            };
            let live = LiveTargets { knobs: None, scraper: None, capture: Some(hub.clone()), default_max_tokens: default_max_tokens.clone(), ctx };
            (codec, ctx, model_id, kernel, None, None, live)
        }
        #[cfg(not(feature = "deepseek4"))]
        unreachable!()
    } else if is_qwen4 {
        #[cfg(feature = "qwen4")]
        {
            // the CPU reference decoder: loaded on the model thread like the qwen35 path
            let (ltx, lrx) = std_mpsc::channel();
            let (path, mmproj, ctx_arg) = (args.model.clone(), args.mmproj.clone(), args.ctx);
            let (gpu_flag, budget_mb) = (args.gpu, args.gpu_budget_mb);
            let (whub, wok) = (hub.clone(), capture_ok.clone());
            std::thread::Builder::new().name("lb-model".into()).spawn(move || match qwen4::load(&path, mmproj.as_deref(), ctx_arg, gpu_flag, budget_mb) {
                Ok((model, codec, ctx, chat_template, eyes)) => {
                    let _ = ltx.send(Ok((codec.clone(), ctx, chat_template, eyes)));
                    worker(model, codec, jrx, whub, wok)
                }
                Err(e) => {
                    let _ = ltx.send(Err(e.to_string()));
                }
            })?;
            type Ready = (Arc<TextCodec>, usize, Option<String>, Option<Arc<dyn pictures::Eyes>>);
            let (codec, ctx, chat_template, seeing): Ready = lrx.recv()?.map_err(|e: String| anyhow::anyhow!("qwen4exp load: {e}"))?;
            eyes = seeing;
            template = qwen4::compile_template(chat_template.as_deref()).map(Arc::new);
            let model_id = args.model_id.clone().unwrap_or_else(|| args.model.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "qwen4exp".into()));
            let kernel: &'static str = if gpu_flag { "qwen4exp device forward (CubeCL), experts cached from the host" } else { "qwen4exp CPU reference (f32 activations, quantised weights from the mmap)" };
            let live = LiveTargets { knobs: None, scraper: None, capture: Some(hub.clone()), default_max_tokens: default_max_tokens.clone(), ctx };
            (codec, ctx, model_id, kernel, None, None, live)
        }
        #[cfg(not(feature = "qwen4"))]
        unreachable!()
    } else if is_qwen {
        #[cfg(feature = "qwen")]
        {
            // the cards are opened and the weights uploaded on the model thread itself: CUDA graphs are recorded on, and replayed from,
            // one OS thread's stream (cubecl gives every thread its own), so the whole pipeline lives on that thread
            // chat history re-renders the previous assistant turn without its think block, so the reusable prefix ends a few tokens before the previous prompt's end
            if std::env::var("LB_PROMPT_CACHE_TAIL").is_err() {
                std::env::set_var("LB_PROMPT_CACHE_TAIL", "8");
            }
            let (ltx, lrx) = std_mpsc::channel();
            let (path, ctx_arg) = (args.model.clone(), args.ctx);
            let (whub, wok) = (hub.clone(), capture_ok.clone());
            std::thread::Builder::new().name("lb-model".into()).spawn(move || match qwen::load(&path, ctx_arg) {
                Ok((model, codec, ctx)) => {
                    let _ = ltx.send(Ok((codec.clone(), ctx)));
                    worker(model, codec, jrx, whub, wok)
                }
                Err(e) => {
                    let _ = ltx.send(Err(e.to_string()));
                }
            })?;
            let (codec, ctx): (Arc<TextCodec>, usize) = lrx.recv()?.map_err(|e| anyhow::anyhow!("qwen35moe load: {e}"))?;
            let model_id = args.model_id.clone().unwrap_or_else(|| args.model.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "qwen35moe".into()));
            let kernel: &'static str = "qwen35moe q5_k/q6_k/q8_0 file-density kernels, CUDA layer pipeline";
            let live = LiveTargets { knobs: None, scraper: None, capture: Some(hub.clone()), default_max_tokens: default_max_tokens.clone(), ctx };
            (codec, ctx, model_id, kernel, None, None, live)
        }
        #[cfg(not(feature = "qwen"))]
        unreachable!()
    } else if is_gguf {
        let mut model = lb_lfm2::Lfm2::load(&args.model, &dev)?;
        let cfg = model.cfg().clone();
        model.store.knobs.set_miss_policy(lb_lfm2::moe::MissPolicy::parse(&args.miss_policy).map_err(|e| anyhow::anyhow!(e))?);
        // Expert VRAM: `LB_EXPERT_VRAM_MIB` overrides `--gpu-budget-mb`; the staging ring
        // (`LB_STAGE=1`, lb-lfm2 `stage.rs`) is carved out of it, so ring-on and ring-off runs
        // hold the same expert bytes on the card.
        let stage_cfg = lb_lfm2::stage::StageCfg::from_env();
        let expert_bytes_max = (0..cfg.n_layer).map(|l| model.w.expert_bytes(l)).max().unwrap_or(0);
        let ring_bytes = stage_cfg.ring_slots(expert_bytes_max) * expert_bytes_max;
        let expert_budget = lb_lfm2::stage::expert_vram_budget(args.gpu_budget_mb * 1_000_000);
        let resident_budget = expert_budget.saturating_sub(ring_bytes);
        // Dynamic expert cache (lb-lfm2 `cache.rs`, engine step E1): on by default when the expert
        // budget is smaller than the model's experts (a card that cannot hold them all), unless
        // `LB_EXPERT_CACHE=0` (the static heat plan) or `--whole-layers`.
        let all_expert_bytes: usize = (0..cfg.n_layer).map(|l| model.w.expert_bytes(l) * cfg.n_expert).sum();
        let cache_on = args.gpu
            && !args.whole_layers
            && match std::env::var("LB_EXPERT_CACHE") {
                Ok(v) => !v.is_empty() && v != "0",
                Err(_) => expert_budget > 0 && expert_budget < all_expert_bytes,
            };
        if stage_cfg.on || std::env::var_os("LB_EXPERT_VRAM_MIB").is_some() {
            eprintln!("expert vram: {:.0} MiB budget = {:.0} MiB static residents + {:.0} MiB staging ring ({:?})", expert_budget as f64 / 1048576.0, resident_budget as f64 / 1048576.0, ring_bytes as f64 / 1048576.0, stage_cfg);
        }
        let mut cache_seed: Vec<(usize, usize)> = Vec::new();
        if cache_on {
            // no static residents: the cache takes the whole expert budget; scrapes only seed it
            if let Some(dir) = &args.placement_from_scrapes {
                cache_seed = lb_lfm2::moe::Histogram::from_path("lfm2", cfg.n_layer, cfg.n_expert, dir)?.heat_order();
            }
            if std::env::var("LB_EXPERT_CACHE_SEED").is_ok_and(|v| v == "0") {
                cache_seed.clear();
            }
        } else if args.whole_layers {
            let bytes: Vec<usize> = (0..cfg.n_layer).map(|l| model.w.expert_bytes(l)).collect();
            model.placement = lb_lfm2::moe::Placement::whole_layers(cfg.n_expert, &bytes, resident_budget);
            eprintln!("placement: {} experts in whole layers ({:.0} MB)", model.placement.n_resident(), model.placement.resident_bytes as f64 / 1e6);
            if args.gpu {
                let n = model.load_residents().map_err(|e| anyhow::anyhow!(e))?;
                eprintln!("uploaded {n} experts ({:.0} MB) to the GPU", model.store.bytes as f64 / 1e6);
            }
        } else if let Some(dir) = &args.placement_from_scrapes {
            let hist = lb_lfm2::moe::Histogram::from_path("lfm2", cfg.n_layer, cfg.n_expert, dir)?;
            let bytes: Vec<usize> = (0..cfg.n_layer).map(|l| model.w.expert_bytes(l)).collect();
            model.placement = lb_lfm2::moe::Placement::plan(&hist, &bytes, resident_budget);
            eprintln!("placement: {} experts planned resident ({:.0} MB) from {}", model.placement.n_resident(), model.placement.resident_bytes as f64 / 1e6, dir.display());
            if args.gpu {
                let n = model.load_residents().map_err(|e| anyhow::anyhow!(e))?;
                eprintln!("uploaded {n} experts ({:.0} MB) to the GPU", model.store.bytes as f64 / 1e6);
            }
        }
        if args.gpu && args.gpu_dense_mb > 0 {
            #[cfg(feature = "gpu")]
            {
                let want = lb_lfm2::dense::DenseStore::candidate_bytes(&model.w);
                let n = model.load_dense(args.gpu_dense_mb * 1_000_000).map_err(|e| anyhow::anyhow!(e))?;
                eprintln!(
                    "dense: {n} matrices resident ({:.0} MB of {:.0} MB available)",
                    model.dense.bytes as f64 / 1e6,
                    want as f64 / 1e6
                );
            }
            #[cfg(not(feature = "gpu"))]
            anyhow::bail!("--gpu-dense-mb needs the `gpu` feature");
        }
        #[cfg(feature = "gpu")]
        if cache_on {
            let n_staging: usize = std::env::var("LB_EXPERT_CACHE_STAGING").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
            let t = Instant::now();
            // seed hottest last: `heat_order` is hottest first, and only what fits is useful
            let (n_slots, bytes) = {
                let eb = (0..cfg.n_layer).map(|l| model.w.expert_bytes(l)).max().unwrap_or(1).max(1);
                let fit = expert_budget / eb;
                let seed: Vec<(usize, usize)> = cache_seed.iter().take(fit).rev().copied().collect();
                model.store.la = lb_lfm2::stage::LookaheadCfg::from_env();
                let la = model.store.la.clone();
                if la.on {
                    eprintln!("look-ahead (E3): {la:?}");
                }
                model.enable_cache_la(expert_budget, n_staging, la.n_landings(), &seed).map_err(|e| anyhow::anyhow!(e))?
            };
            model.knobs().set_dd_host_moe(true);
            eprintln!(
                "expert cache: {n_slots} slots (SLRU), {:.0} MiB device bytes of a {:.0} MiB budget, {n_staging} staging buffers, seeded {} in {:.1}s; LB_DD_HOST_MOE on",
                bytes as f64 / 1048576.0,
                expert_budget as f64 / 1048576.0,
                cache_seed.len().min(n_slots),
                t.elapsed().as_secs_f64()
            );
            if stage_cfg.on {
                eprintln!("expert cache: LB_STAGE ignored (the cache serves every expert; no prefetch in E1)");
            }
        }
        #[cfg(feature = "gpu")]
        if args.gpu && !cache_on {
            let cap = model.enable_stage(stage_cfg.clone()).map_err(|e| anyhow::anyhow!(e))?;
            if cap > 0 {
                eprintln!("stage: ring of {cap} experts on a side stream, {} guesses a layer, min margin {}, keep misses {}", stage_cfg.slots, stage_cfg.min_margin, stage_cfg.keep_misses);
            }
        }
        #[cfg(not(feature = "gpu"))]
        if stage_cfg.on {
            anyhow::bail!("LB_STAGE=1 needs the `gpu` feature");
        }
        #[cfg(feature = "gpu")]
        let in_box = match &args.w2w_placement {
            Some(p) => match model.attach_inbox(p).map_err(|e| anyhow::anyhow!("--w2w-placement {}: {e}", p.display()))? {
                Some(st) => {
                    eprintln!("w2w in-box: {st}");
                    true
                }
                None => false,
            },
            None => false,
        };
        #[cfg(not(feature = "gpu"))]
        let in_box = false;
        if let Some(p) = args.w2w_placement.as_ref().filter(|_| !in_box) {
            let rt = model.attach_remote(p).map_err(|e| anyhow::anyhow!("--w2w-placement {}: {e}", p.display()))?;
            let up = rt.hosts().iter().filter(|h| h.up).count();
            eprintln!("w2w: {} experts placed on {} host(s), {up} up; placement {} is watched", rt.n_placed(), rt.hosts().len(), p.display());
            w2w = Some(rt);
        }
        // a prefill card (LB_PREFILL_CARD=<cuda index>): the leading layers of every device prefill
        // chunk run there (lb-lfm2 device_prefill.rs; LB_DEVICE_PREFILL=1 turns the device prefill on)
        #[cfg(feature = "gpu")]
        if let Some(msg) = model.attach_prefill_card_from_env().map_err(|e| anyhow::anyhow!("prefill card: {e}"))? {
            eprintln!("{msg}");
        }
        let dir = args.model.parent().map(|p| p.to_path_buf()).unwrap_or_else(|| PathBuf::from("."));
        let codec = Arc::new(TextCodec::load_with(&dir.join("tokenizer.json"), cfg.bos, ChatStyle::ChatMl, vec![cfg.eos])?);
        let ctx = args.ctx.min(cfg.n_ctx);
        let model_id = args.model_id.clone().unwrap_or_else(|| args.model.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "lfm2".into()));
        let kernel = model.kernel_name();
        let stats = model.stats.clone();
        let tm = model.timings.clone();
        let live = LiveTargets { knobs: Some(model.knobs()), scraper: Some(model.scraper.clone()), capture: Some(hub.clone()), default_max_tokens: default_max_tokens.clone(), ctx };
        let wc = codec.clone();
        let (whub, wok) = (hub.clone(), capture_ok.clone());
        std::thread::Builder::new().name("lb-model".into()).spawn(move || worker(model, wc, jrx, whub, wok))?;
        (codec, ctx, model_id, kernel, Some(stats), Some(tm), live)
    } else {
        let model = BitNet::load(&args.model, &dev)?;
        let codec = Arc::new(TextCodec::load(&args.model, model.cfg.bos_token_id)?);
        let ctx = args.ctx.min(model.cfg.max_position_embeddings);
        let model_id = args.model_id.clone().unwrap_or_else(|| args.model.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "bitnet".into()));
        let kernel = model.kernel_name();
        let live = LiveTargets { knobs: None, scraper: None, capture: Some(hub.clone()), default_max_tokens: default_max_tokens.clone(), ctx };
        let wc = codec.clone();
        let (whub, wok) = (hub.clone(), capture_ok.clone());
        std::thread::Builder::new().name("lb-model".into()).spawn(move || worker(model, wc, jrx, whub, wok))?;
        (codec, ctx, model_id, kernel, None, None, live)
    };
    let fixed = Tunables::fixed_from_start(
        &args.model.to_string_lossy(),
        args.gpu,
        args.gpu_budget_mb,
        args.gpu_dense_mb,
        args.placement_from_scrapes.as_deref().map(|p| p.to_str().unwrap_or("")),
        ctx,
        rayon::current_num_threads(),
        &model_id,
    );
    let mut fixed = fixed;
    fixed.push(tunables::Fixed {
        name: "capture_dir",
        value: json!(hub.dir().map(|p| p.to_string_lossy().into_owned())),
        ty: "path|null",
        source: "LB_CAPTURE_DIR",
        description: "where value capture files go; unset = capture requests are refused (docs/CAPTURE.md)",
    });
    let tunables = Arc::new(Tunables::new(live, fixed));
    eprintln!(
        "lemonade-burn-server: loaded {} in {:.1}s (kernel {}, {} threads, ctx {ctx})",
        model_id,
        t0.elapsed().as_secs_f64(),
        kernel,
        rayon::current_num_threads()
    );
    let state = Arc::new(AppState {
        model_id,
        ctx,
        default_max_tokens,
        codec,
        template,
        eyes,
        jobs: jtx,
        started: now(),
        kernel,
        threads: rayon::current_num_threads(),
        placement,
        timings,
        w2w,
        capture: hub,
        capture_ok,
    });
    // axum takes 2 MB; a chat request with pictures is larger (what `keep_asked` takes is the limit then)
    let chat_body = axum::extract::DefaultBodyLimit::max(if state.eyes.is_some() { 64 << 20 } else { 2 << 20 });
    let app = Router::new()
        .route("/health", get(health))
        .route("/v1/placement", get(placement_stats))
        .route("/v1/memory", get(|| async { Json(learned::report()) }))
        .route("/v1/health", get(health))
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat).layer::<_, Infallible>(axum::middleware::from_fn(keep_asked)).layer(chat_body))
        .route("/v1/completions", post(completions).layer(axum::middleware::from_fn(keep_asked)))
        .route("/v1/capture", post(capture))
        .route("/api/v1/topology", get(topology))
        .with_state(state)
        .merge(tunables_router(tunables));
    let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build()?;
    rt.block_on(async move {
        let addr = format!("{}:{}", args.host, args.port);
        let listener = tokio::net::TcpListener::bind(&addr).await?;
        eprintln!("lemonade-burn-server: listening on http://{addr}");
        // with the caller's address, for the request record
        axum::serve(listener, app.into_make_service_with_connect_info::<std::net::SocketAddr>())
            .with_graceful_shutdown(async {
                #[cfg(unix)]
                {
                    let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).expect("sigterm handler");
                    tokio::select! { _ = tokio::signal::ctrl_c() => {}, _ = term.recv() => {} }
                }
                #[cfg(not(unix))]
                let _ = tokio::signal::ctrl_c().await;
            })
            .await?;
        Ok(())
    })
}

#[cfg(test)]
mod http_tests {
    //! The routes end to end through the router (no model, no listener).
    use super::*;
    use axum::body::Body;
    use axum::http::Request;
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    fn router() -> (Router, Arc<lb_lfm2::Knobs>) {
        let knobs = Arc::new(lb_lfm2::Knobs::default());
        let scraper = Arc::new(lb_lfm2::moe::Scraper::new(None, "m".into(), "c".into()));
        let live = LiveTargets { knobs: Some(knobs.clone()), scraper: Some(scraper), capture: None, default_max_tokens: Arc::new(AtomicUsize::new(512)), ctx: 2048 };
        let fixed = Tunables::fixed_from_start("/m/x.gguf", true, 14500, 900, None, 2048, 80, "x");
        (tunables_router(Arc::new(Tunables::new(live, fixed))), knobs)
    }

    async fn call(app: &Router, method: &str, body: Option<Value>) -> (u16, Value) {
        let req = match body {
            Some(b) => Request::builder().method(method).uri("/v1/tunables").header("content-type", "application/json").body(Body::from(b.to_string())).unwrap(),
            None => Request::builder().method(method).uri("/v1/tunables").body(Body::empty()).unwrap(),
        };
        let resp = app.clone().oneshot(req).await.unwrap();
        let status = resp.status().as_u16();
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        (status, serde_json::from_slice(&bytes).unwrap_or(Value::Null))
    }

    #[tokio::test]
    async fn get_lists_and_post_changes_live_knobs() {
        let (app, knobs) = router();
        let (status, v) = call(&app, "GET", None).await;
        assert_eq!(status, 200);
        let names: Vec<&str> = v["tunables"].as_array().unwrap().iter().map(|e| e["name"].as_str().unwrap()).collect();
        assert!(names.contains(&"miss_policy") && names.contains(&"gpu_budget_mb") && names.contains(&"batch_miss"), "{names:?}");

        let (status, v) = call(&app, "POST", Some(json!({"miss_policy": "on-demand", "batch_miss": false}))).await;
        assert_eq!(status, 200, "{v}");
        assert_eq!(v["applied"]["miss_policy"], "on-demand");
        assert_eq!(knobs.miss_policy(), lb_lfm2::moe::MissPolicy::OnDemand);
        assert!(!knobs.batch_miss());
        let (_, v) = call(&app, "GET", None).await;
        let e = v["tunables"].as_array().unwrap().iter().find(|e| e["name"] == "miss_policy").unwrap();
        assert_eq!(e["value"], "on-demand");
    }

    #[tokio::test]
    async fn post_refuses_restart_only_with_409_and_the_flag() {
        let (app, knobs) = router();
        let (status, v) = call(&app, "POST", Some(json!({"gpu_budget_mb": 3200, "miss_policy": "on-demand"}))).await;
        assert_eq!(status, 409, "{v}");
        assert!(v["error"]["message"].as_str().unwrap().contains("--gpu-budget-mb"), "{v}");
        assert_eq!(knobs.miss_policy(), lb_lfm2::moe::MissPolicy::Cpu, "nothing in a refused post is applied");
        let (status, _) = call(&app, "POST", Some(json!({"no_such_knob": 1}))).await;
        assert_eq!(status, 400);
        let (status, _) = call(&app, "POST", Some(json!({}))).await;
        assert_eq!(status, 400);
        let (status, _) = call(&app, "POST", Some(json!([1, 2]))).await;
        assert_eq!(status, 400);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn bundled_cuda_path_finds_libdevice_beside_the_binary_or_its_bin_folder() {
        let root = std::env::temp_dir().join(format!("lb-cuda-path-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let bin = root.join("bin");
        std::fs::create_dir_all(&bin).unwrap();
        let exe = bin.join("lemonade-burn-server");
        assert_eq!(bundled_cuda_path(&exe), None, "no libdevice anywhere");
        // an empty cuda-path folder is not enough
        std::fs::create_dir_all(root.join("cuda-path/nvvm")).unwrap();
        assert_eq!(bundled_cuda_path(&exe), None);
        std::fs::create_dir_all(root.join("cuda-path/nvvm/libdevice")).unwrap();
        std::fs::write(root.join("cuda-path/nvvm/libdevice/libdevice.10.bc"), b"x").unwrap();
        assert_eq!(bundled_cuda_path(&exe), Some(root.join("cuda-path")), "<bundle>/{{bin,cuda-path}}");
        std::fs::create_dir_all(bin.join("cuda-path/nvvm/libdevice")).unwrap();
        std::fs::write(bin.join("cuda-path/nvvm/libdevice/libdevice.10.bc"), b"x").unwrap();
        assert_eq!(bundled_cuda_path(&exe), Some(bin.join("cuda-path")), "beside the binary wins");
        std::fs::remove_dir_all(&root).unwrap();
    }

    struct Fake {
        discards: AtomicUsize,
    }
    impl Decoder for Fake {
        type Cache = ();
        fn new_cache(&self) {}
        fn forward(&self, _: &[u32], _: &mut (), _: bool) -> Tensor<2> {
            unimplemented!()
        }
        fn max_context(&self) -> usize {
            0
        }
        fn bos(&self) -> u32 {
            0
        }
        fn kernel_name(&self) -> &'static str {
            "fake"
        }
        type Checkpoint = ();
        fn discard_request(&self) {
            self.discards.fetch_add(1, Ordering::SeqCst);
        }
    }

    /// A decoder whose card is a list of tokens: the next token depends on every one of them. A checkpoint is the list, so it is the whole
    /// state. A cache that does not belong to what the card holds is caught.
    #[derive(Default)]
    struct Toy {
        card: std::cell::RefCell<Vec<u32>>,
        ran: AtomicUsize,
    }
    const TOY_VOCAB: u32 = 50;
    impl Decoder for Toy {
        type Cache = usize;
        fn new_cache(&self) -> usize {
            0
        }
        fn forward(&self, tokens: &[u32], cache: &mut usize, all: bool) -> Tensor<2> {
            Tensor::from_data(burn::tensor::TensorData::new(self.forward_vec(tokens, cache, all), [1, TOY_VOCAB as usize]), &Device::flex())
        }
        fn forward_vec(&self, tokens: &[u32], cache: &mut usize, _: bool) -> Vec<f32> {
            let mut card = self.card.borrow_mut();
            if *cache == 0 {
                card.clear();
            }
            assert_eq!(card.len(), *cache, "another conversation is on the card");
            card.extend(tokens);
            *cache = card.len();
            self.ran.fetch_add(tokens.len(), Ordering::SeqCst);
            let h = card.iter().fold(0xCBF2_9CE4_8422_2325u64, |h, &t| (h ^ t as u64).wrapping_mul(0x0000_0100_0000_01B3));
            (0..TOY_VOCAB).map(|i| if i as u64 == (h >> 20) % TOY_VOCAB as u64 { 1.0 } else { 0.0 }).collect()
        }
        fn max_context(&self) -> usize {
            1 << 20
        }
        fn bos(&self) -> u32 {
            0
        }
        fn kernel_name(&self) -> &'static str {
            "toy"
        }
        type Checkpoint = Vec<u32>;
        fn checkpoint(&self, cache: &mut usize, _: Option<&Vec<u32>>) -> Option<Vec<u32>> {
            Some(self.card.borrow()[..*cache].to_vec())
        }
        fn rewind(&self, cache: &mut usize, cp: &Vec<u32>) -> bool {
            *self.card.borrow_mut() = cp.clone();
            *cache = cp.len();
            true
        }
        fn checkpoint_bytes(&self, cp: &Vec<u32>) -> usize {
            cp.len() * 4
        }
        fn whole_checkpoints(&self) -> bool {
            true
        }
    }

    fn toy_codec() -> TextCodec {
        let vocab = (0..TOY_VOCAB).map(|i| (format!("w{i}"), i)).collect();
        let words = tokenizers::models::wordlevel::WordLevel::builder().vocab(vocab).unk_token("w0".into()).build().unwrap();
        TextCodec { tok: tokenizers::Tokenizer::new(words), bos: 0, style: ChatStyle::ChatMl, stops: vec![] }
    }

    /// One request, as `worker` runs it: (the answer, tokens of the prompt that did not have to run).
    fn ask(m: &Toy, c: &TextCodec, live: &mut Option<Session<Toy>>, shelf: &mut kept::Shelf<Vec<u32>>, prompt: &[u32], n: usize) -> (String, usize) {
        let (tx, mut rx) = mpsc::unbounded_channel();
        let job = Job { prompt: prompt.to_vec(), looks: vec![], max_tokens: n, params: SamplingParams::default(), stop: vec![], capture: None, guide: None, thought: None, tx, asked: None, told: Default::default() };
        let hub = lb_capture::Hub::new(None, 0, "toy", "toy");
        *live = run_job(m, c, &job, live.take(), shelf, &hub, None);
        let (mut text, mut kept) = (String::new(), 0);
        while let Ok(g) = rx.try_recv() {
            match g {
                Gen::Text(t) => text.push_str(&t),
                Gen::Done { cached_tokens, .. } => kept = cached_tokens,
                Gen::Error(e) => panic!("{e}"),
            }
        }
        (text, kept)
    }

    fn words(seed: u32, n: usize) -> Vec<u32> {
        (0..n as u32).map(|i| (seed.wrapping_add(i).wrapping_mul(0x9E37_79B1) >> 13) % TOY_VOCAB).collect()
    }

    #[test]
    fn chats_that_take_turns_answer_as_if_each_were_alone() {
        let (m, c) = (Toy::default(), toy_codec());
        let (mut live, mut shelf) = (None, kept::Shelf::default());
        // four chats: two with the same long instructions, one of its own, one always new and short (a health check)
        let start = words(1, 900);
        let mut chats: Vec<Vec<u32>> = vec![start.clone(), start, words(7_000, 400), Vec::new()];
        let mut from_start = 0;
        let mut r = 12345u32;
        for turn in 0..60u32 {
            r = r.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let who = (r >> 16) as usize % 4;
            let short = words(90_000 + turn, 30);
            let prompt = if who == 3 {
                short
            } else {
                let more = words(50_000 + turn, 20 + (r >> 8) as usize % 60);
                chats[who].extend(more);
                chats[who].clone()
            };
            let n = 1 + (r >> 4) as usize % 90;
            let (text, _) = ask(&m, &c, &mut live, &mut shelf, &prompt, n);
            let alone = Toy::default();
            let (want, _) = ask(&alone, &c, &mut None, &mut kept::Shelf::default(), &prompt, n);
            assert_eq!(text, want, "turn {turn}, chat {who}");
            from_start += alone.ran.load(Ordering::SeqCst);
            // the next turn's history: the answer as it was given, or (every third time) written differently
            if who < 3 {
                let words_said: Vec<u32> = m.card.borrow()[prompt.len()..].to_vec();
                chats[who].extend(if turn % 3 == 0 { words(80_000 + turn, words_said.len()) } else { words_said });
            }
        }
        let ran = m.ran.load(Ordering::SeqCst);
        assert!(ran * 5 < from_start, "{ran} tokens ran, {from_start} without the kept states");
    }

    /// Request the answer with a limit on its thought.
    fn ask_capped(c: &TextCodec, prompt: &[u32], n: usize, thought: Option<ThoughtCap>) -> String {
        let (tx, mut rx) = mpsc::unbounded_channel();
        let job = Job { prompt: prompt.to_vec(), looks: vec![], max_tokens: n, params: SamplingParams::default(), stop: vec![], capture: None, guide: None, thought, tx, asked: None, told: Default::default() };
        run_job(&Toy::default(), c, &job, None, &mut kept::Shelf::default(), &lb_capture::Hub::new(None, 0, "toy", "toy"), None);
        let mut text = String::new();
        while let Ok(g) = rx.try_recv() {
            if let Gen::Text(t) = g {
                text.push_str(&t);
            }
        }
        text
    }

    #[test]
    fn a_thought_ends_at_its_limit_and_the_answer_goes_on_from_there() {
        // two words of their own for the tags: no random reply uses them by chance (the toy knows 50 words)
        let vocab = (0..TOY_VOCAB).map(|i| (format!("w{i}"), i)).chain([("<think>".to_string(), 60), ("</think>".to_string(), 61)]).collect();
        let words_of = tokenizers::models::wordlevel::WordLevel::builder().vocab(vocab).unk_token("w0".into()).build().unwrap();
        let c = TextCodec { tok: tokenizers::Tokenizer::new(words_of), bos: 0, style: ChatStyle::ChatMl, stops: vec![] };
        let ids = |s: &str| -> Vec<u32> { s.split_whitespace().map(|w| c.tok.token_to_id(w).unwrap()).collect() };
        let prompt = words(5, 40);
        let cap = |most, opened| Some(ThoughtCap { most, opened, close: vec![3, 61] });
        let free = ids(&ask_capped(&c, &prompt, 60, None));
        assert_eq!(free.len(), 60);
        let got = ids(&ask_capped(&c, &prompt, 60, cap(10, true)));
        assert_eq!((got.len(), &got[..10], &got[10..12]), (60, &free[..10], &[3, 61][..]));
        // the model has read the closing tokens: the rest is what it says after them
        let after = [&prompt[..], &got[..12]].concat();
        assert_eq!(got[12..], ids(&ask_capped(&c, &after, 48, None)));
        // a reply that does not think is left alone, and so is one that ends before the limit
        assert_eq!(ids(&ask_capped(&c, &prompt, 60, cap(10, false))), free);
        assert_eq!(ids(&ask_capped(&c, &prompt, 60, cap(70, true))), free);
    }

    #[test]
    fn the_limit_of_a_thought_comes_from_the_request_and_then_from_the_server() {
        assert_eq!(thought_limit(Some(300), Some(1000), 512), Some(300));
        assert_eq!(thought_limit(Some(-1), Some(1000), 512), None);
        assert_eq!(thought_limit(None, None, 512), None);
        assert_eq!(thought_limit(None, Some(1000), 4000), Some(1000));
        assert_eq!(thought_limit(None, Some(1000), 400), Some(300), "a quarter of the room stays for the answer");
    }

    #[test]
    fn a_health_check_between_two_turns_costs_the_chat_nothing() {
        let (m, c) = (Toy::default(), toy_codec());
        let (mut live, mut shelf) = (None, kept::Shelf::default());
        let mut chat = words(1, 3000);
        assert_eq!(ask(&m, &c, &mut live, &mut shelf, &chat, 5).1, 0);
        assert_eq!(ask(&m, &c, &mut live, &mut shelf, &words(9_000, 30), 5).1, 0);
        chat.extend(words(4_000, 40));
        assert_eq!(ask(&m, &c, &mut live, &mut shelf, &chat, 5).1, 3000);
    }

    /// A decoder whose card can be full: then every pass panics, as an allocation that fails does.
    struct Full {
        full: std::cell::Cell<bool>,
        /// whether giving the spare buffers back is enough
        frees: bool,
        longest: AtomicUsize,
    }
    impl Decoder for Full {
        type Cache = ();
        fn new_cache(&self) {}
        fn forward(&self, _: &[u32], _: &mut (), _: bool) -> Tensor<2> {
            unimplemented!()
        }
        fn forward_vec(&self, t: &[u32], _: &mut (), _: bool) -> Vec<f32> {
            self.longest.fetch_max(t.len(), Ordering::SeqCst);
            assert!(!self.full.get(), "out of memory");
            vec![0.0]
        }
        fn recover(&self) {
            if self.frees {
                self.full.set(false);
            }
        }
        fn max_context(&self) -> usize {
            4096
        }
        fn bos(&self) -> u32 {
            0
        }
        fn kernel_name(&self) -> &'static str {
            "full"
        }
        type Checkpoint = ();
    }

    #[test]
    fn health_tells_of_a_model_that_can_no_longer_answer() {
        let m = |full, frees| Full { full: std::cell::Cell::new(full), frees, longest: AtomicUsize::new(0) };
        // the card stays full: the fault is named, and /health is not ok
        let f = still_works(&m(true, false), 9000).unwrap_err();
        assert!(f.contains("out of memory"), "{f}");
        assert_eq!(health_state(true, Some(&f)).0, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(health_state(true, Some(&f)).1, "error");
        // the spare buffers were what filled it; or one request was at fault: both go on
        assert_eq!(still_works(&m(true, true), 9000), Ok(()));
        let one = m(false, false);
        assert_eq!(still_works(&one, 9000), Ok(()));
        // tried with as much as the request had, but not longer than a large batch
        assert_eq!(one.longest.load(Ordering::SeqCst), 2048);
        assert_eq!(health_state(true, None), (StatusCode::OK, "ok"));
        assert_eq!(health_state(false, None), (StatusCode::SERVICE_UNAVAILABLE, "loading"));
    }

    #[test]
    fn request_state_is_discarded_on_every_exit() {
        let m = Fake { discards: AtomicUsize::new(0) };
        assert!(guarded(&m, || {}).is_ok()); // normal / early return (client gone)
        assert_eq!(m.discards.load(Ordering::SeqCst), 1);
        let r = guarded(&m, || panic!("boom")); // generation panic is caught, state still dropped
        assert!(r.is_err());
        assert_eq!(m.discards.load(Ordering::SeqCst), 2);
    }
}

#[cfg(test)]
mod think_tests {
    use super::*;

    fn run(start_in_reasoning: bool, chunks: &[&str]) -> (String, String) {
        let mut sp = ThinkSplit::new(start_in_reasoning);
        let (mut r, mut c) = (String::new(), String::new());
        for ch in chunks {
            let (a, b) = sp.push(ch, false);
            r += &a;
            c += &b;
        }
        let (a, b) = sp.push("", true);
        (r + &a, c + &b)
    }

    #[test]
    fn open_block_splits_at_close_tag_even_across_chunks() {
        let (r, c) = run(true, &["Here's a th", "inking <", "/thi", "nk>\n\n", "391"]);
        assert_eq!((r.as_str(), c.as_str()), ("Here's a thinking ", "391"));
    }

    #[test]
    fn whitespace_after_close_tag_is_dropped_across_chunks() {
        let (r, c) = run(true, &["think", "</think>", "\n", "\n", "```rust\nfn x() {}\n```"]);
        assert_eq!((r.as_str(), c.as_str()), ("think", "```rust\nfn x() {}\n```"));
    }

    #[test]
    fn closed_block_is_all_content() {
        let (r, c) = run(false, &["fn main() {", " let a = x < y; }"]);
        assert_eq!((r.as_str(), c.as_str()), ("", "fn main() { let a = x < y; }"));
    }

    #[test]
    fn closed_block_reply_that_opens_its_own_think_is_split() {
        let (r, c) = run(false, &["<th", "ink>\nhmm</think>\n\nanswer"]);
        assert_eq!((r.as_str(), c.as_str()), ("hmm", "answer"));
    }

    #[test]
    fn unfinished_reasoning_is_flushed_as_reasoning() {
        let (r, c) = run(true, &["still thinking <"]);
        assert_eq!((r.as_str(), c.as_str()), ("still thinking <", ""));
    }

    #[test]
    fn thinking_switches() {
        let req = |j: Value| -> ChatReq { serde_json::from_value(j).unwrap() };
        assert!(!thinking_on(&req(json!({"messages": []}))));
        assert!(thinking_on(&req(json!({"chat_template_kwargs": {"enable_thinking": true}}))));
        assert!(!thinking_on(&req(json!({"chat_template_kwargs": {"enable_thinking": false}, "reasoning_budget": -1}))));
        assert!(!thinking_on(&req(json!({"reasoning_budget": 0}))));
        assert!(thinking_on(&req(json!({"reasoning_budget": -1}))));
        assert!(thinking_on(&req(json!({"reasoning_effort": "high"}))));
        assert!(!thinking_on(&req(json!({"reasoning_effort": "none"}))));
    }
}

#[cfg(test)]
mod tool_tests {
    //! Tool calls through the chat route: the real handler, request struct, template and reply code, with a tokenizer that
    //! writes one token a byte and a worker thread that answers with fixed text (no model).
    use super::*;
    use axum::body::Body;
    use axum::http::Request;
    use http_body_util::BodyExt;
    use serde::Deserialize;
    use std::sync::Mutex;
    use tower::ServiceExt;

    const TEMPLATE: &str = include_str!("../tests/data/qwen4-chat-template.jinja");
    const CASES: &str = include_str!("../tests/data/qwen4_chat_cases.json");
    const MISTRAL_TEMPLATE: &str = include_str!("../tests/data/nanochonk-chat-template.jinja");
    const MISTRAL_CASES: &str = include_str!("../tests/data/nanochonk_chat_cases.json");

    /// A case of `scripts/qwen4/chat_cases.py`; the request keeps its key order.
    #[derive(Deserialize)]
    struct Case {
        name: String,
        request: minijinja::Value,
        expected: Option<String>,
        error: Option<String>,
    }

    /// One token a byte: a decode gives the prompt text back.
    fn byte_codec(style: ChatStyle) -> Arc<TextCodec> {
        let mut chars: Vec<char> = tokenizers::pre_tokenizers::byte_level::ByteLevel::alphabet().into_iter().collect();
        chars.sort();
        let vocab: serde_json::Map<String, Value> = chars.iter().enumerate().map(|(i, c)| (c.to_string(), json!(i))).collect();
        let byte_level = json!({"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false});
        let file = json!({
            "version": "1.0", "truncation": null, "padding": null, "added_tokens": [], "normalizer": null, "post_processor": null,
            "pre_tokenizer": byte_level, "decoder": byte_level,
            "model": {"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null, "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false, "ignore_merges": false, "vocab": vocab, "merges": []}
        });
        let mut tok: tokenizers::Tokenizer = file.to_string().parse().unwrap();
        if style == ChatStyle::Glimmer {
            tok.add_special_tokens(["<|start|>", "<|message|>", "<|eom|>", "<|eot|>"].map(|t| tokenizers::AddedToken::from(t, true))).unwrap();
        }
        Arc::new(TextCodec { tok, bos: 0, style, stops: vec![] })
    }

    /// The chat route over a worker that records each prompt (as text) and answers with the chunks of `reply`.
    struct Rig {
        app: Router,
        prompts: Arc<Mutex<Vec<String>>>,
        reply: Arc<Mutex<Vec<String>>>,
        /// What each job carried as "the request as received".
        asked: Arc<Mutex<Vec<Option<Arc<Received>>>>>,
    }

    fn rig(style: ChatStyle, template: bool) -> Rig {
        rig_with(byte_codec(style), style, template, None)
    }

    fn rig_with(codec: Arc<TextCodec>, style: ChatStyle, template: bool, eyes: Option<Arc<dyn pictures::Eyes>>) -> Rig {
        let (jtx, jrx) = std_mpsc::channel::<Job>();
        let prompts = Arc::new(Mutex::new(Vec::new()));
        let reply = Arc::new(Mutex::new(Vec::<String>::new()));
        let asked = Arc::new(Mutex::new(Vec::new()));
        let (wc, wp, wr, wa) = (codec.clone(), prompts.clone(), reply.clone(), asked.clone());
        std::thread::spawn(move || {
            while let Ok(job) = jrx.recv() {
                wa.lock().unwrap().push(job.asked.clone());
                wp.lock().unwrap().push(wc.tok.decode(&job.prompt, false).unwrap());
                let chunks = wr.lock().unwrap().clone();
                for c in &chunks {
                    let _ = job.tx.send(Gen::Text(c.clone()));
                }
                let _ = job.tx.send(Gen::Done { finish_reason: "stop", prompt_tokens: job.prompt.len(), cached_tokens: 0, completion_tokens: chunks.len(), prefill_s: 0.0, decode_s: 0.0, saved: saved::Used::default(), capture: None });
            }
        });
        let state = Arc::new(AppState {
            model_id: "m".into(),
            ctx: 1 << 20,
            default_max_tokens: Arc::new(AtomicUsize::new(64)),
            codec,
            template: template.then(|| {
                Arc::new(match style {
                    ChatStyle::MistralV15 => ChatTemplate::for_family(MISTRAL_TEMPLATE, chat_template::Family::MistralV15 { bos: "<s>".into(), eos: "</s>".into() }),
                    ChatStyle::Glimmer => ChatTemplate::new(include_str!("../tests/data/glimmer-chat-template.jinja")),
                    _ => ChatTemplate::new(TEMPLATE),
                }.unwrap())
            }),
            eyes,
            jobs: jtx,
            started: 0,
            kernel: "none",
            threads: 1,
            placement: None,
            w2w: None,
            timings: None,
            capture: Arc::new(lb_capture::Hub::from_env("", "")),
            capture_ok: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        });
        // the route as the server mounts it: with the layer that keeps the request as received
        Rig { app: Router::new().route("/v1/chat/completions", post(chat).layer(axum::middleware::from_fn(keep_asked))).with_state(state), prompts, reply, asked }
    }

    impl Rig {
        fn answer(&self, chunks: &[&str]) {
            *self.reply.lock().unwrap() = chunks.iter().map(|c| c.to_string()).collect();
        }
        fn last_prompt(&self) -> String {
            self.prompts.lock().unwrap().last().cloned().unwrap_or_default()
        }
        /// POST a request body; the status and the body (JSON, or the text of an event stream).
        async fn post(&self, body: String) -> (u16, String) {
            let req = Request::builder().method("POST").uri("/v1/chat/completions").header("content-type", "application/json").body(Body::from(body)).unwrap();
            let resp = self.app.clone().oneshot(req).await.unwrap();
            let status = resp.status().as_u16();
            let bytes = resp.into_body().collect().await.unwrap().to_bytes();
            (status, String::from_utf8(bytes.to_vec()).unwrap())
        }
        async fn ask(&self, body: Value) -> (u16, Value) {
            let (status, text) = self.post(body.to_string()).await;
            (status, serde_json::from_str(&text).unwrap_or(Value::Null))
        }
        /// A streamed request: the `data:` payloads in order.
        async fn stream(&self, mut body: Value) -> Vec<String> {
            body["stream"] = json!(true);
            let (status, text) = self.post(body.to_string()).await;
            assert_eq!(status, 200, "{text}");
            text.lines().filter_map(|l| l.strip_prefix("data: ")).map(String::from).collect()
        }
    }

    fn tools() -> Value {
        json!([
            {"type": "function", "function": {"name": "get_weather", "description": "Weather in a city for one day.", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "day": {"type": "string"}}, "required": ["city", "day"]}}},
            {"type": "function", "function": {"name": "find_files", "description": "Find files.", "parameters": {"type": "object", "properties": {"folder": {"type": "string"}, "pattern": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["folder", "pattern"]}}}
        ])
    }

    fn body(extra: Value) -> Value {
        let mut b = json!({"messages": [{"role": "user", "content": "Weather in Oslo on 2026-12-24?"}], "tools": tools(), "enable_thinking": false});
        for (k, v) in extra.as_object().unwrap() {
            b[k] = v.clone();
        }
        b
    }

    const CALL: &str = "<tool_call>\n<function=get_weather>\n<parameter=city>\nOslo\n</parameter>\n<parameter=day>\n2026-12-24\n</parameter>\n</function>\n</tool_call>";
    const CALL2: &str = "<tool_call>\n<function=find_files>\n<parameter=folder>\n/srv/logs\n</parameter>\n<parameter=pattern>\n*.log\n</parameter>\n<parameter=limit>\n20\n</parameter>\n</function>\n</tool_call>";

    /// Every case of the jinja2 reference through the route: the prompt the worker gets is the jinja2 render (requests without
    /// tools take the built-in prompt, the others the file's template), and what the template refuses is a 400 with its message.
    #[tokio::test]
    async fn the_route_writes_the_prompts_jinja2_writes() {
        let r = rig(ChatStyle::Qwen4, true);
        let cases: Vec<Case> = serde_json::from_str(CASES).unwrap();
        assert_eq!(cases.len(), 31);
        let (mut plain, mut refused) = (0, 0);
        for c in &cases {
            let sent = serde_json::to_string(&c.request).unwrap();
            let req: ChatReq = serde_json::from_str(&sent).unwrap();
            let msgs: Vec<Value> = req.messages.iter().map(|m| serde_json::to_value(m).unwrap()).collect();
            plain += !uses_tools(&req, &msgs) as usize;
            let before = r.prompts.lock().unwrap().len();
            let (status, text) = r.post(sent).await;
            // the template leaves pictures out (`chat_template.rs` holds it to that); the route does not get that far with one
            if c.name == "media_parts_left_out" {
                assert!(status == 400 && r.prompts.lock().unwrap().len() == before, "case {}: {text}", c.name);
                continue;
            }
            match (&c.expected, &c.error) {
                (Some(want), _) => {
                    assert_eq!(status, 200, "case {}: {text}", c.name);
                    assert_eq!(&r.last_prompt(), want, "case {}", c.name);
                }
                (None, Some(why)) => {
                    assert_eq!(status, 400, "case {}", c.name);
                    assert_eq!(serde_json::from_str::<Value>(&text).unwrap()["error"]["message"], json!(why), "case {}", c.name);
                    assert_eq!(r.prompts.lock().unwrap().len(), before, "case {}: nothing may reach the model", c.name);
                    refused += 1;
                }
                (None, None) => panic!("case {}", c.name),
            }
        }
        assert_eq!((plain, refused), (4, 1), "the four cases without tools take the built-in prompt");
        // an empty tools list is no tools; a tool result alone, or asking for a call, is enough to need the template
        let needs = |body: Value| {
            let req: ChatReq = serde_json::from_value(body).unwrap();
            let msgs: Vec<Value> = req.messages.iter().map(|m| serde_json::to_value(m).unwrap()).collect();
            uses_tools(&req, &msgs)
        };
        assert!(!needs(json!({"messages": [{"role": "user", "content": "hi"}], "tools": [], "tool_choice": "auto"})));
        assert!(!needs(json!({"messages": [{"role": "assistant", "content": "x", "tool_calls": null}], "tools": null, "tool_choice": "none"})));
        assert!(needs(json!({"messages": [{"role": "tool", "content": "42"}]})));
        assert!(needs(json!({"messages": [{"role": "assistant", "tool_calls": [{"function": {"name": "f", "arguments": "{}"}}]}]})));
        assert!(needs(json!({"messages": [{"role": "user", "content": "hi"}], "tool_choice": "required"})));
        assert!(needs(json!({"messages": [{"role": "user", "content": "hi"}], "tools": "x"})));
    }

    /// Eyes that take any file: its first byte says how many cells it has.
    struct Fake;
    struct FakeLook(u32);
    impl pictures::Look for FakeLook {
        fn ids(&self) -> Vec<u32> {
            // the byte codec's '#'
            vec![2; self.0 as usize]
        }
        fn see(&self) -> Result<(), String> {
            Ok(())
        }
    }
    impl pictures::Eyes for Fake {
        fn pad(&self) -> u32 {
            300
        }
        fn take(&self, file: &[u8]) -> Result<Arc<dyn pictures::Look>, String> {
            if file[0] == 0 { Err("broken picture".into()) } else { Ok(Arc::new(FakeLook(file[0] as u32))) }
        }
        fn max_bytes(&self) -> usize {
            100
        }
        fn most(&self) -> usize {
            2
        }
    }

    #[tokio::test]
    async fn pictures_take_their_place_in_the_prompt() {
        let codec = |pad: bool| {
            let mut c = Arc::into_inner(byte_codec(ChatStyle::Qwen4)).unwrap();
            if pad {
                // ids go on after the 256 bytes: fill up to 300
                let fill: Vec<_> = (256..300).map(|i| tokenizers::AddedToken::from(format!("<|fill{i}|>"), true)).chain([tokenizers::AddedToken::from("<|image_pad|>", true)]).collect();
                c.tok.add_special_tokens(fill).unwrap();
                assert_eq!(c.tok.token_to_id("<|image_pad|>"), Some(300));
            }
            Arc::new(c)
        };
        let pic = |data: &str| json!({"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{data}")}});
        let ask = |parts: Value| json!({"messages": [{"role": "user", "content": parts}], "enable_thinking": false});
        let r = rig_with(codec(true), ChatStyle::Qwen4, true, Some(Arc::new(Fake)));
        // AwAA = 3, BQAA = 5, AAAA = 0
        let (st, v) = r.ask(ask(json!([{"type": "text", "text": "A"}, pic("AwAA"), {"type": "text", "text": "B"}, pic("BQAA"), {"type": "text", "text": "C"}]))).await;
        assert_eq!(st, 200, "{v}");
        assert!(r.asked.lock().unwrap().last().unwrap().is_none(), "a request with pictures leaves no record");
        // the prompt is that of the same words with the cells written out
        let got = r.last_prompt();
        assert_eq!(r.ask(ask(json!("A<|vision_start|>###<|vision_end|>B<|vision_start|>#####<|vision_end|>C"))).await.0, 200);
        assert_eq!(got, r.last_prompt());
        for (parts, why) in [
            (json!([pic("AAAA")]), "broken picture"),
            (json!([pic("AwAA"), pic("AwAA"), pic("AwAA")]), "at most 2"),
            (json!([pic("%%%")]), "base64"),
            (json!([{"type": "image_url", "image_url": {"url": "https://example.org/a.png"}}]), "does not fetch"),
            (json!([{"type": "text", "text": "<|image_pad|>"}, pic("AwAA")]), "must not contain"),
        ] {
            let (st, v) = r.ask(ask(parts)).await;
            assert!(st == 400 && v["error"]["message"].as_str().unwrap().contains(why), "{st} {v}");
        }
        // with tools too
        let mut b = ask(json!([pic("AwAA"), {"type": "text", "text": "A"}]));
        b["tools"] = tools();
        let (st, v) = r.ask(b).await;
        assert!(st == 200 && r.last_prompt().contains("<|im_start|>user\n<|vision_start|>###<|vision_end|>A<|im_end|>"), "{st} {v}");
        // without a picture part: refused, and text parts alone are what they were
        let r = rig(ChatStyle::Qwen4, true);
        let (st, v) = r.ask(ask(json!([{"type": "text", "text": "A"}, pic("AwAA")]))).await;
        assert!(st == 400 && v["error"]["message"].as_str().unwrap().contains("--mmproj"), "{st} {v}");
        assert_eq!(r.ask(ask(json!([{"type": "text", "text": "A"}]))).await.0, 200);
    }

    #[tokio::test]
    async fn a_call_comes_back_as_tool_calls() {
        let r = rig(ChatStyle::Qwen4, true);
        // thinking on: reasoning, a line of text, then the call; the tags arrive in pieces
        r.answer(&["Need the wea", "ther.</thi", "nk>\n\nI will check.\n\n<tool_", "call>\n<function=get_weather>\n<parameter=city>\nOslo\n</par", "ameter>\n<parameter=day>\n2026-12-24\n</parameter>\n</function>\n</tool_call>"]);
        let (status, v) = r.ask(body(json!({"enable_thinking": true}))).await;
        assert_eq!(status, 200, "{v}");
        // the tools are listed with their keys in the order sent (this test's `json!` sorts them; the jinja2 cases send other orders)
        assert!(r.last_prompt().contains("<tools>\n{\"function\": {\"description\": \"Weather in a city for one day.\", \"name\": \"get_weather\", ") && r.last_prompt().ends_with("<|im_start|>assistant\n<think>"), "{}", r.last_prompt());
        let (choice, msg) = (&v["choices"][0], &v["choices"][0]["message"]);
        assert_eq!(choice["finish_reason"], "tool_calls");
        assert_eq!(msg["content"], "I will check.");
        assert_eq!(msg["reasoning_content"], "Need the weather.");
        let calls = msg["tool_calls"].as_array().unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["type"], "function");
        assert!(calls[0]["id"].as_str().unwrap().starts_with("call_") && calls[0].get("index").is_none(), "{}", calls[0]);
        assert_eq!(calls[0]["function"]["name"], "get_weather");
        // `arguments` is a JSON string
        let args: Value = serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(args, json!({"city": "Oslo", "day": "2026-12-24"}));

        // two calls and nothing else: content is null, typed arguments, different ids
        r.answer(&[CALL, CALL2]);
        let (_, v) = r.ask(body(json!({}))).await;
        let msg = &v["choices"][0]["message"];
        assert_eq!((&msg["content"], &v["choices"][0]["finish_reason"]), (&Value::Null, &json!("tool_calls")));
        assert!(msg.get("reasoning_content").is_none());
        let calls = msg["tool_calls"].as_array().unwrap();
        assert_eq!(calls.len(), 2);
        assert_ne!(calls[0]["id"], calls[1]["id"]);
        assert_eq!(calls[1]["function"]["arguments"], r#"{"folder": "/srv/logs", "pattern": "*.log", "limit": 20}"#);
    }

    #[tokio::test]
    async fn a_reply_without_a_call_and_a_block_that_is_none() {
        let r = rig(ChatStyle::Qwen4, true);
        r.answer(&["It is 144.", " No tool needed.\n"]);
        let (_, v) = r.ask(body(json!({}))).await;
        let msg = &v["choices"][0]["message"];
        assert_eq!((&msg["content"], &v["choices"][0]["finish_reason"]), (&json!("It is 144. No tool needed.\n"), &json!("stop")));
        assert!(msg.get("tool_calls").is_none());
        // not a call: the text comes back as it was written
        let bad = "Calling: <tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \n</tool_call>";
        r.answer(&[bad]);
        let (status, v) = r.ask(body(json!({}))).await;
        assert_eq!((status, &v["choices"][0]["message"]["content"], &v["choices"][0]["finish_reason"]), (200, &json!(bad), &json!("stop")));
        assert!(v["choices"][0]["message"].get("tool_calls").is_none());
    }

    #[tokio::test]
    async fn a_stream_sends_each_call_whole_and_no_tag_text() {
        let r = rig(ChatStyle::Qwen4, true);
        // one character a chunk: every tag is split at every place
        let reply = format!("Two things.</think>\n\nOn it. \n{CALL}\n{CALL2}");
        let chars: Vec<String> = reply.chars().map(String::from).collect();
        r.answer(&chars.iter().map(String::as_str).collect::<Vec<_>>());
        let events = r.stream(body(json!({"enable_thinking": true}))).await;
        assert_eq!(events.last().map(String::as_str), Some("[DONE]"));
        let chunks: Vec<Value> = events[..events.len() - 1].iter().map(|e| serde_json::from_str(e).unwrap()).collect();
        let (mut reasoning, mut content, mut calls) = (String::new(), String::new(), Vec::new());
        for c in &chunks[..chunks.len() - 1] {
            let d = &c["choices"][0]["delta"];
            assert_eq!(c["choices"][0]["finish_reason"], Value::Null);
            reasoning += d["reasoning_content"].as_str().unwrap_or("");
            content += d["content"].as_str().unwrap_or("");
            calls.extend(d["tool_calls"].as_array().into_iter().flatten().cloned());
        }
        assert_eq!((reasoning.as_str(), content.as_str()), ("Two things.", "On it."), "no tag text, no whitespace around the calls");
        assert_eq!(calls.len(), 2);
        assert_eq!((&calls[0]["index"], &calls[1]["index"]), (&json!(0), &json!(1)));
        assert_eq!(calls[0]["type"], "function");
        assert!(calls[0]["id"].as_str().unwrap().starts_with("call_") && calls[0]["id"] != calls[1]["id"]);
        assert_eq!(calls[0]["function"], json!({"name": "get_weather", "arguments": r#"{"city": "Oslo", "day": "2026-12-24"}"#}));
        assert_eq!(calls[1]["function"], json!({"name": "find_files", "arguments": r#"{"folder": "/srv/logs", "pattern": "*.log", "limit": 20}"#}));
        let last = chunks.last().unwrap();
        assert_eq!((&last["choices"][0]["finish_reason"], &last["choices"][0]["delta"]), (&json!("tool_calls"), &json!({})));

        // no call: plain content chunks and "stop"
        r.answer(&["a < b, ", "so <tool is text"]);
        let events = r.stream(body(json!({}))).await;
        let chunks: Vec<Value> = events[..events.len() - 1].iter().map(|e| serde_json::from_str(e).unwrap()).collect();
        let content: String = chunks.iter().filter_map(|c| c["choices"][0]["delta"]["content"].as_str()).collect();
        assert_eq!(content, "a < b, so <tool is text");
        assert_eq!(chunks.last().unwrap()["choices"][0]["finish_reason"], "stop");
    }

    #[tokio::test]
    async fn tool_choice_none_required_and_named() {
        let r = rig(ChatStyle::Qwen4, true);
        // none: no tools in the prompt, and a block in the reply stays text
        r.answer(&[CALL]);
        let (status, v) = r.ask(body(json!({"tool_choice": "none"}))).await;
        assert_eq!(status, 200);
        assert!(!r.last_prompt().contains("<tools>"));
        assert_eq!((&v["choices"][0]["message"]["content"], &v["choices"][0]["finish_reason"]), (&json!(CALL), &json!("stop")));
        assert!(v["choices"][0]["message"].get("tool_calls").is_none());
        // required: the prompt opens the call, the reply goes on inside it
        r.answer(&["=get_weather>\n<parameter=city>\nOslo\n</parameter>\n<parameter=day>\n2026-12-24\n</parameter>\n</function>\n</tool_call>"]);
        let (status, v) = r.ask(body(json!({"tool_choice": "required"}))).await;
        assert_eq!(status, 200, "{v}");
        assert!(r.last_prompt().ends_with("<|im_start|>assistant\n<think></think><tool_call>\n<function"), "{}", r.last_prompt());
        assert_eq!(v["choices"][0]["message"]["tool_calls"][0]["function"], json!({"name": "get_weather", "arguments": r#"{"city": "Oslo", "day": "2026-12-24"}"#}));
        assert_eq!((&v["choices"][0]["message"]["content"], &v["choices"][0]["finish_reason"]), (&Value::Null, &json!("tool_calls")));
        // named: the function name is in the prompt too; streamed
        r.answer(&["<parameter=folder>\n/srv\n</parameter>\n<parameter=pattern>\n*\n</para", "meter>\n</function>\n</tool_call>"]);
        let events = r.stream(body(json!({"tool_choice": {"type": "function", "function": {"name": "find_files"}}}))).await;
        assert!(r.last_prompt().ends_with("<think></think><tool_call>\n<function=find_files>\n"), "{}", r.last_prompt());
        let chunks: Vec<Value> = events[..events.len() - 1].iter().map(|e| serde_json::from_str(e).unwrap()).collect();
        let calls: Vec<&Value> = chunks.iter().filter_map(|c| c["choices"][0]["delta"]["tool_calls"].as_array()).flatten().collect();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["function"], json!({"name": "find_files", "arguments": r#"{"folder": "/srv", "pattern": "*"}"#}));
        assert_eq!(chunks.last().unwrap()["choices"][0]["finish_reason"], "tool_calls");
    }

    #[tokio::test]
    async fn what_is_refused() {
        let r = rig(ChatStyle::Qwen4, true);
        let refused = |v: Value| v["error"]["message"].as_str().unwrap_or("").to_string();
        let n = || r.prompts.lock().unwrap().len();
        for (extra, why) in [
            (json!({"tool_choice": "required", "enable_thinking": true}), "thinking off"),
            (json!({"tool_choice": {"type": "function", "function": {"name": "nope"}}}), "not in tools"),
            (json!({"tool_choice": "any"}), "not supported"),
            (json!({"tools": [{"type": "code_interpreter"}]}), "only function tools"),
            (json!({"tools": {"name": "f"}}), "must be an array"),
            (json!({"tools": [], "tool_choice": "required"}), "no tools"),
            (json!({"messages": [{"role": "assistant", "content": "", "tool_calls": [{"id": "a", "type": "function", "function": {"name": "f", "arguments": "[1]"}}]}]}), "must hold a JSON object"),
        ] {
            let (status, v) = r.ask(body(extra.clone())).await;
            assert_eq!(status, 400, "{extra}");
            assert!(refused(v.clone()).contains(why), "{extra}: {v}");
        }
        assert_eq!(n(), 0, "a refused request does not reach the model");
        // a file without a template it could compile: tools are refused, plain chat goes on
        let r = rig(ChatStyle::Qwen4, false);
        let (status, v) = r.ask(body(json!({}))).await;
        assert_eq!(status, 501, "{v}");
        r.answer(&["hi"]);
        let (status, v) = r.ask(json!({"messages": [{"role": "user", "content": "Hello there"}], "enable_thinking": false})).await;
        assert_eq!((status, &v["choices"][0]["message"]["content"]), (200, &json!("hi")));
        assert_eq!(r.last_prompt(), "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nHello there<|im_end|>\n<|im_start|>assistant\n<think></think>");
    }

    /// NemoChonk-Nano: a picture's cells stand where the template writes `[IMG]`; a single picture at the end of a turn goes to its front.
    #[tokio::test]
    async fn mistral_pictures_take_their_place_in_the_prompt() {
        let mut c = Arc::into_inner(byte_codec(ChatStyle::MistralV15)).unwrap();
        let fill: Vec<_> = (256..300).map(|i| tokenizers::AddedToken::from(format!("<|fill{i}|>"), true)).chain([tokenizers::AddedToken::from("[IMG]", true)]).collect();
        c.tok.add_special_tokens(fill).unwrap();
        assert_eq!(c.tok.token_to_id("[IMG]"), Some(300));
        let r = rig_with(Arc::new(c), ChatStyle::MistralV15, true, Some(Arc::new(Fake)));
        // AwAA = 3, BQAA = 5 cells
        let pic = |data: &str| json!({"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{data}")}});
        let text = |t: &str| json!({"type": "text", "text": t});
        for (parts, want) in [
            (json!([pic("AwAA"), text("What is it?")]), "[INST]###What is it?[/INST]"),
            (json!([text("What is it?"), pic("AwAA")]), "[INST]###What is it?[/INST]"),
            (json!([text("A"), pic("AwAA"), text("B"), pic("BQAA"), text("C")]), "[INST]A###B#####C[/INST]"),
        ] {
            let (st, v) = r.ask(json!({"messages": [{"role": "user", "content": parts}], "enable_thinking": false})).await;
            assert!(st == 200 && r.last_prompt().contains(want), "{st} {v} {want}: {}", r.last_prompt());
        }
        let (st, v) = r.ask(json!({"messages": [{"role": "user", "content": [text("[IMG]"), pic("AwAA")]}]})).await;
        assert!(st == 400 && v["error"]["message"].as_str().unwrap().contains("must not contain"), "{st} {v}");
    }

    /// NemoChonk-Nano: every prompt comes from the file's template, thinking off closes the reasoning block (scripts/nanochonk/chat_cases.py).
    #[tokio::test]
    async fn mistral_prompts_are_the_ones_jinja2_writes() {
        let r = rig(ChatStyle::MistralV15, true);
        let cases: Vec<Case> = serde_json::from_str(MISTRAL_CASES).unwrap();
        assert_eq!(cases.len(), 36);
        let mut refused = 0;
        for c in &cases {
            let (status, text) = r.post(serde_json::to_string(&c.request).unwrap()).await;
            if c.name == "media_parts" {
                // (its text is that of a server that leaves pictures out; ours says that it has no picture part)
                assert!(status == 400 && text.contains("--mmproj"), "{status} {text}");
                continue;
            }
            match (&c.expected, &c.error) {
                (Some(want), _) => {
                    assert_eq!(status, 200, "case {}: {text}", c.name);
                    assert_eq!(&r.last_prompt(), want, "case {}", c.name);
                }
                (None, why) => {
                    assert_eq!(status, 400, "case {}", c.name);
                    assert_eq!(serde_json::from_str::<Value>(&text).unwrap()["error"]["message"], json!(why), "case {}", c.name);
                    refused += 1;
                }
            }
        }
        assert_eq!(refused, 1);
        // thinking is off unless asked for; an effort asks for it
        r.ask(json!({"messages": [{"role": "user", "content": "Hi"}]})).await;
        assert_eq!(r.last_prompt(), "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]Hi[/INST][THINK][/THINK]");
        r.ask(json!({"messages": [{"role": "user", "content": "Hi"}], "reasoning_effort": "low"})).await;
        assert_eq!(r.last_prompt(), "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]Hi[/INST]");
        // no template: no chat
        let r = rig(ChatStyle::MistralV15, false);
        assert_eq!(r.ask(json!({"messages": [{"role": "user", "content": "Hi"}]})).await.0, 501);
    }

    /// The model opens its reasoning itself; calls come as `[TOOL_CALLS]NAME[ARGS]{..}`; what the client sends back is the text the model wrote.
    #[tokio::test]
    async fn mistral_replies_with_reasoning_and_calls() {
        let r = rig(ChatStyle::MistralV15, true);
        r.answer(&["<think>Need the wea", "ther.</think>I will", " check.[TOOL_CALLS]get_wea", "ther[ARGS]{\"city\":\"Oslo\",", "\"day\":\"2026-12-24\"}[TOOL_CALLS]find_files[ARGS]{\"folder\": \"/srv\", \"pattern\": \"*\"}"]);
        let (status, v) = r.ask(body(json!({"enable_thinking": true}))).await;
        assert_eq!(status, 200, "{v}");
        let msg = &v["choices"][0]["message"];
        assert_eq!((&msg["content"], &msg["reasoning_content"], &v["choices"][0]["finish_reason"]), (&json!("I will check."), &json!("Need the weather."), &json!("tool_calls")));
        assert_eq!(msg["tool_calls"][0]["function"], json!({"name": "get_weather", "arguments": "{\"city\":\"Oslo\",\"day\":\"2026-12-24\"}"}));
        assert_eq!(msg["tool_calls"][1]["function"]["name"], "find_files");
        // the next turn repeats the call as the model wrote it
        let next = json!({"messages": [{"role": "user", "content": "Weather?"}, msg, {"role": "tool", "tool_call_id": msg["tool_calls"][0]["id"], "content": "snow"}], "tools": tools()});
        assert_eq!(r.ask(next).await.0, 200);
        assert!(r.last_prompt().contains("[/INST][THINK]Need the weather.[/THINK]I will check.[TOOL_CALLS]get_weather[ARGS]{\"city\":\"Oslo\",\"day\":\"2026-12-24\"}[TOOL_CALLS]find_files"), "{}", r.last_prompt());
        // streamed
        let events = r.stream(body(json!({}))).await;
        let chunks: Vec<Value> = events[..events.len() - 1].iter().map(|e| serde_json::from_str(e).unwrap()).collect();
        let calls: Vec<&Value> = chunks.iter().filter_map(|c| c["choices"][0]["delta"]["tool_calls"].as_array()).flatten().collect();
        assert_eq!((calls.len(), &calls[1]["index"]), (2, &json!(1)));
        assert_eq!(chunks.iter().filter_map(|c| c["choices"][0]["delta"]["content"].as_str()).collect::<String>(), "I will check.");
        assert_eq!(chunks.last().unwrap()["choices"][0]["finish_reason"], "tool_calls");
        // a named function: the prompt opens the call
        r.answer(&["{\"folder\": \"/srv\", ", "\"pattern\": \"*\"}"]);
        let (_, v) = r.ask(body(json!({"tool_choice": {"type": "function", "function": {"name": "find_files"}}}))).await;
        assert!(r.last_prompt().ends_with("[/INST][THINK][/THINK][TOOL_CALLS]find_files[ARGS]"), "{}", r.last_prompt());
        assert_eq!(v["choices"][0]["message"]["tool_calls"][0]["function"], json!({"name": "find_files", "arguments": "{\"folder\": \"/srv\", \"pattern\": \"*\"}"}));
        // no tools in the request: the text stays as it is
        r.answer(&["It is 144."]);
        let (_, v) = r.ask(json!({"messages": [{"role": "user", "content": "12 x 12?"}]})).await;
        assert_eq!((&v["choices"][0]["message"]["content"], &v["choices"][0]["finish_reason"]), (&json!("It is 144."), &json!("stop")));
    }

    /// Inkling 2 behind the route: tools in the prompt, calls in the reply (as the codec hands them on), the next turn, and a stream.
    #[cfg(feature = "inkling2")]
    #[tokio::test]
    async fn inkling2_calls_tools() {
        let r = rig(ChatStyle::Inkling2, false);
        r.answer(&["<think>Need the wea", "ther.</think>I will", " check.<tool_", "call>{\"name\":\"get_weather\",\"args\":{\"city\":\"Oslo\"", ",\"day\":\"2026-12-24\"}}</tool_call>"]);
        let (status, v) = r.ask(body(json!({"enable_thinking": true, "reasoning_effort": "low"}))).await;
        assert_eq!(status, 200, "{v}");
        let p = r.last_prompt();
        assert!(p.starts_with("<|message_system|>tool_declare<|content_xml|>[{\"description\":\"Weather in a city for one day.\",\"name\":\"get_weather\",") && p.contains("Thinking effort level: 0.2<|end_message|>") && p.ends_with("<|end_message|>"), "{p}");
        let msg = &v["choices"][0]["message"];
        assert_eq!((&msg["content"], &msg["reasoning_content"], &v["choices"][0]["finish_reason"]), (&json!("I will check."), &json!("Need the weather."), &json!("tool_calls")));
        assert_eq!(msg["tool_calls"][0]["function"], json!({"name": "get_weather", "arguments": "{\"city\": \"Oslo\", \"day\": \"2026-12-24\"}"}));
        let next = json!({"messages": [{"role": "user", "content": "Weather?"}, msg, {"role": "tool", "tool_call_id": msg["tool_calls"][0]["id"], "content": "snow"}], "tools": tools()});
        assert_eq!(r.ask(next).await.0, 200);
        assert!(r.last_prompt().ends_with(concat!("<|message_model|><|content_thinking|>Need the weather.<|end_message|><|message_model|><|content_text|>I will check.<|end_message|>",
            "<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Oslo\",\"day\":\"2026-12-24\"}}<|end_message|><|content_model_end_sampling|>",
            "<|message_tool|>get_weather<|content_text|>snow<|end_message|>")), "{}", r.last_prompt());
        let events = r.stream(body(json!({}))).await;
        let chunks: Vec<Value> = events[..events.len() - 1].iter().map(|e| serde_json::from_str(e).unwrap()).collect();
        let calls: Vec<&Value> = chunks.iter().filter_map(|c| c["choices"][0]["delta"]["tool_calls"].as_array()).flatten().collect();
        assert_eq!((calls.len(), &calls[0]["function"]["name"]), (1, &json!("get_weather")));
        assert_eq!(chunks.iter().filter_map(|c| c["choices"][0]["delta"]["content"].as_str()).collect::<String>(), "I will check.");
        assert_eq!(chunks.last().unwrap()["choices"][0]["finish_reason"], "tool_calls");
        // no tools: a plain chat as before
        r.answer(&["It is 144."]);
        let (_, v) = r.ask(json!({"messages": [{"role": "user", "content": "12 x 12?"}]})).await;
        assert_eq!((&v["choices"][0]["message"]["content"], &v["choices"][0]["finish_reason"]), (&json!("It is 144."), &json!("stop")));
        assert!(r.last_prompt().ends_with("12 x 12?<|end_message|><|message_model|><|content_text|>"));
        let (status, v) = r.ask(body(json!({"tool_choice": "required"}))).await;
        assert_eq!(status, 400, "{v}");
    }

    /// Other families do not read `tools` (as before): the prompt has none and a block in the reply is text.
    #[tokio::test]
    async fn a_job_carries_the_request_as_received_and_its_record_is_written_beside_the_scrapes() {
        let r = rig(ChatStyle::Qwen4, true);
        r.answer(&["Rayleigh ", "scattering."]);
        let body = r#"{"messages":[{"role":"user","content":"why is the sky blue"}], "max_tokens": 8, "unknown_field": [1, 2]}"#;
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("content-type", "application/json")
            .header("user-agent", "forge/1")
            .header("x-forge-role", "coder")
            .header("authorization", "Bearer abc")
            .header("x-api-key", "k")
            .header("accept", "*/*")
            .body(Body::from(body))
            .unwrap();
        let resp = r.app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status().as_u16(), 200, "the handler still reads the body after the layer took a copy");
        let got = r.asked.lock().unwrap().last().cloned().flatten().expect("the job carries the request");
        // byte for byte, with the field the server itself does not know and the spacing of the sender
        assert_eq!(&got.body[..], body.as_bytes());
        assert_eq!(got.endpoint, "/v1/chat/completions");
        assert_eq!(got.user_agent.as_deref(), Some("forge/1"));
        assert_eq!(got.headers.keys().map(String::as_str).collect::<Vec<_>>(), ["x-forge-role"], "no secret header, no header outside the list");
        assert!(got.at > 1.7e9);

        // the record of that job, as the model thread writes it
        let dir = std::env::temp_dir().join(format!("lb-server-request-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let s = lb_capture::scrape::Scraper::new(Some(dir.clone()), "m".into(), "live-test".into());
        s.set_requests(true, 4 << 20);
        let codec = byte_codec(ChatStyle::Qwen4);
        // the tokens of the prompt as the model reads them (no start token added here: the record shows exactly the tokens it is given)
        let prompt: Vec<u32> = codec.tok.encode("<|im_start|>user\nwhy is the sky blue", false).unwrap().get_ids().to_vec();
        let told = lb_capture::scrape::Told { answer: "Rayleigh scattering.".into(), n_cached_tokens: 3, n_answer_tokens: 2, finish: "stop".into(), ms_prompt: Some(1.0), ms_answer: Some(2.0), ..Default::default() };
        let path = write_request_record(&s, &codec, &got, &prompt, told, &["lb-lfm2-1-0".to_string()]).unwrap().expect("requests are on");
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(!text.contains("Bearer") && !text.contains("api-key"), "{text}");
        let v: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(v["body"], body);
        assert_eq!(v["prompt"], "<|im_start|>user\nwhy is the sky blue");
        assert_eq!(v["n_prompt_tokens"], prompt.len());
        assert_eq!(v["n_cached_tokens"], 3);
        assert_eq!(v["answer"], "Rayleigh scattering.");
        assert_eq!(v["caller"], json!({"user_agent": "forge/1", "headers": {"x-forge-role": "coder"}}));
        assert_eq!(v["scrapes"], json!(["lb-lfm2-1-0"]));
        // off: no file
        s.set_requests(false, 4 << 20);
        assert_eq!(write_request_record(&s, &codec, &got, &prompt, Default::default(), &[]).unwrap(), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn other_families_are_unchanged() {
        let r = rig(ChatStyle::ChatMl, false);
        r.answer(&[CALL]);
        let (status, v) = r.ask(body(json!({}))).await;
        assert_eq!(status, 200, "{v}");
        assert!(r.last_prompt().ends_with("<|im_start|>user\nWeather in Oslo on 2026-12-24?<|im_end|>\n<|im_start|>assistant\n") && !r.last_prompt().contains("get_weather"), "{}", r.last_prompt());
        assert_eq!((&v["choices"][0]["message"]["content"], &v["choices"][0]["finish_reason"]), (&json!(CALL), &json!("stop")));
    }

    /// Reasoning, text and calls cut into two chunks at every place: the deltas add up to the same reply.
    #[test]
    fn a_call_after_reasoning_at_every_split() {
        let reply = format!("Think <tool_call> twice. </think>\n\nOn it.\n{CALL}\n{CALL2}\n");
        let run = |chunks: &[&str]| {
            let mut sp = StreamSplit { split: Split::Tags { think: Some(ThinkSplit::new(true)), tools: Some(ToolSplit::new(Some(&tools()))) }, n_calls: 0 };
            let (mut reasoning, mut content, mut calls) = (String::new(), String::new(), Vec::new());
            for (i, ch) in chunks.iter().enumerate() {
                for d in sp.deltas(ch, false, "chatcmpl-ab").into_iter().chain(if i + 1 == chunks.len() { sp.deltas("", true, "chatcmpl-ab") } else { vec![] }) {
                    reasoning += d["reasoning_content"].as_str().unwrap_or("");
                    content += d["content"].as_str().unwrap_or("");
                    assert!(!d["content"].as_str().unwrap_or("").contains('<'), "tag text in content: {d}");
                    calls.extend(d["tool_calls"].as_array().into_iter().flatten().map(|c| (c["index"].as_u64().unwrap(), c["id"].as_str().unwrap().to_string(), c["function"]["name"].as_str().unwrap().to_string(), c["function"]["arguments"].as_str().unwrap().to_string())));
                }
            }
            (reasoning, content, calls)
        };
        let whole = run(&[&reply]);
        // a tool-call tag inside the reasoning is reasoning
        assert_eq!((whole.0.as_str(), whole.1.as_str()), ("Think <tool_call> twice. ", "On it."));
        assert_eq!(whole.2, vec![
            (0, "call_ab00".to_string(), "get_weather".to_string(), r#"{"city": "Oslo", "day": "2026-12-24"}"#.to_string()),
            (1, "call_ab01".to_string(), "find_files".to_string(), r#"{"folder": "/srv/logs", "pattern": "*.log", "limit": 20}"#.to_string()),
        ]);
        for a in 1..reply.len() {
            assert_eq!(run(&[&reply[..a], &reply[a..]]), whole, "cut at {a}");
        }
    }

    const ATEM: &str = "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Oslo</atem:parameter>\n<atem:parameter name=\"day\">2026-12-24</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";

    /// Muse Glimmer through the route: the file's template writes every prompt, the reply's messages become content, reasoning and calls.
    #[tokio::test]
    async fn glimmer_prompts_and_replies() {
        let rig = rig(ChatStyle::Glimmer, true);
        // no tools, thinking off (the default): after an empty note to itself the answer is opened in the prompt
        rig.answer(&["Hel", "lo."]);
        let (status, v) = rig.ask(json!({"messages": [{"role": "user", "content": "Hi"}]})).await;
        assert_eq!(status, 200, "{v}");
        let p = rig.last_prompt();
        assert!(p.ends_with("<|start|>user<|message|>Hi<|eot|><|start|>assistant to=self<|message|><|eom|><|start|>assistant to=user<|message|>") && p.contains("Reasoning strength: 8."), "{p}");
        assert_eq!((&v["choices"][0]["message"]["content"], &v["choices"][0]["finish_reason"]), (&json!("Hello."), &json!("stop")));
        // thinking on: the model opens its reasoning itself
        rig.answer(&["self<|message|>Hm.<|eom|><|start|>assistant to=user<|mess", "age|>Hello."]);
        let (_, v) = rig.ask(json!({"messages": [{"role": "user", "content": "Hi"}], "reasoning_effort": "high"})).await;
        let p = rig.last_prompt();
        assert!(p.ends_with("<|start|>user<|message|>Hi<|eot|><|start|>assistant to=") && p.contains("Reasoning strength: 256."), "{p}");
        assert_eq!(v["choices"][0]["message"], json!({"role": "assistant", "content": "Hello.", "reasoning_content": "Hm."}));
        // a call, and the turn after it: the model reads its own words again, so the cards can go on from there
        let said = format!("commentary<|message|>I look.<|eom|><|start|>assistant to=get_weather<|message|>{ATEM}");
        rig.answer(&[&said]);
        let (_, v) = rig.ask(body(json!({}))).await;
        let first = rig.last_prompt();
        let msg = &v["choices"][0]["message"];
        assert_eq!((&msg["content"], &v["choices"][0]["finish_reason"]), (&json!("I look."), &json!("tool_calls")));
        assert_eq!(msg["tool_calls"][0]["function"], json!({"name": "get_weather", "arguments": r#"{"city": "Oslo", "day": "2026-12-24"}"#}));
        rig.answer(&["user<|message|>Snow."]);
        let (_, v) = rig.ask(body(json!({"messages": [{"role": "user", "content": "Weather in Oslo on 2026-12-24?"}, msg, {"role": "tool", "tool_call_id": msg["tool_calls"][0]["id"], "content": "snow"}]}))).await;
        let p = rig.last_prompt();
        assert!(p.starts_with(&format!("{first}{said}<|eot|>")), "{p}");
        assert!(p.ends_with("<|start|>tool get_weather<|message|><tool_output name=\"get_weather\">\nsnow\n</tool_output><|eot|><|start|>assistant to=self<|message|><|eom|><|start|>assistant to="), "{p}");
        assert_eq!(v["choices"][0]["message"]["content"], "Snow.");
        // streamed
        rig.answer(&["get_weather<|message|>", &ATEM[..40], &ATEM[40..]]);
        let out = rig.stream(body(json!({}))).await;
        let calls: Vec<Value> = out.iter().filter_map(|l| serde_json::from_str::<Value>(l).ok()).filter(|c| c["choices"][0]["delta"].get("tool_calls").is_some()).collect();
        assert_eq!(calls.len(), 1, "{out:?}");
        assert_eq!(calls[0]["choices"][0]["delta"]["tool_calls"][0]["function"]["name"], "get_weather");
        assert!(out.iter().any(|l| l.contains("\"finish_reason\":\"tool_calls\"")) && out.last().unwrap() == "[DONE]");
        // a named function is opened in the prompt; one that does not exist is refused; so is a word for the effort nobody knows
        rig.answer(&[&ATEM[ATEM.find("<atem:parameter").unwrap()..]]);
        let (_, v) = rig.ask(body(json!({"tool_choice": {"type": "function", "function": {"name": "get_weather"}}}))).await;
        assert!(rig.last_prompt().ends_with("<|start|>assistant to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n"));
        assert_eq!(v["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "get_weather");
        assert_eq!(rig.ask(body(json!({"tool_choice": {"type": "function", "function": {"name": "none"}}}))).await.0, 400);
        assert_eq!(rig.ask(body(json!({"enable_thinking": true, "reasoning_effort": "lots"}))).await.0, 400);
    }
}

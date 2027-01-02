//! `qwen4exp` CPU reference decoder (Qwen4-35B-A3B), written from llama.cpp b12973 `src/models/qwen4exp.cpp` (MIT) and the
//! ggml CPU ops it uses; the code is this engine's own. Facts, citations and check results: `docs/QWEN4.md`.
//!
//! The pass (per token, 40 trunk layers + 1 MTP block that plain decoding does not run, hidden 2048):
//! * the residual stream is `hc` = 4 hyper-connection streams, all starting as the token embedding;
//! * per sub-layer an HC mixer (low rank 256) reads the stream state: grouped RMS norm, `silu(down(xn)/hc)`, `up` -> a sigmoid
//!   gate per stream element, the sub-layer input is the mean over streams of `xn * sigmoid(gate)`, and 4 injection weights
//!   `2*sigmoid(inject/hc)` scale how the block output is added back into each stream;
//! * layer 1 first adds the PLE term: 16 rows hashed from the last 3 tokens (EOS resets the window) out of the 11.5 GB
//!   n-gram table, gated against the stream, plus a dilated depthwise causal conv over tokens;
//! * mixer: gated delta-net (3 of 4 layers; the same core as qwen35moe with a sigmoid output gate) or gated GQA attention
//!   (every 4th: 16 heads / 2 kv heads x 256, q and gate interleaved per head, q/k RMS norm, IMRoPE = NEOX over 64 dims for
//!   text) with QSA block selection (blocks of 4 keys scored by a 4-head indexer, top 512 blocks + the incomplete tail:
//!   dense up to 2048 tokens, a real selection beyond);
//! * MoE: softmax router, 8 of 256 experts with renormalised weights, SwiGLU, sigmoid-gated shared expert;
//! * head: the final HC mixer is the output norm, then `output.weight`.

pub mod ahead;
pub mod draft;
pub mod fit;
pub mod pics;
pub mod ple;
pub mod qsa;
#[cfg(feature = "gpu")]
pub mod dev;
// No card is needed for the costs and the slots: lb-calibrate replays the same rule over scrapes.
pub mod lane;
pub mod stage;
#[cfg(feature = "gpu")]
pub mod pipe;

use anyhow::{anyhow, bail, Result};
use lb_gguf::{GgmlType, GgufSet, QuantMat};
pub use lb_qwen35::tokenizer;
use lb_qwen35::{delta_net_core, dot, matvec, rms_norm, sigmoid, silu, softplus, DeltaGeom};
use rayon::prelude::*;

pub use lb_capture::Taps;

#[derive(Clone, Debug)]
pub struct Config {
    pub n_layer: usize, // trunk blocks; the file has `n_nextn` more
    pub n_nextn: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_rot: usize,
    pub rope_base: f32,
    pub eps: f32,
    pub n_expert: usize,
    pub n_used: usize,
    pub ff_exp: usize,
    pub ff_shexp: usize,
    pub d_conv: usize,
    pub head_k: usize,
    pub n_k_heads: usize,
    pub n_v_heads: usize,
    pub d_inner: usize,
    pub recurrent: Vec<bool>,
    pub hc: usize,
    pub hc_lr: usize,
    pub idx_heads: usize,
    pub idx_dim: usize,
    pub idx_top_k: usize,
    pub ratios: Vec<usize>,
    pub kpool: usize,
    pub ple: Option<ple::PleConfig>,
    pub vocab: usize,
}

impl Config {
    /// A config with only the QSA geometry set, for the unit tests of the selection.
    #[cfg(test)]
    pub(crate) fn for_qsa_test(kpool: usize, idx_top_k: usize) -> Self {
        Config {
            n_layer: 0, n_nextn: 0, n_embd: 0, n_head: 0, n_head_kv: 0, head_dim: 0, n_rot: 0, rope_base: 0.0, eps: 0.0, n_expert: 0, n_used: 0, ff_exp: 0,
            ff_shexp: 0, d_conv: 0, head_k: 0, n_k_heads: 0, n_v_heads: 0, d_inner: 0, recurrent: Vec::new(), hc: 0, hc_lr: 0, idx_heads: 0, idx_dim: 0,
            idx_top_k, ratios: Vec::new(), kpool, ple: None, vocab: 0,
        }
    }

    pub fn from_gguf(g: &GgufSet) -> Result<Self> {
        let arch = g.meta_str("general.architecture").unwrap_or("");
        if arch != "qwen4exp" {
            bail!("architecture {arch:?}, this crate loads qwen4exp");
        }
        let u = |k: &str| g.meta_u64(&format!("qwen4exp.{k}")).map(|v| v as usize).ok_or_else(|| anyhow!("missing qwen4exp.{k}"));
        let f = |k: &str| g.meta_f64(&format!("qwen4exp.{k}")).map(|v| v as f32).ok_or_else(|| anyhow!("missing qwen4exp.{k}"));
        let arr = |k: &str| -> Option<Vec<lb_gguf::MetaValue>> { g.meta().get(&format!("qwen4exp.{k}")).and_then(|v| v.as_array()).map(|a| a.to_vec()) };
        let n_nextn = g.meta_u64("qwen4exp.nextn_predict_layers").unwrap_or(0) as usize;
        let n_layer = u("block_count")? - n_nextn;
        let interval = g.meta_u64("qwen4exp.full_attention_interval").unwrap_or(4) as usize;
        let recurrent: Vec<bool> = match arr("attention.recurrent_layers") {
            Some(a) => a.iter().take(n_layer).map(|v| matches!(v, lb_gguf::MetaValue::Bool(true))).collect(),
            None => (0..n_layer).map(|i| (i + 1) % interval != 0).collect(),
        };
        let ratios: Vec<usize> = match arr("attention.compress_ratios") {
            Some(a) => a.iter().map(|v| v.as_u64().unwrap_or(0) as usize).collect(),
            None => vec![0; n_layer + n_nextn],
        };
        let mut kpool = 0;
        for &r in ratios.iter().take(n_layer) {
            if r != 0 {
                if kpool != 0 && kpool != r {
                    bail!("QSA layers must share one compress ratio");
                }
                kpool = r;
            }
        }
        let ple = ple::PleConfig::from_gguf(g, n_layer)?;
        let c = Config {
            n_layer,
            n_nextn,
            n_embd: u("embedding_length")?,
            n_head: u("attention.head_count")?,
            n_head_kv: u("attention.head_count_kv")?,
            head_dim: u("attention.key_length")?,
            n_rot: u("rope.dimension_count")?,
            rope_base: f("rope.freq_base")?,
            eps: f("attention.layer_norm_rms_epsilon")?,
            n_expert: u("expert_count")?,
            n_used: u("expert_used_count")?,
            ff_exp: u("expert_feed_forward_length")?,
            ff_shexp: u("expert_shared_feed_forward_length")?,
            d_conv: u("ssm.conv_kernel")?,
            head_k: u("ssm.state_size")?,
            n_k_heads: u("ssm.group_count")?,
            n_v_heads: u("ssm.time_step_rank")?,
            d_inner: u("ssm.inner_size")?,
            recurrent,
            hc: u("hyper_connection.count")?,
            hc_lr: u("hyper_connection.low_rank")?,
            idx_heads: u("attention.indexer.head_count")?,
            idx_dim: u("attention.indexer.key_length")?,
            idx_top_k: u("attention.indexer.top_k")?,
            ratios,
            kpool,
            ple,
            vocab: g.tensor("token_embd.weight").map(|t| t.dims[1]).ok_or_else(|| anyhow!("no token_embd"))?,
        };
        if g.meta_u64("qwen4exp.attention.value_length").map(|v| v as usize) != Some(c.head_dim) {
            bail!("key_length != value_length");
        }
        if c.hc <= 1 || c.n_v_heads % c.n_k_heads != 0 || c.d_inner != c.n_v_heads * c.head_k {
            bail!("hc / ssm geometry");
        }
        let mut c = c;
        // LB_Q4_QSA_TOPK=N: a smaller selection budget than the file's (2048), for TESTS ONLY: it makes the sparse-selection branch
        // run on short sequences, so the CPU path and the device path can be compared without a 2,000-token run. Not the model.
        if let Some(n) = std::env::var("LB_Q4_QSA_TOPK").ok().and_then(|v| v.parse::<usize>().ok()) {
            eprintln!("qwen4: LB_Q4_QSA_TOPK={n}: QSA budget {} -> {n} cells (test setting, not the model's)", c.idx_top_k);
            c.idx_top_k = n;
        }
        if c.kpool == 1 || (c.kpool > 0 && (c.idx_top_k % c.kpool != 0 || c.idx_top_k == 0)) {
            bail!("QSA needs a compress ratio above 1 that divides the budget");
        }
        Ok(c)
    }
    pub fn conv_channels(&self) -> usize {
        self.d_inner + 2 * self.n_k_heads * self.head_k
    }
    pub fn hc_dim(&self) -> usize {
        self.hc * self.n_embd
    }
    fn geom(&self) -> DeltaGeom {
        DeltaGeom { d_conv: self.d_conv, head_k: self.head_k, n_k_heads: self.n_k_heads, n_v_heads: self.n_v_heads, eps: self.eps }
    }
}

/// One matrix of the file by tensor name (for checks that need single tensors, not the model).
pub fn matrix<'a>(g: &'a GgufSet, name: &str) -> Result<QuantMat<'a>> {
    qmat(g, name)
}

fn qmat<'a>(g: &'a GgufSet, name: &str) -> Result<QuantMat<'a>> {
    let (f, t) = g.find(name).ok_or_else(|| anyhow!("missing tensor {name}"))?;
    let cols = t.dims[0];
    let rows = t.n_elems() / cols;
    Ok(QuantMat::new(t.ty, rows, cols, f.tensor_bytes(t)))
}

fn qmat_shape<'a>(g: &'a GgufSet, name: &str, rows: usize, cols: usize) -> Result<QuantMat<'a>> {
    let m = qmat(g, name)?;
    if m.rows != rows || m.cols != cols {
        bail!("{name}: {} rows x {} cols, expected {rows} x {cols}", m.rows, m.cols);
    }
    Ok(m)
}

fn vecf(g: &GgufSet, name: &str, n: usize) -> Result<Vec<f32>> {
    let v = g.tensor_f32(name).ok_or_else(|| anyhow!("missing tensor {name}"))?;
    if v.len() != n {
        bail!("{name}: {} values, expected {n}", v.len());
    }
    Ok(v)
}

/// Rows `[r0, r0 + n)` of a matrix as their own view.
fn sub<'a>(w: &QuantMat<'a>, r0: usize, n: usize) -> QuantMat<'a> {
    let rb = w.row_bytes();
    QuantMat::new(w.ty, n, w.cols, &w.bytes[r0 * rb..(r0 + n) * rb])
}

/// One HC mixer: the `[n_embd, hc]` norm gammas (the converter folded them to `1 + w`), the low-rank `down` and `up`, and the
/// per-stream injection logits (absent in the output head).
pub struct Hc<'a> {
    norm: Vec<f32>,
    down: QuantMat<'a>,
    inject: Option<QuantMat<'a>>,
    up: QuantMat<'a>,
}

fn load_hc<'a>(g: &'a GgufSet, c: &Config, prefix: &str, merged: &str, down: &str, inject: Option<&str>, up: &str, norm: &str) -> Result<Hc<'a>> {
    let (hcd, lr, hc) = (c.hc_dim(), c.hc_lr, c.hc);
    let (d, i) = if g.tensor(&format!("{prefix}{merged}.weight")).is_some() {
        let m = qmat_shape(g, &format!("{prefix}{merged}.weight"), lr + hc, hcd)?;
        (sub(&m, 0, lr), Some(sub(&m, lr, hc)))
    } else {
        let d = qmat_shape(g, &format!("{prefix}{down}.weight"), lr, hcd)?;
        let i = match inject {
            Some(n) => Some(qmat_shape(g, &format!("{prefix}{n}.weight"), hc, hcd)?),
            None => None,
        };
        (d, i)
    };
    Ok(Hc { norm: vecf(g, &format!("{prefix}{norm}.weight"), hcd)?, down: d, inject: i, up: qmat_shape(g, &format!("{prefix}{up}.weight"), hcd, lr)? })
}

pub(crate) struct AttnW<'a> {
    q: QuantMat<'a>, // [n_head * head_dim * 2] rows: per head [q | gate]
    k: QuantMat<'a>,
    v: QuantMat<'a>,
    o: QuantMat<'a>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    idx: Option<IdxW<'a>>,
}

pub(crate) struct IdxW<'a> {
    q_proj: QuantMat<'a>, // [idx_heads * idx_dim]
    k_proj: QuantMat<'a>, // [idx_dim]
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
}

pub(crate) struct LinW<'a> {
    qkv_z: QuantMat<'a>,     // [conv_channels + d_inner] rows: qkv then z
    beta_alpha: QuantMat<'a>, // [2 * n_v_heads] rows: beta then alpha
    conv: Vec<f32>,          // [conv_channels][d_conv]
    a: Vec<f32>,
    dt_bias: Vec<f32>,
    norm: Vec<f32>,
    out: QuantMat<'a>,
}

pub(crate) enum Mixer<'a> {
    Attn(AttnW<'a>),
    Lin(LinW<'a>),
}

pub(crate) struct PleW<'a> {
    key: QuantMat<'a>,   // [hc_dim] rows from n_embd
    value: QuantMat<'a>, // [n_embd]
    norm_key: Vec<f32>,
    norm_query: Vec<f32>,
    norm_conv: Vec<f32>,
    conv: Vec<f32>, // [hc_dim][kernel]
}

pub(crate) struct Layer<'a> {
    hc_attn: Hc<'a>,
    hc_ffn: Hc<'a>,
    mixer: Mixer<'a>,
    ple: Option<PleW<'a>>,
    router: Vec<f32>, // [n_expert][n_embd]
    gate_exps: QuantMat<'a>,
    up_exps: QuantMat<'a>,
    down_exps: QuantMat<'a>,
    sh_gate: QuantMat<'a>,
    sh_up: QuantMat<'a>,
    sh_down: QuantMat<'a>,
    sh_gate_inp: Vec<f32>,
}

pub struct Model<'a> {
    pub cfg: Config,
    /// the file(s) it came from
    pub files: &'a GgufSet,
    tok_embd: QuantMat<'a>,
    output: QuantMat<'a>,
    head: Hc<'a>,
    ple_table: Option<QuantMat<'a>>,
    layers: Vec<Layer<'a>>,
    /// the model's own multi-token-prediction (nextn) block, when the file has it
    pub mtp: Option<Mtp<'a>>,
    /// the pictures of the sequences: whoever makes a token list with picture cells announces them here first
    pub pics: std::sync::Arc<pics::Book>,
}

/// The nextn / MTP block (`blk.<n_layer>.*`): one attention + MoE layer fed by `eh_proj([enorm(emb) ; hnorm(h_s)])` per stream, with its own
/// output head mixer. Math from llama.cpp b12973 `qwen4exp.cpp` `graph_mtp`. Its indexer is not loaded: attention is dense (contexts up to 2048).
pub struct Mtp<'a> {
    layer: Layer<'a>,
    eh: QuantMat<'a>,
    enorm: Vec<f32>,
    hnorm: Vec<f32>,
    head: Hc<'a>,
}

/// K/V cache of the MTP layer, one cell per position.
#[derive(Clone, Default)]
pub struct MtpState {
    k: Vec<f32>,
    v: Vec<f32>,
}

impl MtpState {
    pub fn len_cells(&self, c: &Config) -> usize {
        self.k.len() / (c.n_head_kv * c.head_dim)
    }
}

#[derive(Clone)]
pub(crate) enum LayerState {
    Attn { k: Vec<f32>, v: Vec<f32>, idx_raw: Vec<f32>, idx_pool: Vec<f32> },
    Lin { conv: Vec<f32>, s: Vec<f32> },
}

#[derive(Clone)]
pub struct State {
    pub pos: usize,
    pub tokens: Vec<u32>,
    pub(crate) layers: Vec<LayerState>,
    /// PLE conv history: the last `(kernel - 1) * ngram` normalised columns of `hc_dim` values, oldest first
    pub(crate) ple_hist: Vec<f32>,
    /// the `hc * n_embd` stream state after the last trunk layer of the last token (what the MTP block reads as `h`)
    pub last_h: Vec<f32>,
}

impl<'a> Model<'a> {
    pub fn load(g: &'a GgufSet) -> Result<Self> {
        let cfg = Config::from_gguf(g)?;
        let c = &cfg;
        let tok_embd = qmat_shape(g, "token_embd.weight", c.vocab, c.n_embd)?;
        let output = if g.tensor("output.weight").is_some() { qmat_shape(g, "output.weight", c.vocab, c.n_embd)? } else { qmat_shape(g, "token_embd.weight", c.vocab, c.n_embd)? };
        let head = load_hc(g, c, "", "output_hc_down_inject", "output_hc_down", None, "output_hc_up", "output_hc_norm")?;
        let ple_table = match &c.ple {
            Some(p) => {
                let t = qmat(g, "per_layer_token_embd.weight")?;
                if t.cols != p.dim || t.rows < p.min_rows() {
                    bail!("per_layer_token_embd: {} rows x {} cols, need {} x {}", t.rows, t.cols, p.min_rows(), p.dim);
                }
                Some(t)
            }
            None => None,
        };
        let mut layers = Vec::with_capacity(c.n_layer);
        for il in 0..c.n_layer {
            layers.push(load_layer(g, c, il)?);
        }
        let mtp = if c.n_nextn >= 1 && g.tensor(&format!("blk.{}.nextn.eh_proj.weight", c.n_layer)).is_some() {
            let il = c.n_layer;
            let mut layer = load_layer(g, c, il)?;
            if let Mixer::Attn(a) = &mut layer.mixer {
                a.idx = None;
            }
            let p = format!("blk.{il}.nextn.");
            Some(Mtp {
                layer,
                eh: qmat_shape(g, &format!("{p}eh_proj.weight"), c.n_embd, 2 * c.n_embd)?,
                enorm: vecf(g, &format!("{p}enorm.weight"), c.n_embd)?,
                hnorm: vecf(g, &format!("{p}hnorm.weight"), c.hc_dim())?,
                head: load_hc(g, c, &p, "hc_head_down_inject", "hc_head_down", None, "hc_head_up", "hc_head_norm")?,
            })
        } else {
            None
        };
        Ok(Model { cfg, files: g, tok_embd, output, head, ple_table, layers, mtp, pics: Default::default() })
    }

    /// The embedding of the token in a cell: a row of the table, or for a picture's cell the tower's vector out of `places`. A picture without
    /// vectors (the draft layer may meet one: old cells it catches up on) reads as the picture token.
    pub(crate) fn embed(&self, tok: u32, cell: usize, places: Option<&pics::Places>, out: &mut [f32]) {
        match places.filter(|_| pics::is_pic(tok)).and_then(|p| p.emb(cell)) {
            Some(v) => out.copy_from_slice(v),
            None => self.tok_embd.dequant_row(self.word(tok) as usize, out),
        }
    }

    /// A token of the table for `tok`: the picture token for a picture's cell.
    pub(crate) fn word(&self, tok: u32) -> u32 {
        if pics::is_pic(tok) { self.cfg.ple.as_ref().map_or(0, |p| p.image) } else { tok }
    }

    pub fn new_state(&self) -> State {
        let c = &self.cfg;
        let layers = (0..c.n_layer)
            .map(|il| {
                if c.recurrent[il] {
                    LayerState::Lin { conv: vec![0.0; (c.d_conv - 1) * c.conv_channels()], s: vec![0.0; c.n_v_heads * c.head_k * c.head_k] }
                } else {
                    LayerState::Attn { k: Vec::new(), v: Vec::new(), idx_raw: Vec::new(), idx_pool: Vec::new() }
                }
            })
            .collect();
        let hist = c.ple.as_ref().map(|p| p.hist() * c.hc_dim()).unwrap_or(0);
        State { pos: 0, tokens: Vec::new(), layers, ple_hist: vec![0.0; hist], last_h: Vec::new() }
    }

    /// One token. Returns the logits when `want_logits`. `taps`, when given, receives llama.cpp-named intermediates
    /// (`l_last-<il>` = the `hc * n_embd` stream state after layer `il`, ...), values appended per token.
    pub fn forward(&self, st: &mut State, tok: u32, want_logits: bool, taps: Option<&mut Taps>) -> Option<Vec<f32>> {
        self.forward_hub(st, tok, want_logits, None, taps)
    }

    /// As [`forward`](Self::forward), also handing the values to an armed capture hub (`lb_capture`; rows are `hc * n_embd` wide, see
    /// the comment at `AttnOut` in the body; the router's choice goes in through `hub.routes`). Arming changes no arithmetic.
    /// `hub.commit()` runs at the end of the pass.
    pub fn forward_hub(&self, st: &mut State, tok: u32, want_logits: bool, hub: Option<&lb_capture::Hub>, mut taps: Option<&mut Taps>) -> Option<Vec<f32>> {
        use lb_capture::Tap;
        let hub = hub.filter(|h| h.on());
        let c = &self.cfg;
        let (ne, hc, hcd) = (c.n_embd, c.hc, c.hc_dim());
        let pos = st.pos;
        let put = |il: usize, tap: Tap, dim: usize, v: &[f32]| {
            if let Some(h) = hub {
                if h.want(il as u32, tap) {
                    h.put(il as u32, tap, pos as u32, dim, v);
                }
            }
        };
        st.tokens.push(tok);
        let places = self.pics.places(&st.tokens);
        if let Some(p) = &places {
            assert!(p.missing(pos).is_none(), "a picture whose vectors were not worked out");
        }
        let place = |cell: usize| places.as_ref().map_or([cell as u32; 3], |p| p.at(cell));
        let mut emb = vec![0f32; ne];
        self.embed(tok, pos, places.as_ref(), &mut emb);
        tap(&mut taps, "model.input_embed", -1, &emb);
        let mut res = vec![0f32; hcd];
        for s in 0..hc {
            res[s * ne..(s + 1) * ne].copy_from_slice(&emb);
        }
        let ple_emb = self.ple_table.as_ref().map(|t| ple::gather(c.ple.as_ref().unwrap(), t, &st.tokens));
        if let Some(e) = &ple_emb {
            tap(&mut taps, "ple_embd", -1, e);
        }
        for (il, l) in self.layers.iter().enumerate() {
            if let (Some(w), Some(e)) = (&l.ple, &ple_emb) {
                self.ple_block(w, e, &mut res, &mut st.ple_hist, il, &mut taps);
            }
            let (cur, inj) = hc_mix(c, &l.hc_attn, &res);
            tap(&mut taps, "hc_mixed", il as i32, &cur);
            let a = match (&l.mixer, &mut st.layers[il]) {
                (Mixer::Attn(w), LayerState::Attn { k, v, idx_raw, idx_pool }) => self.attention(il, w, &cur, st.pos, &place, k, v, idx_raw, idx_pool),
                (Mixer::Lin(w), LayerState::Lin { conv, s }) => self.delta_net(w, &cur, conv, s),
                _ => unreachable!(),
            };
            tap(&mut taps, if c.recurrent[il] { "linear_attn_out" } else { "attn_output" }, il as i32, &a);
            // capture rows are `hc * n_embd` wide: AttnOut / FfnOut are what the block ADDED to each stream (`block * 2 sigmoid(inject_s)`),
            // so `FfnInp = layer input + AttnOut` and `LOut = FfnInp + FfnOut` hold per stream
            if hub.is_some_and(|h| h.want(il as u32, Tap::AttnOut)) {
                put(il, Tap::AttnOut, hcd, &hc_delta(c, &a, &inj));
            }
            hc_combine(c, &mut res, &a, &inj);
            put(il, Tap::FfnInp, hcd, &res);
            tap(&mut taps, "ffn_inp_streams", il as i32, &res);
            let (cur2, inj2) = hc_mix(c, &l.hc_ffn, &res);
            tap(&mut taps, "hc_mixed#1", il as i32, &cur2);
            if let Some(hb) = hub {
                let il32 = il as u32;
                if hb.want(il32, Tap::MoeTopk) || hb.want(il32, Tap::MoeWeights) {
                    let (ids, ws) = route(c, &l.router, &cur2);
                    let ids: Vec<u32> = ids.iter().map(|&i| i as u32).collect();
                    hb.routes(il32, pos as u32, &ids, &ws);
                }
            }
            let f = self.moe(il, l, &cur2, &mut taps);
            tap(&mut taps, "ffn_out", il as i32, &f);
            if hub.is_some_and(|h| h.want(il as u32, Tap::FfnOut)) {
                put(il, Tap::FfnOut, hcd, &hc_delta(c, &f, &inj2));
            }
            hc_combine(c, &mut res, &f, &inj2);
            tap(&mut taps, "l_last", il as i32, &res);
            put(il, Tap::LOut, hcd, &res);
        }
        st.pos += 1;
        st.last_h = res.clone();
        if let Some(h) = hub {
            h.commit();
        }
        if !want_logits {
            return None;
        }
        let (h, _) = hc_mix(c, &self.head, &res);
        tap(&mut taps, "result_norm", -1, &h);
        let mut logits = vec![0f32; c.vocab];
        matvec(&self.output, &h, &mut logits);
        Some(logits)
    }

    /// One step of the MTP block: the token `tok` at position `pos` paired with the trunk stream state `h` of position `pos - 1` (zeros for
    /// position 0, or the previous MTP step's `h_next` when drafting several steps). Returns the logits (the prediction for position
    /// `pos + 1`, like the trunk's logits at `pos`) and the block's own output stream state. The cache is cut back to `pos` first, so a
    /// speculative cell is simply overwritten.
    pub fn mtp_step(&self, ms: &mut MtpState, tok: u32, h: &[f32], pos: usize) -> (Vec<f32>, Vec<f32>) {
        let m = self.mtp.as_ref().expect("this file has no MTP block");
        let c = &self.cfg;
        let (ne, hc, hcd) = (c.n_embd, c.hc, c.hc_dim());
        let cell = c.n_head_kv * c.head_dim;
        ms.k.truncate(pos * cell);
        ms.v.truncate(pos * cell);
        assert_eq!(ms.k.len(), pos * cell, "MTP cache must hold every earlier position");
        let mut emb = vec![0f32; ne];
        self.embed(tok, pos, None, &mut emb);
        let en = rms_norm(&emb, &m.enorm, c.eps);
        let mut res = vec![0f32; hcd];
        let zeros = vec![0f32; hcd];
        let h = if h.len() == hcd { h } else { &zeros[..] };
        let mut inp = vec![0f32; 2 * ne];
        inp[..ne].copy_from_slice(&en);
        for s in 0..hc {
            let hn = rms_norm(&h[s * ne..(s + 1) * ne], &m.hnorm[s * ne..(s + 1) * ne], c.eps);
            inp[ne..].copy_from_slice(&hn);
            matvec(&m.eh, &inp, &mut res[s * ne..(s + 1) * ne]);
        }
        let l = &m.layer;
        let (cur, inj) = hc_mix(c, &l.hc_attn, &res);
        let (mut idx_raw, mut idx_pool) = (Vec::new(), Vec::new());
        let a = match &l.mixer {
            Mixer::Attn(w) => self.attention(c.n_layer, w, &cur, pos, &|cell| [cell as u32; 3], &mut ms.k, &mut ms.v, &mut idx_raw, &mut idx_pool),
            Mixer::Lin(_) => unreachable!("the MTP block is an attention layer"),
        };
        hc_combine(c, &mut res, &a, &inj);
        let (cur2, inj2) = hc_mix(c, &l.hc_ffn, &res);
        let f = self.moe(c.n_layer, l, &cur2, &mut None);
        hc_combine(c, &mut res, &f, &inj2);
        let (hh, _) = hc_mix(c, &m.head, &res);
        let mut logits = vec![0f32; c.vocab];
        matvec(&self.output, &hh, &mut logits);
        (logits, res)
    }

    fn ple_block(&self, w: &PleW<'_>, emb: &[f32], res: &mut [f32], hist: &mut Vec<f32>, il: usize, taps: &mut Option<&mut Taps>) {
        let c = &self.cfg;
        let p = c.ple.as_ref().unwrap();
        let (ne, hc, hcd) = (c.n_embd, c.hc, c.hc_dim());
        let mut key = vec![0f32; hcd];
        let mut value = vec![0f32; ne];
        matvec(&w.key, emb, &mut key);
        matvec(&w.value, emb, &mut value);
        let gn = |x: &[f32], wt: &[f32]| -> Vec<f32> {
            let mut o = vec![0f32; x.len()];
            for s in 0..hc {
                o[s * ne..(s + 1) * ne].copy_from_slice(&rms_norm(&x[s * ne..(s + 1) * ne], &wt[s * ne..(s + 1) * ne], c.eps));
            }
            o
        };
        let key = gn(&key, &w.norm_key);
        let query = gn(res, &w.norm_query);
        let mut gated = vec![0f32; hcd];
        let mut gates = vec![0f32; hc];
        for s in 0..hc {
            let sc = dot(&key[s * ne..(s + 1) * ne], &query[s * ne..(s + 1) * ne]) / (ne as f32).sqrt();
            let mag = sc.abs().max(1e-6).sqrt();
            let sgn = if sc > 0.0 { 1.0 } else if sc < 0.0 { -1.0 } else { 0.0 };
            let gate = sigmoid(sgn * mag);
            gates[s] = gate;
            for e in 0..ne {
                gated[s * ne + e] = value[e] * gate;
            }
        }
        tap(taps, "ple_gate", il as i32, &gates);
        let normalized = gn(&gated, &w.norm_conv);
        // depthwise causal conv, dilated by the n-gram size: out[c] = sum_k w[c][k] * x[c, t - (K-1-k)*dil]
        let (kern, dil) = (p.conv_kernel, p.ngram);
        let nh = p.hist();
        let mut conv_out = vec![0f32; hcd];
        for ch in 0..hcd {
            let mut sum = 0f32;
            for k in 0..kern {
                let back = (kern - 1 - k) * dil; // 0 = current column
                let xv = if back == 0 { normalized[ch] } else { hist[(nh - back) * hcd + ch] };
                sum += w.conv[ch * kern + k] * xv;
            }
            conv_out[ch] = silu(sum);
        }
        // history keeps the last `nh` columns, oldest first
        hist.copy_within(hcd.., 0);
        let n = hist.len();
        hist[n - hcd..].copy_from_slice(&normalized);
        tap(taps, "ple_conv_out", il as i32, &conv_out);
        for i in 0..hcd {
            res[i] += gated[i] + conv_out[i];
        }
    }

    fn attention(&self, il: usize, w: &AttnW<'_>, h: &[f32], pos: usize, place: &dyn Fn(usize) -> pics::At, kc: &mut Vec<f32>, vc: &mut Vec<f32>, idx_raw: &mut Vec<f32>, idx_pool: &mut Vec<f32>) -> Vec<f32> {
        let c = &self.cfg;
        let (nh, nkv, hd) = (c.n_head, c.n_head_kv, c.head_dim);
        let mut qf = vec![0f32; nh * hd * 2];
        matvec(&w.q, h, &mut qf);
        let mut k = vec![0f32; nkv * hd];
        let mut v = vec![0f32; nkv * hd];
        matvec(&w.k, h, &mut k);
        matvec(&w.v, h, &mut v);
        let mut q = vec![0f32; nh * hd];
        let mut gate = vec![0f32; nh * hd];
        for hh in 0..nh {
            q[hh * hd..(hh + 1) * hd].copy_from_slice(&qf[hh * 2 * hd..hh * 2 * hd + hd]);
            gate[hh * hd..(hh + 1) * hd].copy_from_slice(&qf[hh * 2 * hd + hd..(hh + 1) * 2 * hd]);
        }
        for hh in 0..nh {
            let s = &mut q[hh * hd..(hh + 1) * hd];
            let n = rms_norm(s, &w.q_norm, c.eps);
            s.copy_from_slice(&n);
            pics::rope(s, place(pos), c.n_rot, c.rope_base);
        }
        for hh in 0..nkv {
            let s = &mut k[hh * hd..(hh + 1) * hd];
            let n = rms_norm(s, &w.k_norm, c.eps);
            s.copy_from_slice(&n);
            pics::rope(s, place(pos), c.n_rot, c.rope_base);
        }
        // llama.cpp's default K/V cache is F16 and its CPU flash attention rounds Q to F16 too (emulated with LB_QWEN_ACTQ=1)
        if lb_qwen35::act_quant_enabled() {
            for t in k.iter_mut().chain(v.iter_mut()).chain(q.iter_mut()) {
                *t = half::f16::from_f32(*t).to_f32();
            }
        }
        kc.extend_from_slice(&k);
        vc.extend_from_slice(&v);
        let n = kc.len() / (nkv * hd);
        // QSA: which cells this token attends to (None = all of them)
        let sel: Option<Vec<usize>> = match &w.idx {
            Some(iw) if c.ratios[il] > 0 => qsa::select(c, iw, h, pos, place, idx_raw, idx_pool),
            _ => None,
        };
        let scale = 1.0 / (hd as f32).sqrt();
        let group = nh / nkv;
        let mut o = vec![0f32; nh * hd];
        o.par_chunks_mut(hd).enumerate().for_each(|(hh, oh)| {
            let kvh = hh / group;
            let qh = &q[hh * hd..(hh + 1) * hd];
            let cells: &dyn Fn(usize) -> usize = &|i| match &sel {
                Some(s) => s[i],
                None => i,
            };
            let m_cells = sel.as_ref().map(|s| s.len()).unwrap_or(n);
            let mut sc = vec![0f32; m_cells];
            for (i, s) in sc.iter_mut().enumerate() {
                let t = cells(i);
                let kk = &kc[(t * nkv + kvh) * hd..(t * nkv + kvh + 1) * hd];
                *s = dot(qh, kk) * scale;
            }
            let m = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0f32;
            for s in sc.iter_mut() {
                *s = (*s - m).exp();
                sum += *s;
            }
            for (i, s) in sc.iter().enumerate() {
                let t = cells(i);
                let vv = &vc[(t * nkv + kvh) * hd..(t * nkv + kvh + 1) * hd];
                let p = s / sum;
                for (od, vd) in oh.iter_mut().zip(vv) {
                    *od += p * vd;
                }
            }
        });
        for (oi, gi) in o.iter_mut().zip(&gate) {
            *oi *= sigmoid(*gi);
        }
        let mut out = vec![0f32; c.n_embd];
        matvec(&w.o, &o, &mut out);
        out
    }

    fn delta_net(&self, w: &LinW<'_>, h: &[f32], conv_state: &mut [f32], s: &mut [f32]) -> Vec<f32> {
        let c = &self.cfg;
        let (nv, ch) = (c.n_v_heads, c.conv_channels());
        let mut qkvz = vec![0f32; ch + c.d_inner];
        matvec(&w.qkv_z, h, &mut qkvz);
        let (qkv, z) = qkvz.split_at(ch);
        let mut ba = vec![0f32; 2 * nv];
        matvec(&w.beta_alpha, h, &mut ba);
        let beta: Vec<f32> = (0..nv).map(|i| sigmoid(ba[i])).collect();
        let g: Vec<f32> = (0..nv).map(|i| softplus(ba[nv + i] + w.dt_bias[i]) * w.a[i]).collect();
        // the one numerical difference from qwen35moe: the output gate of the gated norm is a sigmoid, not SiLU
        let gated = delta_net_core(&c.geom(), qkv, z, &beta, &g, &w.conv, &w.norm, conv_state, s, sigmoid);
        let mut y = vec![0f32; c.n_embd];
        matvec(&w.out, &gated, &mut y);
        y
    }

    /// One routed expert of layer `il` on the host for one token: `down(silu(gate h) * up h)`, `n_embd` floats, single thread (the CPU lane
    /// of the expert streamer computes cold experts with this while the card works on the hot ones).
    pub fn expert_cpu(&self, il: usize, e: usize, h: &[f32]) -> Vec<f32> {
        let c = &self.cfg;
        let (ne, ff) = (c.n_embd, c.ff_exp);
        let lw = &self.layers[il];
        let (rb_gu, rb_up, rb_dn) = (lw.gate_exps.ty.row_bytes(ne).unwrap(), lw.up_exps.ty.row_bytes(ne).unwrap(), lw.down_exps.ty.row_bytes(ff).unwrap());
        let mut buf = vec![0f32; ne.max(ff)];
        let mut hidden = vec![0f32; ff];
        for (r, o) in hidden.iter_mut().enumerate() {
            lw.gate_exps.ty.dequant_row(&lw.gate_exps.bytes[(e * ff + r) * rb_gu..(e * ff + r + 1) * rb_gu], &mut buf[..ne]);
            let g = dot(&buf[..ne], h);
            lw.up_exps.ty.dequant_row(&lw.up_exps.bytes[(e * ff + r) * rb_up..(e * ff + r + 1) * rb_up], &mut buf[..ne]);
            let u = dot(&buf[..ne], h);
            *o = silu(g) * u;
        }
        let mut y = vec![0f32; ne];
        for (r, o) in y.iter_mut().enumerate() {
            lw.down_exps.ty.dequant_row(&lw.down_exps.bytes[(e * ne + r) * rb_dn..(e * ne + r + 1) * rb_dn], &mut buf[..ff]);
            *o = dot(&buf[..ff], &hidden);
        }
        y
    }

    fn moe(&self, il: usize, lw: &Layer<'_>, h: &[f32], taps: &mut Option<&mut Taps>) -> Vec<f32> {
        let c = &self.cfg;
        let (ids, ws) = route(c, &lw.router, h);
        // LB_Q4_TRACE_ROUTE=<margin>: print every routing decision whose 8th and 9th router logits are closer than the margin (a
        // near tie: another engine's float noise can pick the other expert there). The call number gives the token: call / n_layer.
        if let Some(thr) = route_trace_margin() {
            let call = ROUTE_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let lg: Vec<f32> = (0..c.n_expert).map(|e| dot(&lw.router[e * c.n_embd..(e + 1) * c.n_embd], h)).collect();
            let mut order: Vec<usize> = (0..c.n_expert).collect();
            order.sort_by(|&a, &b| lg[b].total_cmp(&lg[a]).then(a.cmp(&b)));
            let gap = lg[order[c.n_used - 1]] - lg[order[c.n_used]];
            if gap < thr {
                eprintln!("route near-tie: token {} layer {il}: expert {} (logit {:.6}) in, expert {} ({:.6}) out, gap {:.2e}", call / c.n_layer, order[c.n_used - 1], lg[order[c.n_used - 1]], order[c.n_used], lg[order[c.n_used]], gap);
            }
        }
        let ne = c.n_embd;
        // all selected experts at once, rows in parallel (8 experts alone would leave most cores idle); each row's dot is the
        // same single dequantise-then-dot as `matvec`, so the result does not depend on how the rows are scheduled
        let (ff, nu) = (c.ff_exp, ids.len());
        let rb_gu = lw.gate_exps.ty.row_bytes(ne).unwrap();
        let rb_up = lw.up_exps.ty.row_bytes(ne).unwrap();
        let rb_dn = lw.down_exps.ty.row_bytes(ff).unwrap();
        let aq = lb_qwen35::act_quant_enabled();
        let hg = if aq { lb_qwen35::act_quant_roundtrip(lw.gate_exps.ty, h) } else { h.to_vec() };
        let hu = if aq { lb_qwen35::act_quant_roundtrip(lw.up_exps.ty, h) } else { h.to_vec() };
        let wave = lb_gguf::wave::get().filter(|v| !aq && v.takes(lw.gate_exps.ty, ff, ne) && v.takes(lw.up_exps.ty, ff, ne) && v.takes(lw.down_exps.ty, ne, ff));
        let mut hidden = vec![0f32; nu * ff];
        if let Some(v) = wave {
            const N: usize = 2 * lb_gguf::wave::ROWS;
            let a = lb_gguf::wave::Acts::new(h, 1);
            let of = |rb: usize, e: usize, n: usize, c: usize, len: usize| (e * n + c * N) * rb..(e * n + c * N + len) * rb;
            hidden.par_chunks_mut(ff).enumerate().for_each(|(k, chunk)| {
                chunk.par_chunks_mut(N).enumerate().for_each(|(c, o)| {
                    let (g, u) = (of(rb_gu, ids[k], ff, c, o.len()), of(rb_up, ids[k], ff, c, o.len()));
                    v.units((lw.gate_exps.ty, &lw.gate_exps.bytes[g]), (lw.up_exps.ty, &lw.up_exps.bytes[u]), false, ne, &a, o);
                });
            });
            let mut y = vec![0f32; nu * ne];
            y.par_chunks_mut(ne).enumerate().for_each(|(k, chunk)| {
                let a = lb_gguf::wave::Acts::new(&hidden[k * ff..(k + 1) * ff], 1);
                chunk.par_chunks_mut(4 * N).enumerate().for_each(|(c, o)| {
                    let d = of(rb_dn, ids[k], ne, 4 * c, o.len());
                    v.rows(lw.down_exps.ty, false, &lw.down_exps.bytes[d], ff, &a, o);
                });
            });
            return self.moe_end(il, lw, h, &ws, &y, taps);
        }
        hidden.par_chunks_mut(16).enumerate().for_each_init(
            || vec![0f32; ne],
            |buf, (ci, chunk)| {
                for (j, o) in chunk.iter_mut().enumerate() {
                    let idx = ci * 16 + j;
                    let (e, r) = (ids[idx / ff], idx % ff);
                    let grow = &lw.gate_exps.bytes[(e * ff + r) * rb_gu..(e * ff + r + 1) * rb_gu];
                    lw.gate_exps.ty.dequant_row(grow, buf);
                    let g = dot(buf, &hg);
                    let urow = &lw.up_exps.bytes[(e * ff + r) * rb_up..(e * ff + r + 1) * rb_up];
                    lw.up_exps.ty.dequant_row(urow, buf);
                    let u = dot(buf, &hu);
                    *o = silu(g) * u;
                }
            },
        );
        // each expert's hidden vector is its own activation row for the down matmul
        let hidden: Vec<f32> = if aq { hidden.chunks(ff).flat_map(|r| lb_qwen35::act_quant_roundtrip(lw.down_exps.ty, r)).collect() } else { hidden };
        let mut y = vec![0f32; nu * ne];
        y.par_chunks_mut(16).enumerate().for_each_init(
            || vec![0f32; ff],
            |buf, (ci, chunk)| {
                for (j, o) in chunk.iter_mut().enumerate() {
                    let idx = ci * 16 + j;
                    let (k, r) = (idx / ne, idx % ne);
                    let e = ids[k];
                    let drow = &lw.down_exps.bytes[(e * ne + r) * rb_dn..(e * ne + r + 1) * rb_dn];
                    lw.down_exps.ty.dequant_row(drow, buf);
                    *o = dot(buf, &hidden[k * ff..(k + 1) * ff]);
                }
            },
        );
        self.moe_end(il, lw, h, &ws, &y, taps)
    }

    /// The experts' outputs `y` by their weights, and the shared expert.
    fn moe_end(&self, il: usize, lw: &Layer<'_>, h: &[f32], ws: &[f32], y: &[f32], taps: &mut Option<&mut Taps>) -> Vec<f32> {
        let ne = self.cfg.n_embd;
        let mut out = vec![0f32; ne];
        for (k, &wt) in ws.iter().enumerate() {
            for (o, yi) in out.iter_mut().zip(&y[k * ne..(k + 1) * ne]) {
                *o += wt * yi;
            }
        }
        tap(taps, "ffn_moe_out", il as i32, &out);
        let sh = swiglu(&lw.sh_gate, &lw.sh_up, &lw.sh_down, h);
        let gate = sigmoid(dot(&lw.sh_gate_inp, h));
        let gated: Vec<f32> = sh.iter().map(|s| gate * s).collect();
        tap(taps, "ffn_shexp_gated", il as i32, &gated);
        for (o, s) in out.iter_mut().zip(&gated) {
            *o += s;
        }
        out
    }
}

fn tap(taps: &mut Option<&mut Taps>, name: &str, il: i32, v: &[f32]) {
    if let Some(t) = taps.as_deref_mut() {
        // "name#k" = the k-th repeat of a name within a layer, written like the reference harness does: "name-il#k"
        let key = match name.split_once('#') {
            Some((base, k)) => format!("{base}-{il}#{k}"),
            None => format!("{name}-{il}"),
        };
        t.entry(key).or_default().extend_from_slice(v);
    }
}

/// The HC mixer: returns the mixed sub-layer input (`n_embd`) and the `hc` injection logits (empty for the output head).
pub fn hc_mix(c: &Config, m: &Hc<'_>, x: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let (ne, hc, hcd) = (c.n_embd, c.hc, c.hc_dim());
    let inv = 1.0 / hc as f32;
    let mut xn = vec![0f32; hcd];
    for s in 0..hc {
        xn[s * ne..(s + 1) * ne].copy_from_slice(&rms_norm(&x[s * ne..(s + 1) * ne], &m.norm[s * ne..(s + 1) * ne], c.eps));
    }
    let mut lo = vec![0f32; c.hc_lr];
    matvec(&m.down, &xn, &mut lo);
    for v in lo.iter_mut() {
        *v = silu(*v * inv);
    }
    let mut gate = vec![0f32; hcd];
    matvec(&m.up, &lo, &mut gate);
    let mut mixed = vec![0f32; ne];
    for s in 0..hc {
        for e in 0..ne {
            mixed[e] += xn[s * ne + e] * sigmoid(gate[s * ne + e]);
        }
    }
    for v in mixed.iter_mut() {
        *v *= inv;
    }
    let inject = match &m.inject {
        Some(w) => {
            let mut i = vec![0f32; hc];
            matvec(w, &xn, &mut i);
            i.iter_mut().for_each(|v| *v *= inv);
            i
        }
        None => Vec::new(),
    };
    (mixed, inject)
}

/// What [`hc_combine`] adds to each stream: `block_out * 2 * sigmoid(inject[s])`, `[stream][n_embd]`.
pub fn hc_delta(c: &Config, block: &[f32], inject: &[f32]) -> Vec<f32> {
    let ne = c.n_embd;
    let mut d = vec![0f32; c.hc_dim()];
    for s in 0..c.hc {
        let w = 2.0 * sigmoid(inject[s]);
        for e in 0..ne {
            d[s * ne + e] = block[e] * w;
        }
    }
    d
}

/// `res[s] += block_out * 2 * sigmoid(inject[s])`.
pub fn hc_combine(c: &Config, res: &mut [f32], block: &[f32], inject: &[f32]) {
    let ne = c.n_embd;
    for s in 0..c.hc {
        let w = 2.0 * sigmoid(inject[s]);
        for e in 0..ne {
            res[s * ne + e] += block[e] * w;
        }
    }
}

/// Softmax over all experts, top-k, weights renormalised.
static ROUTE_CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn route_trace_margin() -> Option<f32> {
    static M: std::sync::OnceLock<Option<f32>> = std::sync::OnceLock::new();
    *M.get_or_init(|| std::env::var("LB_Q4_TRACE_ROUTE").ok().and_then(|v| v.parse().ok()))
}

/// The `keep` experts a router scores highest, best first.
pub fn route_ranked(c: &Config, router: &[f32], h: &[f32], keep: usize) -> Vec<usize> {
    let l: Vec<f32> = (0..c.n_expert).map(|e| dot(&router[e * c.n_embd..(e + 1) * c.n_embd], h)).collect();
    let mut idx: Vec<usize> = (0..c.n_expert).collect();
    idx.sort_by(|&a, &b| l[b].total_cmp(&l[a]).then(a.cmp(&b)));
    idx.truncate(keep);
    idx
}

pub fn route(c: &Config, router: &[f32], h: &[f32]) -> (Vec<usize>, Vec<f32>) {
    let logits: Vec<f32> = (0..c.n_expert).map(|e| dot(&router[e * c.n_embd..(e + 1) * c.n_embd], h)).collect();
    let m = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut p: Vec<f32> = logits.iter().map(|l| (l - m).exp()).collect();
    let s: f32 = p.iter().sum();
    p.iter_mut().for_each(|x| *x /= s);
    let mut idx: Vec<usize> = (0..c.n_expert).collect();
    idx.sort_by(|&a, &b| p[b].total_cmp(&p[a]).then(a.cmp(&b)));
    idx.truncate(c.n_used);
    let sum: f32 = idx.iter().map(|&i| p[i]).sum();
    let w = idx.iter().map(|&i| p[i] / sum).collect();
    (idx, w)
}

fn swiglu(gate: &QuantMat<'_>, up: &QuantMat<'_>, down: &QuantMat<'_>, h: &[f32]) -> Vec<f32> {
    let mut g = vec![0f32; gate.rows];
    let mut u = vec![0f32; up.rows];
    matvec(gate, h, &mut g);
    matvec(up, h, &mut u);
    for (gi, ui) in g.iter_mut().zip(&u) {
        *gi = silu(*gi) * ui;
    }
    let mut y = vec![0f32; down.rows];
    matvec(down, &g, &mut y);
    y
}

fn load_layer<'a>(g: &'a GgufSet, c: &Config, il: usize) -> Result<Layer<'a>> {
    let p = format!("blk.{il}.");
    let (ne, hcd) = (c.n_embd, c.hc_dim());
    let hc_attn = load_hc(g, c, &p, "hc_attn_down_inject", "hc_attn_down", Some("hc_attn_inject"), "hc_attn_up", "hc_attn_norm")?;
    let hc_ffn = load_hc(g, c, &p, "hc_ffn_down_inject", "hc_ffn_down", Some("hc_ffn_inject"), "hc_ffn_up", "hc_ffn_norm")?;
    let mixer = if c.recurrent.get(il).copied().unwrap_or(false) {
        let ch = c.conv_channels();
        let qkv_z = if g.tensor(&format!("{p}attn_qkv_gate.weight")).is_some() {
            qmat_shape(g, &format!("{p}attn_qkv_gate.weight"), ch + c.d_inner, ne)?
        } else {
            bail!("{p}attn_qkv_gate.weight missing (unmerged qkv/gate files are not handled)");
        };
        let beta_alpha = qmat_shape(g, &format!("{p}ssm_beta_alpha.weight"), 2 * c.n_v_heads, ne)?;
        Mixer::Lin(LinW {
            qkv_z,
            beta_alpha,
            conv: vecf(g, &format!("{p}ssm_conv1d.weight"), ch * c.d_conv)?,
            a: vecf(g, &format!("{p}ssm_a"), c.n_v_heads)?,
            dt_bias: vecf(g, &format!("{p}ssm_dt.bias"), c.n_v_heads)?,
            norm: vecf(g, &format!("{p}ssm_norm.weight"), c.head_k)?,
            out: qmat_shape(g, &format!("{p}ssm_out.weight"), ne, c.d_inner)?,
        })
    } else {
        let (nh, nkv, hd) = (c.n_head, c.n_head_kv, c.head_dim);
        let idx = if c.ratios[il] > 0 {
            Some(IdxW {
                q_proj: qmat_shape(g, &format!("{p}indexer.q_proj.weight"), c.idx_heads * c.idx_dim, ne)?,
                k_proj: qmat_shape(g, &format!("{p}indexer.k_proj.weight"), c.idx_dim, ne)?,
                q_norm: vecf(g, &format!("{p}indexer.q_norm.weight"), c.idx_dim)?,
                k_norm: vecf(g, &format!("{p}indexer.k_norm.weight"), c.idx_dim)?,
            })
        } else {
            None
        };
        Mixer::Attn(AttnW {
            q: qmat_shape(g, &format!("{p}attn_q.weight"), nh * hd * 2, ne)?,
            k: qmat_shape(g, &format!("{p}attn_k.weight"), nkv * hd, ne)?,
            v: qmat_shape(g, &format!("{p}attn_v.weight"), nkv * hd, ne)?,
            o: qmat_shape(g, &format!("{p}attn_output.weight"), ne, nh * hd)?,
            q_norm: vecf(g, &format!("{p}attn_q_norm.weight"), hd)?,
            k_norm: vecf(g, &format!("{p}attn_k_norm.weight"), hd)?,
            idx,
        })
    };
    let ple = match (&c.ple, il) {
        (Some(pc), _) if pc.layer == il => Some(PleW {
            key: qmat_shape(g, &format!("{p}ple_key.weight"), hcd, ne)?,
            value: qmat_shape(g, &format!("{p}ple_value.weight"), ne, ne)?,
            norm_key: vecf(g, &format!("{p}ple_norm_key.weight"), hcd)?,
            norm_query: vecf(g, &format!("{p}ple_norm_query.weight"), hcd)?,
            norm_conv: vecf(g, &format!("{p}ple_norm_conv.weight"), hcd)?,
            conv: vecf(g, &format!("{p}ple_conv1d.weight"), hcd * pc.conv_kernel)?,
        }),
        _ => None,
    };
    let _ = GgmlType::F32;
    Ok(Layer {
        hc_attn,
        hc_ffn,
        mixer,
        ple,
        router: vecf(g, &format!("{p}ffn_gate_inp.weight"), c.n_expert * ne)?,
        gate_exps: qmat(g, &format!("{p}ffn_gate_exps.weight"))?,
        up_exps: qmat(g, &format!("{p}ffn_up_exps.weight"))?,
        down_exps: qmat(g, &format!("{p}ffn_down_exps.weight"))?,
        sh_gate: qmat_shape(g, &format!("{p}ffn_gate_shexp.weight"), c.ff_shexp, ne)?,
        sh_up: qmat_shape(g, &format!("{p}ffn_up_shexp.weight"), c.ff_shexp, ne)?,
        sh_down: qmat_shape(g, &format!("{p}ffn_down_shexp.weight"), ne, c.ff_shexp)?,
        sh_gate_inp: vecf(g, &format!("{p}ffn_gate_inp_shexp.weight"), ne)?,
    })
}

pub fn argmax(v: &[f32]) -> usize {
    let mut b = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[b] {
            b = i;
        }
    }
    b
}

/// Quant types the file uses with element counts (for a dequantiser coverage check).
pub fn types_used(g: &GgufSet) -> Vec<(GgmlType, usize)> {
    let mut m: std::collections::BTreeMap<String, (GgmlType, usize)> = Default::default();
    for (_, t) in g.tensors() {
        let e = m.entry(t.ty.name()).or_insert((t.ty, 0));
        e.1 += t.n_elems();
    }
    m.into_values().collect()
}

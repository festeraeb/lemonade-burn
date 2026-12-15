//! `kimi-linear` CPU reference decoder (Kimi-Linear-48B-A3B-Instruct), written from llama.cpp b12973
//! `src/models/kimi-linear.cpp` and the ggml CPU ops it uses (MIT); the code is this engine's own. Facts and check results:
//! `docs/KIMI_LINEAR.md`.
//!
//! The pass (per token, 27 layers, hidden 2304, plain residual stream, RMS norms, no rotary anywhere):
//! * 20 KDA layers (Kimi Delta Attention, `head_count_kv == 0`): q/k/v projections, causal depthwise conv (4 taps, per
//!   channel) + SiLU, L2 norm of q and k per head, a delta rule with a PER-CHANNEL decay `exp(g)` on the key axis
//!   (`g = softplus(f_b(f_a(x)) + dt_bias) * -exp(A_log)`), beta = sigmoid, output RMS-normed per head and gated by
//!   `sigmoid(g_b(g_a(x)))`;
//! * 7 MLA layers (3, 7, 11, 15, 19, 23, 26; `head_count_kv == 1`): NO rope (q_pe / k_pe are used as stored). The cache is
//!   the latent `kv_c` (512, RMS-normed) plus `k_pe` (64) per position; `wk_b` absorbs into q_nope, `wv_b` expands the
//!   latent context, 32 heads x 192 (128 nope + 64 pe), scale `1/sqrt(192)`;
//! * FFN: layer 0 dense SwiGLU (9216); layers 1.. a 256-expert MoE (sigmoid router, selection on `sigmoid + exp_probs_b`,
//!   weights = the unbiased sigmoids of the 8 picked, renormalised to sum 1 and times 2.446) plus one shared SwiGLU expert.

#[cfg(feature = "gpu")]
pub mod dev;
/// Host-side pieces of the device path that need no device (slot packing, the expert LRU ring, layer split, Q5_0 re-encode).
pub mod host;

use anyhow::{anyhow, bail, Result};
use lb_gguf::{GgmlType, GgufSet, QuantMat};
use lb_qwen35::{act_quant_enabled, act_quant_roundtrip, dot, matvec, rms_norm, sigmoid, silu, softplus};
use rayon::prelude::*;

#[derive(Clone, Debug)]
pub struct Config {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub eps: f32,
    pub n_expert: usize,
    pub n_used: usize,
    pub ff_exp: usize,
    pub ff_dense: usize,
    pub n_dense_lead: usize,
    pub w_scale: f32,
    pub gating: u32,
    pub d_conv: usize,
    pub kda_dim: usize,
    pub kv_lora: usize,
    pub n_rot: usize,
    pub k_mla: usize,
    pub v_mla: usize,
    pub vocab: usize,
    /// `true` for KDA (recurrent) layers
    pub recurrent: Vec<bool>,
}

impl Config {
    pub fn from_gguf(g: &GgufSet) -> Result<Self> {
        let arch = g.meta_str("general.architecture").unwrap_or("");
        if arch != "kimi-linear" {
            bail!("architecture {arch:?}, this crate loads kimi-linear");
        }
        let u = |k: &str| g.meta_u64(&format!("kimi-linear.{k}")).map(|v| v as usize).ok_or_else(|| anyhow!("missing kimi-linear.{k}"));
        let f = |k: &str| g.meta_f64(&format!("kimi-linear.{k}")).map(|v| v as f32).ok_or_else(|| anyhow!("missing kimi-linear.{k}"));
        let n_layer = u("block_count")?;
        let kv = g.meta_u64_array("kimi-linear.attention.head_count_kv").ok_or_else(|| anyhow!("missing head_count_kv array"))?;
        if kv.len() < n_layer {
            bail!("head_count_kv has {} entries for {n_layer} layers", kv.len());
        }
        let c = Config {
            n_layer,
            n_embd: u("embedding_length")?,
            n_head: u("attention.head_count")?,
            eps: f("attention.layer_norm_rms_epsilon")?,
            n_expert: u("expert_count")?,
            n_used: u("expert_used_count")?,
            ff_exp: u("expert_feed_forward_length")?,
            ff_dense: u("feed_forward_length")?,
            n_dense_lead: g.meta_u64("kimi-linear.leading_dense_block_count").unwrap_or(0) as usize,
            w_scale: f("expert_weights_scale")?,
            gating: u("expert_gating_func")? as u32,
            d_conv: u("ssm.conv_kernel")?,
            kda_dim: u("kda.head_dim")?,
            kv_lora: u("attention.kv_lora_rank")?,
            n_rot: u("rope.dimension_count")?,
            k_mla: u("attention.key_length_mla")?,
            v_mla: u("attention.value_length_mla")?,
            vocab: g.tensor("token_embd.weight").map(|t| t.dims[1]).ok_or_else(|| anyhow!("no token_embd"))?,
            recurrent: kv.iter().take(n_layer).map(|&v| v == 0).collect(),
        };
        if c.gating != 2 {
            bail!("expert_gating_func {} (this crate implements 2 = sigmoid)", c.gating);
        }
        if g.meta_u64("kimi-linear.expert_shared_count") != Some(1) || g.meta_u64("kimi-linear.expert_group_used_count").unwrap_or(1) != 1 {
            bail!("one shared expert and no expert groups expected");
        }
        Ok(c)
    }
    pub fn d_inner(&self) -> usize {
        self.n_head * self.kda_dim
    }
    pub fn nope(&self) -> usize {
        self.k_mla - self.n_rot
    }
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

pub struct KdaW<'a> {
    pub q: QuantMat<'a>,
    pub k: QuantMat<'a>,
    pub v: QuantMat<'a>,
    pub q_conv: Vec<f32>, // [d_inner][d_conv]
    pub k_conv: Vec<f32>,
    pub v_conv: Vec<f32>,
    pub f_a: QuantMat<'a>,
    pub f_b: QuantMat<'a>,
    pub g_a: QuantMat<'a>,
    pub g_b: QuantMat<'a>,
    pub beta: QuantMat<'a>,
    pub a: Vec<f32>,       // [n_head], already -exp(A_log)
    pub dt_bias: Vec<f32>, // [d_inner]
    pub o_norm: Vec<f32>,  // [kda_dim]
    pub o: QuantMat<'a>,
}

pub struct MlaW<'a> {
    pub q: QuantMat<'a>,    // [n_head * k_mla]
    pub kv_a: QuantMat<'a>, // [kv_lora + n_rot]
    pub kv_a_norm: Vec<f32>,
    pub wk_b: QuantMat<'a>, // rows n_head * kv_lora (row h*kv_lora + r), cols nope
    pub wv_b: QuantMat<'a>, // rows n_head * v_mla (row h*v_mla + j), cols kv_lora
    pub o: QuantMat<'a>,
}

pub enum Mixer<'a> {
    Kda(KdaW<'a>),
    Mla(MlaW<'a>),
}

pub enum Ffn<'a> {
    Dense { gate: QuantMat<'a>, up: QuantMat<'a>, down: QuantMat<'a> },
    Moe {
        router: Vec<f32>, // [n_expert][n_embd]
        probs_b: Vec<f32>,
        gate_exps: QuantMat<'a>,
        up_exps: QuantMat<'a>,
        down_exps: QuantMat<'a>,
        sh_gate: QuantMat<'a>,
        sh_up: QuantMat<'a>,
        sh_down: QuantMat<'a>,
    },
}

pub struct Layer<'a> {
    pub attn_norm: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub mixer: Mixer<'a>,
    pub ffn: Ffn<'a>,
}

pub struct Model<'a> {
    pub cfg: Config,
    pub tok_embd: QuantMat<'a>,
    pub output: QuantMat<'a>,
    pub output_norm: Vec<f32>,
    pub layers: Vec<Layer<'a>>,
}

#[derive(Clone)]
pub enum LayerState {
    /// conv history of q, k, v (`[d_conv-1][d_inner]` each, oldest first) and the delta state `[n_head][v][k]`
    Kda { conv: [Vec<f32>; 3], s: Vec<f32> },
    /// per position: `kv_lora` normed latent then `n_rot` k_pe (rounded to f16 like llama.cpp's default cache)
    Mla { kv: Vec<f32> },
}

#[derive(Clone)]
pub struct State {
    pub pos: usize,
    pub layers: Vec<LayerState>,
}

/// Called with `(name, layer, values)` for the checked intermediates.
pub type Tap<'t> = &'t mut dyn FnMut(&str, usize, &[f32]);

fn kv16_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LB_KIMI_KV16").map(|v| v != "0").unwrap_or(true))
}

/// `LB_KIMI_KV=q8`: the MLA cache is stored as q8_0 (blocks of 32, scale `amax / 127`, value `floor(x * 127 / amax + 0.5)`), as on the device
pub fn kv_q8() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LB_KIMI_KV").map(|v| v == "q8").unwrap_or(false))
}

fn q8_roundtrip(x: &mut [f32]) {
    for blk in x.as_chunks_mut::<32>().0 {
        let amax = blk.iter().fold(0f32, |m, v| m.max(v.abs()));
        let sc = amax / 127.0;
        let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        for v in blk.iter_mut() {
            *v = (*v * inv + 0.5).floor() * sc;
        }
    }
}

fn f16r(x: f32) -> f32 {
    half::f16::from_f32(x).to_f32()
}

impl<'a> Model<'a> {
    pub fn load(g: &'a GgufSet) -> Result<Self> {
        let cfg = Config::from_gguf(g)?;
        let c = &cfg;
        let ne = c.n_embd;
        let di = c.d_inner();
        let mut layers = Vec::with_capacity(c.n_layer);
        for il in 0..c.n_layer {
            let p = format!("blk.{il}.");
            let mixer = if c.recurrent[il] {
                Mixer::Kda(KdaW {
                    q: qmat_shape(g, &format!("{p}attn_q.weight"), di, ne)?,
                    k: qmat_shape(g, &format!("{p}attn_k.weight"), di, ne)?,
                    v: qmat_shape(g, &format!("{p}attn_v.weight"), di, ne)?,
                    q_conv: vecf(g, &format!("{p}ssm_conv1d_q.weight"), di * c.d_conv)?,
                    k_conv: vecf(g, &format!("{p}ssm_conv1d_k.weight"), di * c.d_conv)?,
                    v_conv: vecf(g, &format!("{p}ssm_conv1d_v.weight"), di * c.d_conv)?,
                    f_a: qmat_shape(g, &format!("{p}ssm_f_a.weight"), c.kda_dim, ne)?,
                    f_b: qmat_shape(g, &format!("{p}ssm_f_b.weight"), di, c.kda_dim)?,
                    g_a: qmat_shape(g, &format!("{p}ssm_g_a.weight"), c.kda_dim, ne)?,
                    g_b: qmat_shape(g, &format!("{p}ssm_g_b.weight"), di, c.kda_dim)?,
                    beta: qmat_shape(g, &format!("{p}ssm_beta.weight"), c.n_head, ne)?,
                    a: vecf(g, &format!("{p}ssm_a"), c.n_head)?,
                    dt_bias: vecf(g, &format!("{p}ssm_dt.bias"), di)?,
                    o_norm: vecf(g, &format!("{p}ssm_norm.weight"), c.kda_dim)?,
                    o: qmat_shape(g, &format!("{p}attn_output.weight"), ne, di)?,
                })
            } else {
                if g.tensor(&format!("{p}attn_q_a.weight")).is_some() {
                    bail!("{p}: q-lora MLA is not implemented (this model has none)");
                }
                Mixer::Mla(MlaW {
                    q: qmat_shape(g, &format!("{p}attn_q.weight"), c.n_head * c.k_mla, ne)?,
                    kv_a: qmat_shape(g, &format!("{p}attn_kv_a_mqa.weight"), c.kv_lora + c.n_rot, ne)?,
                    kv_a_norm: vecf(g, &format!("{p}attn_kv_a_norm.weight"), c.kv_lora)?,
                    wk_b: qmat_shape(g, &format!("{p}attn_k_b.weight"), c.n_head * c.kv_lora, c.nope())?,
                    wv_b: qmat_shape(g, &format!("{p}attn_v_b.weight"), c.n_head * c.v_mla, c.kv_lora)?,
                    o: qmat_shape(g, &format!("{p}attn_output.weight"), ne, c.n_head * c.v_mla)?,
                })
            };
            let ffn = if il < c.n_dense_lead {
                Ffn::Dense {
                    gate: qmat_shape(g, &format!("{p}ffn_gate.weight"), c.ff_dense, ne)?,
                    up: qmat_shape(g, &format!("{p}ffn_up.weight"), c.ff_dense, ne)?,
                    down: qmat_shape(g, &format!("{p}ffn_down.weight"), ne, c.ff_dense)?,
                }
            } else {
                Ffn::Moe {
                    router: vecf(g, &format!("{p}ffn_gate_inp.weight"), c.n_expert * ne)?,
                    probs_b: vecf(g, &format!("{p}exp_probs_b.bias"), c.n_expert)?,
                    gate_exps: qmat_shape(g, &format!("{p}ffn_gate_exps.weight"), c.n_expert * c.ff_exp, ne)?,
                    up_exps: qmat_shape(g, &format!("{p}ffn_up_exps.weight"), c.n_expert * c.ff_exp, ne)?,
                    down_exps: qmat_shape(g, &format!("{p}ffn_down_exps.weight"), c.n_expert * ne, c.ff_exp)?,
                    sh_gate: qmat_shape(g, &format!("{p}ffn_gate_shexp.weight"), c.ff_exp, ne)?,
                    sh_up: qmat_shape(g, &format!("{p}ffn_up_shexp.weight"), c.ff_exp, ne)?,
                    sh_down: qmat_shape(g, &format!("{p}ffn_down_shexp.weight"), ne, c.ff_exp)?,
                }
            };
            layers.push(Layer { attn_norm: vecf(g, &format!("{p}attn_norm.weight"), ne)?, ffn_norm: vecf(g, &format!("{p}ffn_norm.weight"), ne)?, mixer, ffn });
        }
        Ok(Self {
            tok_embd: qmat_shape(g, "token_embd.weight", c.vocab, ne)?,
            output: qmat_shape(g, "output.weight", c.vocab, ne)?,
            output_norm: vecf(g, "output_norm.weight", ne)?,
            layers,
            cfg,
        })
    }

    pub fn new_state(&self) -> State {
        let c = &self.cfg;
        let di = c.d_inner();
        State {
            pos: 0,
            layers: self
                .layers
                .iter()
                .map(|l| match l.mixer {
                    Mixer::Kda(_) => LayerState::Kda { conv: [vec![0.0; (c.d_conv - 1) * di], vec![0.0; (c.d_conv - 1) * di], vec![0.0; (c.d_conv - 1) * di]], s: vec![0.0; c.n_head * c.kda_dim * c.kda_dim] },
                    Mixer::Mla(_) => LayerState::Mla { kv: Vec::new() },
                })
                .collect(),
        }
    }

    pub fn embed(&self, tok: u32) -> Vec<f32> {
        let mut x = vec![0f32; self.cfg.n_embd];
        self.tok_embd.dequant_row(tok as usize, &mut x);
        x
    }

    /// One token. Returns the logits when `want_logits`.
    pub fn forward(&self, st: &mut State, tok: u32, want_logits: bool, mut tap: Option<Tap<'_>>) -> Option<Vec<f32>> {
        let c = &self.cfg;
        let mut h = self.embed(tok);
        if let Some(t) = tap.as_mut() {
            t("model.embed_tokens", 0, &h);
        }
        for (il, (lw, ls)) in self.layers.iter().zip(st.layers.iter_mut()).enumerate() {
            let x = rms_norm(&h, &lw.attn_norm, c.eps);
            let a = match (&lw.mixer, ls) {
                (Mixer::Kda(w), LayerState::Kda { conv, s }) => self.kda(w, &x, conv, s),
                (Mixer::Mla(w), LayerState::Mla { kv }) => self.mla(w, &x, kv),
                _ => unreachable!("layer state kind"),
            };
            if let Some(t) = tap.as_mut() {
                t(if c.recurrent[il] { "kda_out" } else { "mla_out" }, il, &a);
            }
            for (hi, ai) in h.iter_mut().zip(&a) {
                *hi += ai;
            }
            if let Some(t) = tap.as_mut() {
                t("ffn_inp", il, &h);
            }
            let x = rms_norm(&h, &lw.ffn_norm, c.eps);
            let f = match &lw.ffn {
                Ffn::Dense { gate, up, down } => swiglu(gate, up, down, &x),
                Ffn::Moe { .. } => self.moe(il, lw, &x, &mut tap),
            };
            for (hi, fi) in h.iter_mut().zip(&f) {
                *hi += fi;
            }
            if let Some(t) = tap.as_mut() {
                t("l_out", il, &h);
            }
        }
        st.pos += 1;
        if !want_logits {
            return None;
        }
        let hn = rms_norm(&h, &self.output_norm, c.eps);
        if let Some(t) = tap.as_mut() {
            t("result_norm", 0, &hn);
        }
        let mut logits = vec![0f32; c.vocab];
        matvec(&self.output, &hn, &mut logits);
        Some(logits)
    }

    fn kda(&self, w: &KdaW<'_>, x: &[f32], conv: &mut [Vec<f32>; 3], s: &mut [f32]) -> Vec<f32> {
        let c = &self.cfg;
        let (di, hd, nh, kd) = (c.d_inner(), c.kda_dim, c.n_head, c.d_conv);
        let mut proj = [vec![0f32; di], vec![0f32; di], vec![0f32; di]];
        matvec(&w.q, x, &mut proj[0]);
        matvec(&w.k, x, &mut proj[1]);
        matvec(&w.v, x, &mut proj[2]);
        let convw = [&w.q_conv, &w.k_conv, &w.v_conv];
        let mut act = [vec![0f32; di], vec![0f32; di], vec![0f32; di]];
        for i in 0..3 {
            let st = &mut conv[i];
            for ch in 0..di {
                let mut sum = 0f32;
                for t in 0..kd - 1 {
                    sum += st[t * di + ch] * convw[i][ch * kd + t];
                }
                sum += proj[i][ch] * convw[i][ch * kd + kd - 1];
                act[i][ch] = silu(sum);
            }
            for t in 0..kd - 2 {
                let (a, b) = st.split_at_mut((t + 1) * di);
                a[t * di..(t + 1) * di].copy_from_slice(&b[..di]);
            }
            st[(kd - 2) * di..(kd - 1) * di].copy_from_slice(&proj[i]);
        }
        let [mut q, mut k, v] = act;
        for hh in 0..nh {
            lb_qwen35::l2_norm(&mut q[hh * hd..(hh + 1) * hd], c.eps);
            lb_qwen35::l2_norm(&mut k[hh * hd..(hh + 1) * hd], c.eps);
        }
        // per-channel log decay
        let mut fa = vec![0f32; hd];
        matvec(&w.f_a, x, &mut fa);
        let mut g = vec![0f32; di];
        matvec(&w.f_b, &fa, &mut g);
        for (i, gi) in g.iter_mut().enumerate() {
            *gi = softplus(*gi + w.dt_bias[i]) * w.a[i / hd];
        }
        let mut beta = vec![0f32; nh];
        matvec(&w.beta, x, &mut beta);
        beta.iter_mut().for_each(|b| *b = sigmoid(*b));
        let scale = 1.0 / (hd as f32).sqrt();
        let mut out = vec![0f32; di];
        s.par_chunks_mut(hd * hd).zip(out.par_chunks_mut(hd)).enumerate().for_each(|(hh, (st, oh))| {
            let kh = &k[hh * hd..(hh + 1) * hd];
            let qh = &q[hh * hd..(hh + 1) * hd];
            let vh = &v[hh * hd..(hh + 1) * hd];
            let dec: Vec<f32> = g[hh * hd..(hh + 1) * hd].iter().map(|x| x.exp()).collect();
            for j in 0..hd {
                let row = &mut st[j * hd..(j + 1) * hd];
                for (r, d) in row.iter_mut().zip(&dec) {
                    *r *= d;
                }
                let sk = dot(row, kh);
                let d = (vh[j] - sk) * beta[hh];
                for (r, kj) in row.iter_mut().zip(kh) {
                    *r += kj * d;
                }
                oh[j] = dot(row, qh) * scale;
            }
        });
        // output gate
        let mut ga = vec![0f32; hd];
        matvec(&w.g_a, x, &mut ga);
        let mut g2 = vec![0f32; di];
        matvec(&w.g_b, &ga, &mut g2);
        let mut gated = vec![0f32; di];
        for hh in 0..nh {
            let n = rms_norm(&out[hh * hd..(hh + 1) * hd], &w.o_norm, c.eps);
            for i in 0..hd {
                gated[hh * hd + i] = n[i] * sigmoid(g2[hh * hd + i]);
            }
        }
        let mut y = vec![0f32; c.n_embd];
        matvec(&w.o, &gated, &mut y);
        y
    }

    fn mla(&self, w: &MlaW<'_>, x: &[f32], kv: &mut Vec<f32>) -> Vec<f32> {
        let c = &self.cfg;
        let (nh, nope, rope, lora, vd) = (c.n_head, c.nope(), c.n_rot, c.kv_lora, c.v_mla);
        let cell = lora + rope;
        let mut q = vec![0f32; nh * c.k_mla];
        matvec(&w.q, x, &mut q);
        let mut kvp = vec![0f32; cell];
        matvec(&w.kv_a, x, &mut kvp);
        let cmpr = rms_norm(&kvp[..lora], &w.kv_a_norm, c.eps);
        if kv_q8() {
            let mut cell_v: Vec<f32> = cmpr.iter().copied().chain(kvp[lora..].iter().copied()).collect();
            q8_roundtrip(&mut cell_v);
            kv.extend(cell_v);
        } else {
            let r = |v: f32| if kv16_on() { f16r(v) } else { v };
            kv.extend(cmpr.iter().map(|&v| r(v)));
            kv.extend(kvp[lora..].iter().map(|&v| r(v)));
        }
        let n = kv.len() / cell;
        // absorb wk_b into q_nope: q_abs[h][r] = wk_b[h*lora + r, :] . q_nope[h]
        let mut qa = vec![0f32; nh * lora];
        qa.par_chunks_mut(lora).enumerate().for_each_init(|| vec![0f32; nope], |buf, (hh, out)| {
            let qn = &q[hh * c.k_mla..hh * c.k_mla + nope];
            let qn_a = if act_quant_enabled() { act_quant_roundtrip(w.wk_b.ty, qn) } else { qn.to_vec() };
            for (rr, o) in out.iter_mut().enumerate() {
                w.wk_b.ty.dequant_row(w.wk_b.row(hh * lora + rr), buf);
                *o = dot(buf, &qn_a);
            }
        });
        let scale = 1.0 / (c.k_mla as f32).sqrt();
        let cells = &kv[..];
        let ctx: Vec<Vec<f32>> = (0..nh)
            .into_par_iter()
            .map(|hh| {
                let qh = &qa[hh * lora..(hh + 1) * lora];
                let qp = &q[hh * c.k_mla + nope..(hh + 1) * c.k_mla];
                let mut sc: Vec<f32> = (0..n).map(|t| (dot(qh, &cells[t * cell..t * cell + lora]) + dot(qp, &cells[t * cell + lora..(t + 1) * cell])) * scale).collect();
                let m = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0f32;
                for s in sc.iter_mut() {
                    *s = (*s - m).exp();
                    sum += *s;
                }
                let mut o = vec![0f32; lora];
                for (t, s) in sc.iter().enumerate() {
                    let p = s / sum;
                    for (oi, ci) in o.iter_mut().zip(&cells[t * cell..t * cell + lora]) {
                        *oi += p * ci;
                    }
                }
                o
            })
            .collect();
        let mut vout = vec![0f32; nh * vd];
        vout.par_chunks_mut(vd).enumerate().for_each_init(|| vec![0f32; lora], |buf, (hh, out)| {
            let cx = if act_quant_enabled() { act_quant_roundtrip(w.wv_b.ty, &ctx[hh]) } else { ctx[hh].clone() };
            for (j, o) in out.iter_mut().enumerate() {
                w.wv_b.ty.dequant_row(w.wv_b.row(hh * vd + j), buf);
                *o = dot(buf, &cx);
            }
        });
        let mut y = vec![0f32; c.n_embd];
        matvec(&w.o, &vout, &mut y);
        y
    }

    fn moe(&self, il: usize, lw: &Layer<'_>, h: &[f32], tap: &mut Option<Tap<'_>>) -> Vec<f32> {
        let c = &self.cfg;
        let Ffn::Moe { router, probs_b, gate_exps, up_exps, down_exps, sh_gate, sh_up, sh_down } = &lw.ffn else { unreachable!() };
        let (ids, ws) = route(c, router, probs_b, h);
        let (ne, ff, nu) = (c.n_embd, c.ff_exp, ids.len());
        let rb_gu = gate_exps.ty.row_bytes(ne).unwrap();
        let rb_up = up_exps.ty.row_bytes(ne).unwrap();
        let rb_dn = down_exps.ty.row_bytes(ff).unwrap();
        let aq = act_quant_enabled();
        let hg = if aq { act_quant_roundtrip(gate_exps.ty, h) } else { h.to_vec() };
        let hu = if aq { act_quant_roundtrip(up_exps.ty, h) } else { h.to_vec() };
        let mut hidden = vec![0f32; nu * ff];
        hidden.par_chunks_mut(16).enumerate().for_each_init(
            || vec![0f32; ne],
            |buf, (ci, chunk)| {
                for (j, o) in chunk.iter_mut().enumerate() {
                    let idx = ci * 16 + j;
                    let (e, r) = (ids[idx / ff], idx % ff);
                    gate_exps.ty.dequant_row(&gate_exps.bytes[(e * ff + r) * rb_gu..(e * ff + r + 1) * rb_gu], buf);
                    let g = dot(buf, &hg);
                    up_exps.ty.dequant_row(&up_exps.bytes[(e * ff + r) * rb_up..(e * ff + r + 1) * rb_up], buf);
                    let u = dot(buf, &hu);
                    *o = silu(g) * u;
                }
            },
        );
        let hidden: Vec<f32> = if aq { hidden.chunks(ff).flat_map(|r| act_quant_roundtrip(down_exps.ty, r)).collect() } else { hidden };
        let mut y = vec![0f32; nu * ne];
        y.par_chunks_mut(16).enumerate().for_each_init(
            || vec![0f32; ff],
            |buf, (ci, chunk)| {
                for (j, o) in chunk.iter_mut().enumerate() {
                    let idx = ci * 16 + j;
                    let (k, r) = (idx / ne, idx % ne);
                    let e = ids[k];
                    down_exps.ty.dequant_row(&down_exps.bytes[(e * ne + r) * rb_dn..(e * ne + r + 1) * rb_dn], buf);
                    *o = dot(buf, &hidden[k * ff..(k + 1) * ff]);
                }
            },
        );
        let mut out = vec![0f32; ne];
        for (k, &wt) in ws.iter().enumerate() {
            for (o, yi) in out.iter_mut().zip(&y[k * ne..(k + 1) * ne]) {
                *o += wt * yi;
            }
        }
        if let Some(t) = tap.as_mut() {
            t("ffn_moe_out", il, &out);
        }
        let sh = swiglu(sh_gate, sh_up, sh_down, h);
        if let Some(t) = tap.as_mut() {
            t("ffn_shexp", il, &sh);
        }
        for (o, s) in out.iter_mut().zip(&sh) {
            *o += s;
        }
        out
    }
}

/// 2^-14 (the smallest normal f16), the floor of the routed-weight sum; written as a power so the f32 value is exact.
const MIN_ROUTE_SUM: f32 = 1.0 / 16384.0;

/// Sigmoid router: pick on `sigmoid(l) + bias`, weights are the unbiased sigmoids, renormalised, times `w_scale`.
pub fn route(c: &Config, router: &[f32], probs_b: &[f32], h: &[f32]) -> (Vec<usize>, Vec<f32>) {
    let p: Vec<f32> = (0..c.n_expert).map(|e| sigmoid(dot(&router[e * c.n_embd..(e + 1) * c.n_embd], h))).collect();
    let sel: Vec<f32> = p.iter().zip(probs_b).map(|(a, b)| a + b).collect();
    let mut idx: Vec<usize> = (0..c.n_expert).collect();
    idx.sort_by(|&a, &b| sel[b].total_cmp(&sel[a]).then(a.cmp(&b)));
    idx.truncate(c.n_used);
    let sum = idx.iter().map(|&i| p[i]).sum::<f32>().max(MIN_ROUTE_SUM);
    let w = idx.iter().map(|&i| p[i] / sum * c.w_scale).collect();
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

pub fn argmax(v: &[f32]) -> usize {
    let mut b = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[b] {
            b = i;
        }
    }
    b
}

/// Quant types the file uses with element counts.
pub fn types_used(g: &GgufSet) -> Vec<(GgmlType, usize)> {
    let mut m: std::collections::BTreeMap<String, (GgmlType, usize)> = Default::default();
    for (_, t) in g.tensors() {
        let e = m.entry(t.ty.name()).or_insert((t.ty, 0));
        e.1 += t.n_elems();
    }
    m.into_values().collect()
}

#[cfg(test)]
mod tests;

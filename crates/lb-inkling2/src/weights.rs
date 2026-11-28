//! Weights of an inkling2_loop GGUF, checked against the forward spec's tensor census (names and
//! dims as stored, `dims[0]` contiguous). Q8_0 / NVFP4 matrices stay quantised `QuantMat` views
//! into the mapping; F32 and BF16 tensors are dequantised to `Vec<f32>` at load.
//!
//! Matmul activation rounding follows ggml's CPU `vec_dot_type` (`LB_INK_ACT_EMU`, default on):
//! Q8_0 blocks for Q8_0 / NVFP4 weights, BF16 for BF16 weights, none for F32.

use crate::Config;
use anyhow::{anyhow, bail, Result};
use lb_gguf::{GgmlType, GgufSet, QuantMat, TensorInfo};
use rayon::prelude::*;

/// Whether matmul inputs are rounded as ggml's CPU matmul rounds them (`LB_INK_ACT_EMU`, default 1).
pub fn act_emu() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("LB_INK_ACT_EMU").map(|v| v != "0").unwrap_or(true))
}

/// `out[t * rows + r] = W[r] . x[t]` for `m` rows of `x`; inputs rounded per `LB_INK_ACT_EMU`.
///
/// Every (row, token) product is the same per-row block dot (`QuantMat::dot`: block scale applied
/// after the in-block sum, as ggml's quantised dots do) whatever `m` is, so a batch gives exactly
/// the numbers of one-token calls. Types without a block dot are dequantised once per row.
pub fn mm(w: QuantMat<'_>, x: &[f32], m: usize) -> Vec<f32> {
    assert_eq!(x.len(), m * w.cols);
    if m == 0 {
        return Vec::new();
    }
    let xr: std::borrow::Cow<[f32]> = if act_emu() && w.ty != GgmlType::F32 {
        let mut v = x.to_vec();
        lb_gguf::act::act_round(w.ty, &mut v, w.cols);
        v.into()
    } else {
        x.into()
    };
    let (rows, cols) = (w.rows, w.cols);
    let block_dot = matches!(w.ty, GgmlType::Q8_0 | GgmlType::Q4_0 | GgmlType::MXFP4 | GgmlType::NVFP4);
    const CHUNK: usize = 32;
    // Transposed result [r][t], filled per chunk of rows, then laid out as [t][r].
    let mut tr = vec![0f32; rows * m];
    tr.par_chunks_mut(CHUNK * m).enumerate().for_each(|(ci, o)| {
        let mut buf = if block_dot { Vec::new() } else { vec![0f32; cols] };
        for (i, orow) in o.chunks_exact_mut(m).enumerate() {
            let r = ci * CHUNK + i;
            if !block_dot {
                w.dequant_row(r, &mut buf);
            }
            for (t, ov) in orow.iter_mut().enumerate() {
                let xt = &xr[t * cols..(t + 1) * cols];
                *ov = if block_dot { w.dot(r, xt) } else { buf.iter().zip(xt).map(|(a, b)| a * b).sum() };
            }
        }
    });
    if m == 1 {
        return tr;
    }
    let mut out = vec![0f32; m * rows];
    for (r, row) in tr.chunks_exact(m).enumerate() {
        for (t, &v) in row.iter().enumerate() {
            out[t * rows + r] = v;
        }
    }
    out
}

/// A dequantised (F32 or BF16 in the file) matrix: `rows` rows of `cols`, row-major. `ty` is the
/// stored type, which decides the activation rounding in [`DenseMat::mm`].
#[derive(Clone, Debug)]
pub struct DenseMat {
    pub w: Vec<f32>,
    pub rows: usize,
    pub cols: usize,
    pub ty: GgmlType,
}

impl DenseMat {
    /// `out[t * rows + r] = W[r] . x[t]`; for a BF16 weight the input is BF16-rounded per
    /// `LB_INK_ACT_EMU` (ggml's `vec_dot_type` for BF16). Rayon over rows.
    pub fn mm(&self, x: &[f32], m: usize) -> Vec<f32> {
        assert_eq!(x.len(), m * self.cols);
        let xr: std::borrow::Cow<[f32]> = if act_emu() && self.ty != GgmlType::F32 {
            let mut v = x.to_vec();
            lb_gguf::act::act_round(self.ty, &mut v, self.cols);
            v.into()
        } else {
            x.into()
        };
        let cols = self.cols;
        let mut out = vec![0f32; m * self.rows];
        out.par_chunks_mut(self.rows).enumerate().for_each(|(t, o)| {
            let xt = &xr[t * cols..(t + 1) * cols];
            for (r, ov) in o.iter_mut().enumerate() {
                *ov = self.w[r * cols..(r + 1) * cols].iter().zip(xt).map(|(a, b)| a * b).sum();
            }
        });
        out
    }
}

/// One loop-control head (`loop_{q,k,v,ffn}_ctrl_*`), F32, laid out for `math::control`:
/// `down` [2E, rank] (row r at `[r*2E..]`), `gain` / `forget` [rank, E] (row i at `[i*rank..]`).
#[derive(Clone, Debug)]
pub struct Ctrl {
    pub down: Vec<f32>,
    pub gain: Vec<f32>,
    pub forget: Vec<f32>,
}

/// Loop weights of a physical layer in `loop_start..loop_end`.
#[derive(Clone, Debug)]
pub struct LoopCtrl {
    pub q: Ctrl,
    pub k: Ctrl,
    pub v: Ctrl,
    pub ffn: Ctrl,
    /// `loop_msg_query` [E, 4]: column j (Q, K, V, FFN) at `[j*E..(j+1)*E]`.
    pub msg_query: Vec<f32>,
}

/// Weights of one physical layer. Field names follow the tensor names (without `.weight`).
pub struct Layer<'a> {
    /// SWA layers only.
    pub attn_norm: Option<Vec<f32>>,
    /// Global layers only.
    pub attn_q_inp_norm: Option<Vec<f32>>,
    pub attn_k_inp_norm: Option<Vec<f32>>,
    pub attn_v_inp_norm: Option<Vec<f32>>,
    /// [n_head*D][E]
    pub attn_q: QuantMat<'a>,
    /// [n_head_kv*D][E]
    pub attn_k: QuantMat<'a>,
    pub attn_v: QuantMat<'a>,
    /// [n_head*D][E]
    pub attn_gate: QuantMat<'a>,
    /// [E][n_head*D]
    pub attn_output: QuantMat<'a>,
    /// [rel_len*n_head][E]
    pub attn_rel: QuantMat<'a>,
    /// `rel_extent` rows (bins) of `rel_len`: bin b at `[b*rel_len..]`.
    pub attn_rel_bias: Vec<f32>,
    /// [n_head][rel_len], head h at `[h*rel_len..]`.
    pub attn_rel_clip: Vec<f32>,
    /// [n_head][D], head h at `[h*D..]`.
    pub attn_q_clip: Vec<f32>,
    /// BF16 [n_head][E].
    pub attn_sink_proj: DenseMat,
    /// [4, n_head_kv*D]: tap k of channel c at `[k + 4c]`.
    pub attn_k_conv: Vec<f32>,
    pub attn_v_conv: Vec<f32>,
    /// [4, E]
    pub attn_post_conv: Vec<f32>,
    /// BF16 [4*n_head_kv][E], global layers only.
    pub attn_k_conv_proj: Option<DenseMat>,
    pub attn_v_conv_proj: Option<DenseMat>,
    /// Absent at physical layer 0; [E] on SWA layers (1 column), [E, 3] on global layers
    /// (columns Q, K, V at `[j*E..]`).
    pub attn_res_query: Option<Vec<f32>>,
    pub ffn_norm: Vec<f32>,
    /// [E] (one column).
    pub ffn_res_query: Vec<f32>,
    /// [4, E]
    pub ffn_post_conv: Vec<f32>,
    /// F32 router [n_expert][E].
    pub ffn_gate_inp: DenseMat,
    /// `exp_probs_b.bias` [n_expert].
    pub exp_probs_b: Vec<f32>,
    /// [n_expert * 2*n_ff][E]: expert e at rows `e*2*n_ff..`, gate half first.
    pub ffn_gate_up_exps: QuantMat<'a>,
    /// [n_expert * E][n_ff]: expert e at rows `e*E..`.
    pub ffn_down_exps: QuantMat<'a>,
    /// [n_expert]; present on NVFP4-expert layers only (absent = 1.0).
    pub ffn_gate_up_exps_scale: Option<Vec<f32>>,
    pub ffn_down_exps_scale: Option<Vec<f32>>,
    /// Loop layers (`loop_start..loop_end`) only.
    pub loop_ctrl: Option<LoopCtrl>,
}

pub struct Model<'a> {
    pub cfg: Config,
    /// [n_vocab][E] Q8_0.
    pub token_embd: QuantMat<'a>,
    pub token_embd_norm: Vec<f32>,
    pub output_norm: Vec<f32>,
    pub output_res_query: Vec<f32>,
    /// [n_vocab][E] Q8_0.
    pub output: QuantMat<'a>,
    /// Indexed by physical layer.
    pub layers: Vec<Layer<'a>>,
    /// Round cached K/V to f16 (`LB_INK_KV_F16`, default on), as llama.cpp's default cache type.
    pub kv_f16: bool,
}

fn info<'g>(g: &'g GgufSet, name: &str, dims: &[usize]) -> Result<&'g TensorInfo> {
    let t = g.tensor(name).ok_or_else(|| anyhow!("missing tensor {name}"))?;
    if t.dims != dims {
        bail!("tensor {name} has dims {:?}, expected {dims:?}", t.dims);
    }
    Ok(t)
}

/// Quantised matrix view, dims checked; rows = product of dims[1..].
fn qmat<'a>(g: &'a GgufSet, name: &str, dims: &[usize]) -> Result<QuantMat<'a>> {
    info(g, name, dims)?;
    let (f, t) = g.find(name).ok_or_else(|| anyhow!("missing tensor {name}"))?;
    if t.ty.row_bytes(t.dims[0]).is_none() {
        bail!("tensor {name}: type {} rows of {} are not whole blocks", t.ty.name(), t.dims[0]);
    }
    let cols = t.dims[0];
    Ok(QuantMat::new(t.ty, t.n_elems() / cols, cols, f.tensor_bytes(t)))
}

/// Whole tensor as f32, dims checked.
fn vecf(g: &GgufSet, name: &str, dims: &[usize]) -> Result<Vec<f32>> {
    info(g, name, dims)?;
    g.tensor_f32(name).ok_or_else(|| anyhow!("missing tensor {name}"))
}

fn vecf_opt(g: &GgufSet, name: &str, dims: &[usize]) -> Result<Option<Vec<f32>>> {
    if g.tensor(name).is_none() {
        return Ok(None);
    }
    vecf(g, name, dims).map(Some)
}

/// Dequantised matrix [rows][cols] (stored dims [cols, rows]).
fn dense(g: &GgufSet, name: &str, cols: usize, rows: usize) -> Result<DenseMat> {
    let ty = info(g, name, &[cols, rows])?.ty;
    Ok(DenseMat { w: vecf(g, name, &[cols, rows])?, rows, cols, ty })
}

fn absent(g: &GgufSet, name: &str) -> Result<()> {
    if g.tensor(name).is_some() {
        bail!("unexpected tensor {name}");
    }
    Ok(())
}

impl<'a> Model<'a> {
    pub fn load(g: &'a GgufSet) -> Result<Self> {
        let cfg = Config::from_gguf(g)?;
        let e = cfg.n_embd;
        let (nh, nkv, hd) = (cfg.n_head, cfg.n_head_kv, cfg.head_dim);
        let (rl, c4) = (cfg.rel_len, cfg.conv_len);
        let (nx, nff) = (cfg.n_expert, cfg.n_ff_exp);
        if c4 != 4 {
            bail!("shortconv.l_cache {c4}: the short conv is written for 4 taps");
        }
        if cfg.n_head % nkv != 0 {
            bail!("n_head {nh} not a multiple of n_head_kv {nkv}");
        }
        if cfg.n_swa > cfg.rel_extent {
            bail!("sliding_window {} > relative_extent {}: SWA bins would index past the bias table", cfg.n_swa, cfg.rel_extent);
        }
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            let p = |s: &str| format!("blk.{il}.{s}");
            let swa = cfg.swa[il];
            let (attn_norm, qn, kn, vn, kcp, vcp);
            if swa {
                attn_norm = Some(vecf(g, &p("attn_norm.weight"), &[e])?);
                for s in ["attn_q_inp_norm", "attn_k_inp_norm", "attn_v_inp_norm", "attn_k_conv_proj", "attn_v_conv_proj"] {
                    absent(g, &p(&format!("{s}.weight")))?;
                }
                (qn, kn, vn, kcp, vcp) = (None, None, None, None, None);
            } else {
                absent(g, &p("attn_norm.weight"))?;
                attn_norm = None;
                qn = Some(vecf(g, &p("attn_q_inp_norm.weight"), &[e])?);
                kn = Some(vecf(g, &p("attn_k_inp_norm.weight"), &[e])?);
                vn = Some(vecf(g, &p("attn_v_inp_norm.weight"), &[e])?);
                kcp = Some(dense(g, &p("attn_k_conv_proj.weight"), e, c4 * nkv)?);
                vcp = Some(dense(g, &p("attn_v_conv_proj.weight"), e, c4 * nkv)?);
            }
            let rq_name = p("attn_res_query.weight");
            let attn_res_query = if il == 0 {
                absent(g, &rq_name)?;
                None
            } else if swa {
                Some(vecf(g, &rq_name, &[e])?)
            } else {
                Some(vecf(g, &rq_name, &[e, 3])?)
            };
            let gu = qmat(g, &p("ffn_gate_up_exps.weight"), &[e, 2 * nff, nx])?;
            let dn = qmat(g, &p("ffn_down_exps.weight"), &[nff, e, nx])?;
            let gus = vecf_opt(g, &p("ffn_gate_up_exps.scale"), &[nx])?;
            let dns = vecf_opt(g, &p("ffn_down_exps.scale"), &[nx])?;
            if gus.is_some() != dns.is_some() {
                bail!("blk.{il}: only one of ffn_gate_up_exps.scale / ffn_down_exps.scale present");
            }
            let (gu_nv, dn_nv) = (gu.ty == GgmlType::NVFP4, dn.ty == GgmlType::NVFP4);
            if gu_nv != dn_nv {
                bail!("blk.{il}: expert types differ ({} gate_up, {} down)", gu.ty.name(), dn.ty.name());
            }
            if gu_nv && gus.is_none() {
                bail!("blk.{il}: NVFP4 experts without ffn_gate_up_exps.scale / ffn_down_exps.scale");
            }
            if !gu_nv && gus.is_some() {
                bail!("blk.{il}: expert .scale tensors on {} (non-NVFP4) experts", gu.ty.name());
            }
            let in_loop = (cfg.loop_start..cfg.loop_end).contains(&il);
            let loop_ctrl = if in_loop {
                let ctrl = |k: &str| -> Result<Ctrl> {
                    Ok(Ctrl {
                        down: vecf(g, &p(&format!("loop_{k}_ctrl_down.weight")), &[2 * e, cfg.loop_rank])?,
                        gain: vecf(g, &p(&format!("loop_{k}_ctrl_gain.weight")), &[cfg.loop_rank, e])?,
                        forget: vecf(g, &p(&format!("loop_{k}_ctrl_forget.weight")), &[cfg.loop_rank, e])?,
                    })
                };
                Some(LoopCtrl {
                    q: ctrl("q")?,
                    k: ctrl("k")?,
                    v: ctrl("v")?,
                    ffn: ctrl("ffn")?,
                    msg_query: vecf(g, &p("loop_msg_query.weight"), &[e, 4])?,
                })
            } else {
                absent(g, &p("loop_msg_query.weight"))?;
                None
            };
            layers.push(Layer {
                attn_norm,
                attn_q_inp_norm: qn,
                attn_k_inp_norm: kn,
                attn_v_inp_norm: vn,
                attn_q: qmat(g, &p("attn_q.weight"), &[e, nh * hd])?,
                attn_k: qmat(g, &p("attn_k.weight"), &[e, nkv * hd])?,
                attn_v: qmat(g, &p("attn_v.weight"), &[e, nkv * hd])?,
                attn_gate: qmat(g, &p("attn_gate.weight"), &[e, nh * hd])?,
                attn_output: qmat(g, &p("attn_output.weight"), &[nh * hd, e])?,
                attn_rel: qmat(g, &p("attn_rel.weight"), &[e, rl * nh])?,
                attn_rel_bias: vecf(g, &p("attn_rel_bias.weight"), &[rl, cfg.rel_extent])?,
                attn_rel_clip: vecf(g, &p("attn_rel_clip.weight"), &[rl, nh])?,
                attn_q_clip: vecf(g, &p("attn_q_clip.weight"), &[hd, nh])?,
                attn_sink_proj: dense(g, &p("attn_sink_proj.weight"), e, nh)?,
                attn_k_conv: vecf(g, &p("attn_k_conv.weight"), &[c4, nkv * hd])?,
                attn_v_conv: vecf(g, &p("attn_v_conv.weight"), &[c4, nkv * hd])?,
                attn_post_conv: vecf(g, &p("attn_post_conv.weight"), &[c4, e])?,
                attn_k_conv_proj: kcp,
                attn_v_conv_proj: vcp,
                attn_res_query,
                ffn_norm: vecf(g, &p("ffn_norm.weight"), &[e])?,
                ffn_res_query: vecf(g, &p("ffn_res_query.weight"), &[e])?,
                ffn_post_conv: vecf(g, &p("ffn_post_conv.weight"), &[c4, e])?,
                ffn_gate_inp: dense(g, &p("ffn_gate_inp.weight"), e, nx)?,
                exp_probs_b: vecf(g, &p("exp_probs_b.bias"), &[nx])?,
                ffn_gate_up_exps: gu,
                ffn_down_exps: dn,
                ffn_gate_up_exps_scale: gus,
                ffn_down_exps_scale: dns,
                loop_ctrl,
            });
        }
        let kv_f16 = std::env::var("LB_INK_KV_F16").map(|v| v != "0").unwrap_or(true);
        Ok(Model {
            token_embd: qmat(g, "token_embd.weight", &[e, cfg.n_vocab])?,
            token_embd_norm: vecf(g, "token_embd_norm.weight", &[e])?,
            output_norm: vecf(g, "output_norm.weight", &[e])?,
            output_res_query: vecf(g, "output_res_query.weight", &[e])?,
            output: qmat(g, "output.weight", &[e, cfg.n_vocab])?,
            layers,
            cfg,
            kv_f16,
        })
    }
}

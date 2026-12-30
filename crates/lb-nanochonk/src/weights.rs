//! The tensors of a `nemochonk` file as views into the mapped file (llama.cpp `load_arch_tensors`). Nothing is copied
//! except the small f32 vectors.

use crate::config::{Config, FfnKind, Mixer};
use anyhow::{anyhow, bail, Result};
use lb_gguf::{GgufSet, QuantMat};

pub fn qmat<'a>(g: &'a GgufSet, name: &str) -> Result<QuantMat<'a>> {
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

/// Rows `[r0, r0 + n)` of a matrix as their own view (one expert of a stacked expert tensor).
pub fn sub<'a>(w: &QuantMat<'a>, r0: usize, n: usize) -> QuantMat<'a> {
    let rb = w.row_bytes();
    QuantMat::new(w.ty, n, w.cols, &w.bytes[r0 * rb..(r0 + n) * rb])
}

/// One hyper-connection port: how a sub-layer reads the streams, and how its output goes back.
pub struct Port {
    pub read: Vec<f32>,
    pub write: Vec<f32>,
    /// `[n_stream][n_stream]`, row = the stream written
    pub mix: Vec<f32>,
}

pub struct Delta<'a> {
    pub wq: QuantMat<'a>,
    pub wk: QuantMat<'a>,
    pub wv: QuantMat<'a>,
    pub wo: QuantMat<'a>,
    pub wg: QuantMat<'a>,
    /// `[channel][kernel]`
    pub conv: Vec<f32>,
    pub alpha: QuantMat<'a>,
    pub beta: QuantMat<'a>,
    pub a: Vec<f32>,
    pub dt_b: Vec<f32>,
    pub norm: Vec<f32>,
}

/// The indexer of an attention layer (llama.cpp `build_indexer_mask`).
pub struct Indexer<'a> {
    pub q_norm: Vec<f32>,
    pub q_norm_b: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub k_norm_b: Vec<f32>,
    pub attn_q: QuantMat<'a>,
    pub attn_k: QuantMat<'a>,
    pub proj: QuantMat<'a>,
}

pub struct Attn<'a> {
    pub wq: QuantMat<'a>,
    pub wk: QuantMat<'a>,
    pub wv: QuantMat<'a>,
    pub wo: QuantMat<'a>,
    pub idx: Indexer<'a>,
}

pub enum MixerW<'a> {
    Delta(Delta<'a>),
    Attn(Attn<'a>),
}

pub struct Moe<'a> {
    pub read: Vec<f32>,
    pub pre_exp_norm: Vec<f32>,
    /// `[n_expert][n_embd]`
    pub gate_inp: QuantMat<'a>,
    pub probs_b: Vec<f32>,
    pub latent_down: QuantMat<'a>,
    pub latent_up: QuantMat<'a>,
    pub routed_norm: Vec<f32>,
    /// `[n_expert * ff][latent]`
    pub up_exps: QuantMat<'a>,
    /// `[n_expert * latent][ff]`
    pub down_exps: QuantMat<'a>,
    pub up_shexp: QuantMat<'a>,
    pub down_shexp: QuantMat<'a>,
    pub ff: usize,
}

pub enum FfnW<'a> {
    None,
    Dense { norm: Vec<f32>, port: Port, up: QuantMat<'a>, down: QuantMat<'a> },
    Moe { norm: Vec<f32>, port: Port, moe: Box<Moe<'a>> },
}

pub struct Layer<'a> {
    pub attn_norm: Vec<f32>,
    pub attn_port: Port,
    pub mixer: MixerW<'a>,
    pub ffn: FfnW<'a>,
}

pub struct Weights<'a> {
    pub tok_embd: QuantMat<'a>,
    pub output: QuantMat<'a>,
    pub output_norm: Vec<f32>,
    pub head_read: Vec<f32>,
    pub layers: Vec<Layer<'a>>,
}

fn port(g: &GgufSet, il: usize, which: &str, ns: usize) -> Result<Port> {
    Ok(Port {
        read: vecf(g, &format!("blk.{il}.hc_{which}_read.weight"), ns)?,
        write: vecf(g, &format!("blk.{il}.hc_{which}_write.weight"), ns)?,
        mix: vecf(g, &format!("blk.{il}.hc_{which}_mix.weight"), ns * ns)?,
    })
}

/// How a sub-layer of the draft block meets the streams: there is one, in the place of the first; it is read as it is and added to.
fn plain_port(ns: usize) -> Port {
    let one = |i: usize| (i == 0) as u32 as f32;
    Port { read: (0..ns).map(one).collect(), write: (0..ns).map(one).collect(), mix: (0..ns * ns).map(|i| (i % (ns + 1) == 0) as u32 as f32).collect() }
}

/// Layer `il` of the file. `draft`: the draft block, which has no hyper-connections (`build_mtp`): a layer whose ports are [`plain_port`]s.
fn layer<'a>(g: &'a GgufSet, c: &Config, il: usize, draft: bool) -> Result<Layer<'a>> {
    let (e, ns) = (c.n_embd, c.n_stream);
    let port = |g: &GgufSet, il: usize, which: &str, ns: usize| if draft { Ok(plain_port(ns)) } else { port(g, il, which, ns) };
    let n = |s: &str| format!("blk.{il}.{s}");
    let mixer = match c.mixer[il] {
        Mixer::Delta => {
            let (h, d, v, r, k) = (c.groups, c.d_state, c.d_value, c.updates, c.d_conv);
            let ch = c.conv_channels();
            MixerW::Delta(Delta {
                wq: qmat_shape(g, &n("attn_q.weight"), h * d, e)?,
                wk: qmat_shape(g, &n("attn_k.weight"), h * d * r, e)?,
                wv: qmat_shape(g, &n("attn_v.weight"), h * v * r, e)?,
                wo: qmat_shape(g, &n("attn_output.weight"), e, h * v)?,
                wg: qmat_shape(g, &n("attn_gate.weight"), h * v, e)?,
                conv: vecf(g, &n("ssm_conv1d.weight"), k * ch)?,
                alpha: qmat_shape(g, &n("ssm_alpha.weight"), h, e)?,
                beta: qmat_shape(g, &n("ssm_beta.weight"), h * r, e)?,
                a: vecf(g, &n("ssm_a.weight"), h)?,
                dt_b: vecf(g, &n("ssm_dt.bias"), h)?,
                norm: vecf(g, &n("ssm_norm.weight"), h * v)?,
            })
        }
        Mixer::Attn => {
            let (nh, hd) = (c.n_head, c.head_dim);
            MixerW::Attn(Attn {
                wq: qmat_shape(g, &n("attn_q.weight"), nh * hd, e)?,
                wk: qmat_shape(g, &n("attn_k.weight"), hd, e)?,
                wv: qmat_shape(g, &n("attn_v.weight"), hd, e)?,
                wo: qmat_shape(g, &n("attn_output.weight"), e, nh * hd)?,
                idx: Indexer {
                    q_norm: vecf(g, &n("indexer.q_norm.weight"), e)?,
                    q_norm_b: vecf(g, &n("indexer.q_norm.bias"), e)?,
                    k_norm: vecf(g, &n("indexer.k_norm.weight"), c.idx_dim)?,
                    k_norm_b: vecf(g, &n("indexer.k_norm.bias"), c.idx_dim)?,
                    attn_q: qmat_shape(g, &n("indexer.attn_q_b.weight"), c.idx_dim * c.idx_heads, e)?,
                    attn_k: qmat_shape(g, &n("indexer.attn_k.weight"), c.idx_dim, e)?,
                    proj: qmat_shape(g, &n("indexer.proj.weight"), c.idx_heads, e)?,
                },
            })
        }
    };
    let ffn = match c.ffn[il] {
        FfnKind::None => FfnW::None,
        FfnKind::Dense(ff) => FfnW::Dense {
            norm: vecf(g, &n("ffn_norm.weight"), e)?,
            port: port(g, il, "ffn", ns)?,
            up: qmat_shape(g, &n("ffn_up.weight"), ff, e)?,
            down: qmat_shape(g, &n("ffn_down.weight"), e, ff)?,
        },
        FfnKind::Moe(ff) => FfnW::Moe {
            norm: vecf(g, &n("ffn_norm.weight"), e)?,
            port: port(g, il, "ffn", ns)?,
            moe: Box::new(Moe {
                read: if draft { plain_port(ns).read } else { vecf(g, &n("hc_moe_read.weight"), ns)? },
                pre_exp_norm: vecf(g, &n("ffn_pre_exp_norm.weight"), e)?,
                gate_inp: qmat_shape(g, &n("ffn_gate_inp.weight"), c.n_expert, e)?,
                probs_b: vecf(g, &n("exp_probs_b.bias"), c.n_expert)?,
                latent_down: qmat_shape(g, &n("ffn_latent_down.weight"), c.latent, e)?,
                latent_up: qmat_shape(g, &n("ffn_latent_up.weight"), e, c.latent)?,
                routed_norm: vecf(g, &n("ffn_routed_norm.weight"), c.latent)?,
                up_exps: qmat_shape(g, &n("ffn_up_exps.weight"), c.n_expert * ff, c.latent)?,
                down_exps: qmat_shape(g, &n("ffn_down_exps.weight"), c.n_expert * c.latent, ff)?,
                up_shexp: qmat_shape(g, &n("ffn_up_shexp.weight"), ff, e)?,
                down_shexp: qmat_shape(g, &n("ffn_down_shexp.weight"), e, ff)?,
                ff,
            }),
        },
    };
    Ok(Layer { attn_norm: vecf(g, &n("attn_norm.weight"), e)?, attn_port: port(g, il, "attn", ns)?, mixer, ffn })
}

/// The model's own draft block (`build_mtp`), from a file of its own: attention and routed experts as in a layer of the trunk (it is kept as one,
/// behind the trunk's: `Weights::layers[n_layer]`), on `eh_proj . [norm(embedding of the token), norm(what the trunk's head read of the
/// token before)]`. Its own head read guesses the token after; the embedding and the output matrix are the trunk's.
pub struct Draft<'a> {
    pub eh_proj: QuantMat<'a>,
    pub enorm: Vec<f32>,
    pub hnorm: Vec<f32>,
    pub head_norm: Vec<f32>,
    pub head_read: Vec<f32>,
    pub file: &'a GgufSet,
}

impl<'a> Draft<'a> {
    /// The block of `g`, layer `il` = the trunk's number of layers.
    pub fn load(g: &'a GgufSet, c: &Config) -> Result<(Self, Layer<'a>)> {
        let il = c.n_layer;
        let n = |s: &str| format!("blk.{il}.nextn.{s}.weight");
        let e = c.n_embd;
        let d = Draft {
            eh_proj: qmat_shape(g, &n("eh_proj"), e, 2 * e)?,
            enorm: vecf(g, &n("enorm"), e)?,
            hnorm: vecf(g, &n("hnorm"), e)?,
            head_norm: vecf(g, &n("shared_head_norm"), e)?,
            head_read: plain_port(c.n_stream).read,
            file: g,
        };
        Ok((d, layer(g, c, il, true)?))
    }
}

impl<'a> Weights<'a> {
    pub fn load(g: &'a GgufSet, c: &Config) -> Result<Self> {
        let (e, ns) = (c.n_embd, c.n_stream);
        let layers = (0..c.n_layer).map(|il| layer(g, c, il, false)).collect::<Result<Vec<_>>>()?;
        Ok(Weights {
            tok_embd: qmat_shape(g, "token_embd.weight", c.n_vocab, e)?,
            output: qmat_shape(g, "output.weight", c.n_vocab, e)?,
            output_norm: vecf(g, "output_norm.weight", e)?,
            head_read: vecf(g, "hc_head_read.weight", ns)?,
            layers,
        })
    }
}

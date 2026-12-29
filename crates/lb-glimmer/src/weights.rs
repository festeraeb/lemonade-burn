//! The weights of a muse-glimmer GGUF. Names and shapes are checked against what llama.cpp's `load_arch_tensors` asks for.
//! The matrices stay quantised views into the mapped file; the norm weights are read as f32.

use crate::Config;
use anyhow::Result;
use lb_gguf::{GgufSet, QuantMat};
use lb_inkling2::weights::{qmat, vecf};

pub struct Layer<'a> {
    /// before attention (the file holds `weight + 1` already)
    pub attn_norm: Vec<f32>,
    /// [n_head * head_dim][n_embd]
    pub q: QuantMat<'a>,
    /// [n_head_kv * head_dim][n_embd]
    pub k: QuantMat<'a>,
    pub v: QuantMat<'a>,
    /// [head_dim]: per-head norm of the queries (the model's query scale is folded in) and of the keys
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    /// [n_head * head_dim][n_embd]: its sigmoid scales what the heads read, before `o`
    pub gate: QuantMat<'a>,
    /// [n_embd][n_head * head_dim]
    pub o: QuantMat<'a>,
    pub attn_post_norm: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    /// [n_ff][n_embd]
    pub ffn_gate: QuantMat<'a>,
    pub ffn_up: QuantMat<'a>,
    /// [n_embd][n_ff]
    pub ffn_down: QuantMat<'a>,
    pub ffn_post_norm: Vec<f32>,
}

pub struct Model<'a> {
    pub cfg: Config,
    /// [n_vocab][n_embd]
    pub token_embd: QuantMat<'a>,
    pub output_norm: Vec<f32>,
    /// [n_vocab][n_embd]; its own matrix, not the embedding again
    pub output: QuantMat<'a>,
    pub layers: Vec<Layer<'a>>,
    /// Round stored keys and values to f16 (`LB_GLIMMER_KV_F16`, default on), as llama.cpp's cache does.
    pub kv_f16: bool,
}

impl<'a> Model<'a> {
    pub fn load(g: &'a GgufSet) -> Result<Self> {
        let cfg = Config::from_gguf(g)?;
        let (e, ff, hd) = (cfg.n_embd, cfg.n_ff, cfg.head_dim);
        let (qd, kvd) = (cfg.q_dim(), cfg.kv_dim());
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            let p = |s: &str| format!("blk.{il}.{s}.weight");
            layers.push(Layer {
                attn_norm: vecf(g, &p("attn_norm"), &[e])?,
                q: qmat(g, &p("attn_q"), &[e, qd])?,
                k: qmat(g, &p("attn_k"), &[e, kvd])?,
                v: qmat(g, &p("attn_v"), &[e, kvd])?,
                q_norm: vecf(g, &p("attn_q_norm"), &[hd])?,
                k_norm: vecf(g, &p("attn_k_norm"), &[hd])?,
                gate: qmat(g, &p("attn_gate"), &[e, qd])?,
                o: qmat(g, &p("attn_output"), &[qd, e])?,
                attn_post_norm: vecf(g, &p("post_attention_norm"), &[e])?,
                ffn_norm: vecf(g, &p("ffn_norm"), &[e])?,
                ffn_gate: qmat(g, &p("ffn_gate"), &[e, ff])?,
                ffn_up: qmat(g, &p("ffn_up"), &[e, ff])?,
                ffn_down: qmat(g, &p("ffn_down"), &[ff, e])?,
                ffn_post_norm: vecf(g, &p("post_ffw_norm"), &[e])?,
            });
        }
        Ok(Model {
            token_embd: qmat(g, "token_embd.weight", &[e, cfg.n_vocab])?,
            output_norm: vecf(g, "output_norm.weight", &[e])?,
            output: qmat(g, "output.weight", &[e, cfg.n_vocab])?,
            layers,
            cfg,
            kv_f16: std::env::var("LB_GLIMMER_KV_F16").map(|v| v != "0").unwrap_or(true),
        })
    }
}

//! Model settings from the GGUF metadata (`muse-glimmer.*`).

use anyhow::{anyhow, bail, Result};
use lb_gguf::{GgufSet, MetaValue};

pub const ARCH: &str = "muse-glimmer";

#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub n_embd: usize,
    pub n_layer: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    /// true = this layer only looks back `n_swa` positions; false = it sees everything before it.
    pub swa: Vec<bool>,
    pub n_swa: usize,
    pub rope_base: f32,
    /// The base on the sliding-window layers (the same as `rope_base` unless the file says otherwise).
    pub rope_base_swa: f32,
    /// eps of the weighted norms before attention and FFN, of the per-head norms and of the two weightless end norms.
    pub eps: f32,
    pub logit_scale: f32,
    /// 0 = no cap.
    pub softcap: f32,
    pub n_vocab: usize,
    pub bos: u32,
    pub eos: u32,
}

/// eps of the norms after attention and after the FFN: a literal in llama.cpp (`post_norm_eps`), not the file's value.
pub const POST_NORM_EPS: f32 = 1e-8;

impl Config {
    pub fn from_gguf(g: &GgufSet) -> Result<Self> {
        let arch = g.meta_str("general.architecture").unwrap_or("");
        if arch != ARCH {
            bail!("architecture {arch:?}, this crate loads {ARCH}");
        }
        let key = |k: &str| format!("{ARCH}.{k}");
        // a value that may be stored once or once a layer (then all layers must agree)
        let u = |k: &str| -> Result<usize> {
            let k = key(k);
            if let Some(v) = g.meta_u64(&k) {
                return Ok(v as usize);
            }
            let a = g.meta_u64_array(&k).ok_or_else(|| anyhow!("missing {k}"))?;
            let v = *a.first().ok_or_else(|| anyhow!("empty array {k}"))?;
            if a.iter().any(|&x| x != v) {
                bail!("{k} is not the same on every layer: {a:?}");
            }
            Ok(v as usize)
        };
        let f = |k: &str| g.meta_f64(&key(k)).map(|v| v as f32);
        let need = |k: &str| f(k).ok_or_else(|| anyhow!("missing {}", key(k)));
        let n_layer = u("block_count")?;
        let pat = key("attention.sliding_window_pattern");
        let swa: Vec<bool> = match g.meta().get(&pat) {
            Some(MetaValue::Array(a)) => a
                .iter()
                .map(|v| match v {
                    MetaValue::Bool(b) => Ok(*b),
                    other => other.as_u64().map(|x| x != 0).ok_or_else(|| anyhow!("{pat}: {other:?} is neither true/false nor a number")),
                })
                .collect::<Result<_>>()?,
            // llama.cpp's `load_swa_pattern(ml, 4)` without the key: every 4th layer is global, the others local
            None => (0..n_layer).map(|il| il % 4 < 3).collect(),
            Some(other) => bail!("{pat} is not a list: {other:?}"),
        };
        if swa.len() != n_layer {
            bail!("{pat} has {} entries, block_count is {n_layer}", swa.len());
        }
        let rope_base = need("rope.freq_base")?;
        let (hk, hv) = (u("attention.key_length")?, u("attention.value_length")?);
        if hk != hv {
            bail!("key length {hk} and value length {hv} differ: llama.cpp asserts they are equal for this model");
        }
        let n_vocab = g.tensor("output.weight").map(|t| t.dims[1]).ok_or_else(|| anyhow!("missing tensor output.weight"))?;
        let c = Config {
            n_embd: u("embedding_length")?,
            n_layer,
            n_ff: u("feed_forward_length")?,
            n_head: u("attention.head_count")?,
            n_head_kv: u("attention.head_count_kv")?,
            head_dim: hk,
            swa,
            n_swa: u("attention.sliding_window")?,
            rope_base,
            rope_base_swa: f("rope.freq_base_swa").unwrap_or(rope_base),
            eps: need("attention.layer_norm_rms_epsilon")?,
            logit_scale: need("logit_scale")?,
            softcap: f("final_logit_softcapping").unwrap_or(0.0),
            n_vocab,
            bos: g.meta_u64("tokenizer.ggml.bos_token_id").unwrap_or(0) as u32,
            eos: g.meta_u64("tokenizer.ggml.eos_token_id").unwrap_or(0) as u32,
        };
        c.check()?;
        Ok(c)
    }

    pub fn check(&self) -> Result<()> {
        if self.n_head_kv == 0 || self.n_head % self.n_head_kv != 0 {
            bail!("{} heads are not a multiple of {} key/value heads", self.n_head, self.n_head_kv);
        }
        if self.head_dim % 2 != 0 {
            bail!("head size {} is odd: the position rotation works on pairs", self.head_dim);
        }
        if self.n_swa == 0 {
            bail!("sliding window of 0");
        }
        Ok(())
    }

    /// Width of the query projection (`n_head * head_dim`).
    pub fn q_dim(&self) -> usize {
        self.n_head * self.head_dim
    }
    /// Width of the key and of the value projection (`n_head_kv * head_dim`).
    pub fn kv_dim(&self) -> usize {
        self.n_head_kv * self.head_dim
    }
    pub fn rope_base_of(&self, il: usize) -> f32 {
        if self.swa[il] { self.rope_base_swa } else { self.rope_base }
    }
    /// Whether layer `il` turns its queries and keys by their position. Only the sliding-window layers do: llama.cpp sets
    /// `rope_pattern = is_swa` for this model and `has_rope(il)` reads it, so a global layer compares queries and keys by
    /// content alone. (Measured 2026-12-29: rotating on the global layers too differs from llama.cpp by up to 0.47.)
    pub fn rotates(&self, il: usize) -> bool {
        self.swa[il]
    }
}

#[cfg(test)]
pub(crate) fn tiny() -> Config {
    Config { n_embd: 8, n_layer: 2, n_ff: 16, n_head: 4, n_head_kv: 2, head_dim: 4, swa: vec![true, false], n_swa: 3, rope_base: 100.0, rope_base_swa: 100.0, eps: 1e-5, logit_scale: 0.5, softcap: 20.0, n_vocab: 11, bos: 1, eos: 2 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_widths_follow_from_heads_and_head_size() {
        let c = tiny();
        assert_eq!((c.q_dim(), c.kv_dim()), (16, 8));
        assert!(c.check().is_ok());
    }

    #[test]
    fn only_the_sliding_window_layers_turn_by_position() {
        let c = tiny();
        assert!(c.rotates(0), "layer 0 of the test model is local");
        assert!(!c.rotates(1), "layer 1 is global: no rotation");
    }

    #[test]
    fn heads_that_do_not_share_evenly_are_refused() {
        let mut c = tiny();
        c.n_head_kv = 3;
        assert!(c.check().is_err());
        c.n_head_kv = 2;
        c.head_dim = 5;
        assert!(c.check().is_err());
    }
}

//! Model hyperparameters from GGUF metadata, and the 48-slot loop mapping.
//!
//! Slots follow llama.cpp's cache slots: 0..24 are the physical layers on pass 1; slot
//! `24 + (pass-1)*12 + (ip-6)` is physical layer `ip` in 6..18 on pass 2 or 3.

use anyhow::{anyhow, bail, Result};
use lb_gguf::{GgufSet, MetaValue};

#[derive(Clone, Debug)]
pub struct Config {
    pub n_embd: usize,
    pub n_layer: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_ff_exp: usize,
    pub loop_start: usize,
    pub loop_end: usize,
    pub loop_count: usize,
    pub loop_rank: usize,
    /// true = sliding-window layer, false = global.
    pub swa: Vec<bool>,
    pub n_swa: usize,
    pub rel_len: usize,
    pub rel_extent: usize,
    pub qk_clip: f32,
    pub rel_clip: f32,
    pub log_scale_floor: f32,
    pub log_scale_alpha: f32,
    pub situ_beta: f32,
    pub situ_linear_beta: f32,
    pub expert_weights_scale: f32,
    pub attn_res_block: usize,
    pub softcap: f32,
    pub eps: f32,
    pub n_vocab: usize,
    pub n_vocab_unpadded: usize,
    pub conv_len: usize,
}

impl Config {
    pub fn from_gguf(g: &GgufSet) -> Result<Self> {
        let arch = g.meta_str("general.architecture").unwrap_or("");
        if arch != "inkling2_loop" {
            bail!("architecture {arch:?}, this crate loads inkling2_loop");
        }
        let u = |k: &str| g.meta_u64(&format!("inkling2_loop.{k}")).map(|v| v as usize).ok_or_else(|| anyhow!("missing inkling2_loop.{k}"));
        let f = |k: &str| g.meta_f64(&format!("inkling2_loop.{k}")).map(|v| v as f32).ok_or_else(|| anyhow!("missing inkling2_loop.{k}"));
        let n_layer = u("block_count")?;
        // Per-layer arrays: all layers must share one value (this decoder has one head layout).
        let first = |k: &str| -> Result<usize> {
            let key = format!("inkling2_loop.{k}");
            let a = g.meta_u64_array(&key).ok_or_else(|| anyhow!("missing or non-integer array {key}"))?;
            let v = *a.first().ok_or_else(|| anyhow!("empty array {key}"))?;
            if a.iter().any(|&x| x != v) {
                bail!("{key} is not uniform across layers: {a:?}");
            }
            Ok(v as usize)
        };
        let pat_key = "inkling2_loop.attention.sliding_window_pattern";
        let swa: Vec<bool> = match g.meta().get(pat_key) {
            Some(MetaValue::Array(a)) => a
                .iter()
                .map(|v| match v {
                    MetaValue::Bool(b) => Ok(*b),
                    other => other.as_u64().map(|x| x != 0).ok_or_else(|| anyhow!("{pat_key}: non-bool element {other:?}")),
                })
                .collect::<Result<_>>()?,
            _ => bail!("missing array {pat_key}"),
        };
        if swa.len() != n_layer {
            bail!("{pat_key} has {} entries, block_count is {n_layer}", swa.len());
        }
        let c = Config {
            n_embd: u("embedding_length")?,
            n_layer,
            n_head: first("attention.head_count")?,
            n_head_kv: first("attention.head_count_kv")?,
            head_dim: u("attention.key_length")?,
            n_expert: u("expert_count")?,
            n_expert_used: u("expert_used_count")?,
            n_ff_exp: u("expert_feed_forward_length")?,
            loop_start: u("loop.start")?,
            loop_end: u("loop.end")?,
            loop_count: u("loop.count")?,
            loop_rank: u("loop.gate_rank")?,
            swa,
            n_swa: u("attention.sliding_window")?,
            rel_len: u("attention.relative_length")?,
            rel_extent: u("attention.relative_extent")?,
            qk_clip: f("attention.qk_clip")?,
            rel_clip: f("attention.relative_clip")?,
            log_scale_floor: f("attention.log_scale_floor")?,
            log_scale_alpha: f("attention.log_scale_alpha")?,
            situ_beta: f("activation.situ_beta")?,
            situ_linear_beta: f("activation.situ_linear_beta")?,
            expert_weights_scale: f("expert_weights_scale")?,
            attn_res_block: u("attn_res.block_size")?,
            softcap: f("final_logit_softcapping")?,
            eps: f("attention.layer_norm_rms_epsilon")?,
            n_vocab: u("vocab_size")?,
            n_vocab_unpadded: u("vocab_size_unpadded")?,
            conv_len: u("shortconv.l_cache")?,
        };
        if c.loop_start >= c.loop_end || c.loop_end > c.n_layer || c.loop_count == 0 {
            bail!("bad loop range {}..{} x{} for {} layers", c.loop_start, c.loop_end, c.loop_count, c.n_layer);
        }
        Ok(c)
    }

    fn loop_len(&self) -> usize {
        self.loop_end - self.loop_start
    }

    /// Total cache slots: `n_layer + (loop_count-1) * loop_len` (48 for this model).
    pub fn n_slots(&self) -> usize {
        self.n_layer + (self.loop_count - 1) * self.loop_len()
    }

    /// Physical layer a slot runs.
    pub fn phys(&self, slot: usize) -> usize {
        if slot < self.n_layer {
            slot
        } else {
            self.loop_start + (slot - self.n_layer) % self.loop_len()
        }
    }

    /// Loop pass (0-based) a slot belongs to; 0 for the base slots.
    pub fn pass_of(&self, slot: usize) -> usize {
        if slot < self.n_layer {
            0
        } else {
            1 + (slot - self.n_layer) / self.loop_len()
        }
    }

    /// Slot for physical layer `ip` on `pass`.
    pub fn slot_of(&self, pass: usize, ip: usize) -> usize {
        if pass == 0 {
            ip
        } else {
            self.n_layer + (pass - 1) * self.loop_len() + (ip - self.loop_start)
        }
    }

    pub fn is_swa_slot(&self, slot: usize) -> bool {
        self.swa[self.phys(slot)]
    }

    /// Slots in execution order: pre-loop layers, each loop pass, then post-loop layers.
    pub fn exec_order(&self) -> Vec<usize> {
        let mut o: Vec<usize> = (0..self.loop_start).collect();
        for pass in 0..self.loop_count {
            o.extend((self.loop_start..self.loop_end).map(|ip| self.slot_of(pass, ip)));
        }
        o.extend(self.loop_end..self.n_layer);
        o
    }
}

//! Several cards, one model: a contiguous block of trunk layers per card, the design of `lb_qwen35::pipeline` (stage = card + layer
//! range, the last stage holds the output mixer and head, nothing crosses cards inside a layer). What crosses a stage boundary here is the
//! qwen4exp hyper-connection streams (`hc_dim` = 4 x 2048 floats per token), read from one card and written to the next through the host:
//! wgpu cannot share memory between devices (ENGINE_VULKAN 10.3).
//!
//! Cards are named, never counted (ENGINE_VULKAN #5): `LB_Q4_CARDS=bus:0000:23:00.0,bus:0000:0c:00.0` (or `name:...`), in stage
//! order, and `LB_Q4_SPLIT=20,20` = layers per stage (must sum to the layer count; default: an even split).

use crate::dev::{DevCheckpoint, DevModel, Want};
use crate::Model;
use anyhow::{anyhow, bail, Result};
use lb_q4_gpu::Gpu;

pub struct Pipe<'m, 'a> {
    pub stages: Vec<DevModel<'m, 'a>>,
}

impl<'m, 'a> Pipe<'m, 'a> {
    /// `cards[i]` (an `LB_WGPU_DEVICE` spec) runs `split[i]` layers; `budget_mb` is per card (see [`DevModel::new_range`]).
    pub fn new(m: &'m Model<'a>, cards: &[String], split: &[usize], cap: usize, budget_mb: usize) -> Result<Self> {
        let n = m.cfg.n_layer;
        if cards.len() != split.len() || split.iter().sum::<usize>() != n || split.contains(&0) {
            bail!("cards {cards:?} and split {split:?} must pair up and cover {n} layers");
        }
        let mut stages = Vec::new();
        let mut first = 0;
        for (spec, &cnt) in cards.iter().zip(split) {
            let gpu = Gpu::open_wgpu(spec).map_err(|e| anyhow!("{spec}: {e}"))?;
            eprintln!("qwen4 pipe: stage {}: {spec}, layers {first}..{}", stages.len(), first + cnt);
            stages.push(DevModel::new_range(m, gpu, cap, budget_mb, first..first + cnt)?);
            first += cnt;
        }
        Ok(Pipe { stages })
    }

    /// One card holding the whole model (what `DevModel::new` gives).
    pub fn single(d: DevModel<'m, 'a>) -> Self {
        Pipe { stages: vec![d] }
    }

    /// From `LB_Q4_CARDS` / `LB_Q4_SPLIT`; `None` when `LB_Q4_CARDS` is unset (one card, as before).
    pub fn from_env(m: &'m Model<'a>, cap: usize, budget_mb: usize) -> Result<Option<Self>> {
        let Ok(cards) = std::env::var("LB_Q4_CARDS") else { return Ok(None) };
        let cards: Vec<String> = cards.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();
        let n = m.cfg.n_layer;
        let split: Vec<usize> = match std::env::var("LB_Q4_SPLIT") {
            Ok(s) => s.split(',').map(|v| v.trim().parse::<usize>().map_err(|e| anyhow!("LB_Q4_SPLIT {s}: {e}"))).collect::<Result<_>>()?,
            Err(_) => (0..cards.len()).map(|i| n / cards.len() + usize::from(i < n % cards.len())).collect(),
        };
        Self::new(m, &cards, &split, cap, budget_mb).map(Some)
    }

    /// One token; the logits from the last card (empty when `want_logits` is false).
    pub fn forward_opt(&mut self, tok: u32, pos: usize, tokens: &[u32], want_logits: bool) -> Result<Vec<f32>> {
        let ns = self.stages.len();
        let mut v = Vec::new();
        for (i, s) in self.stages.iter_mut().enumerate() {
            if i > 0 {
                s.set_res(&v);
            }
            v = s.forward_opt(tok, pos, tokens, want_logits || i + 1 < ns)?;
        }
        Ok(v)
    }

    pub fn forward(&mut self, tok: u32, pos: usize, tokens: &[u32]) -> Result<Vec<f32>> {
        self.forward_opt(tok, pos, tokens, true)
    }

    /// A batch of tokens through every card in turn (each card runs the whole batch for its layers).
    pub fn forward_batch(&mut self, toks: &[u32], pos0: usize, tokens: &[u32], want: Want) -> Result<Vec<f32>> {
        let mut v = Vec::new();
        for (i, s) in self.stages.iter_mut().enumerate() {
            if i > 0 {
                s.set_res_b(&v);
            }
            v = s.forward_batch(toks, pos0, tokens, want)?;
        }
        Ok(v)
    }

    /// The smallest batch capacity of the cards.
    pub fn batch_cap(&self) -> usize {
        self.stages.iter().map(|s| s.batch_cap()).min().unwrap_or(1)
    }

    pub fn reset(&mut self) {
        for s in &mut self.stages {
            s.reset();
        }
    }

    /// One checkpoint per card (each holds the state of its own layers).
    pub fn checkpoint(&self, len: usize) -> Result<Vec<DevCheckpoint>> {
        self.stages.iter().map(|s| s.checkpoint(len)).collect()
    }

    pub fn restore(&mut self, cps: &[DevCheckpoint]) {
        for (s, cp) in self.stages.iter_mut().zip(cps) {
            s.restore(cp);
        }
    }
}

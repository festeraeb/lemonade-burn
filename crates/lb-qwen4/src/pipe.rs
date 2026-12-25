//! Several cards, one model: a contiguous block of trunk layers per card, the design of `lb_qwen35::pipeline` (stage = card + layer
//! range, the last stage holds the output mixer and head, nothing crosses cards inside a layer). What crosses a stage boundary here is the
//! qwen4exp hyper-connection streams (`hc_dim` = 4 x 2048 floats per token), read from one card and written to the next through the host:
//! wgpu cannot share memory between devices (ENGINE_VULKAN 10.3).
//!
//! Cards are named, never counted (ENGINE_VULKAN #5): `LB_Q4_CARDS=bus:0000:23:00.0,bus:0000:0c:00.0` (or `name:...`), in stage
//! order, and `LB_Q4_SPLIT=20,20` = layers per stage (must sum to the layer count; default: an even split).

use crate::dev::{DevCheckpoint, DevModel, SpecStats, Want};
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
            lb_q4_gpu::bar::prefer_direct();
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

    /// One checkpoint per card (each holds the state of its own layers). `base`: an earlier one of the same sequence, whose cells are shared.
    pub fn checkpoint(&self, len: usize, base: Option<&[DevCheckpoint]>) -> Result<Vec<DevCheckpoint>> {
        self.stages.iter().enumerate().map(|(i, s)| s.checkpoint_after(len, base.and_then(|b| b.get(i)))).collect()
    }

    /// `same`: the cards still hold the sequence the checkpoints were taken from ([`DevModel::restore_same`]).
    pub fn restore(&mut self, cps: &[DevCheckpoint], same: bool) {
        for (s, cp) in self.stages.iter_mut().zip(cps) {
            if same {
                s.restore_same(cp);
            } else {
                s.restore(cp);
            }
        }
    }

    /// The MTP drafting block and the speculative step live on one card holding the whole model: on a split model there is none.
    pub fn has_mtp(&self) -> bool {
        self.stages.len() == 1 && self.stages[0].has_mtp()
    }

    /// The card of a one-card pipe (the speculative and MTP paths work on it directly).
    pub fn single_card(&mut self) -> Option<&mut DevModel<'m, 'a>> {
        if self.stages.len() == 1 { self.stages.first_mut() } else { None }
    }

    /// [`DevModel::mtp_catchup`] (one card only: see [`has_mtp`](Self::has_mtp)).
    pub fn mtp_catchup(&self, toks: &[u32], pos0: usize) -> Result<()> {
        match self.stages.as_slice() {
            [s] => s.mtp_catchup(toks, pos0),
            _ => bail!("the MTP block runs on a one-card model"),
        }
    }

    /// [`DevModel::spec_step`] (one card only).
    pub fn spec_step(&mut self, seq: &mut Vec<u32>, x: u32, k: usize, floor: f32, st: &mut SpecStats) -> Result<Vec<u32>> {
        match self.stages.as_mut_slice() {
            [s] => s.spec_step(seq, x, k, floor, st),
            _ => bail!("the speculative step runs on a one-card model"),
        }
    }

    /// [`DevModel::check_most`]: 0 on a model split over cards (its passes hand the streams on without a way back).
    pub fn check_most(&self) -> usize {
        match self.stages.as_slice() {
            [s] => s.check_most(),
            _ => 0,
        }
    }

    /// [`DevModel::check`] (one card only).
    pub fn check(&mut self, seq: &mut Vec<u32>, x: u32, drafts: &[u32], argmax: bool) -> Result<Vec<f32>> {
        match self.stages.as_mut_slice() {
            [s] => s.check(seq, x, drafts, argmax),
            _ => bail!("drafts are checked on a one-card model"),
        }
    }

    /// [`DevModel::take_back`] on every card.
    pub fn take_back(&mut self, len: usize) {
        for s in &mut self.stages {
            s.take_back(len);
        }
    }

    /// Whether every card can take its part of the checkpoints (one per card, in stage order).
    pub fn check_fits(&self, cps: &[DevCheckpoint]) -> Result<()> {
        if cps.len() != self.stages.len() {
            bail!("{} checkpoints for {} cards", cps.len(), self.stages.len());
        }
        for (s, cp) in self.stages.iter().zip(cps) {
            s.check_fits(cp)?;
        }
        Ok(())
    }
}

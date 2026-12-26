//! Several cards, one model: a contiguous block of trunk layers per card, the design of `lb_qwen35::pipeline` (stage = card + layer
//! range, the last stage holds the output mixer and head, nothing crosses cards inside a layer). What crosses a stage boundary here is the
//! qwen4exp hyper-connection streams (`hc_dim` = 4 x 2048 floats per token), read from one card and written to the next through the host:
//! wgpu cannot share memory between devices (ENGINE_VULKAN 10.3).
//!
//! Cards are named, never counted (ENGINE_VULKAN #5): `LB_Q4_CARDS=bus:0000:23:00.0,bus:0000:0c:00.0` (or `name:...`), in stage
//! order; in a CUDA build `cuda:N` (the order inside `CUDA_VISIBLE_DEVICES`). `LB_Q4_SPLIT=20,20` = layers per stage (must sum to the layer count; default: by
//! the memory free on each card, see [`crate::fit`], or an even split where the driver does not say).

use crate::dev::{DevCheckpoint, DevModel, SpecStats, Want};
use crate::Model;
use anyhow::{anyhow, bail, Result};
use lb_q4_gpu::Gpu;

/// A card by name: `cuda:N`, or an `LB_WGPU_DEVICE` spec.
fn open_card(spec: &str) -> Result<Gpu> {
    if let Some(n) = spec.strip_prefix("cuda:") {
        let n: usize = n.parse().map_err(|e| anyhow!("{spec}: {e}"))?;
        #[cfg(feature = "cuda")]
        return Gpu::open_cuda(n).map_err(|e| anyhow!("{spec}: {e}"));
        #[cfg(not(feature = "cuda"))]
        bail!("cuda:{n}: this build has no CUDA");
    }
    lb_q4_gpu::bar::prefer_direct();
    Gpu::open_wgpu(spec).map_err(|e| anyhow!("{spec}: {e}"))
}

pub struct Pipe<'m, 'a> {
    pub stages: Vec<DevModel<'m, 'a>>,
    /// Seconds each card worked in the last [`read_prompt`](Self::read_prompt) that ran them at the same time.
    pub busy: Vec<f64>,
}

impl<'m, 'a> Pipe<'m, 'a> {
    /// `cards[i]` (an `LB_WGPU_DEVICE` spec) runs `split[i]` layers (`None`: chosen here); `budget_mb` is per card (see [`DevModel::new_range`]).
    pub fn new(m: &'m Model<'a>, cards: &[String], split: Option<&[usize]>, cap: usize, budget_mb: usize) -> Result<Self> {
        let n = m.cfg.n_layer;
        let gpus = cards.iter().map(|c| open_card(c)).collect::<Result<Vec<_>>>()?;
        let split = match split {
            Some(s) => s.to_vec(),
            None => match gpus.iter().map(|g| g.free_memory().map(|f| f.0)).collect::<Option<Vec<_>>>() {
                Some(free) => {
                    let (s, left) = crate::dev::need(m, gpus.iter().map(crate::dev::batch_tokens).max().unwrap_or(1), cap).split(&free).ok_or_else(|| anyhow!("{} cards for {n} layers", free.len()))?;
                    let mb: Vec<usize> = free.iter().map(|f| f >> 20).collect();
                    eprintln!("qwen4 pipe: {mb:?} MiB free: layers {s:?}{}", if left < 0 { "; not every expert fits, the rest stays in RAM" } else { "" });
                    s
                }
                None => (0..cards.len()).map(|i| n / cards.len() + usize::from(i < n % cards.len())).collect(),
            },
        };
        if cards.len() != split.len() || split.iter().sum::<usize>() != n || split.contains(&0) {
            bail!("cards {cards:?} and split {split:?} must pair up and cover {n} layers");
        }
        let mut stages = Vec::new();
        let mut first = 0;
        for ((spec, gpu), &cnt) in cards.iter().zip(gpus).zip(&split) {
            eprintln!("qwen4 pipe: stage {}: {spec}, layers {first}..{}", stages.len(), first + cnt);
            stages.push(DevModel::new_range(m, gpu, cap, budget_mb, first..first + cnt)?);
            first += cnt;
        }
        Ok(Pipe { stages, busy: Vec::new() })
    }

    /// One card holding the whole model (what `DevModel::new` gives).
    pub fn single(d: DevModel<'m, 'a>) -> Self {
        Pipe { stages: vec![d], busy: Vec::new() }
    }

    /// From `LB_Q4_CARDS` / `LB_Q4_SPLIT`; `None` when `LB_Q4_CARDS` is unset (one card, as before).
    pub fn from_env(m: &'m Model<'a>, cap: usize, budget_mb: usize) -> Result<Option<Self>> {
        let Ok(cards) = std::env::var("LB_Q4_CARDS") else { return Ok(None) };
        let cards: Vec<String> = cards.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();
        let split: Option<Vec<usize>> = match std::env::var("LB_Q4_SPLIT") {
            Ok(s) => Some(s.split(',').map(|v| v.trim().parse::<usize>().map_err(|e| anyhow!("LB_Q4_SPLIT {s}: {e}"))).collect::<Result<_>>()?),
            Err(_) => None,
        };
        Self::new(m, &cards, split.as_deref(), cap, budget_mb).map(Some)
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
                s.set_res_b(std::mem::take(&mut v));
            }
            v = s.forward_batch(toks, pos0, tokens, want)?;
        }
        Ok(v)
    }

    /// `toks` at `pos0 ..` in batches of the cards' capacity, the cards working at the same time: while one runs a batch through its layers, the
    /// one before it is already on the next batch. `tokens` is the sequence up to and including the last of `toks`. `want` is for the last batch
    /// (the ones before give nothing); one that returns every position is not for here.
    pub fn read_prompt(&mut self, toks: &[u32], pos0: usize, tokens: &[u32], want: Want) -> Result<Vec<f32>> {
        let nb = self.batch_cap();
        self.read_prompt_by(nb, toks, pos0, tokens, want)
    }

    /// [`read_prompt`](Self::read_prompt) in batches of `nb` tokens. Leaves in `busy` the seconds each card worked, for the split of the layers.
    pub fn read_prompt_by(&mut self, nb: usize, toks: &[u32], pos0: usize, tokens: &[u32], want: Want) -> Result<Vec<f32>> {
        self.busy = vec![0.0; self.stages.len()];
        let cuts: Vec<(usize, usize)> = (0..toks.len()).step_by(nb).map(|a| (a, (a + nb).min(toks.len()))).collect();
        let run = |s: &mut DevModel<'m, 'a>, i: usize| {
            let (a, e) = cuts[i];
            s.forward_batch(&toks[a..e], pos0 + a, &tokens[..pos0 + e], if i + 1 == cuts.len() { want } else { Want::None })
        };
        if self.stages.len() == 1 || cuts.len() == 1 {
            let mut v = Vec::new();
            for i in 0..cuts.len() {
                for (k, s) in self.stages.iter_mut().enumerate() {
                    if k > 0 {
                        s.set_res_b(std::mem::take(&mut v));
                    }
                    v = run(s, i)?;
                }
            }
            return Ok(v);
        }
        // a thread a card. The device queue follows the thread, so each takes on the queue of this one, which the card's buffers belong to.
        let queue = lb_q4_gpu::SideStream::current();
        let (n, run) = (cuts.len(), &run);
        let r = std::thread::scope(|sc| {
            let mut from: Option<std::sync::mpsc::Receiver<(Vec<f32>, Option<lb_q4_gpu::Bytes>)>> = None;
            let mut jobs = Vec::new();
            let last_card = self.stages.len() - 1;
            for (k, s) in self.stages.iter_mut().enumerate() {
                s.keep_out = k < last_card;
            }
            // the processor's part of a batch (n-gram rows, embeddings) is made while the first card does the batch before
            let mut ahead = self.stages[0].takes_input_ahead().then(|| {
                let (tx, rx) = std::sync::mpsc::sync_channel(1);
                let (m, ple, cuts) = (self.stages[0].model(), self.stages[0].has_ngrams(), &cuts);
                sc.spawn(move || {
                    for &(a, e) in cuts {
                        if tx.send(crate::dev::HostIn::from_file(m, &toks[a..e], pos0 + a, &tokens[..pos0 + e], ple)).is_err() {
                            return;
                        }
                    }
                });
                rx
            });
            for (s, busy) in self.stages.iter_mut().zip(self.busy.iter_mut()) {
                let ahead = ahead.take();
                // one batch may wait between two cards
                let (tx, rx) = std::sync::mpsc::sync_channel(1);
                let input = from.replace(rx);
                jobs.push(sc.spawn(move || {
                    queue.run(|| -> Result<()> {
                        for i in 0..n {
                            if let Some(input) = &input {
                                let Ok(v) = input.recv() else { return Ok(()) }; // the card before failed and says why
                                let t = std::time::Instant::now();
                                match v {
                                    (_, Some(b)) => s.set_res_bytes(b),
                                    (v, None) => s.set_res_b(v),
                                }
                                *busy += t.elapsed().as_secs_f64();
                            }
                            let t = std::time::Instant::now();
                            if let Some(i) = ahead.as_ref().and_then(|a| a.recv().ok()) {
                                s.give_input(i);
                            }
                            let v = run(s, i)?;
                            *busy += t.elapsed().as_secs_f64();
                            if tx.send((v, s.out.take())).is_err() {
                                return Ok(());
                            }
                        }
                        Ok(())
                    })
                }));
            }
            let mut last = None;
            for v in from.take().expect("a card") {
                last = Some(v.0);
            }
            for j in jobs {
                j.join().map_err(|_| anyhow!("a card's thread panicked"))??;
            }
            last.ok_or_else(|| anyhow!("the cards returned nothing"))
        });
        self.stages.iter_mut().for_each(|s| s.keep_out = false);
        r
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

    /// [`DevModel::check_most`]: the fewest of any card.
    pub fn check_most(&self) -> usize {
        self.stages.iter().map(|s| s.check_most()).min().unwrap_or(0)
    }

    /// [`DevModel::check`] through every card: each keeps what it needs to take the pass back for its own layers.
    pub fn check(&mut self, seq: &mut Vec<u32>, x: u32, drafts: &[u32], argmax: bool) -> Result<Vec<f32>> {
        let p1 = seq.len();
        seq.push(x);
        seq.extend_from_slice(drafts);
        let batch = seq[p1..].to_vec();
        let l = self.forward_batch(&batch, p1, seq, if argmax { Want::Check } else { Want::CheckAll })?;
        for s in &mut self.stages {
            s.last_pass = Some((p1, batch.len()));
        }
        Ok(l)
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

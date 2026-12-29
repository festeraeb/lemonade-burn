//! Muse Glimmer 1.5 (`muse-glimmer`) behind the server: a [`Decoder`] over `lb_glimmer::dev::Pipe`. The cards hold one conversation, with the keys
//! and values of all its tokens, so the next request goes on from the very token where it parts from the last one ([`Decoder::cut`]).
//!
//! Cards: all that the process sees, in the order of `CUDA_VISIBLE_DEVICES`. How many layers each gets: `LB_GLIMMER_SPLIT=28,24`, or measured at
//! the start (a prompt then takes each card the same time). `LB_GLIMMER_BATCH`: tokens of a prompt that go through together (default 512).
//! `LB_GLIMMER_READ=full`: read prompts in single precision (default half where the card is faster with it). Writing is always single precision.

use crate::Decoder;
use anyhow::{anyhow, bail, Result};
use burn::tensor::{Device, Tensor, TensorData};
use lb_gguf::GgufSet;
use lb_glimmer::dev::{self, Pipe, Plan, Want};
use lb_glimmer::{text, Model};
use lb_model::text::{ChatStyle, TextCodec};
use lb_q4_gpu::Gpu;
use std::cell::RefCell;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

pub const KERNEL: &str = "muse-glimmer device forward (CubeCL), layers over the visible CUDA cards";

/// `<|eot|>`: the end of a turn. The file's end-of-text token stops a reply too.
const EOT: &str = "<|eot|>";

pub struct GlimDev {
    pipe: RefCell<Pipe<'static, 'static>>,
    bos: u32,
    vocab: usize,
}

// created and used by the single model worker thread
unsafe impl Send for GlimDev {}

/// How many tokens of the sequence on the cards are this one's; a new cache starts over.
pub struct GlimCache {
    len: usize,
}

pub fn is_glimmer(p: &Path) -> bool {
    lb_gguf::Gguf::open(p).ok().and_then(|g| g.meta_str("general.architecture").map(|a| a == "muse-glimmer")) == Some(true)
}

fn numbers(name: &str) -> Result<Option<Vec<usize>>> {
    let Some(v) = std::env::var(name).ok().filter(|v| !v.trim().is_empty()) else { return Ok(None) };
    v.split(',').map(|x| x.trim().parse::<usize>().map_err(|e| anyhow!("{name}={v}: {e}"))).collect::<Result<_>>().map(Some)
}

/// Layers a card: `LB_GLIMMER_SPLIT`, else so that all cards are done with a batch at the same time, by a measurement of one layer on each.
fn layers(model: &Model<'_>, gpus: Vec<Gpu>, plan: &mut Plan) -> Result<Vec<Gpu>> {
    if let Some(s) = numbers("LB_GLIMMER_SPLIT")? {
        plan.split = s;
        return Ok(gpus);
    }
    let (mut back, mut free, mut speed) = (Vec::new(), Vec::new(), Vec::new());
    for (i, g) in gpus.into_iter().enumerate() {
        let (g, s) = dev::layer_speed(model, g, plan.batch).map_err(|e| anyhow!("card {i}: {e}"))?;
        free.push(g.free_memory().map_or(0, |f| f.0));
        eprintln!("muse-glimmer: card {i} reads {:.0} tokens a second through one layer, {} MiB free", s.read, free[i] >> 20);
        speed.push(s.read);
        back.push(g);
    }
    plan.split = dev::split_by(model, &free, &speed, plan.n_ctx, plan.batch).ok_or_else(|| {
        let need = dev::stage_bytes(model, 0..model.cfg.n_layer, true, plan.batch, plan.n_ctx);
        anyhow!("the model with a context of {} needs about {} MiB; free on the visible cards: {:?} MiB. A smaller --ctx or another card", plan.n_ctx, need >> 20, free.iter().map(|f| f >> 20).collect::<Vec<_>>())
    })?;
    Ok(back)
}

pub fn load(path: &Path, ctx: usize) -> Result<(GlimDev, Arc<TextCodec>, usize, String)> {
    let g: &'static GgufSet = Box::leak(Box::new(GgufSet::open(path).map_err(|e| anyhow!("{e}"))?));
    let model: &'static Model<'static> = Box::leak(Box::new(Model::load(g)?));
    let template = g.meta_str("tokenizer.chat_template").ok_or_else(|| anyhow!("the file has no chat template"))?.to_string();
    let tok = text::tokenizer(g)?;
    let eot = tok.token_to_id(EOT).ok_or_else(|| anyhow!("the tokenizer has no {EOT}"))?;
    let (bos, eos) = (model.cfg.bos, model.cfg.eos);
    let codec = Arc::new(TextCodec { tok, bos, style: ChatStyle::Glimmer, stops: vec![eot, eos] });
    let train = g.meta_u64("muse-glimmer.context_length").unwrap_or(1 << 17) as usize;
    let n_ctx = if ctx == 0 { 16384 } else { ctx }.min(train);

    let n = lb_q4_gpu::store::probe_cuda_cards().len();
    if n == 0 {
        bail!("no CUDA card is visible (CUDA_VISIBLE_DEVICES)");
    }
    let gpus = (0..n).map(|i| Gpu::open_cuda(i).map_err(|e| anyhow!(e))).collect::<Result<Vec<_>>>()?;
    let half = std::env::var("LB_GLIMMER_READ").map_or(true, |v| v != "full") && gpus.iter().all(|g| g.set_half_read(true));
    if !half {
        gpus.iter().for_each(|g| {
            g.set_half_read(false);
        });
    }
    let mut plan = Plan { n_ctx, batch: dev::batch_from_env(), split: Vec::new(), half };
    let gpus = layers(model, gpus, &mut plan)?;
    let before: Vec<usize> = gpus.iter().map(|g| g.free_memory().map_or(0, |f| f.0)).collect();
    let t = Instant::now();
    let mut pipe = Pipe::new(model, gpus, plan.clone()).map_err(|e| anyhow!(e))?;
    eprintln!("muse-glimmer: layers {:?}, context {n_ctx}, batches of {}, prompts read in {} precision, loaded in {:.0} s", plan.split, plan.batch, if half { "half" } else { "single" }, t.elapsed().as_secs_f64());

    // the kernels are built at first use: a prompt over more than one batch, short pieces, single tokens, each way of asking for the answer
    let t = Instant::now();
    let ids = vec![bos; (plan.batch + 40).min(n_ctx - 8)];
    let mut run = |ids: &[u32], want: Want| pipe.read(ids, want).map(|_| ()).map_err(|e| anyhow!("first run: {e}"));
    run(&ids, Want::Best)?;
    for (n, want) in [(1, Want::Best), (2, Want::Best), (3, Want::Last), (1, Want::Last)] {
        run(&ids[..n], want)?;
    }
    pipe.truncate(0);
    let used: Vec<usize> = pipe.stages.iter().zip(&before).map(|(s, b)| (b - s.gpu().free_memory().map_or(0, |f| f.0).min(*b)) >> 20).collect();
    eprintln!("muse-glimmer: first run {:.0} s; on the cards {used:?} MiB", t.elapsed().as_secs_f64());
    Ok((GlimDev { pipe: RefCell::new(pipe), bos, vocab: model.cfg.n_vocab }, codec, n_ctx, template))
}

impl GlimDev {
    fn read(&self, tokens: &[u32], cache: &mut GlimCache, want: Want) -> Vec<f32> {
        let mut p = self.pipe.borrow_mut();
        assert!(cache.len <= p.len(), "a sequence of {} tokens, the cards hold {}", cache.len, p.len());
        p.truncate(cache.len);
        let v = p.read(tokens, want).unwrap_or_else(|e| panic!("{e}"));
        cache.len += tokens.len();
        v
    }
}

impl Decoder for GlimDev {
    type Cache = GlimCache;
    type Checkpoint = ();
    fn new_cache(&self) -> GlimCache {
        GlimCache { len: 0 }
    }
    fn cuts(&self) -> bool {
        true
    }
    fn cut(&self, cache: &mut GlimCache, n: usize) {
        cache.len = cache.len.min(n);
    }
    fn forward(&self, tokens: &[u32], cache: &mut GlimCache, all_logits: bool) -> Tensor<2> {
        let v = self.forward_vec(tokens, cache, all_logits);
        Tensor::from_data(TensorData::new(v, [1, self.vocab]), &Device::flex())
    }
    fn forward_vec(&self, tokens: &[u32], cache: &mut GlimCache, all_logits: bool) -> Vec<f32> {
        assert!(!all_logits, "the muse-glimmer decoder returns the last position's logits only");
        self.read(tokens, cache, Want::Last)
    }
    fn forward_argmax(&self, tokens: &[u32], cache: &mut GlimCache) -> Option<u32> {
        Some(self.read(tokens, cache, Want::Best)[0] as u32)
    }
    fn max_context(&self) -> usize {
        self.pipe.borrow().plan.n_ctx
    }
    fn bos(&self) -> u32 {
        self.bos
    }
    fn kernel_name(&self) -> &'static str {
        KERNEL
    }
    fn recover(&self) {
        // a panic inside a pass may have left the pipe borrowed for good: then the check that follows says so
        if let Ok(mut p) = self.pipe.try_borrow_mut() {
            p.stages.iter().for_each(|s| s.gpu().free_spare());
            p.truncate(0);
        }
    }
}

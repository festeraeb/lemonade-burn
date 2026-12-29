//! Muse Glimmer 1.5 (`muse-glimmer`) behind the server: a [`Decoder`] over `lb_glimmer::dev::Pipe`. The cards hold one conversation, with the keys
//! and values of all its tokens, so the next request goes on from the very token where it parts from the last one ([`Decoder::cut`]).
//!
//! Cards: all that the process sees, in the order of `CUDA_VISIBLE_DEVICES`. How many layers each gets: `LB_GLIMMER_SPLIT=28,24`, or measured at
//! the start (a prompt then takes each card the same time). `LB_GLIMMER_BATCH`: the most tokens of a prompt that go through together (default 512).
//! `LB_GLIMMER_COPY=0`: no drafts copied from the context. `LB_GLIMMER_READ=full`, `LB_GLIMMER_WRITE=full`: read prompts, write tokens in single precision (default half where the card is faster with it).

use crate::Decoder;
use anyhow::{anyhow, bail, Result};
use burn::tensor::{Device, Tensor, TensorData};
use lb_gguf::GgufSet;
use lb_glimmer::dev::{self, Pipe, Plan, Want, LONG};
use lb_glimmer::{text, Model};
use lb_model::text::{ChatStyle, TextCodec};
use lb_q4_gpu::Gpu;
use lb_qwen4::draft::{Copied, Price};
use std::cell::RefCell;
use std::collections::VecDeque;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

pub const KERNEL: &str = "muse-glimmer device forward (CubeCL), layers over the visible CUDA cards";

/// `<|eot|>`: the end of a turn. The file's end-of-text token stops a reply too.
const EOT: &str = "<|eot|>";

pub struct GlimDev {
    on: RefCell<On>,
    bos: u32,
    vocab: usize,
}

/// The model on its cards, and what is on them.
struct On {
    pipe: Pipe<'static, 'static>,
    /// the tokens whose keys and values the cards hold and the caller knows of
    seq: Vec<u32>,
    copy: Option<Copy>,
}

/// Drafts copied from the context (`lb_qwen4::draft`), for greedy and sampled replies. A pass over the caller's token and some drafts costs less than
/// a pass for each, and gives what follows each. The caller gets that one by one, for as long as the tokens it picks ARE the drafts: the text is
/// the same as without them.
struct Copy {
    text: Copied,
    price: Price,
    /// the checked drafts the caller has not reached yet, in order, each with what follows it
    next: VecDeque<(u32, After)>,
    /// the pass `next` is from: the length of the match, its drafts, and those the caller reached
    open: Option<(usize, usize, usize)>,
    /// this request: passes, those with drafts, drafts, drafts reached
    counts: [usize; 4],
}

enum After {
    Token(u32),
    Logits(Vec<f32>),
}

impl Copy {
    /// The pass `next` is from is over; `missed`: the caller went on with another token than the draft.
    fn close(&mut self, missed: bool) {
        self.next.clear();
        if let Some((matched, drafts, right)) = self.open.take() {
            // a reply that ended inside a draft says nothing about the rest of it
            self.price.was(matched, if missed { drafts } else { right }, right);
            self.counts[3] += right;
        }
    }
}

impl On {
    /// `tokens` as the next ones after the first `len` of the sequence.
    fn read(&mut self, tokens: &[u32], len: usize, want: Want) -> Vec<f32> {
        if let Some(c) = self.copy.as_mut() {
            c.close(false);
        }
        assert!(len <= self.seq.len(), "a sequence of {len} tokens, the cards hold {}", self.seq.len());
        self.seq.truncate(len);
        self.pipe.truncate(len);
        let v = self.pipe.read(tokens, want).unwrap_or_else(|e| panic!("{e}"));
        self.seq.extend_from_slice(tokens);
        v
    }

    /// What follows the caller's one token `t`, from the last pass when `t` is its next draft, else from a new one. `None`: no drafts here.
    fn after(&mut self, t: u32, len: usize, best: bool) -> Option<After> {
        let c = self.copy.as_mut()?;
        let same_kind = len == self.seq.len() && c.next.front().is_some_and(|(_, a)| matches!(a, After::Token(_)) == best);
        if same_kind && c.next[0].0 == t {
            if let Some(o) = c.open.as_mut() {
                o.2 += 1;
            }
            self.seq.push(t);
            return c.next.pop_front().map(|n| n.1);
        }
        c.close(same_kind);
        assert!(len <= self.seq.len(), "a sequence of {len} tokens, the cards hold {}", self.seq.len());
        self.seq.truncate(len);
        self.pipe.truncate(len);
        c.text.sync(&self.seq, Some(t));
        let room = (LONG - 1).min(self.pipe.plan.n_ctx - len - 1);
        let (drafts, matched) = match c.text.find(room) {
            Some((f, m)) => (f[..c.price.drafts(f.len(), m, None)].to_vec(), m),
            None => (Vec::new(), 0),
        };
        let start = Instant::now();
        let all: Vec<u32> = [&[t], &drafts[..]].concat();
        let want = match (best, drafts.is_empty()) {
            (true, true) => Want::Best,
            (true, false) => Want::Each,
            (false, true) => Want::Last,
            (false, false) => Want::All,
        };
        let v = self.pipe.read(&all, want).unwrap_or_else(|e| panic!("{e}"));
        c.price.took(all.len(), start.elapsed().as_secs_f64() * 1e3);
        self.seq.push(t);
        let mut after: VecDeque<After> = if best { v.iter().map(|&b| After::Token(b as u32)).collect() } else { v.chunks_exact(v.len() / all.len()).map(|r| After::Logits(r.to_vec())).collect() };
        let first = after.pop_front()?;
        c.counts[0] += 1;
        if !drafts.is_empty() {
            c.counts[1] += 1;
            c.counts[2] += drafts.len();
            c.open = Some((matched, drafts.len(), 0));
            c.next = drafts.into_iter().zip(after).collect();
        }
        Some(first)
    }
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
        let (g, s) = dev::layer_speed(model, g, plan.batch, plan.half_write).map_err(|e| anyhow!("card {i}: {e}"))?;
        free.push(g.free_memory().map_or(0, |f| f.0));
        eprintln!("muse-glimmer: card {i} reads {:.0} tokens a second through one layer, and writes {:.0}, {} MiB free", s.read, s.write, free[i] >> 20);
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
    let half_write = std::env::var("LB_GLIMMER_WRITE").map_or(true, |v| v != "full");
    let mut plan = Plan { n_ctx, batch: dev::batch_from_env(), split: Vec::new(), half, half_write };
    let gpus = layers(model, gpus, &mut plan)?;
    let before: Vec<usize> = gpus.iter().map(|g| g.free_memory().map_or(0, |f| f.0)).collect();
    let t = Instant::now();
    let mut pipe = Pipe::new(model, gpus, plan.clone()).map_err(|e| anyhow!(e))?;
    eprintln!("muse-glimmer: layers {:?}, context {n_ctx}, batches of {}, prompts read in {} precision, tokens written in {}, loaded in {:.0} s", plan.split, plan.batch, if half { "half" } else { "single" }, if half_write { "half" } else { "single" }, t.elapsed().as_secs_f64());

    // the kernels are built at first use: a prompt over more than one batch, short pieces, single tokens, each way of asking for the answer
    let t = Instant::now();
    let ids = vec![bos; (plan.batch + 40).min(n_ctx - 8)];
    let mut run = |nb: usize, ids: &[u32], want: Want| pipe.read_by(nb, ids, want).map(|_| ()).map_err(|e| anyhow!("first run: {e}"));
    run(plan.batch, &ids, Want::Best)?;
    for n in [128, 64, 28, 12] {
        run(n, &ids[..n.min(ids.len())], Want::Nothing)?;
    }
    for (n, want) in [(1, Want::Best), (2, Want::Each), (3, Want::Each), (4, Want::Each), (LONG, Want::Each), (1, Want::Last)] {
        run(n, &ids[..n], want)?;
    }
    pipe.truncate(0);
    let used: Vec<usize> = pipe.stages.iter().zip(&before).map(|(s, b)| (b - s.gpu().free_memory().map_or(0, |f| f.0).min(*b)) >> 20).collect();
    eprintln!("muse-glimmer: first run {:.0} s; on the cards {used:?} MiB", t.elapsed().as_secs_f64());
    let copy = if std::env::var("LB_GLIMMER_COPY").is_ok_and(|v| v == "0") || !plan.half_write {
        None
    } else {
        // what a pass takes, as a reply finds it: after a prompt of some length
        let mut price = Price::new(0.2, 0.03).up_to(LONG);
        let e = |e: String| anyhow!("first run: {e}");
        pipe.read(&ids, Want::Nothing).map_err(e)?;
        let len = pipe.len();
        let sizes = [1, 2, 3, 4, 5, LONG];
        for n in sizes.into_iter().flat_map(|n| [n; 3]) {
            pipe.truncate(len);
            let t = Instant::now();
            pipe.read(&ids[..n], if n == 1 { Want::Best } else { Want::Each }).map_err(e)?;
            price.took(n, t.elapsed().as_secs_f64() * 1e3);
        }
        pipe.truncate(0);
        eprintln!("muse-glimmer: a pass of {sizes:?} tokens takes {:.1?} ms; tokens the reply repeats from the context are checked together", sizes.map(|n| price.ms(n)));
        Some(Copy { text: Copied::new(), price, next: VecDeque::new(), open: None, counts: [0; 4] })
    };
    Ok((GlimDev { on: RefCell::new(On { pipe, seq: Vec::new(), copy }), bos, vocab: model.cfg.n_vocab }, codec, n_ctx, template))
}

impl GlimDev {
    /// The next tokens of the caller's sequence; `best`: only the greedy one after them.
    fn run(&self, tokens: &[u32], cache: &mut GlimCache, best: bool) -> After {
        let mut on = self.on.borrow_mut();
        let one = if tokens.len() == 1 && cache.len > 0 { on.after(tokens[0], cache.len, best) } else { None };
        let a = one.unwrap_or_else(|| {
            let v = on.read(tokens, cache.len, if best { Want::Best } else { Want::Last });
            if best { After::Token(v[0] as u32) } else { After::Logits(v) }
        });
        cache.len += tokens.len();
        a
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
        match self.run(tokens, cache, false) {
            After::Logits(v) => v,
            After::Token(_) => unreachable!("a token for logits"),
        }
    }
    fn forward_argmax(&self, tokens: &[u32], cache: &mut GlimCache) -> Option<u32> {
        match self.run(tokens, cache, true) {
            After::Token(t) => Some(t),
            After::Logits(_) => unreachable!("logits for a token"),
        }
    }
    fn max_context(&self) -> usize {
        self.on.borrow().pipe.plan.n_ctx
    }
    fn bos(&self) -> u32 {
        self.bos
    }
    fn kernel_name(&self) -> &'static str {
        KERNEL
    }
    fn recover(&self) {
        // a panic inside a pass may have left the pipe borrowed for good: then the check that follows says so
        if let Ok(mut on) = self.on.try_borrow_mut() {
            on.pipe.stages.iter().for_each(|s| s.gpu().free_spare());
            on.pipe.truncate(0);
            on.seq.clear();
            if let Some(c) = on.copy.as_mut() {
                c.close(false);
            }
        }
    }
    fn after_request(&self, _prompt: &[u32], generated: &[u32]) {
        let mut on = self.on.borrow_mut();
        let Some(c) = on.copy.as_mut() else { return };
        c.close(false);
        c.price.next_request();
        let [passes, with, drafts, right] = std::mem::take(&mut c.counts);
        if with > 0 {
            eprintln!("muse-glimmer: {} tokens in {passes} passes, {with} with drafts: {right} of {drafts} right; a pass of 1 / 4 / {LONG} tokens {:.1} / {:.1} / {:.1} ms", generated.len(), c.price.ms(1), c.price.ms(4), c.price.ms(LONG));
        }
    }
}

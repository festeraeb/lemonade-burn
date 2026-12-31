//! NemoChonk-Nano (`nemochonk`) behind the server: a [`Decoder`] over `lb-nanochonk` (docs/NANOCHONK.md).
//!
//! The delta-net layers fold every token into one state and cannot take it back, so a checkpoint is the whole state of the sequence. The
//! server keeps one at the end of each prompt and one a few tokens before it (`LB_PROMPT_CACHE_TAIL`): the next turn of a conversation
//! repeats the text up to the answer, and only what is new is read.

use crate::chat_template::{ChatTemplate, Family};
use crate::Decoder;
use anyhow::{anyhow, Result};
use burn::tensor::{Device, Tensor, TensorData};
use lb_gguf::GgufSet;
use lb_model::text::{ChatStyle, TextCodec};
use lb_nanochonk::{Model, State};
#[cfg(feature = "nanochonk-gpu")]
use lb_qwen4::draft::{Copied, Guess, Price};
#[cfg(feature = "nanochonk-gpu")]
use std::{cell::RefCell, collections::VecDeque, time::Instant};
use std::path::Path;
use std::sync::Arc;

pub struct Chonk {
    model: &'static Model<'static>,
    cap: usize,
    bos: u32,
    kernel: &'static str,
    /// The NautiBurn routing scrape: on when `NAUTIBURN_SCRAPE_DIR` is set (the model records into it, a request's records
    /// are written when the request ends).
    scraper: Arc<lb_capture::scrape::Scraper>,
    #[cfg(feature = "nanochonk-gpu")]
    drafts: Option<RefCell<Drafts>>,
}

// created and used by the single model worker thread
#[cfg(feature = "nanochonk-gpu")]
unsafe impl Send for Chonk {}

pub struct ChonkCache {
    /// the sequence as the model has it: the caller's tokens, and behind them drafts it has not reached yet
    st: State,
    /// the caller's tokens
    len: usize,
}

/// Drafts for greedy and sampled replies (`lb_qwen4::draft`, docs/NANOCHONK.md): copied from the context, or where nothing repeats guessed by the
/// model's own draft block (`LB_NC_DRAFT=FILE`). A pass over the caller's token and some drafts gives the logits after each; the caller gets
/// them one by one for as long as the tokens it picks ARE the drafts. When it goes another way the rest is taken back.
#[cfg(feature = "nanochonk-gpu")]
struct Drafts {
    text: Copied,
    price: Price,
    guess: Guess,
    /// most guesses of the draft block a round; 0: there is none
    most: usize,
    /// the drafts the caller has not reached yet, each with the logits after it
    next: VecDeque<(u32, Vec<f32>)>,
    /// the pass `next` is from: whose drafts they are, how many, and those the caller reached
    open: Option<(By, usize, usize)>,
    /// of one request: passes; passes over copied drafts, the drafts, the right ones; the same for the draft block's
    passes: usize,
    copied: [usize; 3],
    guessed: [usize; 3],
}

#[cfg(feature = "nanochonk-gpu")]
enum By {
    /// copied after a match of this length
    Copied(usize),
    /// the draft block: how sure it was of each word, its ms, and those of the whole step
    Block { said: Vec<f32>, draft_ms: f64, ms: f64 },
}

#[cfg(feature = "nanochonk-gpu")]
impl Drafts {
    /// `None`: this engine does not check drafts, or `LB_NC_DRAFT=0`.
    fn new(model: &mut Model<'_>) -> Result<Option<Self>> {
        let longest = model.check_most();
        if longest < 2 || std::env::var("LB_NC_DRAFT").is_ok_and(|v| v == "0") {
            return Ok(None);
        }
        let number = |n: &str, d: usize| std::env::var(n).ok().filter(|v| !v.is_empty()).map_or(Ok(d), |v| v.parse().map_err(|_| anyhow!("{n}={v:?}: a number")));
        let most = if model.draft.is_some() { number("LB_NC_DRAFTS", 4)?.min(longest - 1) } else { 0 };
        let sizes: Vec<usize> = [1, 2, 3, 4, 6, 8].into_iter().filter(|&n| n <= longest).collect();
        let (ms, one) = model.time_passes(&sizes)?;
        let mut price = Price::new(0.3, 0.03).up_to(longest);
        for (&n, &ms) in sizes.iter().zip(&ms) {
            (0..3).for_each(|_| price.took(n, ms));
        }
        eprintln!("nanochonk: passes of {sizes:?} tokens take {ms:.1?} ms: tokens the reply repeats from the context are checked together{}", if most > 0 { format!("; where nothing repeats the draft block guesses up to {most} words, {one:.1} ms each") } else { String::new() });
        Ok(Some(Drafts { text: Copied::new(), price, guess: Guess::new(), most, next: VecDeque::new(), open: None, passes: 0, copied: [0; 3], guessed: [0; 3] }))
    }

    /// The pass `next` is from is over; `missed`: the caller went on with another token than the draft.
    fn close(&mut self, missed: bool) {
        self.next.clear();
        if let Some((by, drafts, right)) = self.open.take() {
            // a reply that ended inside a draft says nothing about the rest of it
            let tested = if missed { drafts } else { right };
            match by {
                By::Copied(matched) => {
                    self.price.was(matched, tested, right);
                    self.copied[2] += right;
                }
                By::Block { said, draft_ms, ms } => {
                    self.guess.was(&self.price, &said, draft_ms, tested, right, ms);
                    self.guessed[2] += right;
                }
            }
        }
    }

    /// The logits after the caller's next token `t`: from the last pass when `t` is its next draft, else from a new one.
    fn after(&mut self, m: &Model<'_>, cache: &mut ChonkCache, t: u32, cap: usize) -> Result<Vec<f32>> {
        let ahead = cache.st.pos > cache.len;
        if ahead && self.next.front().is_some_and(|n| n.0 == t) {
            if let Some(o) = self.open.as_mut() {
                o.2 += 1;
            }
            cache.len += 1;
            return Ok(self.next.pop_front().expect("a draft").1);
        }
        self.close(ahead);
        settle(m, cache)?;
        let st = &mut cache.st;
        self.text.sync(&st.toks, Some(t));
        let room = (m.check_most() - 1).min(cap - st.pos - 1);
        let start = Instant::now();
        let (mut drafts, mut by) = match self.text.find(room) {
            // a picture's cells are never drafts: the model does not write them
            Some((f, n)) if !lb_pics::is_pic(f[0]) => {
                let f = &f[..f.iter().position(|&t| lb_pics::is_pic(t)).unwrap_or(f.len())];
                (f[..self.price.drafts(f.len(), n, None)].to_vec(), By::Copied(n))
            }
            _ => (Vec::new(), By::Copied(0)),
        };
        // nothing to copy: ask the draft block, while that pays
        let most = self.most.min(room);
        if drafts.is_empty() && most > 0 && self.guess.ask(&self.price) {
            let (guess, price) = (&self.guess, &self.price);
            let (toks, said) = m.draft(st, t, most, &mut |said| guess.more(price, said))?;
            let k = guess.check(price, &said);
            self.guessed[0] += 1;
            self.guessed[1] += k;
            drafts = toks[..k].to_vec();
            by = By::Block { said, draft_ms: start.elapsed().as_secs_f64() * 1e3, ms: 0.0 };
        }
        let pass = Instant::now();
        let mut rows = if drafts.is_empty() {
            m.forward(st, t, true, None)?.ok_or_else(|| anyhow!("no logits"))?
        } else {
            m.check(st, &[&[t], &drafts[..]].concat())?.ok_or_else(|| anyhow!("the engine does not check drafts"))?
        };
        self.price.took(1 + drafts.len(), pass.elapsed().as_secs_f64() * 1e3);
        self.passes += 1;
        cache.len += 1;
        match &mut by {
            By::Copied(_) if drafts.is_empty() => return Ok(rows),
            By::Copied(_) => {
                self.copied[0] += 1;
                self.copied[1] += drafts.len();
            }
            By::Block { ms, .. } => *ms = start.elapsed().as_secs_f64() * 1e3,
        }
        let nv = m.cfg.n_vocab;
        self.open = Some((by, drafts.len(), 0));
        self.next = drafts.into_iter().zip(rows[nv..].chunks_exact(nv).map(<[f32]>::to_vec)).collect();
        rows.truncate(nv);
        Ok(rows)
    }

    fn after_request(&mut self, written: usize) {
        self.close(false);
        self.price.next_request();
        self.guess.next_request();
        let (passes, c, g) = (std::mem::take(&mut self.passes), std::mem::take(&mut self.copied), std::mem::take(&mut self.guessed));
        if c[0] + g[0] > 0 {
            eprintln!("nanochonk: {written} tokens in {passes} passes; copied {} of {} right in {}, guessed {} of {} right in {}; a pass of 1 / 2 / 4 tokens {:.1} / {:.1} / {:.1} ms", c[2], c[1], c[0], g[2], g[1], g[0], self.price.ms(1), self.price.ms(2), self.price.ms(4));
        }
    }
}

/// Only the caller's tokens stay in the sequence.
fn settle(m: &Model<'_>, cache: &mut ChonkCache) -> Result<()> {
    m.take_back(&mut cache.st, cache.len)
}

pub fn is_nanochonk(p: &Path) -> bool {
    lb_gguf::Gguf::open(p).ok().and_then(|g| g.meta_str("general.architecture").map(|a| a == "nemochonk")) == Some(true)
}

/// What the server needs besides the decoder.
pub struct Loaded {
    pub model: Chonk,
    pub codec: Arc<TextCodec>,
    pub eyes: Option<Arc<dyn crate::pictures::Eyes>>,
    pub ctx: usize,
    pub template: Option<String>,
    pub family: Family,
    pub kernel: &'static str,
}

/// The file's chat template ready to write prompts; `None` (and a line on stderr saying why): chat requests are then refused.
pub fn compile_template(source: Option<&str>, family: Family) -> Option<ChatTemplate> {
    let Some(source) = source else {
        eprintln!("nanochonk: the file has no tokenizer.chat_template: chat requests will be refused");
        return None;
    };
    ChatTemplate::for_family(source, family).map_err(|e| eprintln!("nanochonk: the file's chat template does not compile ({e}): chat requests will be refused")).ok()
}

/// The card the model runs on (the first of several), for the picture part.
fn card() -> crate::pictures::part::Card {
    use crate::pictures::part::Card;
    let first = std::env::var("LB_NC_CARDS").ok().and_then(|v| v.split(',').next().map(|v| v.trim().to_string())).filter(|v| !v.is_empty());
    match first {
        Some(v) if cfg!(feature = "nanochonk-vulkan") && !v.starts_with("hip:") => Card::Vulkan(v),
        _ => Card::None,
    }
}

pub fn load(path: &Path, mmproj: Option<&Path>, ctx: usize) -> Result<Loaded> {
    // what a next turn does not repeat is short here: an empty reasoning block (2 tokens), or an opened call (3 or more)
    if std::env::var("LB_PROMPT_CACHE_TAIL").is_err() {
        std::env::set_var("LB_PROMPT_CACHE_TAIL", "4");
    }
    if std::env::var("LB_WARMUP").is_err() {
        std::env::set_var("LB_WARMUP", "2");
    }
    let g: &'static GgufSet = Box::leak(Box::new(GgufSet::open(path).map_err(|e| anyhow!("{e}"))?));
    #[allow(unused_mut)]
    let mut model = Model::load(g)?;
    let part = mmproj.map(|p| crate::pictures::part::Part::open(p, &card())).transpose().map_err(|e| anyhow!("--mmproj: {e}"))?;
    if let Some(p) = &part {
        anyhow::ensure!(p.form() == lb_vision::Form::Pixtral, "--mmproj: a picture part of another family ({:?})", p.form());
        anyhow::ensure!(p.width() == model.cfg.n_embd, "--mmproj: its vectors have {} values, the model's tokens {}: it belongs to another model", p.width(), model.cfg.n_embd);
        if p.room() > 0 {
            eprintln!("nanochonk: a picture of the largest size needs about {} MB of the model's card while it is looked at (LB_VISION_MAX_PIXELS makes it less)", p.room() / 1_000_000);
        }
    }
    #[allow(unused_mut)]
    let mut kernel = "nemochonk on the processor, one token at a time (reference decoder)";
    #[cfg(feature = "nanochonk-gpu")]
    let mut drafts = None;
    #[cfg(feature = "nanochonk-gpu")]
    if let Some(p) = std::env::var("LB_NC_DRAFT").ok().filter(|v| !v.trim().is_empty() && v != "0" && std::env::var("LB_NC_CARDS").is_ok()) {
        // a draft block that cannot be used costs speed, not answers
        let g: std::result::Result<&'static GgufSet, String> = GgufSet::open(Path::new(&p)).map(|g| &*Box::leak(Box::new(g))).map_err(|e| e.to_string());
        if let Err(e) = g.and_then(|g| model.add_draft(g).map_err(|e| e.to_string())) {
            eprintln!("nanochonk: no draft block from {p}: {e}");
        }
    }
    #[cfg(feature = "nanochonk-gpu")]
    let room = {
        let train = g.meta_u64("nemochonk.context_length").unwrap_or(32768) as usize;
        let batch = std::env::var("LB_NC_BLOCK").ok().and_then(|v| v.parse().ok()).unwrap_or(64usize);
        let (usual, pic) = (1000, part.as_ref().map_or(0, |p| p.room() as u64) / 1_000_000);
        let (first, extra) = (crate::learned::spare_mb(usual, pic, batch), crate::learned::load_extra_mb());
        let others = crate::learned::spare_mb(usual, 0, batch).unwrap_or(usual);
        // (the first card's rule is the one a run that was short is measured by)
        let _ = crate::learned::spare_mb(usual, pic, batch);
        if lb_nanochonk::dev::auto_experts() {
            let kept = first.unwrap_or(usual + pic);
            crate::learned::kept(kept);
            eprintln!("nanochonk: {kept} MB of the first card stay free for the work{}, and room for the whole context", if first.is_some() { format!(", learned from earlier runs (the rule says {})", usual + pic) } else { String::new() });
        }
        lb_nanochonk::dev::Room { ctx: if ctx == 0 { train.min(32768) } else { ctx.min(train) }, first_mb: (first.unwrap_or(usual + pic) + extra) as usize, other_mb: (others + extra) as usize }
    };
    #[cfg(feature = "nanochonk-gpu")]
    if let Some((l, _stats)) = lb_nanochonk::dev::attach_from_env(&mut model, g, room).map_err(|e| anyhow!("nanochonk on cards: {e}"))? {
        for ci in 0..l.dense_bytes.len() {
            let last = l.first_layer.get(ci + 1).copied().unwrap_or(model.cfg.n_layer) - 1;
            eprintln!("nanochonk: card {ci}: layers {} to {last}, dense {:.2} GB, {} experts {:.2} GB, trips {}", l.first_layer[ci], l.dense_bytes[ci] as f64 / 1e9, l.experts_on_card[ci], l.expert_bytes[ci] as f64 / 1e9, if l.quick[ci] { "straight into its memory and out of RAM" } else { "through the queue" });
        }
        eprintln!("nanochonk: RAM tier {} experts {:.2} GB{}, file tier {} experts; loaded in {:.1} s; {}", l.experts_in_ram, l.ram_bytes as f64 / 1e9, l.shared_with.map_or(String::new(), |n| format!(" (one copy of all experts, {})", if n == 0 { "filled here".to_string() } else { format!("shared with {n} other engine(s)") })), l.experts_on_disk, l.load_s, if l.chain { "a layer in one trip to its card" } else { "product by product" });
        if l.over_plan > 0 {
            crate::learned::load_extra(l.over_plan as u64);
        }
        if !l.far.is_empty() {
            eprintln!("nanochonk: far RAM {}", l.far);
        }
        let t = std::time::Instant::now();
        model.warm_up()?;
        eprintln!("nanochonk: the cards' kernels built by a warm-up in {:.1} s", t.elapsed().as_secs_f64());
        drafts = Drafts::new(&mut model)?.map(RefCell::new);
        kernel = "nemochonk on cards; routed experts on cards, in RAM, in the file";
    }
    // every model with routed experts gets the routing scrape; the store knows this one under this name
    let scraper = Arc::new(lb_capture::scrape::Scraper::from_env(&std::env::var("NAUTIBURN_MODEL_ID").unwrap_or_else(|_| "nemochonk-nano-95b-a7b".to_string())));
    if scraper.enabled() {
        scraper.set_schema(2);
        model.scraper = Some(scraper.clone());
        eprintln!("nanochonk: NautiBurn routing scrape on, writing to {:?} as {}", scraper.dir(), scraper.model_id());
    }
    let model: &'static Model<'static> = Box::leak(Box::new(model));
    let train = g.meta_u64("nemochonk.context_length").unwrap_or(32768) as usize;
    let cap = if ctx == 0 { train.min(32768) } else { ctx.min(train) };
    let id = |key: &str, or: u32| g.meta_u64(key).map_or(or, |v| v as u32);
    let (bos, eos) = (id("tokenizer.ggml.bos_token_id", 1), id("tokenizer.ggml.eos_token_id", 2));
    let tok = lb_nanochonk::tokenizer::from_gguf(g.first())?;
    let text = |id: u32| tok.id_to_token(id).ok_or_else(|| anyhow!("the vocabulary has no token {id}"));
    let family = Family::MistralV15 { bos: text(bos)?, eos: text(eos)? };
    let picture_token = |t: &str| tok.token_to_id(t).ok_or_else(|| anyhow!("--mmproj: the model has no {t} token"));
    // `[IMG]` becomes the picture's cells (the ends of its rows are among them), `[IMG_END]` follows them
    let eyes = match part {
        Some(p) => Some(p.eyes(model.pics.clone(), picture_token("[IMG]")?, Some(picture_token("[IMG_END]")?))),
        None => None,
    };
    let codec = Arc::new(TextCodec { tok, bos, style: ChatStyle::MistralV15, stops: vec![eos] });
    Ok(Loaded { model: Chonk {
            model,
            cap,
            bos,
            kernel,
            scraper,
            #[cfg(feature = "nanochonk-gpu")]
            drafts,
        }, codec, eyes, ctx: cap, template: g.meta_str("tokenizer.chat_template").map(str::to_string), family, kernel })
}

impl Decoder for Chonk {
    type Cache = ChonkCache;
    type Checkpoint = State;
    fn new_cache(&self) -> ChonkCache {
        ChonkCache { st: self.model.new_state(), len: 0 }
    }
    fn checkpoint(&self, cache: &mut ChonkCache, _base: Option<&State>) -> Option<State> {
        // on cards the delta-net layers' state lives there: fetch it, or the copy would be an old one
        if let Err(e) = settle(self.model, cache).and_then(|()| self.model.sync_state(&mut cache.st)) {
            eprintln!("nanochonk: no checkpoint ({e})");
            return None;
        }
        Some(cache.st.clone())
    }
    fn rewind(&self, cache: &mut ChonkCache, cp: &State) -> bool {
        (cache.st, cache.len) = (cp.clone(), cp.pos);
        true
    }
    fn checkpoint_bytes(&self, cp: &State) -> usize {
        cp.bytes()
    }
    fn checkpoint_pieces(&self, cp: &State) -> Vec<(usize, usize)> {
        cp.pieces()
    }
    fn checkpoint_step(&self, rest: usize) -> Option<usize> {
        // the attention's cells are shared by all checkpoints of a sequence, so one costs only the delta-net layers' state
        Some((rest / 12).max(8192))
    }
    fn whole_checkpoints(&self) -> bool {
        true
    }
    fn forward(&self, tokens: &[u32], cache: &mut ChonkCache, all_logits: bool) -> Tensor<2> {
        let v = self.forward_vec(tokens, cache, all_logits);
        let n = v.len();
        Tensor::from_data(TensorData::new(v, [1, n]), &Device::flex())
    }
    fn forward_vec(&self, tokens: &[u32], cache: &mut ChonkCache, all_logits: bool) -> Vec<f32> {
        assert!(!all_logits, "the nemochonk decoder returns the last position's logits only");
        assert!(cache.len + tokens.len() <= self.cap, "{} tokens do not fit the context of {}", cache.len + tokens.len(), self.cap);
        #[cfg(feature = "nanochonk-gpu")]
        if let Some(d) = &self.drafts {
            let mut d = d.borrow_mut();
            if let (&[t], true) = (tokens, cache.len > 0) {
                return d.after(self.model, cache, t, self.cap).expect("forward");
            }
            d.close(false);
        }
        settle(self.model, cache).expect("forward");
        cache.len += tokens.len();
        self.model.forward_all(&mut cache.st, tokens, true).expect("forward").expect("at least one token")
    }
    fn scraper(&self) -> Option<&lb_capture::scrape::Scraper> {
        Some(&self.scraper)
    }
    fn after_request(&self, prompt: &[u32], generated: &[u32]) {
        #[cfg(feature = "nanochonk-gpu")]
        if let Some(d) = &self.drafts {
            d.borrow_mut().after_request(generated.len());
            // a draft that was taken back was recorded at the place of the right word after it
            self.scraper.keep_last_per_position();
        }
        // prefill and decode routes go to separate files, each labelled with its own phase
        if let Err(e) = self.scraper.flush_request(prompt, generated) {
            eprintln!("scrape flush failed: {e}");
        }
    }
    fn discard_request(&self) {
        self.scraper.take();
        // (a pass that failed inside may hold it)
        #[cfg(feature = "nanochonk-gpu")]
        if let Some(mut d) = self.drafts.as_ref().and_then(|d| d.try_borrow_mut().ok()) {
            d.close(false);
        }
    }
    fn max_context(&self) -> usize {
        self.cap
    }
    fn bos(&self) -> u32 {
        self.bos
    }
    fn kernel_name(&self) -> &'static str {
        self.kernel
    }
}

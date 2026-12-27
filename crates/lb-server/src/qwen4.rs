//! The `qwen4exp` family behind the server: a [`Decoder`] over `lb_qwen4::Model`, the CPU reference forward pass (token at a time,
//! f32 activations, quantised weights read from the mmap). One sequence lives in the model's state at a time: a `Cache` is just
//! the position counter, a new one (position 0) resets the state, and rewinding to a checkpoint clones the state.
//! With `--gpu` the whole forward runs on a card (`lb_qwen4::dev::DevModel`): the context is whatever `--ctx` asks for (past 2,048
//! tokens attention gathers the cells the indexer picks), and a checkpoint is the card's sequence state, which can be written to a
//! file and loaded by another process, card or node (`saved.rs`, docs/QWEN4.md rounds 8 to 10).

use crate::Decoder;
use anyhow::Result;
use burn::tensor::{Device, Tensor, TensorData};
use lb_gguf::GgufSet;
use lb_model::text::{ChatStyle, TextCodec};
use lb_qwen4::{Model, State};
use std::cell::RefCell;
use std::path::Path;
use std::sync::{Arc, Mutex};

pub struct Qwen4Dev {
    model: &'static Model<'static>,
    st: RefCell<State>,
    #[cfg(feature = "qwen4-gpu")]
    /// one card, or several (LB_Q4_CARDS / LB_Q4_SPLIT: a layer range per card, lb_qwen4::pipe)
    dev: Option<RefCell<(lb_qwen4::pipe::Pipe<'static, 'static>, Vec<u32>)>>,
    /// greedy requests with the MTP block (`LB_Q4_MTP=1`): drafts a step, the chain floor, and what is known ahead of the caller
    #[cfg(feature = "qwen4-gpu")]
    ahead: RefCell<Ahead>,
    cap: usize,
    bos: u32,
    vocab: usize,
    /// how many tokens at the start of `dev`'s list are known to have run: their cells on the card are right (a pass that failed leaves
    /// tokens in the list whose cells are not)
    #[cfg(feature = "qwen4-gpu")]
    sure: std::cell::Cell<usize>,
    hub: Mutex<Option<Arc<lb_capture::Hub>>>,
    /// what identifies these weights for saved reads (device path only)
    ident: Option<String>,
}

/// Lines about the time a request spends on its states (with the server's own request lines).
#[cfg(feature = "qwen4-gpu")]
fn trace() -> bool {
    std::env::var_os("LB_TRACE_REQ").is_some()
}

/// The identity of a model file for saved reads: the architecture, the name it gives itself, its size and a hash of its first
/// 4 MiB (the header: every tensor's name, type, shape and offset), and the version of the state layout. The same file on another
/// node gives the same string; another quantisation or another model does not.
fn weights_identity(path: &Path, g: &GgufSet) -> Option<String> {
    use std::io::Read;
    let len = std::fs::metadata(path).ok()?.len();
    let mut head = vec![0u8; (4usize << 20).min(len as usize)];
    std::fs::File::open(path).ok()?.read_exact(&mut head).ok()?;
    let h = head.iter().fold(0xCBF2_9CE4_8422_2325u64, |h, &b| (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01B3));
    Some(format!("qwen4exp|{}|{len}|{h:016x}|LBQ4CKP3", g.first().meta_str("general.name").unwrap_or("?")))
}

/// Tokens the trunk has accepted before the server asked for them: `(token, the greedy token after it)`, in order. The card's state is that many
/// tokens past the caller's cache; [`Qwen4Dev::settle`] takes them back when the caller does not go on with them.
#[cfg(feature = "qwen4-gpu")]
struct Ahead {
    next: std::collections::VecDeque<(u32, u32)>,
    k: usize,
    floor: f32,
    st: lb_qwen4::dev::SpecStats,
    copy: Option<Copy>,
    gears: Option<Gears>,
}

/// The settings that move by themselves (`lb_card_profile::learned`). `LB_LEARNED=FILE`: start with what was learned here;
/// `LB_GEARS=1`: go on learning, one comparison at a time, while answering.
#[cfg(feature = "qwen4-gpu")]
struct Gears {
    file: std::path::PathBuf,
    learned: lb_card_profile::learned::Learned,
    place: lb_card_profile::learned::Place,
    learn: bool,
    trial: Option<Try>,
}

#[cfg(feature = "qwen4-gpu")]
struct Try {
    knob: &'static str,
    a: String,
    b: &'static str,
    t: lb_card_profile::learned::Trial,
}

#[cfg(feature = "qwen4-gpu")]
impl Gears {
    /// `None` without `LB_LEARNED`, or with a file that cannot be read (said on stderr; the file is left alone).
    fn open(dm: &mut lb_qwen4::dev::DevModel<'static, 'static>, model: String, layout: String) -> Option<Gears> {
        use lb_card_profile::learned::{Learned, Place};
        let file = std::path::PathBuf::from(std::env::var_os("LB_LEARNED")?);
        let learned = match Learned::read(&file) {
            Ok(l) => l,
            Err(e) => {
                eprintln!("qwen4: learned settings not used: {e}");
                return None;
            }
        };
        // another build is another engine: its verdicts are its own
        let engine = std::env::current_exe().and_then(std::fs::metadata).ok().and_then(|m| Some(format!("{}-{}", m.len(), m.modified().ok()?.duration_since(std::time::UNIX_EPOCH).ok()?.as_secs()))).unwrap_or_default();
        let k = &dm.gpu().profile.key;
        let place = Place { model, card: format!("{} {:?}", k.name, k.cuda_cc), engine, layout };
        for (knob, v) in learned.at(&place) {
            if std::env::var_os(knob).is_none() && dm.set_live(knob, v) {
                eprintln!("qwen4: {knob}={v} (learned here)");
            }
        }
        Some(Gears { file, learned, place, learn: std::env::var("LB_GEARS").is_ok_and(|v| v != "0"), trial: None })
    }

    /// Before a pass of the answer: the setting it runs with.
    fn before(&mut self, dm: &mut lb_qwen4::dev::DevModel<'static, 'static>, copies: bool) {
        if !self.learn {
            return;
        }
        if self.trial.is_none() {
            // how a batched pass waits only matters to an answer whose passes check drafts
            let knobs: &[&str] = if copies { &["LB_Q4_BATCH_PIPE", "LB_Q4_FLUSH", "LB_Q4_SWAPS"] } else { &["LB_Q4_FLUSH", "LB_Q4_SWAPS"] };
            let Some((knob, b)) = self.learned.next(&self.place, knobs, &|k| dm.live(k), &|k| std::env::var(k).ok()) else {
                self.learn = false;
                return;
            };
            self.trial = dm.live(knob).map(|a| Try { knob, a, b, t: Default::default() });
        }
        if let Some(t) = &self.trial {
            dm.set_live(t.knob, if t.t.on_b() { t.b } else { &t.a });
        }
    }

    /// After it: its time, and what a pass of its length usually takes.
    fn after(&mut self, dm: &mut lb_qwen4::dev::DevModel<'static, 'static>, ms: f64, expected: f64) {
        use lb_card_profile::learned::{Entry, Verdict};
        let Some(t) = self.trial.as_mut() else { return };
        let (take, gain) = match t.t.took(ms, expected) {
            Verdict::Open => return,
            Verdict::Take { gain, .. } => (true, gain),
            Verdict::Keep { gain } => (false, gain),
        };
        let (value, against) = if take { (t.b.to_string(), t.a.clone()) } else { (t.a.clone(), t.b.to_string()) };
        dm.set_live(t.knob, &value);
        eprintln!("qwen4 gears: {} {} against {}: {:+.1} % while answering, {} stays", t.knob, t.b, t.a, gain * 100.0, value);
        let unix = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
        self.learned.entries.push(Entry { place: self.place.clone(), knob: t.knob.into(), value, against, gain, unix });
        if let Err(e) = self.learned.write(&self.file) {
            eprintln!("qwen4 gears: {} not written: {e}", self.file.display());
        }
        self.trial = None;
    }

    /// The answer is over: back to the known value until the next one.
    fn rest(&mut self, dm: &mut lb_qwen4::dev::DevModel<'static, 'static>) {
        if let Some(t) = self.trial.as_mut() {
            t.t.pause();
            dm.set_live(t.knob, &t.a);
        }
    }
}

/// Drafts copied from the context (`LB_Q4_COPY=N`: at most N a pass; `lb_qwen4::draft`), for greedy and sampled requests. A pass over
/// the caller's token and the drafts gives the logits after each; the caller gets them one by one for as long as the tokens it picks
/// ARE the drafts, so a sampled reply is drawn from the same logits as without drafts.
#[cfg(feature = "qwen4-gpu")]
struct Copy {
    most: usize,
    text: lb_qwen4::draft::Copied,
    price: lb_qwen4::draft::Price,
    /// the checked drafts the caller has not reached yet, in order, each with what follows it
    next: std::collections::VecDeque<(u32, After)>,
    /// match length, drafts and those reached, of the pass `next` is from
    open: Option<(usize, usize, usize)>,
    /// this request: passes, passes with drafts, drafts checked, drafts reached
    counts: [usize; 4],
}

#[cfg(feature = "qwen4-gpu")]
enum After {
    Token(u32),
    Logits(Vec<f32>),
}

#[cfg(feature = "qwen4-gpu")]
impl Copy {
    /// The pass `next` is from is over: `missed` when the caller went on with another token than the draft.
    fn close(&mut self, missed: bool) {
        self.next.clear();
        if let Some((m, k, right)) = self.open.take() {
            // a request that ended inside a draft says nothing about the rest of it
            self.price.was(m, if missed { k } else { right }, right);
            self.counts[3] += right;
        }
    }
}

// created on the main thread, then only ever used by the single model worker thread
unsafe impl Send for Qwen4Dev {}

pub struct QCache {
    len: usize,
}

pub struct QSnap {
    len: usize,
    state: Option<State>,
    /// device path: each card's sequence state and the token ids it covers (the n-gram hash needs them)
    #[cfg(feature = "qwen4-gpu")]
    dev: Option<(Vec<lb_qwen4::dev::DevCheckpoint>, Vec<u32>)>,
}

pub fn is_qwen4(p: &Path) -> bool {
    lb_gguf::Gguf::open(p).ok().and_then(|g| g.meta_str("general.architecture").map(|a| a == "qwen4exp")) == Some(true)
}

/// The file's chat template (`tokenizer.chat_template`) ready to write the prompts of requests with tools; `None` (and a line on
/// stderr saying why) when the file has none or it does not compile: such requests are then refused. Requests without tools do not
/// use it (`TextCodec::render_qwen4` writes their prompt); a file whose template writes a plain turn differently is reported.
pub fn compile_template(source: Option<&str>) -> Option<crate::chat_template::ChatTemplate> {
    use lb_model::text::ChatMessage;
    let Some(source) = source else {
        eprintln!("qwen4: the file has no tokenizer.chat_template: requests with tools will be refused");
        return None;
    };
    let t = match crate::chat_template::ChatTemplate::new(source) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("qwen4: the file's chat template does not compile ({e}): requests with tools will be refused");
            return None;
        }
    };
    let turn = [ChatMessage { role: "user".into(), content: "Hi".into() }];
    let msg: Vec<minijinja::Value> = serde_json::from_str(r#"[{"role": "user", "content": "Hi"}]"#).unwrap_or_default();
    for think in [false, true] {
        if t.render(&msg, None, think).ok().as_deref() != Some(TextCodec::render_qwen4(&turn, think).as_str()) {
            eprintln!("qwen4: the file's chat template writes a plain user turn (thinking {think}) differently from the built-in prompt; requests without tools use the built-in one, requests with tools the file's");
        }
    }
    Some(t)
}

/// The tokenizer and stop tokens of a qwen4exp file (its metadata only).
fn text_codec(g: &GgufSet) -> Result<TextCodec> {
    let tok = lb_qwen4::tokenizer::from_gguf(g.first())?;
    // the template adds no BOS; ids as in the GGUF: eos 248046 (<|im_end|>), padding / end of text 248044
    let eos = g.meta_u64("tokenizer.ggml.eos_token_id").unwrap_or(248046) as u32;
    let pad = g.meta_u64("tokenizer.ggml.padding_token_id").unwrap_or(248044) as u32;
    Ok(TextCodec { tok, bos: pad, style: ChatStyle::Qwen4, stops: vec![eos, pad] })
}

/// Prompt tokens of the warm-up (`LB_WARMUP` overrides it). A card builds its kernels when they are first used, and a prompt batch uses others
/// than a few tokens do: with 4 tokens the first request on c1's T10 + P100 waited about 28 s (docs/QWEN4.md round 28). The CPU pass runs about
/// one token a second, so there a long warm-up would cost minutes.
fn warm_up_tokens(gpu: bool) -> usize {
    if gpu { 700 } else { 4 }
}

pub fn load(path: &Path, ctx: usize, gpu: bool, budget_mb: usize) -> Result<(Qwen4Dev, Arc<TextCodec>, usize, Option<String>)> {
    if std::env::var("LB_WARMUP").is_err() {
        std::env::set_var("LB_WARMUP", warm_up_tokens(gpu).to_string());
    }
    let g: &'static GgufSet = Box::leak(Box::new(GgufSet::open(path).map_err(|e| anyhow::anyhow!("{e}"))?));
    let model: &'static Model<'static> = Box::leak(Box::new(Model::load(g)?));
    let train_ctx = g.meta_u64("qwen4exp.context_length").unwrap_or(32768) as usize;
    let cap = if ctx == 0 { train_ctx.min(32768) } else { ctx.min(train_ctx) };
    let codec = Arc::new(text_codec(g)?);
    let pad = codec.bos;
    let chat_template = g.meta_str("tokenizer.chat_template").map(str::to_string);
    let vocab = model.cfg.vocab;
    #[cfg(feature = "qwen4-gpu")]
    let dev = if gpu {
        let pipe = match lb_qwen4::pipe::Pipe::from_env(model, cap, budget_mb)? {
            Some(p) => p,
            None => lb_qwen4::pipe::Pipe::single(lb_qwen4::dev::DevModel::new(model, lb_qwen4::dev::open_gpu()?, cap, budget_mb)?),
        };
        Some(RefCell::new((pipe, Vec::new())))
    } else {
        None
    };
    #[cfg(not(feature = "qwen4-gpu"))]
    if gpu {
        anyhow::bail!("this build has no device path: build lb-server with --features qwen4-cuda or qwen4-vulkan");
    }
    let _ = budget_mb;
    // saved reads: the device path only, and not with a q8_0 cache on the card (its checkpoints are not built)
    let ident = if gpu && std::env::var("LB_Q4_KV").map(|v| v != "q8").unwrap_or(true) { weights_identity(path, g) } else { None };
    #[cfg(feature = "qwen4-gpu")]
    let ahead = {
        let k = std::env::var("LB_MTP_DEPTH").ok().and_then(|v| v.parse().ok()).unwrap_or(1usize).clamp(1, 7);
        let floor = std::env::var("LB_MTP_FLOOR").ok().and_then(|v| v.parse().ok()).unwrap_or(0.3f32);
        if dev.as_ref().is_some_and(|d| d.borrow().0.has_mtp()) {
            eprintln!("qwen4: MTP drafts on for greedy requests: at most {k} a step, checked while their chain is at least {floor} likely");
        }
        let most = std::env::var("LB_Q4_COPY").ok().and_then(|v| v.parse().ok()).unwrap_or(0usize);
        let room = dev.as_ref().map_or(0, |d| if d.borrow().0.has_mtp() { 0 } else { d.borrow().0.check_most() });
        let most = most.min(room.saturating_sub(1)).min(lb_qwen4::draft::MOST - 1);
        let copy = (most > 0).then(|| {
            eprintln!("qwen4: drafts copied from the context: at most {most} a pass, as many as their measured price is worth");
            let mut price = lb_qwen4::draft::Price::new(0.35, 0.03);
            if let Some(d) = &dev {
                price_passes(&mut d.borrow_mut().0, most, pad, &mut price);
            }
            Copy { most, text: Default::default(), price, next: Default::default(), open: None, counts: [0; 4] }
        });
        // one card only: the stages of a split model would each need their own
        let gears = dev.as_ref().and_then(|d| {
            let layout = format!("ctx {cap}, {budget_mb} MB of experts, at most {most} copied");
            Gears::open(d.borrow_mut().0.single_card()?, ident.clone().unwrap_or_else(|| path.display().to_string()), layout)
        });
        RefCell::new(Ahead { next: Default::default(), k, floor, st: Default::default(), copy, gears })
    };
    Ok((Qwen4Dev { model, st: RefCell::new(model.new_state()), #[cfg(feature = "qwen4-gpu")] ahead, #[cfg(feature = "qwen4-gpu")] dev, #[cfg(feature = "qwen4-gpu")] sure: Default::default(), cap, bos: pad, vocab, hub: Mutex::new(None), ident }, codec, cap, chat_template))
}

/// Run a pass of every length that may check drafts, and tell `price` what each takes. The first pass of a length compiles its kernels: that second
/// was taken for its price, and drafts were given up after two passes (two stages, 2026-12-26: 1,097 ms for a pass of four tokens).
#[cfg(feature = "qwen4-gpu")]
fn price_passes(dm: &mut lb_qwen4::pipe::Pipe<'_, '_>, most: usize, tok: u32, price: &mut lb_qwen4::draft::Price) {
    const TIMES: usize = 4;
    let ran = (|| -> Result<Vec<f64>> {
        dm.reset();
        let mut seq = vec![tok; 8];
        dm.forward_batch(&seq, 0, &seq, lb_qwen4::dev::Want::Last)?;
        (1..=most + 1)
            .map(|n| {
                let mut took = [0f64; TIMES];
                for t in &mut took {
                    let start = std::time::Instant::now();
                    if n == 1 {
                        seq.push(tok);
                        dm.forward_opt(tok, seq.len() - 1, &seq, true)?;
                    } else {
                        dm.check(&mut seq, tok, &vec![tok; n - 1], true)?;
                    }
                    *t = start.elapsed().as_secs_f64() * 1e3;
                }
                // the first one compiles
                Ok(took[1..].iter().copied().fold(f64::MAX, f64::min))
            })
            .collect()
    })();
    dm.reset();
    match ran {
        Ok(ms) => {
            eprintln!("qwen4: a pass of 1 to {} tokens takes {ms:.1?} ms", most + 1);
            ms.iter().enumerate().for_each(|(i, &t)| price.took(i + 1, t));
        }
        Err(e) => eprintln!("qwen4: passes not timed: {e}"),
    }
}

impl Qwen4Dev {
    /// Put the card back to the `len` tokens the caller knows of (tokens accepted ahead of it are dropped).
    #[cfg(feature = "qwen4-gpu")]
    fn settle(&self, len: usize) {
        // whatever runs next writes the cells from `len` on
        self.sure.set(self.sure.get().min(len));
        let mut a = self.ahead.borrow_mut();
        let waiting = a.copy.as_ref().is_some_and(|c| !c.next.is_empty());
        if let Some(c) = a.copy.as_mut() {
            c.close(false);
        }
        if a.next.is_empty() && !waiting {
            return;
        }
        a.next.clear();
        let mut d = self.dev.as_ref().unwrap().borrow_mut();
        let (dm, hist) = &mut *d;
        if len > 0 && len < hist.len() {
            dm.take_back(len);
            hist.truncate(len);
        }
    }

    /// The caller's one token `t` with drafts copied from the context: answered from the last checking pass when `t` is its next draft,
    /// else by a new pass. `None`: copying is off, the plain path answers.
    #[cfg(feature = "qwen4-gpu")]
    fn run_copied(&self, t: u32, cache: &mut QCache, argmax: bool) -> Option<After> {
        let d = self.dev.as_ref()?;
        {
            let a = &mut *self.ahead.borrow_mut();
            let c = a.copy.as_mut()?;
            // a request keeps to one kind of answer; the other kind drops what waits
            let same_kind = c.next.front().map(|(_, x)| matches!(x, After::Token(_)) == argmax);
            if same_kind == Some(true) && c.next[0].0 == t {
                let after = c.next.pop_front()?.1;
                if let Some(o) = c.open.as_mut() {
                    o.2 += 1;
                }
                cache.len += 1;
                return Some(after);
            }
            if same_kind == Some(true) {
                let waiting = std::mem::take(&mut c.next);
                c.close(true);
                c.next = waiting; // settle takes the card back
            }
        }
        self.settle(cache.len);
        let mut d = d.borrow_mut();
        let (dm, hist) = &mut *d;
        assert_eq!(hist.len(), cache.len, "device decoder and cache disagree");
        assert!(cache.len < self.cap, "sequence exceeds the context {}", self.cap);
        let a = &mut *self.ahead.borrow_mut();
        let c = a.copy.as_mut()?;
        c.text.sync(hist, Some(t));
        let room = c.most.min(self.cap - cache.len - 1);
        let (drafts, matched) = match c.text.find(room) {
            Some((f, m)) => (f[..c.price.drafts(f.len(), m, None)].to_vec(), m),
            None => (Vec::new(), 0),
        };
        if let (Some(g), Some(m)) = (a.gears.as_mut(), dm.single_card()) {
            g.before(m, true);
        }
        let start = std::time::Instant::now();
        let first = if drafts.is_empty() {
            hist.push(t);
            if argmax {
                After::Token(lb_qwen4::argmax(&dm.forward_opt(t, cache.len, hist, true).expect("device forward")) as u32)
            } else {
                After::Logits(dm.forward_opt(t, cache.len, hist, true).expect("device forward"))
            }
        } else {
            let l = dm.check(hist, t, &drafts, argmax).expect("device checking pass");
            let mut after: std::collections::VecDeque<After> = if argmax { l.iter().map(|v| After::Token(v.to_bits())).collect() } else { l.chunks_exact(self.vocab).map(|r| After::Logits(r.to_vec())).collect() };
            let first = after.pop_front()?;
            c.next = drafts.iter().copied().zip(after).collect();
            c.open = Some((matched, drafts.len(), 0));
            c.counts[1] += 1;
            c.counts[2] += drafts.len();
            first
        };
        c.counts[0] += 1;
        let ms = start.elapsed().as_secs_f64() * 1e3;
        if let (Some(g), Some(m)) = (a.gears.as_mut(), dm.single_card()) {
            g.after(m, ms, c.price.ms(drafts.len() + 1));
        }
        c.price.took(drafts.len() + 1, ms);
        self.sure.set(hist.len());
        cache.len += 1;
        Some(first)
    }

    /// Greedy next token on the card: the logits stay there; with the MTP block, one token may be answered from the last checking pass.
    #[cfg(feature = "qwen4-gpu")]
    fn run_argmax(&self, tokens: &[u32], cache: &mut QCache) -> Option<u32> {
        let d = self.dev.as_ref()?;
        if tokens.len() == 1 && cache.len > 0 {
            if let Some(After::Token(t)) = self.run_copied(tokens[0], cache, true) {
                return Some(t);
            }
        }
        if !d.borrow().0.has_mtp() || tokens.is_empty() {
            return None;
        }
        if tokens.len() == 1 && cache.len > 0 {
            let front = self.ahead.borrow().next.front().copied();
            if let Some((t, after)) = front {
                if t == tokens[0] {
                    self.ahead.borrow_mut().next.pop_front();
                    cache.len += 1;
                    return Some(after);
                }
            }
            self.settle(cache.len);
            let mut d = d.borrow_mut();
            let (dm, hist) = &mut *d;
            assert_eq!(hist.len(), cache.len, "device decoder and cache disagree");
            assert!(cache.len < self.cap, "sequence exceeds the context {}", self.cap);
            let a = &mut *self.ahead.borrow_mut();
            let g = dm.spec_step(hist, tokens[0], a.k, a.floor, &mut a.st).expect("device checking pass");
            // g[0] answers this call; each accepted draft g[i] is what the caller will pass next, g[i + 1] its answer
            a.next.extend(g.windows(2).map(|w| (w[0], w[1])));
            self.sure.set(hist.len());
            cache.len += 1;
            return Some(g[0]);
        }
        let l = self.run(tokens, cache, true)?;
        Some(lb_qwen4::argmax(&l) as u32)
    }

    fn run(&self, tokens: &[u32], cache: &mut QCache, want_last: bool) -> Option<Vec<f32>> {
        assert!(cache.len + tokens.len() <= self.cap, "sequence exceeds the context {}", self.cap);
        #[cfg(feature = "qwen4-gpu")]
        if want_last && tokens.len() == 1 && cache.len > 0 {
            if let Some(After::Logits(l)) = self.run_copied(tokens[0], cache, false) {
                return Some(l);
            }
        }
        #[cfg(feature = "qwen4-gpu")]
        if let Some(d) = &self.dev {
            self.settle(cache.len);
            let mut d = d.borrow_mut();
            let (dm, hist) = &mut *d;
            if cache.len == 0 {
                hist.clear();
            }
            assert_eq!(hist.len(), cache.len, "device decoder and cache disagree");
            // prompt chunks run as batches (layer by layer, dense matvecs shared); a single token takes the one-token pass
            let mut last = None;
            let nb = dm.batch_cap();
            let mut done = 0usize;
            // several cards and more than one batch: they read at the same time
            if dm.stages.len() > 1 && tokens.len() > nb {
                hist.extend_from_slice(tokens);
                let w = if want_last { lb_qwen4::dev::Want::Last } else { lb_qwen4::dev::Want::None };
                let l = dm.read_prompt(tokens, cache.len, hist, w).expect("device forward");
                cache.len += tokens.len();
                self.sure.set(cache.len);
                return want_last.then_some(l);
            }
            while done < tokens.len() {
                let e = (done + nb).min(tokens.len());
                let chunk = &tokens[done..e];
                hist.extend_from_slice(chunk);
                let want = want_last && e == tokens.len();
                if chunk.len() == 1 {
                    let mut a = self.ahead.borrow_mut();
                    // a token of an answer (not the odd last one of a prompt)
                    let mut gears = a.gears.as_mut().filter(|_| tokens.len() == 1 && want);
                    if let (Some(g), Some(m)) = (gears.as_mut(), dm.single_card()) {
                        g.before(m, false);
                    }
                    let start = std::time::Instant::now();
                    let l = dm.forward_opt(chunk[0], cache.len, hist, want).expect("device forward");
                    if let (Some(g), Some(m)) = (gears.as_mut(), dm.single_card()) {
                        g.after(m, start.elapsed().as_secs_f64() * 1e3, 1.0);
                    }
                    if want {
                        last = Some(l);
                    }
                } else {
                    let w = if want { lb_qwen4::dev::Want::Last } else { lb_qwen4::dev::Want::None };
                    let l = dm.forward_batch(chunk, cache.len, hist, w).expect("device forward");
                    if dm.has_mtp() {
                        dm.mtp_catchup(chunk, cache.len).expect("MTP cache");
                    }
                    if want {
                        last = Some(l);
                    }
                }
                cache.len += chunk.len();
                self.sure.set(cache.len);
                done = e;
            }
            return last;
        }
        let mut st = self.st.borrow_mut();
        if cache.len == 0 {
            *st = self.model.new_state();
        }
        assert_eq!(st.pos, cache.len, "decoder state and cache disagree");
        let hub = self.hub.lock().unwrap().clone();
        let mut last = None;
        for (i, &t) in tokens.iter().enumerate() {
            last = self.model.forward_hub(&mut st, t, want_last && i + 1 == tokens.len(), hub.as_deref(), None);
            cache.len += 1;
        }
        last
    }
}

impl Decoder for Qwen4Dev {
    type Cache = QCache;
    type Checkpoint = QSnap;
    fn new_cache(&self) -> QCache {
        QCache { len: 0 }
    }
    fn checkpoint(&self, cache: &mut QCache, base: Option<&QSnap>) -> Option<QSnap> {
        #[cfg(feature = "qwen4-gpu")]
        if let Some(d) = &self.dev {
            let t0 = std::time::Instant::now();
            self.settle(cache.len);
            let d = d.borrow();
            // an earlier state of the sequence that is on the card: only what came after it is read
            let base = base.and_then(|b| b.dev.as_ref()).filter(|(_, toks)| toks.len() <= cache.len && d.1.starts_with(toks));
            let cp = d.0.checkpoint(cache.len, base.map(|b| &b.0[..])).ok()?;
            if trace() {
                eprintln!("qwen4: state after {} tokens read from the card in {:.0} ms ({} shared with an earlier one)", cache.len, t0.elapsed().as_secs_f64() * 1e3, base.map_or(0, |b| b.1.len()));
            }
            return Some(QSnap { len: cache.len, state: None, dev: Some((cp, d.1[..cache.len].to_vec())) });
        }
        let _ = base;
        Some(QSnap { len: cache.len, state: Some(self.st.borrow().clone()), #[cfg(feature = "qwen4-gpu")] dev: None })
    }
    fn rewind(&self, cache: &mut QCache, cp: &QSnap) -> bool {
        #[cfg(feature = "qwen4-gpu")]
        if let Some(d) = &self.dev {
            let Some((dc, toks)) = &cp.dev else { return false };
            {
                // the whole state is replaced
                let mut a = self.ahead.borrow_mut();
                a.next.clear();
                if let Some(c) = a.copy.as_mut() {
                    c.close(false);
                }
            }
            let t0 = std::time::Instant::now();
            let mut d = d.borrow_mut();
            let same = self.sure.get() >= toks.len() && d.1.starts_with(toks);
            d.0.restore(dc, same);
            d.1 = toks.clone();
            self.sure.set(toks.len());
            cache.len = cp.len;
            if trace() {
                eprintln!("qwen4: back to {} tokens in {:.0} ms ({})", cp.len, t0.elapsed().as_secs_f64() * 1e3, if same { "the cells were still there" } else { "all of the state" });
            }
            return true;
        }
        let Some(state) = &cp.state else { return false };
        *self.st.borrow_mut() = state.clone();
        cache.len = cp.len;
        true
    }
    fn checkpoint_bytes(&self, cp: &QSnap) -> usize {
        #[cfg(feature = "qwen4-gpu")]
        if let Some((dc, toks)) = &cp.dev {
            return dc.iter().map(|c| c.bytes()).sum::<usize>() + toks.len() * 4;
        }
        let _ = cp;
        0
    }
    fn checkpoint_pieces(&self, cp: &QSnap) -> Vec<(usize, usize)> {
        #[cfg(feature = "qwen4-gpu")]
        if let Some((dc, toks)) = &cp.dev {
            return dc.iter().flat_map(|c| c.pieces()).chain([(toks.as_ptr() as usize, toks.len() * 4)]).collect();
        }
        vec![(cp as *const QSnap as usize, 0)]
    }
    fn whole_checkpoints(&self) -> bool {
        #[cfg(feature = "qwen4-gpu")]
        return self.dev.is_some();
        #[cfg(not(feature = "qwen4-gpu"))]
        false
    }
    fn state_identity(&self) -> Option<String> {
        #[cfg(feature = "qwen4-gpu")]
        if self.dev.is_some() {
            return self.ident.clone();
        }
        None
    }
    fn save_checkpoint(&self, cp: &QSnap, w: &mut dyn std::io::Write, enc: &str) -> std::io::Result<bool> {
        #[cfg(feature = "qwen4-gpu")]
        if let Some((dc, _)) = &cp.dev {
            let e = match enc {
                "f16" => lb_qwen4::dev::KvEnc::F16,
                "q8" => lb_qwen4::dev::KvEnc::Q8,
                _ => lb_qwen4::dev::KvEnc::F32,
            };
            let mut w = w;
            // one checkpoint per card, in stage order (a one-card file is the single checkpoint, as before)
            for c in dc {
                c.write_to(&mut w, e).map_err(|e| std::io::Error::other(e.to_string()))?;
            }
            return Ok(true);
        }
        let _ = (cp, w, enc);
        Ok(false)
    }
    fn load_checkpoint(&self, r: &mut dyn std::io::Read, tokens: &[u32]) -> Option<QSnap> {
        #[cfg(feature = "qwen4-gpu")]
        if let Some(d) = &self.dev {
            let mut r = r;
            let n_cards = d.borrow().0.stages.len();
            let mut dc = Vec::new();
            for _ in 0..n_cards {
                dc.push(lb_qwen4::dev::DevCheckpoint::read_from(&mut r).ok()?.0);
            }
            if dc.iter().any(|c| c.len != tokens.len()) || tokens.len() > self.cap {
                return None;
            }
            d.borrow().0.check_fits(&dc).ok()?;
            return Some(QSnap { len: tokens.len(), state: None, dev: Some((dc, tokens.to_vec())) });
        }
        let _ = (r, tokens);
        None
    }
    fn forward(&self, tokens: &[u32], cache: &mut QCache, all_logits: bool) -> Tensor<2> {
        let v = self.forward_vec(tokens, cache, all_logits);
        Tensor::from_data(TensorData::new(v, [1, self.vocab]), &Device::flex())
    }
    fn forward_vec(&self, tokens: &[u32], cache: &mut QCache, all_logits: bool) -> Vec<f32> {
        assert!(!all_logits, "qwen4exp decoder returns the last position's logits only");
        self.run(tokens, cache, true).expect("logits")
    }
    fn forward_argmax(&self, tokens: &[u32], cache: &mut QCache) -> Option<u32> {
        #[cfg(feature = "qwen4-gpu")]
        return self.run_argmax(tokens, cache);
        #[cfg(not(feature = "qwen4-gpu"))]
        {
            let _ = (tokens, cache);
            None
        }
    }
    fn after_request(&self, _prompt: &[u32], _generated: &[u32]) {
        #[cfg(feature = "qwen4-gpu")]
        {
            // the routes of this request, prompt and generated tokens in their own files (a draft position recomputed: last pass kept)
            let s = lb_qwen4::dev::scraper();
            if s.enabled() {
                s.keep_last_per_position();
                if let Err(e) = s.flush_request(_prompt, _generated) {
                    eprintln!("qwen4 scrape flush failed: {e}");
                }
            }
            if let (Some(g), Some(d)) = (self.ahead.borrow_mut().gears.as_mut(), self.dev.as_ref()) {
                if let Some(m) = d.borrow_mut().0.single_card() {
                    g.rest(m);
                }
            }
            if let Some(c) = self.ahead.borrow_mut().copy.as_mut() {
                let [passes, drafted, checked, _] = c.counts;
                let reached = c.counts[3] + c.open.map_or(0, |o| o.2);
                c.counts = [0; 4];
                c.price.next_request();
                if let Some(o) = c.open.as_mut() {
                    (o.1, o.2) = (o.1 - o.2, 0);
                }
                if passes > 0 {
                    eprintln!("qwen4 copied drafts: {passes} passes, {drafted} with drafts, {checked} checked, {reached} used, {:.2} tokens a pass; a pass of 1 / {} tokens {:.1} / {:.1} ms", (passes + reached) as f64 / passes as f64, c.most + 1, c.price.ms(1), c.price.ms(c.most + 1));
                }
            }
            let st = std::mem::take(&mut self.ahead.borrow_mut().st);
            if st.cycles > 0 && std::env::var_os("LB_MTP_LOG").is_some() {
                eprintln!("qwen4 mtp: {} passes, {} drafts checked, {} accepted, {} dropped unchecked, {:.2} tokens a pass", st.cycles, st.drafted, st.accepted, st.dropped, (st.accepted + st.cycles) as f64 / st.cycles as f64);
            }
        }
    }
    fn recover(&self) {
        #[cfg(feature = "qwen4-gpu")]
        if let Some(d) = &self.dev {
            {
                let mut a = self.ahead.borrow_mut();
                a.next.clear();
                if let Some(c) = a.copy.as_mut() {
                    c.close(false);
                }
            }
            // no cell on the card is that of a kept sequence any more
            self.sure.set(0);
            let mut d = d.borrow_mut();
            d.1.clear();
            d.0.stages.iter_mut().for_each(|s| s.recover());
        }
    }
    fn discard_request(&self) {
        #[cfg(feature = "qwen4-gpu")]
        lb_qwen4::dev::scraper().take();
    }
    fn scraper(&self) -> Option<&lb_capture::scrape::Scraper> {
        #[cfg(feature = "qwen4-gpu")]
        return Some(lb_qwen4::dev::scraper());
        #[cfg(not(feature = "qwen4-gpu"))]
        None
    }
    fn max_context(&self) -> usize {
        self.cap
    }
    fn bos(&self) -> u32 {
        self.bos
    }
    fn kernel_name(&self) -> &'static str {
        #[cfg(feature = "qwen4-gpu")]
        if self.dev.is_some() {
            return "qwen4exp device forward (CubeCL), experts cached from the host";
        }
        "qwen4exp CPU reference (f32 activations, quantised weights from the mmap)"
    }
    fn attach_capture(&mut self, hub: Arc<lb_capture::Hub>) -> bool {
        let c = &self.model.cfg;
        // capture rows are hc * n_embd wide (the whole stream state, or what a block added to each stream)
        #[cfg(feature = "qwen4-gpu")]
        if self.dev.is_some() {
            return false; // no taps on the device path: capture requests are refused
        }
        hub.set_model("qwen4exp", "qwen4exp", lb_capture::Shape { n_layer: c.n_layer as u32, n_embd: c.hc_dim() as u32, n_expert: c.n_expert as u32, top_k: c.n_used as u32 }, None);
        *self.hub.lock().unwrap() = Some(hub);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// On a card the warm-up has to be long enough to reach the kernels of a prompt batch, or the first request waits for them to be built.
    #[test]
    fn the_warm_up_on_a_card_reads_a_prompt_batch_and_on_the_cpu_a_few_tokens() {
        assert_eq!(warm_up_tokens(false), 4);
        assert!(warm_up_tokens(true) >= 128);
    }
    use crate::tool_calls::{ToolCall, ToolSplit};
    use lb_model::text::StreamDecoder;

    /// With `LB_QWEN4_GGUF=<a qwen4exp file>` (nothing to do without it). Reads the file's metadata only: no weights, no forward
    /// pass. The file's template is the one the pinned prompts were rendered from, a tool call written the template's way comes
    /// back whole through the tokenizer and the stream decoder, and a prompt that opens a call (`tool_choice` "required" or a named
    /// function) ends in tokens the same call starts with when the model writes it by itself.
    #[test]
    fn a_model_file_agrees_with_the_tool_call_test_data() {
        let Ok(path) = std::env::var("LB_QWEN4_GGUF") else { return };
        let g = GgufSet::open(Path::new(&path)).unwrap();
        let codec = text_codec(&g).unwrap();
        let source = g.meta_str("tokenizer.chat_template").expect("the file has a chat template");
        assert!(source == include_str!("../tests/data/qwen4-chat-template.jinja"), "the file has another template than tests/data: render the cases again (scripts/qwen4/chat_cases.py)");
        let tmpl = compile_template(Some(source)).expect("the template compiles");

        let ids = |text: &str| codec.tok.encode(text, false).unwrap().get_ids().to_vec();
        let call = "<tool_call>\n<function=get_weather>\n<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call>";
        let call_ids = ids(call);
        // the two tags are one token each, and a decode keeps them
        assert_eq!(codec.decode(&call_ids[..1]).unwrap(), "<tool_call>");
        assert_eq!(codec.decode(&call_ids[call_ids.len() - 1..]).unwrap(), "</tool_call>");
        // token by token, as the server sends a reply: reasoning first, then the call
        let mut dec = StreamDecoder::new();
        let mut think = crate::ThinkSplit::new(true);
        let mut sp = ToolSplit::new(None);
        let (mut reasoning, mut content, mut calls) = (String::new(), String::new(), Vec::new());
        let mut feed = |piece: &str, last: bool| {
            let (r, c) = think.push(piece, last);
            let (c, mut k) = sp.push(&c, last);
            reasoning += &r;
            content += &c;
            calls.append(&mut k);
        };
        for id in ids(&format!("I need the weather.</think>\n\n{call}")) {
            feed(&dec.push(&codec, id).unwrap(), false);
        }
        feed("", true);
        assert_eq!((reasoning.as_str(), content.as_str()), ("I need the weather.", ""));
        assert_eq!(calls, vec![ToolCall { name: "get_weather".into(), arguments: r#"{"city": "Oslo"}"#.into() }]);

        // a prompt that opens the call ends in the tokens the call itself starts with
        let msgs: Vec<minijinja::Value> = serde_json::from_str(r#"[{"role": "user", "content": "Weather in Oslo?"}]"#).unwrap();
        let tools: minijinja::Value = serde_json::from_str(r#"[{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]"#).unwrap();
        let prompt = |choice: &str| tmpl.chat_prompt(&msgs, Some(&tools), Some(&serde_json::from_str(choice).unwrap()), false).unwrap().text;
        let auto = prompt(r#""auto""#);
        let whole = ids(&format!("{auto}{call}"));
        for choice in [r#""required""#, r#"{"type": "function", "function": {"name": "get_weather"}}"#] {
            let opened = ids(&prompt(choice));
            assert!(opened.len() > ids(&auto).len() && whole.starts_with(&opened), "tool_choice {choice}: the opened call is not a start of the call's own tokens");
        }
        // and the form with `=` at the end is not (why "required" stops before it)
        assert!(!whole.starts_with(&ids(&format!("{auto}<tool_call>\n<function="))));
    }
}

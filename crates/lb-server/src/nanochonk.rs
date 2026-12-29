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
}

pub struct ChonkCache {
    st: State,
}

pub fn is_nanochonk(p: &Path) -> bool {
    lb_gguf::Gguf::open(p).ok().and_then(|g| g.meta_str("general.architecture").map(|a| a == "nemochonk")) == Some(true)
}

/// What the server needs besides the decoder.
pub struct Loaded {
    pub model: Chonk,
    pub codec: Arc<TextCodec>,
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

pub fn load(path: &Path, ctx: usize) -> Result<Loaded> {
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
    #[allow(unused_mut)]
    let mut kernel = "nemochonk on the processor, one token at a time (reference decoder)";
    #[cfg(feature = "nanochonk-gpu")]
    if let Some((l, _stats)) = lb_nanochonk::dev::attach_from_env(&mut model, g).map_err(|e| anyhow!("nanochonk on cards: {e}"))? {
        for ci in 0..l.dense_bytes.len() {
            let last = l.first_layer.get(ci + 1).copied().unwrap_or(model.cfg.n_layer) - 1;
            eprintln!("nanochonk: card {ci}: layers {} to {last}, dense {:.2} GB, {} experts {:.2} GB, trips {}", l.first_layer[ci], l.dense_bytes[ci] as f64 / 1e9, l.experts_on_card[ci], l.expert_bytes[ci] as f64 / 1e9, if l.quick[ci] { "straight into its memory and out of RAM" } else { "through the queue" });
        }
        eprintln!("nanochonk: RAM tier {} experts {:.2} GB, file tier {} experts; loaded in {:.1} s; {}", l.experts_in_ram, l.ram_bytes as f64 / 1e9, l.experts_on_disk, l.load_s, if l.chain { "a layer in one trip to its card" } else { "product by product" });
        if !l.far.is_empty() {
            eprintln!("nanochonk: far RAM {}", l.far);
        }
        let t = std::time::Instant::now();
        model.warm_up()?;
        eprintln!("nanochonk: the cards' kernels built by a warm-up in {:.1} s", t.elapsed().as_secs_f64());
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
    let codec = Arc::new(TextCodec { tok, bos, style: ChatStyle::MistralV15, stops: vec![eos] });
    Ok(Loaded { model: Chonk { model, cap, bos, kernel, scraper }, codec, ctx: cap, template: g.meta_str("tokenizer.chat_template").map(str::to_string), family, kernel })
}

impl Decoder for Chonk {
    type Cache = ChonkCache;
    type Checkpoint = State;
    fn new_cache(&self) -> ChonkCache {
        ChonkCache { st: self.model.new_state() }
    }
    fn checkpoint(&self, cache: &mut ChonkCache, _base: Option<&State>) -> Option<State> {
        // on cards the delta-net layers' state lives there: fetch it, or the copy would be an old one
        if let Err(e) = self.model.sync_state(&mut cache.st) {
            eprintln!("nanochonk: no checkpoint ({e})");
            return None;
        }
        Some(cache.st.clone())
    }
    fn rewind(&self, cache: &mut ChonkCache, cp: &State) -> bool {
        cache.st = cp.clone();
        true
    }
    fn checkpoint_bytes(&self, cp: &State) -> usize {
        cp.bytes()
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
        assert!(cache.st.pos + tokens.len() <= self.cap, "{} tokens do not fit the context of {}", cache.st.pos + tokens.len(), self.cap);
        self.model.forward_all(&mut cache.st, tokens, true).expect("forward").expect("at least one token")
    }
    fn scraper(&self) -> Option<&lb_capture::scrape::Scraper> {
        Some(&self.scraper)
    }
    fn after_request(&self, prompt: &[u32], generated: &[u32]) {
        // prefill and decode routes go to separate files, each labelled with its own phase
        if let Err(e) = self.scraper.flush_request(prompt, generated) {
            eprintln!("scrape flush failed: {e}");
        }
    }
    fn discard_request(&self) {
        self.scraper.take();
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

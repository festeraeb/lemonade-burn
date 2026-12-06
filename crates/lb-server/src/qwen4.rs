//! The `qwen4exp` family behind the server: a [`Decoder`] over `lb_qwen4::Model`, the CPU reference forward pass (token at a time,
//! f32 activations, quantised weights read from the mmap). One sequence lives in the model's state at a time: a `Cache` is just
//! the position counter, a new one (position 0) resets the state, and rewinding to a checkpoint clones the state.
//! The GPU path is not wired yet (docs/QWEN4.md).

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
    cap: usize,
    bos: u32,
    vocab: usize,
    hub: Mutex<Option<Arc<lb_capture::Hub>>>,
}

// created on the main thread, then only ever used by the single model worker thread
unsafe impl Send for Qwen4Dev {}

pub struct QCache {
    len: usize,
}

pub struct QSnap {
    len: usize,
    state: State,
}

pub fn is_qwen4(p: &Path) -> bool {
    lb_gguf::Gguf::open(p).ok().and_then(|g| g.meta_str("general.architecture").map(|a| a == "qwen4exp")) == Some(true)
}

pub fn load(path: &Path, ctx: usize) -> Result<(Qwen4Dev, Arc<TextCodec>, usize)> {
    // the CPU pass runs about one token per second: the default 96-token warm-up would cost minutes
    if std::env::var("LB_WARMUP").is_err() {
        std::env::set_var("LB_WARMUP", "4");
    }
    let g: &'static GgufSet = Box::leak(Box::new(GgufSet::open(path).map_err(|e| anyhow::anyhow!("{e}"))?));
    let model: &'static Model<'static> = Box::leak(Box::new(Model::load(g)?));
    let train_ctx = g.meta_u64("qwen4exp.context_length").unwrap_or(32768) as usize;
    let cap = if ctx == 0 { train_ctx.min(32768) } else { ctx.min(train_ctx) };
    let tok = lb_qwen4::tokenizer::from_gguf(g.first())?;
    // the template adds no BOS; ids as in the GGUF: eos 248046 (<|im_end|>), padding / end of text 248044
    let eos = g.meta_u64("tokenizer.ggml.eos_token_id").unwrap_or(248046) as u32;
    let pad = g.meta_u64("tokenizer.ggml.padding_token_id").unwrap_or(248044) as u32;
    let codec = Arc::new(TextCodec { tok, bos: pad, style: ChatStyle::Qwen4, stops: vec![eos, pad] });
    let vocab = model.cfg.vocab;
    Ok((Qwen4Dev { model, st: RefCell::new(model.new_state()), cap, bos: pad, vocab, hub: Mutex::new(None) }, codec, cap))
}

impl Qwen4Dev {
    fn run(&self, tokens: &[u32], cache: &mut QCache, want_last: bool) -> Option<Vec<f32>> {
        assert!(cache.len + tokens.len() <= self.cap, "sequence exceeds the context {}", self.cap);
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
    fn checkpoint(&self, cache: &mut QCache) -> Option<QSnap> {
        Some(QSnap { len: cache.len, state: self.st.borrow().clone() })
    }
    fn rewind(&self, cache: &mut QCache, cp: &QSnap) -> bool {
        *self.st.borrow_mut() = cp.state.clone();
        cache.len = cp.len;
        true
    }
    fn forward(&self, tokens: &[u32], cache: &mut QCache, all_logits: bool) -> Tensor<2> {
        let v = self.forward_vec(tokens, cache, all_logits);
        Tensor::from_data(TensorData::new(v, [1, self.vocab]), &Device::flex())
    }
    fn forward_vec(&self, tokens: &[u32], cache: &mut QCache, all_logits: bool) -> Vec<f32> {
        assert!(!all_logits, "qwen4exp decoder returns the last position's logits only");
        self.run(tokens, cache, true).expect("logits")
    }
    fn max_context(&self) -> usize {
        self.cap
    }
    fn bos(&self) -> u32 {
        self.bos
    }
    fn kernel_name(&self) -> &'static str {
        "qwen4exp CPU reference (f32 activations, quantised weights from the mmap)"
    }
    fn attach_capture(&mut self, hub: Arc<lb_capture::Hub>) -> bool {
        let c = &self.model.cfg;
        // capture rows are hc * n_embd wide (the whole stream state, or what a block added to each stream)
        hub.set_model("qwen4exp", "qwen4exp", lb_capture::Shape { n_layer: c.n_layer as u32, n_embd: c.hc_dim() as u32, n_expert: c.n_expert as u32, top_k: c.n_used as u32 }, None);
        *self.hub.lock().unwrap() = Some(hub);
        true
    }
}

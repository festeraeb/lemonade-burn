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
    dev: Option<RefCell<(lb_qwen4::dev::DevModel<'static, 'static>, Vec<u32>)>>,
    cap: usize,
    bos: u32,
    vocab: usize,
    hub: Mutex<Option<Arc<lb_capture::Hub>>>,
    /// what identifies these weights for saved reads (device path only)
    ident: Option<String>,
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

// created on the main thread, then only ever used by the single model worker thread
unsafe impl Send for Qwen4Dev {}

pub struct QCache {
    len: usize,
}

pub struct QSnap {
    len: usize,
    state: Option<State>,
    /// device path: the card's sequence state and the token ids it covers (the n-gram hash needs them)
    #[cfg(feature = "qwen4-gpu")]
    dev: Option<(lb_qwen4::dev::DevCheckpoint, Vec<u32>)>,
}

pub fn is_qwen4(p: &Path) -> bool {
    lb_gguf::Gguf::open(p).ok().and_then(|g| g.meta_str("general.architecture").map(|a| a == "qwen4exp")) == Some(true)
}

pub fn load(path: &Path, ctx: usize, gpu: bool, budget_mb: usize) -> Result<(Qwen4Dev, Arc<TextCodec>, usize)> {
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
    #[cfg(feature = "qwen4-gpu")]
    let dev = if gpu {
        let card = lb_qwen4::dev::open_gpu()?;
        Some(RefCell::new((lb_qwen4::dev::DevModel::new(model, card, cap, budget_mb)?, Vec::new())))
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
    Ok((Qwen4Dev { model, st: RefCell::new(model.new_state()), #[cfg(feature = "qwen4-gpu")] dev, cap, bos: pad, vocab, hub: Mutex::new(None), ident }, codec, cap))
}

impl Qwen4Dev {
    fn run(&self, tokens: &[u32], cache: &mut QCache, want_last: bool) -> Option<Vec<f32>> {
        assert!(cache.len + tokens.len() <= self.cap, "sequence exceeds the context {}", self.cap);
        #[cfg(feature = "qwen4-gpu")]
        if let Some(d) = &self.dev {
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
            while done < tokens.len() {
                let e = (done + nb).min(tokens.len());
                let chunk = &tokens[done..e];
                hist.extend_from_slice(chunk);
                let want = want_last && e == tokens.len();
                if chunk.len() == 1 {
                    let l = dm.forward_opt(chunk[0], cache.len, hist, want).expect("device forward");
                    if want {
                        last = Some(l);
                    }
                } else {
                    let w = if want { lb_qwen4::dev::Want::Last } else { lb_qwen4::dev::Want::None };
                    let l = dm.forward_batch(chunk, cache.len, hist, w).expect("device forward");
                    if want {
                        last = Some(l);
                    }
                }
                cache.len += chunk.len();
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
    fn checkpoint(&self, cache: &mut QCache) -> Option<QSnap> {
        #[cfg(feature = "qwen4-gpu")]
        if let Some(d) = &self.dev {
            let d = d.borrow();
            let cp = d.0.checkpoint(cache.len).ok()?;
            return Some(QSnap { len: cache.len, state: None, dev: Some((cp, d.1[..cache.len].to_vec())) });
        }
        Some(QSnap { len: cache.len, state: Some(self.st.borrow().clone()), #[cfg(feature = "qwen4-gpu")] dev: None })
    }
    fn rewind(&self, cache: &mut QCache, cp: &QSnap) -> bool {
        #[cfg(feature = "qwen4-gpu")]
        if let Some(d) = &self.dev {
            let Some((dc, toks)) = &cp.dev else { return false };
            let mut d = d.borrow_mut();
            d.0.restore(dc);
            d.1 = toks.clone();
            cache.len = cp.len;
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
            return dc.bytes() + toks.len() * 4;
        }
        let _ = cp;
        0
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
            dc.write_to(&mut w, e).map_err(|e| std::io::Error::other(e.to_string()))?;
            return Ok(true);
        }
        let _ = (cp, w, enc);
        Ok(false)
    }
    fn load_checkpoint(&self, r: &mut dyn std::io::Read, tokens: &[u32]) -> Option<QSnap> {
        #[cfg(feature = "qwen4-gpu")]
        if let Some(d) = &self.dev {
            let mut r = r;
            let (dc, _) = lb_qwen4::dev::DevCheckpoint::read_from(&mut r).ok()?;
            if dc.len != tokens.len() || dc.len > self.cap {
                return None;
            }
            d.borrow().0.check_fits(&dc).ok()?;
            return Some(QSnap { len: dc.len, state: None, dev: Some((dc, tokens.to_vec())) });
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

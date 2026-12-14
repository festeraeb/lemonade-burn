//! Inkling 2 (`inkling2_loop`) behind the server: a [`Decoder`] over `lb_inkling2::dev::DevModel`. The card holds one conversation; a
//! `Cache` is its token count, a new one (0) starts over. A checkpoint is a mark (conv states) into the keys still on the card, so it costs
//! 4 MB, and is refused once the sliding windows have moved on too far or the tokens before it changed.

use crate::Decoder;
use anyhow::{anyhow, Result};
use burn::tensor::{Device, Tensor, TensorData};
use lb_gguf::GgufSet;
use lb_inkling2::dev::{plan, trunk_bytes, DevCache, DevMark, DevModel, Place};
use lb_inkling2::{tokenizer, Model};
use lb_model::text::{ChatStyle, TextCodec};
use lb_q4_gpu::Gpu;
use std::cell::RefCell;
use std::path::Path;
use std::sync::Arc;

pub const KERNEL: &str = "inkling2_loop device forward (CubeCL), experts kept once per physical layer";

struct Seq {
    cache: DevCache,
    toks: Vec<u32>,
}

pub struct InkDev {
    dm: DevModel<'static, 'static>,
    seq: RefCell<Seq>,
    vocab: usize,
}

// created and used by the single model worker thread
unsafe impl Send for InkDev {}

pub struct InkCache {
    len: usize,
}

pub struct InkSnap {
    mark: DevMark,
    toks: Vec<u32>,
}

unsafe impl Send for InkSnap {}

pub fn is_inkling2(p: &Path) -> bool {
    lb_gguf::Gguf::open(p).ok().and_then(|g| g.meta_str("general.architecture").map(|a| a == "inkling2_loop")) == Some(true)
}

fn second_card() -> Result<Option<Gpu>> {
    let Ok(v) = std::env::var("LB_INK_FAR") else { return Ok(None) };
    #[cfg(feature = "inkling2-cuda")]
    if let Ok(i) = v.parse::<usize>() {
        return Gpu::open_cuda(i).map(Some).map_err(|e| anyhow!(e));
    }
    Gpu::open_wgpu(&v).map(Some).map_err(|e| anyhow!(e))
}

pub fn load(path: &Path, ctx: usize, budget_mb: usize) -> Result<(InkDev, Arc<TextCodec>, usize)> {
    let g: &'static GgufSet = Box::leak(Box::new(GgufSet::open(path).map_err(|e| anyhow!("{e}"))?));
    let model: &'static Model<'static> = Box::leak(Box::new(Model::load(g)?));
    let train = g.meta_u64("inkling2_loop.context_length").unwrap_or(8192) as usize;
    let cap = if ctx == 0 { train.min(8192) } else { ctx.min(train) };
    let codec = Arc::new(TextCodec { tok: tokenizer::from_gguf(g)?, bos: tokenizer::EOS_ID, style: ChatStyle::Inkling2, stops: vec![tokenizer::EOS_ID] });
    let trunk = trunk_bytes(model, cap);
    let room = (budget_mb << 20).checked_sub(trunk).ok_or_else(|| anyhow!("--gpu-budget-mb {budget_mb}: the model needs {} MB on the card before any expert", trunk >> 20))?;
    let far = second_card()?;
    let places = plan(model, room, if far.is_some() { Place::Far } else { Place::Host });
    let away: Vec<usize> = (0..places.len()).filter(|&i| places[i] != Place::Home).collect();
    eprintln!("inkling2: context {cap}, {} MB on the main card before experts; expert layers {}: {away:?}", trunk >> 20, if far.is_some() { "on the second card" } else { "left to the CPU" });
    let dm = DevModel::new(model, Gpu::open().map_err(|e| anyhow!(e))?, far, cap, &|i| places[i]).map_err(|e| anyhow!(e))?;
    let seq = RefCell::new(Seq { cache: dm.cache(), toks: Vec::new() });
    Ok((InkDev { dm, seq, vocab: model.cfg.n_vocab_unpadded }, codec, cap))
}

impl Decoder for InkDev {
    type Cache = InkCache;
    type Checkpoint = InkSnap;
    fn new_cache(&self) -> InkCache {
        InkCache { len: 0 }
    }
    fn checkpoint(&self, cache: &mut InkCache) -> Option<InkSnap> {
        let s = self.seq.borrow();
        if s.cache.len != cache.len {
            return None;
        }
        Some(InkSnap { mark: self.dm.mark(&s.cache).ok()?, toks: s.toks.clone() })
    }
    fn rewind(&self, cache: &mut InkCache, cp: &InkSnap) -> bool {
        let mut s = self.seq.borrow_mut();
        if !s.toks.starts_with(&cp.toks) || !self.dm.rewind(&mut s.cache, &cp.mark) {
            return false;
        }
        s.toks.truncate(cp.toks.len());
        cache.len = cp.toks.len();
        true
    }
    fn checkpoint_bytes(&self, cp: &InkSnap) -> usize {
        cp.mark.bytes() + 4 * cp.toks.len()
    }
    fn forward(&self, tokens: &[u32], cache: &mut InkCache, all_logits: bool) -> Tensor<2> {
        let v = self.forward_vec(tokens, cache, all_logits);
        Tensor::from_data(TensorData::new(v, [1, self.vocab]), &Device::flex())
    }
    fn forward_vec(&self, tokens: &[u32], cache: &mut InkCache, all_logits: bool) -> Vec<f32> {
        assert!(!all_logits, "the inkling2 decoder returns the last position's logits only");
        let s = &mut *self.seq.borrow_mut();
        if cache.len == 0 {
            self.dm.reset(&mut s.cache);
            s.toks.clear();
        }
        assert_eq!(s.cache.len, cache.len, "device decoder and cache disagree");
        let mut last = None;
        for (i, &t) in tokens.iter().enumerate() {
            last = self.dm.step(t, &mut s.cache, i + 1 == tokens.len()).expect("device forward");
            s.toks.push(t);
            cache.len += 1;
        }
        last.expect("logits")
    }
    fn max_context(&self) -> usize {
        self.dm.n_ctx()
    }
    fn bos(&self) -> u32 {
        tokenizer::EOS_ID
    }
    fn kernel_name(&self) -> &'static str {
        KERNEL
    }
}

#[cfg(test)]
mod tests {
    use lb_inkling2::chat::{render, Effort, Msg};
    use lb_model::text::{ChatMessage, TextCodec};

    /// The server's plain-text render against the full template port.
    #[test]
    fn render_matches_the_template_port() {
        let turns = [("system", "Be brief."), ("user", "Hi  there\n"), ("assistant", "Hello!"), ("user", "Name a lake.")];
        for n in 1..=turns.len() {
            let a: Vec<ChatMessage> = turns[..n].iter().map(|(r, c)| ChatMessage { role: r.to_string(), content: c.to_string() }).collect();
            let b: Vec<Msg> = turns[..n].iter().map(|&(r, c)| if r == "system" { Msg::system(c) } else if r == "user" { Msg::user(c) } else { Msg::assistant(c) }).collect();
            assert_eq!(TextCodec::render_inkling2(&a, true), render(&b, None, Effort::High, true).unwrap());
            let off = format!("{}<|message_model|><|content_text|>", render(&b, None, Effort::None, true).unwrap());
            assert_eq!(TextCodec::render_inkling2(&a, false), off);
        }
    }
}

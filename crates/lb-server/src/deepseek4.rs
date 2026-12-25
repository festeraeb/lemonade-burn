//! DeepSeek V4.1 Flash (`deepseek41`) behind `lemonade-burn-server`.
//!
//! Supports both the CPU reference forward (`lb_deepseek4::Model`) and the heterogeneous multi-GPU
//! CubeCL device runner (`--gpu`, `lb_deepseek4::dev::DevModel`: dense card + ReBAR MI25 expert
//! LRU cache with batched `moe_combine_add` + L->L+1 lookahead pinning + host-mmap Engram).

use crate::Decoder;
use anyhow::Result;
use burn::tensor::{Device, Tensor, TensorData};
use lb_deepseek4::{Cache, Model, MAX_CTX};
use lb_gguf::GgufSet;
use lb_model::text::{ChatStyle, TextCodec};
use std::cell::RefCell;
use std::path::Path;
use std::sync::Arc;

pub struct Ds4Dev {
    model: &'static Model<'static>,
    cpu_cache: RefCell<Cache>,
    #[cfg(feature = "deepseek4-gpu")]
    dev: Option<RefCell<lb_deepseek4::dev::DevModel<'static, 'static>>>,
    cap: usize,
    bos: u32,
    vocab: usize,
}

// Created on the model worker thread and only ever touched by that thread.
unsafe impl Send for Ds4Dev {}

pub struct Ds4Cache {
    len: usize,
}

pub struct Ds4Snap;

pub fn is_deepseek4(p: &Path) -> bool {
    lb_gguf::Gguf::open(p)
        .ok()
        .and_then(|g| g.meta_str("general.architecture").map(|a| a == "deepseek41"))
        == Some(true)
}

pub fn load(path: &Path, ctx: usize, gpu: bool, budget_mb: usize) -> Result<(Ds4Dev, Arc<TextCodec>, usize)> {
    if std::env::var("LB_WARMUP").is_err() {
        std::env::set_var("LB_WARMUP", "2");
    }
    let g: &'static GgufSet = Box::leak(Box::new(GgufSet::open(path).map_err(|e| anyhow::anyhow!("{e}"))?));
    let model: &'static Model<'static> = Box::leak(Box::new(Model::load(g)?));
    #[cfg(feature = "deepseek4-gpu")]
    let max_cap = if gpu { lb_deepseek4::dev::DEV_MAX_CTX } else { MAX_CTX };
    #[cfg(not(feature = "deepseek4-gpu"))]
    let max_cap = MAX_CTX;
    let cap = if ctx == 0 { max_cap } else { ctx.min(max_cap) };
    let tok = lb_deepseek4::tokenizer::from_gguf(g.first())?;
    let bos = g.meta_u64("tokenizer.ggml.bos_token_id").unwrap_or(0) as u32;
    let eos = g.meta_u64("tokenizer.ggml.eos_token_id").unwrap_or(1) as u32;
    let mut stops = vec![eos];
    if let Some(im_end) = tok.token_to_id("<|im_end|>") {
        if !stops.contains(&im_end) {
            stops.push(im_end);
        }
    }
    let codec = Arc::new(TextCodec {
        tok,
        bos,
        style: ChatStyle::ChatMl,
        stops,
    });
    let vocab = model.cfg.vocab;
    #[cfg(feature = "deepseek4-gpu")]
    let dev = if gpu {
        let mut cfg = lb_deepseek4::dev::DevConfig::default();
        if budget_mb > 0 {
            cfg.expert_budget_mb = budget_mb;
        }
        cfg.max_ctx = cap;
        let dm = lb_deepseek4::dev::DevModel::new(model, cfg)?;
        Some(RefCell::new(dm))
    } else {
        None
    };
    #[cfg(not(feature = "deepseek4-gpu"))]
    if gpu {
        anyhow::bail!("this build has no deepseek4 device path: build lb-server with --features deepseek4-gpu");
    }
    let _ = budget_mb;
    let cpu_cache = RefCell::new(Cache::new(model.cfg.n_layer));
    Ok((
        Ds4Dev {
            model,
            cpu_cache,
            #[cfg(feature = "deepseek4-gpu")]
            dev,
            cap,
            bos,
            vocab,
        },
        codec,
        cap,
    ))
}

impl Decoder for Ds4Dev {
    type Cache = Ds4Cache;
    type Checkpoint = Ds4Snap;

    fn new_cache(&self) -> Ds4Cache {
        Ds4Cache { len: 0 }
    }

    fn checkpoint(&self, _cache: &mut Ds4Cache, _base: Option<&Ds4Snap>) -> Option<Ds4Snap> {
        None
    }

    fn rewind(&self, _cache: &mut Ds4Cache, _cp: &Ds4Snap) -> bool {
        false
    }

    fn forward(&self, tokens: &[u32], cache: &mut Ds4Cache, all_logits: bool) -> Tensor<2> {
        let v = self.forward_vec(tokens, cache, all_logits);
        Tensor::from_data(TensorData::new(v, [1, self.vocab]), &Device::flex())
    }

    fn forward_vec(&self, tokens: &[u32], cache: &mut Ds4Cache, all_logits: bool) -> Vec<f32> {
        assert!(!all_logits, "deepseek4 decoder returns last position's logits only");
        #[cfg(feature = "deepseek4-gpu")]
        if let Some(dev_cell) = &self.dev {
            let mut dm = dev_cell.borrow_mut();
            if cache.len == 0 {
                dm.reset();
            }
            let mut last = Vec::new();
            for &t in tokens {
                last = dm.forward_token(t).expect("deepseek4 device forward");
            }
            cache.len += tokens.len();
            return last;
        }
        let mut c = self.cpu_cache.borrow_mut();
        if cache.len == 0 {
            *c = Cache::new(self.model.cfg.n_layer);
        }
        let logits = self.model.forward(tokens, &mut c, None).expect("deepseek4 cpu forward");
        cache.len += tokens.len();
        logits
    }

    fn max_context(&self) -> usize {
        self.cap
    }

    fn bos(&self) -> u32 {
        self.bos
    }

    fn kernel_name(&self) -> &'static str {
        #[cfg(feature = "deepseek4-gpu")]
        if self.dev.is_some() {
            return "deepseek41 multi-GPU CubeCL (batched MoE + lookahead + host Engram)";
        }
        "deepseek41 CPU reference (f32 activations, mmap weights)"
    }
}

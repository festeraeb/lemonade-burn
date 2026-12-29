//! Text in and out: the tokenizer of the GGUF (`gpt2` with llama.cpp's `inkling2` pre-tokenizer, shared with Inkling 2).

use anyhow::{bail, Result};
use lb_gguf::GgufSet;
pub use lb_inkling2::tokenizer::{decode, encode};
use tokenizers::Tokenizer;

/// The tokenizer over every entry of the file's token list (the output head has one logit an entry).
pub fn tokenizer(g: &GgufSet) -> Result<Tokenizer> {
    let n = match g.meta().get("tokenizer.ggml.tokens") {
        Some(lb_gguf::MetaValue::Array(a)) => a.len(),
        _ => bail!("no tokenizer.ggml.tokens in the file"),
    };
    lb_inkling2::tokenizer::from_gguf_n(g, n)
}

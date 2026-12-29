//! Tokenizer for `tokenizer.ggml.model = gpt2`, `tokenizer.ggml.pre = inkling2`, built from the GGUF's own token and merge
//! tables: byte-level BPE behind the GPT-4o (o200k) pre-tokenizer regex, `ignore_merges` on (llama.cpp's `inkling2` pre type).
//! Control (type 3) and user-defined (type 4) tokens are matched in text like `llama_tokenize(parse_special=true)`.
//! No BOS is added. The GGUF token list is padded past the real vocabulary (201024 entries); it is cut to [`VOCAB_SIZE`].

use anyhow::{anyhow, Result};
use lb_gguf::GgufSet;
use std::collections::HashMap;
use tokenizers::decoders::byte_level::ByteLevel as ByteLevelDec;
use tokenizers::models::bpe::BPE;
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::pre_tokenizers::sequence::Sequence;
use tokenizers::pre_tokenizers::split::{Split, SplitPattern};
use tokenizers::{AddedToken, SplitDelimiterBehavior, Tokenizer};

/// Real vocabulary size (logits width).
pub const VOCAB_SIZE: usize = 200058;
/// `<|content_model_end_sampling|>`.
pub const EOS_ID: u32 = 200006;

/// The original o200k expression as recalled, NOT yet verified against llama.cpp's adapted GPT-4o regex; verify against
/// `tok.jsonl` once it exists.
pub const INKLING2_PRE: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

pub fn from_gguf(g: &GgufSet) -> Result<Tokenizer> {
    from_gguf_n(g, VOCAB_SIZE)
}

/// The same tokenizer for another model of the family (`tokenizer.ggml.pre = inkling2`), with that model's own number of real
/// tokens: the first `n_real` entries of the GGUF's list.
pub fn from_gguf_n(g: &GgufSet, n_real: usize) -> Result<Tokenizer> {
    let pre = g.meta_str("tokenizer.ggml.pre").unwrap_or("");
    if g.meta_str("tokenizer.ggml.model") != Some("gpt2") || pre != "inkling2" {
        return Err(anyhow!("tokenizer model/pre {:?}/{pre:?} not supported (gpt2/inkling2)", g.meta_str("tokenizer.ggml.model")));
    }
    let meta = g.meta();
    let toks = meta.get("tokenizer.ggml.tokens").and_then(|v| v.as_array()).ok_or_else(|| anyhow!("no tokens"))?;
    let merges = meta.get("tokenizer.ggml.merges").and_then(|v| v.as_array()).ok_or_else(|| anyhow!("no merges"))?;
    let types = meta.get("tokenizer.ggml.token_type").and_then(|v| v.as_array()).ok_or_else(|| anyhow!("no token_type"))?;
    if toks.len() < n_real || types.len() < n_real {
        return Err(anyhow!("token list has {} entries / token_type {}, need at least {n_real}", toks.len(), types.len()));
    }
    let toks: Vec<&str> = toks[..n_real].iter().enumerate().map(|(i, t)| t.as_str().ok_or_else(|| anyhow!("token {i} is not a string"))).collect::<Result<_>>()?;
    let mut vocab: HashMap<String, u32> = HashMap::with_capacity(n_real);
    for (i, t) in toks.iter().enumerate() {
        if let Some(prev) = vocab.insert(t.to_string(), i as u32) {
            return Err(anyhow!("duplicate token {t:?} at ids {prev} and {i}"));
        }
    }
    let merges: Vec<(String, String)> = merges
        .iter()
        .enumerate()
        .map(|(i, m)| {
            let s = m.as_str().ok_or_else(|| anyhow!("merge {i} is not a string"))?;
            let (a, b) = s.split_once(' ').ok_or_else(|| anyhow!("merge {i} has no space: {s:?}"))?;
            Ok((a.to_string(), b.to_string()))
        })
        .collect::<Result<_>>()?;
    let bpe = BPE::builder()
        .vocab_and_merges(vocab.into_iter().collect::<ahash::AHashMap<_, _>>(), merges)
        .ignore_merges(true)
        .build()
        .map_err(|e| anyhow!("bpe: {e}"))?;
    let mut tk = Tokenizer::new(bpe);
    let split = Split::new(SplitPattern::Regex(INKLING2_PRE.to_string()), SplitDelimiterBehavior::Isolated, false).map_err(|e| anyhow!("split: {e}"))?;
    tk.with_pre_tokenizer(Some(Sequence::new(vec![split.into(), ByteLevel::new(false, false, false).into()])));
    tk.with_decoder(Some(ByteLevelDec::default()));
    {
        let mut special = Vec::new();
        let mut user = Vec::new();
        for (i, t) in types.iter().take(n_real).enumerate() {
            match t.as_u64() {
                Some(3) => special.push(AddedToken::from(toks[i].to_string(), true)),
                Some(4) => user.push(AddedToken::from(toks[i].to_string(), false)),
                _ => {}
            }
        }
        tk.add_special_tokens(special).map_err(|e| anyhow!("special tokens: {e}"))?;
        tk.add_tokens(user).map_err(|e| anyhow!("user tokens: {e}"))?;
    }
    Ok(tk)
}

pub fn encode(tk: &Tokenizer, text: &str) -> Result<Vec<u32>> {
    Ok(tk.encode(text, false).map_err(|e| anyhow!("encode: {e}"))?.get_ids().to_vec())
}

pub fn decode(tk: &Tokenizer, ids: &[u32]) -> Result<String> {
    tk.decode(ids, false).map_err(|e| anyhow!("decode: {e}"))
}

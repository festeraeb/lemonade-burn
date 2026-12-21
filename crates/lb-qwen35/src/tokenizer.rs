//! Tokenizer for `tokenizer.ggml.model = gpt2`, `tokenizer.ggml.pre = qwen35`, built from the GGUF's own token and merge tables
//! (no external tokenizer.json): byte-level BPE behind the qwen35 pre-tokenizer regex from llama.cpp's `llama-vocab.cpp`
//! (MIT). Control (type 3) and user-defined (type 4) tokens are matched in text, like `llama_tokenize(parse_special=true)`.

use anyhow::{anyhow, Result};
use lb_gguf::Gguf;
use std::collections::HashMap;
use tokenizers::decoders::byte_level::ByteLevel as ByteLevelDec;
use tokenizers::models::bpe::BPE;
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::pre_tokenizers::sequence::Sequence;
use tokenizers::pre_tokenizers::split::{Split, SplitPattern};
use tokenizers::{AddedToken, SplitDelimiterBehavior, Tokenizer};

const QWEN35_PRE: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

pub fn from_gguf(g: &Gguf) -> Result<Tokenizer> {
    let pre = g.meta_str("tokenizer.ggml.pre").unwrap_or("");
    // `qwen4` is the qwen35 regex with `ignore_merges` (llama.cpp: a pre-token that is itself a vocabulary entry is used whole)
    if g.meta_str("tokenizer.ggml.model") != Some("gpt2") || (pre != "qwen35" && pre != "qwen4") {
        return Err(anyhow!("tokenizer model/pre {:?}/{pre:?} not supported (gpt2/qwen35|qwen4)", g.meta_str("tokenizer.ggml.model")));
    }
    let ignore_merges = pre == "qwen4";
    let toks = g.meta.get("tokenizer.ggml.tokens").and_then(|v| v.as_array()).ok_or_else(|| anyhow!("no tokens"))?;
    let merges = g.meta.get("tokenizer.ggml.merges").and_then(|v| v.as_array()).ok_or_else(|| anyhow!("no merges"))?;
    let types = g.meta.get("tokenizer.ggml.token_type").and_then(|v| v.as_array());
    let vocab: HashMap<String, u32> = toks.iter().enumerate().map(|(i, t)| (t.as_str().unwrap_or("").to_string(), i as u32)).collect();
    let merges: Vec<(String, String)> = merges
        .iter()
        .map(|m| {
            let s = m.as_str().unwrap_or("");
            let (a, b) = s.split_once(' ').unwrap_or((s, ""));
            (a.to_string(), b.to_string())
        })
        .collect();
    let bpe = BPE::builder().vocab_and_merges(vocab.into_iter().collect::<ahash::AHashMap<_, _>>(), merges).ignore_merges(ignore_merges).build().map_err(|e| anyhow!("bpe: {e}"))?;
    let mut tk = Tokenizer::new(bpe);
    let split = Split::new(SplitPattern::Regex(QWEN35_PRE.to_string()), SplitDelimiterBehavior::Isolated, false).map_err(|e| anyhow!("split: {e}"))?;
    tk.with_pre_tokenizer(Some(Sequence::new(vec![split.into(), ByteLevel::new(false, false, false).into()])));
    tk.with_decoder(Some(ByteLevelDec::default()));
    if let Some(types) = types {
        let toks: Vec<&str> = toks.iter().map(|t| t.as_str().unwrap_or("")).collect();
        let types: Vec<u64> = types.iter().map(|t| t.as_u64().unwrap_or(0)).collect();
        add_marked(&mut tk, &toks, &types);
    }
    Ok(tk)
}

/// Tags a reader of the reply needs to see (they split thinking and tool calls from the answer). The qwen35 files mark them user-defined
/// (type 4), the qwen4 files control (type 3); as control tokens a decode drops them and the whole reply stays "thinking".
const REPLY_TAGS: [&str; 4] = ["<think>", "</think>", "<tool_call>", "</tool_call>"];

/// Control tokens (type 3) are dropped by a decode, user-defined ones (type 4) and [`REPLY_TAGS`] are kept; all are matched in text.
fn add_marked(tk: &mut Tokenizer, toks: &[&str], types: &[u64]) {
    let mut special = Vec::new();
    let mut user = Vec::new();
    for (t, ty) in toks.iter().zip(types) {
        match ty {
            3 if !REPLY_TAGS.contains(t) => special.push(AddedToken::from(t.to_string(), true)),
            3 | 4 => user.push(AddedToken::from(t.to_string(), false)),
            _ => {}
        }
    }
    tk.add_special_tokens(special);
    tk.add_tokens(user);
}

pub fn encode(tk: &Tokenizer, text: &str) -> Result<Vec<u32>> {
    Ok(tk.encode(text, false).map_err(|e| anyhow!("encode: {e}"))?.get_ids().to_vec())
}

pub fn decode(tk: &Tokenizer, ids: &[u32]) -> Result<String> {
    tk.decode(ids, false).map_err(|e| anyhow!("decode: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_decode_keeps_the_reply_tags_and_drops_control_tokens() {
        let toks = ["a", "b", "<|im_end|>", "<think>", "</think>", "<mine>"];
        let vocab: HashMap<String, u32> = toks.iter().enumerate().map(|(i, t)| (t.to_string(), i as u32)).collect();
        let bpe = BPE::builder().vocab_and_merges(vocab.into_iter().collect::<ahash::AHashMap<_, _>>(), vec![]).build().unwrap();
        let mut tk = Tokenizer::new(bpe);
        tk.with_decoder(Some(ByteLevelDec::default()));
        add_marked(&mut tk, &toks, &[1, 1, 3, 3, 3, 4]);
        assert_eq!(tk.encode("<think>a</think>b<|im_end|>", false).unwrap().get_ids(), &[3, 0, 4, 1, 2]);
        assert_eq!(tk.decode(&[3, 0, 4, 1, 5, 2], true).unwrap(), "<think>a</think>b<mine>");
    }
}

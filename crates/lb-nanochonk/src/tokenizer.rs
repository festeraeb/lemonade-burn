//! Tokenizer for `tokenizer.ggml.model = gpt2`, `tokenizer.ggml.pre = tekken-num3`, built from the file's own token and merge
//! tables: byte-level BPE behind llama.cpp's `LLAMA_VOCAB_PRE_TYPE_TEKKEN_NUM3` split (`llama-vocab.cpp`, MIT), with
//! `ignore_merges` (a piece that is itself in the vocabulary is taken whole) as llama.cpp sets for this family. Control
//! tokens (type 3) are matched in text, like `llama_tokenize(parse_special = true)`. No BOS is added here.

use anyhow::{anyhow, Result};
use lb_gguf::Gguf;
use std::collections::HashMap;
use tokenizers::decoders::byte_level::ByteLevel as ByteLevelDec;
use tokenizers::models::bpe::BPE;
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::pre_tokenizers::sequence::Sequence;
use tokenizers::pre_tokenizers::split::{Split, SplitPattern};
use tokenizers::{AddedToken, SplitDelimiterBehavior, Tokenizer};

/// llama.cpp's five alternatives, in its order: words (only the ASCII letters have a case: capitals, then small letters, or
/// capitals alone), digits in groups of three counted from the right, a short run of digits, punctuation with an optional
/// leading space and trailing line ends or slashes, white space.
const TEKKEN_NUM3: &str = concat!(
    r"[^\r\n\p{L}\p{N}]?(?:(?=[\p{L}\p{M}])[^a-z])*(?:(?=[\p{L}\p{M}])[^A-Z])+",
    r"|[^\r\n\p{L}\p{N}]?(?:(?=[\p{L}\p{M}])[^a-z])+(?:(?=[\p{L}\p{M}])[^A-Z])*",
    r"|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))",
    r"|\p{N}{1,2}",
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*",
    r"|\s*[\r\n]+|\s+(?!\S)|\s+"
);

/// Tags a reader of the reply needs to see: they split thinking and tool calls from the answer. A decode drops every other
/// control token.
const REPLY_TAGS: [&str; 5] = ["[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]", "[CALL_ID]"];

pub fn from_gguf(g: &Gguf) -> Result<Tokenizer> {
    let pre = g.meta_str("tokenizer.ggml.pre").unwrap_or("");
    if g.meta_str("tokenizer.ggml.model") != Some("gpt2") || pre != "tekken-num3" {
        return Err(anyhow!("tokenizer model/pre {:?}/{pre:?} not supported (gpt2/tekken-num3)", g.meta_str("tokenizer.ggml.model")));
    }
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
    let bpe = BPE::builder().vocab_and_merges(vocab.into_iter().collect::<ahash::AHashMap<_, _>>(), merges).ignore_merges(true).build().map_err(|e| anyhow!("bpe: {e}"))?;
    let mut tk = Tokenizer::new(bpe);
    let split = Split::new(SplitPattern::Regex(TEKKEN_NUM3.to_string()), SplitDelimiterBehavior::Isolated, false).map_err(|e| anyhow!("split: {e}"))?;
    tk.with_pre_tokenizer(Some(Sequence::new(vec![split.into(), ByteLevel::new(false, false, false).into()])));
    tk.with_decoder(Some(ByteLevelDec::default()));
    if let Some(types) = types {
        let (mut special, mut shown) = (Vec::new(), Vec::new());
        for (t, ty) in toks.iter().zip(types) {
            let t = t.as_str().unwrap_or("");
            if ty.as_u64() == Some(3) {
                if REPLY_TAGS.contains(&t) {
                    shown.push(AddedToken::from(t.to_string(), false));
                } else {
                    special.push(AddedToken::from(t.to_string(), true));
                }
            }
        }
        tk.add_special_tokens(special).map_err(|e| anyhow!("control tokens: {e}"))?;
        tk.add_tokens(shown).map_err(|e| anyhow!("reply tags: {e}"))?;
    }
    Ok(tk)
}

pub fn encode(tk: &Tokenizer, text: &str) -> Result<Vec<u32>> {
    Ok(tk.encode(text, false).map_err(|e| anyhow!("encode: {e}"))?.get_ids().to_vec())
}

/// Text of `ids`; control tokens are left out except the tags a reader needs.
pub fn decode(tk: &Tokenizer, ids: &[u32]) -> Result<String> {
    tk.decode(ids, true).map_err(|e| anyhow!("decode: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokenizers::{PreTokenizedString, PreTokenizer};

    fn pieces(text: &str) -> Vec<String> {
        let split = Split::new(SplitPattern::Regex(TEKKEN_NUM3.to_string()), SplitDelimiterBehavior::Isolated, false).unwrap();
        let mut p = PreTokenizedString::from(text);
        split.pre_tokenize(&mut p).unwrap();
        p.get_splits(tokenizers::OffsetReferential::Original, tokenizers::OffsetType::Byte).into_iter().map(|s| s.0.to_string()).collect()
    }

    #[test]
    fn digits_are_cut_in_threes_from_the_right() {
        assert_eq!(pieces("1234567"), ["1", "234", "567"]);
        assert_eq!(pieces("12"), ["12"]);
        assert_eq!(pieces("x 1000."), ["x", " ", "1", "000", "."]);
    }

    #[test]
    fn words_keep_their_leading_space_and_split_where_capitals_follow_small_letters() {
        assert_eq!(pieces("Hello world"), ["Hello", " world"]);
        assert_eq!(pieces("camelCase HTTPServer"), ["camel", "Case", " HTTPServer"]);
        assert_eq!(pieces("a,\n b"), ["a", ",\n", " b"]);
    }
}

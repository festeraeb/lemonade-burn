//! SentencePiece tokenizer (GGUF `tokenizer.ggml.model = "llama"`) built from the GGUF file itself, so no
//! tokenizer.json is needed. Must give exactly the ids llama.cpp gives for the same file
//! (tests/fixtures/spm_cases.json).
//!
//! What the file holds (embeddinggemma-300m.Q8_0.gguf): `tokenizer.ggml.tokens` (string array, 262144),
//! `tokenizer.ggml.scores` (f32 array), `tokenizer.ggml.token_type` (i32 array: 1 normal, 2 unknown, 3 control,
//! 4 user-defined, 5 unused, 6 byte), `add_bos_token` true (bos id 2), `add_eos_token` true (eos id 1),
//! `add_space_prefix` false, unknown id 3.

pub struct SpmTokenizer {}

impl SpmTokenizer {
    /// Read the vocabulary from a GGUF file's metadata (the tensors are not read).
    pub fn from_gguf(path: &str) -> Result<SpmTokenizer, String> {
        let _ = path;
        todo!()
    }

    /// Token ids for `text`; with `add_special`, bos first and eos last (as the file says).
    pub fn encode(&self, text: &str, add_special: bool) -> Vec<u32> {
        let _ = (text, add_special);
        todo!()
    }
}

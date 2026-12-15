//! Text embeddings on our own engine (operator 2026-12-15: embedders on our engines, as Lemonade backends).
//! `tokenizer`: the SentencePiece ("llama") tokenizer rebuilt from a GGUF file's own vocabulary.
pub mod model;
pub mod tokenizer;

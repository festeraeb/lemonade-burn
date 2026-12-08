//! Shared by the model-backed tests: finding the model file and reading the llama.cpp reference fixture.
#![allow(dead_code)]

use std::path::PathBuf;

/// The Q4_K_M file named by `KIMI_LINEAR_GGUF`, or `None` after printing why the test is skipped.
pub fn model_path(test: &str) -> Option<PathBuf> {
    match std::env::var_os("KIMI_LINEAR_GGUF") {
        None => {
            eprintln!("SKIP {test}: KIMI_LINEAR_GGUF is not set (point it at the Kimi-Linear-48B-A3B Q4_K_M .gguf)");
            None
        }
        Some(p) => {
            let p = PathBuf::from(p);
            if p.is_file() {
                Some(p)
            } else {
                eprintln!("SKIP {test}: KIMI_LINEAR_GGUF={} is not a file", p.display());
                None
            }
        }
    }
}

pub struct RefPos {
    pub pos: usize,
    /// (token id, llama.cpp logit), largest first
    pub top: Vec<(u32, f32)>,
}

pub struct Fixture {
    pub tokens: Vec<u32>,
    pub positions: Vec<RefPos>,
}

/// `tests/fixtures/kimi_q4km_ref.txt`: `#` comments, `tokens ID ID ..`, then per reference position `pos N` followed by `ID LOGIT` lines.
pub fn fixture() -> Fixture {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/kimi_q4km_ref.txt");
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut f = Fixture { tokens: Vec::new(), positions: Vec::new() };
    for line in text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
        let mut it = line.split_whitespace();
        match it.next().unwrap() {
            "tokens" => f.tokens = it.map(|t| t.parse().unwrap()).collect(),
            "pos" => f.positions.push(RefPos { pos: it.next().unwrap().parse().unwrap(), top: Vec::new() }),
            id => {
                let logit: f32 = it.next().expect("logit").parse().unwrap();
                f.positions.last_mut().expect("`pos` line first").top.push((id.parse().unwrap(), logit));
            }
        }
    }
    assert!(!f.tokens.is_empty() && !f.positions.is_empty(), "empty fixture");
    f
}

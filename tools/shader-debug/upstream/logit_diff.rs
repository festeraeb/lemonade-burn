//! Logit diff: engine top-k next-token log-probabilities vs a reference
//! (llama.cpp `llama-server` on the SAME GGUF), with token strings.
//!
//! Tokens are taken from the reference's own `/tokenize`, so tokenizer bugs and
//! forward-pass bugs are reported separately (`shader_debug logit-diff` also
//! prints the engine tokenizer's ids for comparison when it has one).
//!
//! Reading the result: matching argmax with log-prob differences under ~0.1 is
//! normal quantisation noise between implementations (llama.cpp quantises the
//! activations to Q8 for K-quant dot products, the engine does not). A different
//! argmax, or differences of whole nats, is a bug.

use serde::Deserialize;

#[derive(Debug, Clone)]
pub struct Cand {
    pub id: u32,
    pub logprob: f32,
    pub text: String,
}

#[derive(Debug, Clone)]
pub struct TopK {
    pub source: String,
    pub cands: Vec<Cand>,
}

/// log-softmax of full logits, top-k by value.
pub fn topk_from_logits(source: &str, logits: &[f32], k: usize) -> TopK {
    let m = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let lse = m + logits.iter().map(|&l| ((l - m) as f64).exp()).sum::<f64>().ln() as f32;
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_unstable_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap_or(std::cmp::Ordering::Equal));
    TopK {
        source: source.into(),
        cands: idx.into_iter().take(k).map(|i| Cand { id: i as u32, logprob: logits[i] - lse, text: String::new() }).collect(),
    }
}

#[derive(Deserialize)]
struct TokResp {
    tokens: Vec<u32>,
}
#[derive(Deserialize)]
struct Prob {
    id: u32,
    token: String,
    logprob: f32,
}
#[derive(Deserialize)]
struct CompProb {
    top_logprobs: Vec<Prob>,
}
#[derive(Deserialize)]
struct CompResp {
    completion_probabilities: Vec<CompProb>,
}

/// Client for a llama-server reference (e.g. `llama-server -m X.gguf -ngl 0 --port 18977`).
pub struct LlamaServerRef {
    pub url: String,
    rt: tokio::runtime::Runtime,
    http: reqwest::Client,
}

impl LlamaServerRef {
    pub fn new(url: &str) -> Result<Self, String> {
        Ok(Self {
            url: url.trim_end_matches('/').into(),
            rt: tokio::runtime::Builder::new_current_thread().enable_all().build().map_err(|e| e.to_string())?,
            http: reqwest::Client::new(),
        })
    }

    fn post<T: for<'a> Deserialize<'a>>(&self, path: &str, body: serde_json::Value) -> Result<T, String> {
        self.rt.block_on(async {
            let r = self.http.post(format!("{}{}", self.url, path)).header("content-type", "application/json").body(body.to_string()).send().await.map_err(|e| format!("{path}: {e}"))?;
            let s = r.status();
            let t = r.text().await.map_err(|e| e.to_string())?;
            if !s.is_success() {
                return Err(format!("{path}: HTTP {s}: {t}"));
            }
            serde_json::from_str(&t).map_err(|e| format!("{path}: {e}: {}", &t[..t.len().min(300)]))
        })
    }

    /// Tokenize with the reference (BOS added as llama.cpp would for this model).
    pub fn tokenize(&self, text: &str) -> Result<Vec<u32>, String> {
        let r: TokResp = self.post("/tokenize", serde_json::json!({"content": text, "add_special": true}))?;
        Ok(r.tokens)
    }

    pub fn detokenize(&self, ids: &[u32]) -> Result<String, String> {
        #[derive(Deserialize)]
        struct D {
            content: String,
        }
        let r: D = self.post("/detokenize", serde_json::json!({"tokens": ids}))?;
        Ok(r.content)
    }

    /// Top-k log-probs of the next token after `tokens`, from raw logits
    /// (pre-sampling), greedy.
    pub fn next_topk(&self, tokens: &[u32], k: usize) -> Result<TopK, String> {
        let r: CompResp = self.post(
            "/completion",
            serde_json::json!({
                "prompt": tokens, "n_predict": 1, "n_probs": k, "temperature": 0.0,
                "post_sampling_probs": false, "cache_prompt": false, "samplers": []
            }),
        )?;
        let p = r.completion_probabilities.into_iter().next().ok_or("no completion_probabilities")?;
        Ok(TopK {
            source: format!("llama-server {}", self.url),
            cands: p.top_logprobs.into_iter().map(|c| Cand { id: c.id, logprob: c.logprob, text: c.token }).collect(),
        })
    }
}

#[derive(Debug)]
pub struct DiffReport {
    pub argmax_match: bool,
    pub overlap: usize,
    pub k: usize,
    /// max |logprob_engine - logprob_ref| over tokens present in both lists
    pub max_dlogprob: f32,
    pub lines: Vec<String>,
}

pub fn diff(engine: &TopK, reference: &TopK) -> DiffReport {
    let k = engine.cands.len().min(reference.cands.len());
    let ids_r: Vec<u32> = reference.cands.iter().map(|c| c.id).collect();
    let mut overlap = 0;
    let mut max_d = 0.0f32;
    for c in &engine.cands[..k] {
        if let Some(r) = reference.cands.iter().find(|r| r.id == c.id) {
            overlap += 1;
            max_d = max_d.max((c.logprob - r.logprob).abs());
        }
    }
    let mut lines = vec![format!("{:>4} | {:>8} {:>9} {:24} | {:>8} {:>9} {:24}", "rank", "ref id", "ref lp", "ref token", "eng id", "eng lp", "eng token")];
    for i in 0..k {
        let r = &reference.cands[i];
        let e = &engine.cands[i];
        let mark = if ids_r.contains(&e.id) { "" } else { "  <- not in ref top-k" };
        lines.push(format!("{:>4} | {:>8} {:>9.4} {:24} | {:>8} {:>9.4} {:24}{mark}", i, r.id, r.logprob, format!("{:?}", r.text), e.id, e.logprob, format!("{:?}", e.text)));
    }
    DiffReport { argmax_match: engine.cands.first().map(|c| c.id) == reference.cands.first().map(|c| c.id), overlap, k, max_dlogprob: max_d, lines }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn topk_logprobs_sum_to_one_over_full_vocab() {
        let logits = vec![1.0f32, 3.0, 2.0, -1.0];
        let t = topk_from_logits("x", &logits, 4);
        assert_eq!(t.cands[0].id, 1);
        let s: f32 = t.cands.iter().map(|c| c.logprob.exp()).sum();
        assert!((s - 1.0).abs() < 1e-5);
    }
}

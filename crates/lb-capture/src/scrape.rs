//! The NautiBurn routing scrape: which experts each token was routed to, one JSON file per
//! request phase. Moved here unchanged from `lb_lfm2::moe` (which re-exports it) so that
//! every model family writes the same files; NautiBurn's consumer ingests them as they are.

use serde::{Deserialize, Serialize};
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

/// Selected experts and their weights for one token.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Route {
    pub experts: Vec<usize>,
    pub weights: Vec<f32>,
    /// Raw router logit of every expert (`x W_r^T`, before the sigmoid and the bias), indexed by
    /// expert id. Empty when the route came from a device that only reads back the top-k.
    pub logits: Vec<f32>,
    /// Runners-up: the experts ranked `k+1 ..= 2k` by the score the router selects on
    /// (`sigmoid(logit) + bias`), best first. Empty when `logits` is.
    pub near: Vec<usize>,
}

// ---- NautiBurn routing scrape (schema_version 2; 1 when no v2 field is present) ----
//
// v2 adds optional per-row fields, so a v1 reader that ignores unknown fields still reads the
// ids, and a v1 file still parses here:
//   weights      each fired expert's weight in the expert sum (normalised), aligned with expert_ids
//   scores       each fired expert's raw router logit (before sigmoid and bias)
//   near_ids     runners-up, ranks k+1..2k by the selection score (sigmoid(logit) + bias)
//   near_scores  their raw router logits
// and file-level `score_kind` ("logit"), `gating` ("sigmoid") and `near_k`.

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Activation {
    pub layer: u32,
    pub token_pos: u32,
    pub expert_ids: Vec<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weights: Option<Vec<f32>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scores: Option<Vec<f32>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub near_ids: Option<Vec<u32>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub near_scores: Option<Vec<f32>>,
}

impl Activation {
    fn has_v2(&self) -> bool {
        self.weights.is_some() || self.scores.is_some() || self.near_ids.is_some()
    }
}

/// One scrape file, the format NautiBurn's consumer ingests
/// (`run-<epoch>-<seq>.json`, `schema_version` 1 or 2).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Scrape {
    pub schema_version: u32,
    pub model_id: String,
    pub request_id: String,
    pub class_id: String,
    pub source: String,
    pub phase: String,
    pub n_tokens: u32,
    pub dtype: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub score_kind: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gating: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub near_k: Option<u32>,
    pub token_ids: Vec<u32>,
    pub activations: Vec<Activation>,
}

/// Collects routes during a forward pass and writes a scrape file per request when
/// `NAUTIBURN_SCRAPE_DIR` is set (`NAUTIBURN_MODEL_ID`, `NAUTIBURN_CLASS_ID` optional).
pub struct Scraper {
    /// Where files go; `None` disables recording. Live: the server can point it elsewhere or
    /// switch it off between requests.
    dir: Mutex<Option<PathBuf>>,
    model_id: Mutex<String>,
    class_id: Mutex<String>,
    seq: AtomicU64,
    pending: Mutex<Vec<Activation>>,
    /// 2 (default): ids plus weights, logit scores and runners-up; 1: ids only, for an ingest
    /// that does not read v2 yet (`NAUTIBURN_SCRAPE_SCHEMA=1`).
    schema: std::sync::atomic::AtomicU32,
}

impl Scraper {
    pub fn from_env(default_model_id: &str) -> Self {
        Self::new(
            std::env::var_os("NAUTIBURN_SCRAPE_DIR").map(PathBuf::from),
            std::env::var("NAUTIBURN_MODEL_ID").unwrap_or_else(|_| default_model_id.to_string()),
            std::env::var("NAUTIBURN_CLASS_ID").unwrap_or_else(|_| "lb-lfm2".to_string()),
        )
    }

    pub fn new(dir: Option<PathBuf>, model_id: String, class_id: String) -> Self {
        let schema = if std::env::var("NAUTIBURN_SCRAPE_SCHEMA").is_ok_and(|v| v.trim() == "1") { 1 } else { 2 };
        Self { dir: Mutex::new(dir), model_id: Mutex::new(model_id), class_id: Mutex::new(class_id), seq: AtomicU64::new(0), pending: Mutex::new(Vec::new()), schema: std::sync::atomic::AtomicU32::new(schema) }
    }

    /// Scrape schema written: 1 (ids only) or 2.
    pub fn schema(&self) -> u32 {
        self.schema.load(Ordering::Relaxed)
    }

    pub fn set_schema(&self, v: u32) {
        self.schema.store(if v == 1 { 1 } else { 2 }, Ordering::Relaxed);
    }

    pub fn enabled(&self) -> bool {
        self.dir.lock().unwrap().is_some()
    }

    pub fn dir(&self) -> Option<PathBuf> {
        self.dir.lock().unwrap().clone()
    }

    /// Point the scraper at `dir` (`None` switches recording off). Takes effect at the next
    /// flush; activations already pending go to the new place.
    pub fn set_dir(&self, dir: Option<PathBuf>) {
        *self.dir.lock().unwrap() = dir;
    }

    pub fn model_id(&self) -> String {
        self.model_id.lock().unwrap().clone()
    }

    pub fn set_model_id(&self, id: String) {
        *self.model_id.lock().unwrap() = id;
    }

    pub fn class_id(&self) -> String {
        self.class_id.lock().unwrap().clone()
    }

    pub fn set_class_id(&self, id: String) {
        *self.class_id.lock().unwrap() = id;
    }

    pub fn record(&self, layer: usize, pos0: usize, routes: &[Route]) {
        if !self.enabled() {
            return;
        }
        let v2 = self.schema() >= 2;
        let mut p = self.pending.lock().unwrap();
        for (i, r) in routes.iter().enumerate() {
            let mut a = Activation {
                layer: layer as u32,
                token_pos: (pos0 + i) as u32,
                expert_ids: r.experts.iter().map(|&e| e as u32).collect(),
                ..Default::default()
            };
            if v2 {
                if r.weights.len() == r.experts.len() {
                    a.weights = Some(r.weights.clone());
                }
                if !r.logits.is_empty() && r.experts.iter().chain(&r.near).all(|&e| e < r.logits.len()) {
                    a.scores = Some(r.experts.iter().map(|&e| r.logits[e]).collect());
                    if !r.near.is_empty() {
                        a.near_ids = Some(r.near.iter().map(|&e| e as u32).collect());
                        a.near_scores = Some(r.near.iter().map(|&e| r.logits[e]).collect());
                    }
                }
            }
            p.push(a);
        }
    }

    /// Keep only the last activation of every (layer, position): a decoder that recomputes a position (a speculative draft that was
    /// rejected, then run again with the right token) records it twice, and the later pass is the one that produced the output.
    pub fn keep_last_per_position(&self) {
        let mut p = self.pending.lock().unwrap();
        let mut seen = std::collections::HashSet::new();
        let mut kept: Vec<Activation> = p.drain(..).rev().filter(|a| seen.insert((a.layer, a.token_pos))).collect();
        kept.reverse();
        *p = kept;
    }

    /// Take the recorded activations (also used by tests and by the histogram builder).
    pub fn take(&self) -> Vec<Activation> {
        std::mem::take(&mut *self.pending.lock().unwrap())
    }

    /// Write the pending activations as one scrape file; returns its path when enabled.
    pub fn flush(&self, phase: &str, token_ids: &[u32]) -> std::io::Result<Option<PathBuf>> {
        let acts = self.take();
        self.write(phase, token_ids, acts)
    }

    /// Write one request's pending activations as up to two correctly labelled files: the
    /// positions inside the prompt as `prefill` (`token_ids` = the prompt), and the later
    /// positions as `decode` (`token_ids` = prompt plus the generated tokens that were fed
    /// back, so every row's `token_pos` is below `n_tokens`). Returns the paths written.
    pub fn flush_request(&self, prompt: &[u32], generated: &[u32]) -> std::io::Result<Vec<PathBuf>> {
        let acts = self.take();
        let n_prompt = prompt.len() as u32;
        let (pre, dec): (Vec<Activation>, Vec<Activation>) = acts.into_iter().partition(|a| a.token_pos < n_prompt);
        let mut out = Vec::new();
        out.extend(self.write("prefill", prompt, pre)?);
        if let Some(n_total) = dec.iter().map(|a| a.token_pos as usize + 1).max() {
            let history: Vec<u32> = prompt.iter().chain(generated).copied().take(n_total).collect();
            out.extend(self.write("decode", &history, dec)?);
        }
        Ok(out)
    }

    fn write(&self, phase: &str, token_ids: &[u32], acts: Vec<Activation>) -> std::io::Result<Option<PathBuf>> {
        let Some(dir) = self.dir() else { return Ok(None) };
        if acts.is_empty() {
            return Ok(None);
        }
        let epoch = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs();
        self.write_at(epoch, dir, phase, token_ids, acts)
    }

    /// `write` with the clock given, so a test can pin the bytes of a file.
    fn write_at(&self, epoch: u64, dir: PathBuf, phase: &str, token_ids: &[u32], acts: Vec<Activation>) -> std::io::Result<Option<PathBuf>> {
        let seq = self.seq.fetch_add(1, Ordering::Relaxed);
        let v2 = acts.iter().any(Activation::has_v2);
        let near_k = acts.iter().filter_map(|a| a.near_ids.as_ref().map(|n| n.len() as u32)).max();
        let s = Scrape {
            schema_version: if v2 { 2 } else { 1 },
            score_kind: v2.then(|| "logit".to_string()),
            gating: v2.then(|| "sigmoid".to_string()),
            near_k,
            model_id: self.model_id(),
            request_id: format!("lb-lfm2-{epoch}-{seq}"),
            class_id: self.class_id(),
            source: "scrape".into(),
            phase: phase.into(),
            n_tokens: token_ids.len() as u32,
            dtype: "gguf".into(),
            token_ids: token_ids.to_vec(),
            activations: acts,
        };
        std::fs::create_dir_all(&dir)?;
        let path = dir.join(format!("run-{epoch}-{seq}.json"));
        let tmp = dir.join(format!(".run-{epoch}-{seq}.json.tmp"));
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(serde_json::to_string(&s)?.as_bytes())?;
        std::fs::rename(&tmp, &path)?;
        Ok(Some(path))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keep_last_per_position_drops_the_earlier_pass() {
        let s = Scraper::new(Some(std::env::temp_dir()), "m".into(), "c".into());
        let r = |e: usize| Route { experts: vec![e, e + 1], ..Default::default() };
        s.record(0, 5, &[r(1)]);
        s.record(1, 5, &[r(2)]);
        s.record(0, 5, &[r(7)]); // position 5 of layer 0 again (a rejected draft run once more)
        s.record(0, 6, &[r(3)]);
        s.keep_last_per_position();
        let a = s.take();
        let got: Vec<(u32, u32, Vec<u32>)> = a.iter().map(|x| (x.layer, x.token_pos, x.expert_ids.clone())).collect();
        assert_eq!(got, vec![(1, 5, vec![2, 3]), (0, 5, vec![7, 8]), (0, 6, vec![3, 4])]);
    }

    /// The bytes NautiBurn ingests. If this changes, the consumer's schema changed.
    #[test]
    fn scrape_file_bytes_are_pinned() {
        let dir = std::env::temp_dir().join(format!("lb-capture-scrape-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let s = Scraper::new(Some(dir.clone()), "m".into(), "c".into());
        s.set_schema(1); // the v1 file: ids only
        s.record(3, 5, &[Route { experts: vec![7, 2], weights: vec![0.75, 0.25], ..Default::default() }, Route { experts: vec![1], weights: vec![1.0], ..Default::default() }]);
        let acts = s.take();
        let path = s.write_at(1_700_000_000, dir.clone(), "prefill", &[10, 11, 12, 13, 14, 15, 16], acts).unwrap().unwrap();
        assert_eq!(path.file_name().unwrap().to_str().unwrap(), "run-1700000000-0.json");
        let got = std::fs::read_to_string(&path).unwrap();
        let want = concat!(
            r#"{"schema_version":1,"model_id":"m","request_id":"lb-lfm2-1700000000-0","class_id":"c","#,
            r#""source":"scrape","phase":"prefill","n_tokens":7,"dtype":"gguf","token_ids":[10,11,12,13,14,15,16],"#,
            r#""activations":[{"layer":3,"token_pos":5,"expert_ids":[7,2]},{"layer":3,"token_pos":6,"expert_ids":[1]}]}"#
        );
        assert_eq!(got, want);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The schema-2 bytes: weights always (when aligned), logit scores and runners-up when the route carries the logits.
    #[test]
    fn scrape_v2_file_bytes_are_pinned() {
        let dir = std::env::temp_dir().join(format!("lb-capture-scrape-v2-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let s = Scraper::new(Some(dir.clone()), "m".into(), "c".into());
        s.set_schema(2);
        s.record(3, 5, &[Route { experts: vec![1, 0], weights: vec![0.75, 0.25], logits: vec![0.5, 2.0, -1.0], near: vec![2] }]);
        let acts = s.take();
        let path = s.write_at(1_700_000_000, dir.clone(), "prefill", &[10, 11, 12, 13, 14, 15], acts).unwrap().unwrap();
        let got = std::fs::read_to_string(&path).unwrap();
        let want = concat!(
            r#"{"schema_version":2,"model_id":"m","request_id":"lb-lfm2-1700000000-0","class_id":"c","#,
            r#""source":"scrape","phase":"prefill","n_tokens":6,"dtype":"gguf","score_kind":"logit","gating":"sigmoid","near_k":1,"token_ids":[10,11,12,13,14,15],"#,
            r#""activations":[{"layer":3,"token_pos":5,"expert_ids":[1,0],"weights":[0.75,0.25],"scores":[2.0,0.5],"near_ids":[2],"near_scores":[-1.0]}]}"#
        );
        assert_eq!(got, want);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn nothing_is_written_when_off_or_empty() {
        let s = Scraper::new(None, "m".into(), "c".into());
        s.record(0, 0, &[Route { experts: vec![1], weights: vec![1.0], ..Default::default() }]);
        assert!(s.take().is_empty());
        assert!(s.flush("decode", &[1]).unwrap().is_none());
    }
}

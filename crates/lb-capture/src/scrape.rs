//! The NautiBurn routing scrape: which experts each token was routed to, one JSON file per
//! request phase. Moved here unchanged from `lb_lfm2::moe` (which re-exports it) so that
//! every model family writes the same files; NautiBurn's consumer ingests them as they are.
//!
//! Beside the scrape files of a request goes its request record (`run-<epoch>-<seq>-request.json`, kind
//! "request", schema 1): what was asked (the body as received, the caller, the prompt after the chat
//! template), the answer, the token counts and times, and the `request_id` of each scrape file written
//! for it. NautiBurn files it in its request log. On whenever the scrape is on;
//! `NAUTIBURN_SCRAPE_REQUESTS=0` switches it off, `NAUTIBURN_SCRAPE_REQUEST_MAX_BYTES` (default
//! 4194304) cuts body, prompt and answer, each. Headers that can hold a secret are never written.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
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
    /// `request_id` of each scrape file written since the last `take_written`.
    written: Mutex<Vec<String>>,
    /// Request records on (`NAUTIBURN_SCRAPE_REQUESTS`), and where body, prompt and answer are cut.
    requests: std::sync::atomic::AtomicBool,
    request_max_bytes: std::sync::atomic::AtomicUsize,
}

/// A request as the server received it, for its request record.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Asked {
    /// Unix seconds when the request arrived.
    pub received_unix: f64,
    pub endpoint: String,
    pub user_agent: Option<String>,
    /// Address the request came from.
    pub remote: Option<String>,
    /// Other request headers (any that can hold a secret are dropped when the record is written).
    pub headers: BTreeMap<String, String>,
    /// The request body as it was received.
    pub body: String,
    /// The text the model was given (after the chat template).
    pub prompt: String,
}

/// How a request went, for its request record.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Told {
    pub answer: String,
    pub n_prompt_tokens: usize,
    pub n_cached_tokens: usize,
    pub n_answer_tokens: usize,
    /// stop, length, or unfinished (the request ended without a full answer: client gone, error, panic).
    pub finish: String,
    pub ms_prompt: Option<f64>,
    pub ms_answer: Option<f64>,
}

/// True for a header that may carry a key, a login or a cookie.
pub fn secret_header(name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    ["auth", "key", "token", "secret", "cookie", "password", "credential", "session"].iter().any(|w| n.contains(w))
}

/// Where a serving process starts its file counter: 1000..=9999 times one million, from the process id and the clock.
/// File names are `run-<second>-<n>.json`. With every counter starting at 0, two engines that write into one folder
/// (one engine per card of a node, or several nodes pulled into one folder) could make the same name in the same
/// second: the later file replaced the earlier one, or the consumer took it for a file it had already loaded.
/// The name keeps its shape, and one process still counts upwards.
pub fn process_seq_base() -> u64 {
    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(0);
    seq_base_of(std::process::id() as u64, nanos)
}

fn seq_base_of(pid: u64, nanos: u64) -> u64 {
    let mix = (pid.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ nanos).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    ((mix >> 20) % 9000 + 1000) * 1_000_000
}

/// `text` cut at `max` bytes, on a character boundary.
fn cut(text: &str, max: usize) -> &str {
    if text.len() <= max {
        return text;
    }
    let mut at = max;
    while !text.is_char_boundary(at) {
        at -= 1;
    }
    &text[..at]
}

impl Scraper {
    /// The scraper of a serving process. Its file counter starts at a base of its own ([`process_seq_base`]); `new`
    /// starts at 0 (tests pin file names with it).
    pub fn from_env(default_model_id: &str) -> Self {
        let s = Self::new(
            std::env::var_os("NAUTIBURN_SCRAPE_DIR").map(PathBuf::from),
            std::env::var("NAUTIBURN_MODEL_ID").unwrap_or_else(|_| default_model_id.to_string()),
            std::env::var("NAUTIBURN_CLASS_ID").unwrap_or_else(|_| "lb-lfm2".to_string()),
        );
        s.seq.store(process_seq_base(), Ordering::Relaxed);
        s
    }

    /// The number the next file gets.
    pub fn next_seq(&self) -> u64 {
        self.seq.load(Ordering::Relaxed)
    }

    pub fn new(dir: Option<PathBuf>, model_id: String, class_id: String) -> Self {
        let schema = if std::env::var("NAUTIBURN_SCRAPE_SCHEMA").is_ok_and(|v| v.trim() == "1") { 1 } else { 2 };
        let requests = !std::env::var("NAUTIBURN_SCRAPE_REQUESTS").is_ok_and(|v| matches!(v.trim(), "0" | "off" | "false"));
        let max_bytes = std::env::var("NAUTIBURN_SCRAPE_REQUEST_MAX_BYTES").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(4 << 20).max(1024);
        Self {
            dir: Mutex::new(dir),
            model_id: Mutex::new(model_id),
            class_id: Mutex::new(class_id),
            seq: AtomicU64::new(0),
            pending: Mutex::new(Vec::new()),
            schema: std::sync::atomic::AtomicU32::new(schema),
            written: Mutex::new(Vec::new()),
            requests: std::sync::atomic::AtomicBool::new(requests),
            request_max_bytes: std::sync::atomic::AtomicUsize::new(max_bytes),
        }
    }

    /// Are request records written (the scrape is on and they were not switched off)?
    pub fn requests_on(&self) -> bool {
        self.enabled() && self.requests.load(Ordering::Relaxed)
    }

    pub fn set_requests(&self, on: bool, max_bytes: usize) {
        self.requests.store(on, Ordering::Relaxed);
        self.request_max_bytes.store(max_bytes.max(1024), Ordering::Relaxed);
    }

    /// The `request_id` of each scrape file written since the last call. The server takes them when a
    /// request ends, whether or not a record is written, so one request's files never count for the next.
    pub fn take_written(&self) -> Vec<String> {
        std::mem::take(&mut *self.written.lock().unwrap())
    }

    /// Write one request record beside the scrape files; `scrapes` are the ids `take_written` gave for
    /// this request. Returns the path, or `None` when request records are off.
    pub fn write_request(&self, asked: &Asked, told: &Told, scrapes: &[String]) -> std::io::Result<Option<PathBuf>> {
        if !self.requests_on() {
            return Ok(None);
        }
        let Some(dir) = self.dir() else { return Ok(None) };
        let epoch = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs();
        self.write_request_at(epoch, dir, asked, told, scrapes).map(Some)
    }

    /// `write_request` with the clock given, so a test can pin the bytes of a file.
    fn write_request_at(&self, epoch: u64, dir: PathBuf, asked: &Asked, told: &Told, scrapes: &[String]) -> std::io::Result<PathBuf> {
        let seq = self.seq.fetch_add(1, Ordering::Relaxed);
        let max = self.request_max_bytes.load(Ordering::Relaxed);
        let mut caller = serde_json::Map::new();
        if let Some(u) = &asked.user_agent {
            caller.insert("user_agent".into(), u.as_str().into());
        }
        if let Some(r) = &asked.remote {
            caller.insert("remote".into(), r.as_str().into());
        }
        let headers: serde_json::Map<String, serde_json::Value> =
            asked.headers.iter().filter(|(k, _)| !secret_header(k)).map(|(k, v)| (k.to_ascii_lowercase(), cut(v, 512).into())).collect();
        if !headers.is_empty() {
            caller.insert("headers".into(), headers.into());
        }
        let mut rec = serde_json::Map::new();
        let mut put = |k: &str, v: serde_json::Value| {
            rec.insert(k.to_string(), v);
        };
        put("kind", "request".into());
        put("schema_version", 1.into());
        put("request_id", format!("lb-req-{epoch}-{seq}").into());
        put("model_id", self.model_id().into());
        put("class_id", self.class_id().into());
        put("engine", "lemonade-burn".into());
        put("received_unix", asked.received_unix.into());
        put("endpoint", asked.endpoint.as_str().into());
        put("caller", caller.into());
        put("body", cut(&asked.body, max).into());
        put("body_bytes", asked.body.len().into());
        put("prompt", cut(&asked.prompt, max).into());
        if asked.prompt.len() > max {
            put("prompt_bytes", asked.prompt.len().into());
        }
        put("n_prompt_tokens", told.n_prompt_tokens.into());
        put("n_cached_tokens", told.n_cached_tokens.into());
        put("answer", cut(&told.answer, max).into());
        if told.answer.len() > max {
            put("answer_bytes", told.answer.len().into());
        }
        put("n_answer_tokens", told.n_answer_tokens.into());
        put("finish", told.finish.as_str().into());
        if let Some(ms) = told.ms_prompt.filter(|v| v.is_finite()) {
            put("ms_prompt", ms.into());
        }
        if let Some(ms) = told.ms_answer.filter(|v| v.is_finite()) {
            put("ms_answer", ms.into());
        }
        put("scrapes", scrapes.to_vec().into());
        std::fs::create_dir_all(&dir)?;
        let path = dir.join(format!("run-{epoch}-{seq}-request.json"));
        let tmp = dir.join(format!(".run-{epoch}-{seq}-request.json.tmp"));
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(serde_json::to_string(&serde_json::Value::Object(rec))?.as_bytes())?;
        std::fs::rename(&tmp, &path)?;
        Ok(path)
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
        // drafts checked behind the last token of the reply are nobody's tokens
        let end = prompt.len() + generated.len();
        let acts: Vec<Activation> = self.take().into_iter().filter(|a| (a.token_pos as usize) < end).collect();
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
        self.written.lock().unwrap().push(s.request_id);
        Ok(Some(path))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_serving_process_counts_its_files_from_a_base_of_its_own() {
        // every base keeps the name's shape: a number of 10 digits that leaves room for a million files below the next base
        let mut bases = std::collections::HashSet::new();
        for pid in 1..200u64 {
            for t in [0u64, 1, 1_797_960_908_123_456_789] {
                let b = seq_base_of(pid, t);
                assert!((1_000_000_000..=9_999_000_000).contains(&b) && b % 1_000_000 == 0, "{b}");
                bases.insert(b);
            }
        }
        // two engines started together (neighbouring process ids, the same clock) do not share a base
        assert_ne!(seq_base_of(4242, 1_797_960_908_000_000_000), seq_base_of(4243, 1_797_960_908_000_000_000));
        assert!(bases.len() > 500, "597 inputs gave only {} different bases", bases.len());
        // the serving constructor uses it, the plain one starts at 0
        assert!(Scraper::from_env("m").next_seq() >= 1_000_000_000);
        assert_eq!(Scraper::new(None, "m".into(), "c".into()).next_seq(), 0);
    }

    #[test]
    fn a_request_record_names_its_scrape_files_and_never_holds_a_secret_header() {
        let dir = std::env::temp_dir().join(format!("lb-capture-request-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let s = Scraper::new(Some(dir.clone()), "qwen4-35b-a3b".into(), "live-test".into());
        s.set_requests(true, 1024);
        let r = |e: usize| Route { experts: vec![e, e + 1], ..Default::default() };
        s.record(0, 0, &[r(1), r(2)]);
        s.record(0, 2, &[r(3)]);
        s.flush_request(&[5, 6], &[7]).unwrap();
        let scrapes = s.take_written();
        assert_eq!(scrapes.len(), 2, "one prefill and one decode file: {scrapes:?}");
        assert!(s.take_written().is_empty(), "taken once");
        let asked = Asked {
            received_unix: 1797910204.25,
            endpoint: "/v1/chat/completions".into(),
            user_agent: Some("forge/1".into()),
            remote: Some("192.168.4.10".into()),
            headers: [("X-Forge-Role", "coder"), ("Authorization", "Bearer abc"), ("x-api-key", "k")].into_iter().map(|(k, v)| (k.to_string(), v.to_string())).collect(),
            body: r#"{"messages":[{"role":"user","content":"why is the sky blue"}]}"#.into(),
            prompt: "é".repeat(600), // 1200 bytes: cut at 1024, on a character
        };
        let told = Told { answer: "Rayleigh scattering.".into(), n_prompt_tokens: 2, n_cached_tokens: 0, n_answer_tokens: 1, finish: "stop".into(), ms_prompt: Some(12.5), ms_answer: Some(f64::NAN) };
        let path = s.write_request_at(1797910204, dir.clone(), &asked, &told, &scrapes).unwrap();
        assert!(path.file_name().unwrap().to_str().unwrap().ends_with("-request.json"));
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(!text.contains("abc") && !text.contains("api-key"), "{text}");
        let v: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(v["kind"], "request");
        assert_eq!(v["schema_version"], 1);
        assert_eq!(v["request_id"], "lb-req-1797910204-2");
        assert_eq!(v["engine"], "lemonade-burn");
        assert_eq!(v["model_id"], "qwen4-35b-a3b");
        assert_eq!(v["class_id"], "live-test");
        assert_eq!(v["caller"], serde_json::json!({"user_agent": "forge/1", "remote": "192.168.4.10", "headers": {"x-forge-role": "coder"}}));
        assert_eq!(v["body"], asked.body.as_str());
        assert_eq!(v["body_bytes"], asked.body.len());
        assert_eq!(v["prompt"].as_str().unwrap().len(), 1024);
        assert_eq!(v["prompt_bytes"], 1200);
        assert_eq!(v["answer"], "Rayleigh scattering.");
        assert_eq!(v["finish"], "stop");
        assert_eq!(v["ms_prompt"], 12.5);
        assert!(v.get("ms_answer").is_none(), "a time that is not a number is left out");
        assert_eq!(v["scrapes"], serde_json::json!(scrapes));
        // the scrape reader skips the record: a folder of scrapes with records in it reads as before
        let n_scrapes = std::fs::read_dir(&dir).unwrap().filter_map(|e| serde_json::from_str::<Scrape>(&std::fs::read_to_string(e.ok()?.path()).ok()?).ok()).count();
        assert_eq!(n_scrapes, 2);
        // off: nothing is written
        s.set_requests(false, 1024);
        assert_eq!(s.write_request(&asked, &told, &[]).unwrap(), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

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

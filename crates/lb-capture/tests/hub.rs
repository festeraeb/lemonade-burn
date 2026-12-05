//! The hub against a plain re-computation: seeded rows, handed in as a prefill chunk plus
//! single decode tokens, with an abandoned pass and a pass handed in twice.

use lb_capture::st::{self, Data};
use lb_capture::{Hub, Positions, Scope, Spec, Tap};
use std::path::PathBuf;

struct Rng(u64);
impl Rng {
    fn f(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

const DIM: usize = 5;
const N_PROMPT: u32 = 7;
const N_GEN: u32 = 9;

fn row(layer: u32, pos: u32) -> Vec<f32> {
    let mut r = Rng(0x9E37_79B9_7F4A_7C15 ^ ((layer as u64) << 32 | pos as u64 + 1));
    (0..DIM).map(|_| r.f()).collect()
}

fn dir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("lb-capture-hub-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    d
}

/// Run one request through the hub the way a model would and return the kept rows of
/// `l_out-<layer>` with their positions, plus the metadata.
fn run(name: &str, positions: Positions, scope: Scope, layers: Vec<u32>) -> (Vec<st::Tensor>, Vec<(String, String)>) {
    let d = dir(name);
    let hub = Hub::new(Some(d.clone()), 1 << 20, "test-model", "test-arch");
    assert!(!hub.on());
    hub.arm(Spec { layers, taps: vec![Tap::LOut], positions, scope, tag: Some("t".into()) }, N_PROMPT, 0, None).unwrap();
    assert!(hub.on());
    for layer in 0..3u32 {
        if !hub.want(layer, Tap::LOut) {
            continue;
        }
        // An abandoned device prefill: garbage that must not reach the file.
        hub.put(layer, Tap::LOut, 0, DIM, &vec![9.0; DIM * N_PROMPT as usize]);
    }
    hub.rollback();
    for layer in 0..3u32 {
        if hub.want(layer, Tap::LOut) {
            let chunk: Vec<f32> = (0..N_PROMPT).flat_map(|p| row(layer, p)).collect();
            hub.put(layer, Tap::LOut, 0, DIM, &chunk);
        }
        assert!(!hub.want(layer, Tap::FfnOut));
        hub.put(layer, Tap::FfnOut, 0, DIM, &[1.0; DIM]); // not asked for: ignored
    }
    hub.commit();
    for pos in N_PROMPT..N_PROMPT + N_GEN {
        for layer in 0..3u32 {
            if hub.want(layer, Tap::LOut) {
                hub.put(layer, Tap::LOut, pos, DIM, &row(layer, pos));
                if pos == N_PROMPT + 2 {
                    hub.put(layer, Tap::LOut, pos, DIM, &row(layer, pos)); // the same token handed in twice
                }
            }
        }
        hub.commit();
    }
    let prompt: Vec<u32> = (100..100 + N_PROMPT).collect();
    let generated: Vec<u32> = (200..200 + N_GEN).collect();
    let w = hub.finish(&prompt, &generated).unwrap().unwrap();
    assert!(!hub.on());
    assert_eq!(w.n_tokens, (N_PROMPT + N_GEN) as usize);
    let out = st::read(&w.path).unwrap();
    assert_eq!(std::fs::metadata(&w.path).unwrap().len(), w.bytes);
    let _ = std::fs::remove_dir_all(&d);
    out
}

fn tensor<'a>(ts: &'a [st::Tensor], name: &str) -> &'a st::Tensor {
    ts.iter().find(|t| t.name == name).unwrap_or_else(|| panic!("no tensor {name}"))
}

fn u32s(t: &st::Tensor) -> Vec<u32> {
    match &t.data {
        Data::U32(v) => v.clone(),
        _ => panic!("{} is not U32", t.name),
    }
}

fn f32s(t: &st::Tensor) -> Vec<f32> {
    match &t.data {
        Data::F32(v) => v.clone(),
        _ => panic!("{} is not F32", t.name),
    }
}

fn expect(ts: &[st::Tensor], layer: u32, want_pos: &[u32]) {
    assert_eq!(u32s(tensor(ts, "positions")), want_pos);
    let t = tensor(ts, &format!("l_out-{layer}"));
    assert_eq!(t.shape, vec![want_pos.len(), DIM]);
    let want: Vec<f32> = want_pos.iter().flat_map(|&p| row(layer, p)).collect();
    assert_eq!(f32s(t), want);
}

#[test]
fn all_positions_every_layer() {
    let (ts, meta) = run("all", Positions::All, Scope::All, vec![]);
    let all: Vec<u32> = (0..N_PROMPT + N_GEN).collect();
    for layer in 0..3 {
        expect(&ts, layer, &all);
    }
    assert_eq!(u32s(tensor(&ts, "token_ids")).len(), (N_PROMPT + N_GEN) as usize);
    let get = |k: &str| meta.iter().find(|(a, _)| a == k).map(|(_, v)| v.as_str()).unwrap();
    assert_eq!(get("schema"), "lb-capture/1");
    assert_eq!(get("model_id"), "test-model");
    assert_eq!(get("n_prompt"), "7");
    assert_eq!(get("positions"), "\"all\"");
    assert_eq!(get("tag"), "t");
}

#[test]
fn chosen_layers_only() {
    let (ts, _) = run("layers", Positions::All, Scope::Prompt, vec![1]);
    expect(&ts, 1, &(0..N_PROMPT).collect::<Vec<_>>());
    assert!(ts.iter().all(|t| t.name != "l_out-0" && t.name != "l_out-2"));
}

#[test]
fn every_k_counts_from_the_start_of_the_scope() {
    let (ts, _) = run("every", Positions::Every(4), Scope::Generated, vec![2]);
    expect(&ts, 2, &[N_PROMPT, N_PROMPT + 4, N_PROMPT + 8]);
    let (ts, _) = run("every-all", Positions::Every(5), Scope::All, vec![0]);
    expect(&ts, 0, &[0, 5, 10, 15]);
}

#[test]
fn last_k() {
    let (ts, _) = run("last", Positions::Last(3), Scope::All, vec![0]);
    expect(&ts, 0, &[13, 14, 15]);
    let (ts, _) = run("last-prompt", Positions::Last(2), Scope::Prompt, vec![0]);
    expect(&ts, 0, &[5, 6]);
}

#[test]
fn mean_counts_each_position_once() {
    let (ts, meta) = run("mean", Positions::Mean, Scope::Generated, vec![1]);
    let t = tensor(&ts, "l_out-1");
    assert_eq!(t.shape, vec![1, DIM]);
    let mut want = vec![0f64; DIM];
    for p in N_PROMPT..N_PROMPT + N_GEN {
        for (a, b) in want.iter_mut().zip(row(1, p)) {
            *a += b as f64;
        }
    }
    let want: Vec<f32> = want.iter().map(|s| (s / N_GEN as f64) as f32).collect();
    assert_eq!(f32s(t), want);
    assert_eq!(u32s(tensor(&ts, "positions")), (N_PROMPT..N_PROMPT + N_GEN).collect::<Vec<_>>());
    let rows = &meta.iter().find(|(a, _)| a == "rows").unwrap().1;
    assert_eq!(rows, "{\"l_out-1\":9}");
}

#[test]
fn routes_and_derived_flag() {
    let d = dir("routes");
    let hub = Hub::new(Some(d.clone()), 1 << 20, "m", "a");
    let spec = Spec { layers: vec![4], taps: vec![Tap::MoeTopk, Tap::MoeWeights, Tap::AttnOut], positions: Positions::All, scope: Scope::All, tag: None };
    hub.arm(spec, 2, 0, None).unwrap();
    hub.routes(4, 0, &[7, 2], &[0.75, 0.25]);
    hub.routes(4, 1, &[1, 3], &[0.5, 0.5]);
    hub.routes(5, 1, &[9, 9], &[0.5, 0.5]); // layer not asked for
    hub.put(4, Tap::AttnOut, 0, 2, &[1.0, 2.0, 3.0, 4.0]);
    hub.mark_derived(Tap::AttnOut);
    let w = hub.finish(&[1, 2], &[]).unwrap().unwrap();
    let (ts, meta) = st::read(&w.path).unwrap();
    assert_eq!(u32s(tensor(&ts, "ffn_moe_topk-4")), vec![7, 2, 1, 3]);
    assert_eq!(tensor(&ts, "ffn_moe_topk-4").shape, vec![2, 2]);
    assert_eq!(f32s(tensor(&ts, "ffn_moe_weights-4")), vec![0.75, 0.25, 0.5, 0.5]);
    assert_eq!(meta.iter().find(|(a, _)| a == "derived").unwrap().1, "attn_out");
    assert!(ts.iter().all(|t| !t.name.ends_with("-5")));
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn refusals() {
    let d = dir("refuse");
    let spec = |positions| Spec { layers: vec![], taps: vec![Tap::LOut], positions, scope: Scope::All, tag: None };
    // Off: no directory.
    let off = Hub::new(None, 100, "m", "a");
    assert!(off.arm(spec(Positions::All), 0, 0, None).unwrap_err().contains("LB_CAPTURE_DIR"));
    assert!(!off.on());
    assert!(off.finish(&[], &[]).unwrap().is_none());
    let hub = Hub::new(Some(d.clone()), 100, "m", "a");
    // Same directory as the routing scrape.
    assert!(hub.arm(spec(Positions::All), 0, 0, Some(&d)).unwrap_err().contains("scrape"));
    // Estimate over the limit, before anything runs.
    let e = spec(Positions::All).estimate(24, 1000, |_| 2048);
    assert_eq!(e, 24 * 2048 * 1000);
    assert!(hub.arm(spec(Positions::All), 0, e, None).unwrap_err().contains("over the limit"));
    assert_eq!(spec(Positions::Every(16)).estimate(2, 100, |_| 10), 2 * 10 * 7);
    assert_eq!(spec(Positions::Last(4)).estimate(2, 100, |_| 10), 80);
    assert_eq!(spec(Positions::Mean).estimate(2, 100, |_| 10), 20);
    // Bad specs.
    assert!(hub.arm(spec(Positions::Every(0)), 0, 0, None).is_err());
    assert!(hub.arm(Spec { taps: vec![], ..spec(Positions::All) }, 0, 0, None).is_err());
    assert!(hub.arm(Spec { taps: vec![Tap::MoeTopk], ..spec(Positions::Mean) }, 0, 0, None).is_err());
    assert!(!hub.on());
    // Armed twice.
    hub.arm(spec(Positions::All), 0, 0, None).unwrap();
    assert!(hub.arm(spec(Positions::All), 0, 0, None).unwrap_err().contains("already"));
    // Collected nothing: an error, not an empty file.
    assert!(hub.finish(&[1], &[]).unwrap_err().contains("no rows"));
    // Grew past the limit while running: an error and no file.
    hub.arm(spec(Positions::All), 0, 0, None).unwrap();
    hub.put(0, Tap::LOut, 0, 60, &vec![0.0; 120]);
    assert!(hub.finish(&[1, 2], &[]).unwrap_err().contains("past the limit"));
    // A ragged row is reported.
    hub.arm(spec(Positions::All), 0, 0, None).unwrap();
    hub.put(0, Tap::LOut, 0, 4, &[0.0; 6]);
    assert!(hub.finish(&[1], &[]).unwrap_err().contains("whole number of rows"));
    assert!(!d.exists() || std::fs::read_dir(&d).unwrap().next().is_none());
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn spec_reads_from_a_request_body() {
    let s: Spec = serde_json::from_str(r#"{"layers":[4,8],"taps":["l_out","ffn_moe_topk"],"positions":{"every":16},"scope":"generated"}"#).unwrap();
    assert_eq!(s.layers, vec![4, 8]);
    assert_eq!(s.taps, vec![Tap::LOut, Tap::MoeTopk]);
    assert_eq!(s.positions, Positions::Every(16));
    assert_eq!(s.scope, Scope::Generated);
    let s: Spec = serde_json::from_str(r#"{"taps":["ffn_out"],"positions":"mean"}"#).unwrap();
    assert_eq!((s.positions, s.scope, s.layers.len()), (Positions::Mean, Scope::All, 0));
    assert!(serde_json::from_str::<Spec>(r#"{"taps":["kqv_out"],"positions":"all"}"#).is_err());
    assert!(serde_json::from_str::<Spec>(r#"{"taps":["l_out"],"positions":"all","layer":[1]}"#).is_err());
}

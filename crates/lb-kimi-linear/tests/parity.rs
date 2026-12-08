//! CPU path against llama.cpp reference log-probabilities stored in `tests/fixtures/kimi_q4km_ref.txt` (4 positions, top-32 each; no weights).
//! `#[ignore]`: needs the Q4_K_M file.
//!
//!   KIMI_LINEAR_GGUF=/path/to/...Q4_K_M.gguf RAYON_NUM_THREADS=16 nice -n 10 cargo test --release -p lb-kimi-linear --test parity -- --ignored --nocapture
mod common;

use lb_gguf::GgufSet;
use lb_kimi_linear::{argmax, Model};

/// llama.cpp and this path differ by f32 summation order, activation handling and (here) a different llama.cpp build, so the values are
/// compared with bounds, not bit for bit. The bounds are wide against what is measured (see docs/KIMI_LINEAR.md) and narrow against a wrong
/// layer, a wrong expert route or a broken state, which move logits by many units. First run (t440, 2026-12-08): max 0.41, mean 0.079-0.135.
const MAX_ABS_TOP: f32 = 1.0;
const MEAN_ABS_TOP: f32 = 0.3;
/// a top-1 mismatch is tolerated only where llama.cpp's own margin between its top two is below this
const NEAR_TIE: f32 = 0.5;

#[test]
#[ignore = "needs KIMI_LINEAR_GGUF (the Q4_K_M file); about 10 minutes on a loaded CPU"]
fn cpu_logits_match_llama_cpp_fixture() {
    let Some(path) = common::model_path("cpu_logits_match_llama_cpp_fixture") else { return };
    let fx = common::fixture();
    let g = GgufSet::open(&path).expect("open gguf");
    let m = Model::load(&g).expect("load model");
    let mut st = m.new_state();
    let last = fx.positions.iter().map(|p| p.pos).max().unwrap();
    assert!(last < fx.tokens.len());
    let mut checked = 0;
    for (i, &t) in fx.tokens.iter().enumerate().take(last + 1) {
        let rp = fx.positions.iter().find(|p| p.pos == i);
        let logits = m.forward(&mut st, t, rp.is_some(), None);
        let Some(rp) = rp else { continue };
        let l = logits.expect("logits");
        // the fixture holds log-softmax values; ours is the same transform of our logits over the whole vocabulary
        let mx = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
        let lse = mx + l.iter().map(|&x| (x as f64 - mx).exp()).sum::<f64>().ln();
        let (mut maxd, mut sumd) = (0f32, 0f32);
        for &(id, r) in &rp.top {
            let d = ((l[id as usize] as f64 - lse) as f32 - r).abs();
            maxd = maxd.max(d);
            sumd += d;
        }
        let mean = sumd / rp.top.len() as f32;
        let (ref_top, ref_second) = (rp.top[0], rp.top[1]);
        let ours = argmax(&l) as u32;
        eprintln!("pos {i}: ref top-1 {} (logprob {:.3}), ours {ours} ({:.3}); over the top-{} max |dlogprob| {maxd:.3} mean {mean:.3}", ref_top.0, ref_top.1, l[ours as usize] as f64 - lse, rp.top.len());
        assert!(maxd <= MAX_ABS_TOP, "pos {i}: max |dlogprob| over the reference top-k {maxd} > {MAX_ABS_TOP}");
        assert!(mean <= MEAN_ABS_TOP, "pos {i}: mean |dlogprob| {mean} > {MEAN_ABS_TOP}");
        if ours != ref_top.0 {
            assert!(ref_top.1 - ref_second.1 < NEAR_TIE, "pos {i}: top-1 {ours} != llama.cpp {} and its margin {} is not a near tie", ref_top.0, ref_top.1 - ref_second.1);
        }
        checked += 1;
    }
    assert_eq!(checked, fx.positions.len());
}

//! Device forward (CUDA or wgpu) against the CPU path on the fixture tokens. `#[ignore]`: needs the Q4_K_M file AND a free GPU, so it is
//! never part of the plain test run and has to be started by hand on a card nobody else holds (check `nvidia-smi` and Buzz #ops first).
//!
//!   KIMI_LINEAR_GGUF=/path/to/...Q4_K_M.gguf KIMI_LINEAR_DEVICE=cuda:0 RAYON_NUM_THREADS=16 \
//!     cargo test --release -p lb-kimi-linear --features cuda --test device_parity -- --ignored --nocapture
//!
//! `KIMI_LINEAR_DEVICE` is `cuda:N`, `wgpu:SPEC` or unset (`Gpu::open()` defaults). `KIMI_LINEAR_EXPERT_MB` / `KIMI_LINEAR_RING_MB`
//! (default 11000 / 1500, as in kimi-gpu-check) size the expert memory; lower them for a smaller card.
#![cfg(feature = "gpu")]
mod common;

use lb_gguf::GgufSet;
use lb_kimi_linear::dev::{open_device, DevModel};
use lb_kimi_linear::{argmax, Model};

fn env_usize(k: &str, d: usize) -> usize {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

#[test]
#[ignore = "needs KIMI_LINEAR_GGUF and a free GPU (not run on shared cards)"]
fn device_matches_cpu_on_fixture_tokens() {
    let Some(path) = common::model_path("device_matches_cpu_on_fixture_tokens") else { return };
    // the device keeps the MLA cache in f32; the CPU path rounds it to f16 unless told otherwise (see dev.rs)
    std::env::set_var("LB_KIMI_KV16", "0");
    let fx = common::fixture();
    let g = GgufSet::open(&path).expect("open gguf");
    let m = Model::load(&g).expect("load model");
    let n = fx.positions.iter().map(|p| p.pos).max().unwrap() + 1;
    let toks = &fx.tokens[..n];

    let mut st = m.new_state();
    let cpu: Vec<Vec<f32>> = toks.iter().enumerate().map(|(i, &t)| m.forward(&mut st, t, true, None).unwrap_or_else(|| panic!("cpu logits {i}"))).collect();

    let gpu = match open_device(&std::env::var("KIMI_LINEAR_DEVICE").unwrap_or_default()) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("SKIP device_matches_cpu_on_fixture_tokens: no usable device ({e})");
            return;
        }
    };
    let mut dm = DevModel::new(&m, gpu, 256, env_usize("KIMI_LINEAR_EXPERT_MB", 11000), env_usize("KIMI_LINEAR_RING_MB", 1500), None).expect("device model");
    let (mut agree, mut maxd, mut sumd, mut cnt) = (0usize, 0f32, 0f64, 0usize);
    for (i, &t) in toks.iter().enumerate() {
        let l = dm.forward(t, i, true).expect("device forward");
        if argmax(&l) == argmax(&cpu[i]) {
            agree += 1;
        }
        for (a, b) in l.iter().zip(&cpu[i]) {
            let d = (a - b).abs();
            maxd = maxd.max(d);
            sumd += d as f64;
            cnt += 1;
        }
    }
    let mean = sumd / cnt as f64;
    eprintln!("device vs CPU over {n} positions: top-1 {agree}/{n}, max |d| {maxd:.4}, mean |d| {mean:.5}");
    // Bounds taken from docs/KIMI_LINEAR.md ("device path parity": 932/932 top-1, max 2e-4, mean < 5e-6 against the CPU path with an f32 cache,
    // measured on the Q8_0 file). They are loosened ~100x for float noise and NOT yet confirmed on the Q4_K_M file: this test has not been run.
    assert_eq!(agree, n, "top-1 agreement {agree}/{n}");
    assert!(maxd < 0.1, "max |dlogit| {maxd}");
    assert!(mean < 1e-3, "mean |dlogit| {mean}");
}

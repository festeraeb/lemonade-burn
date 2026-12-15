//! Embed token-id cases with the Burn model and print one JSON line per case, plus timing on stderr.
//!   cargo run --release -p lb-embed --features cuda --example embed_ids -- MODEL.gguf CASES.json cuda:0 [N] [BATCH (0 = one at a time)] [REPEAT]
//! CASES.json: {"cases": [{"text": "...", "ids": [2, ..., 1]}]} (tests/fixtures/spm_cases.json has this shape).
use burn::tensor::{Device, DeviceKind};
use lb_embed::model::EmbedModel;
use std::path::Path;
use std::time::Instant;

fn device(spec: &str) -> Device {
    match spec {
        s if s.starts_with("cuda") => {
            #[cfg(feature = "cuda")]
            {
                return Device::cuda(s.split(':').nth(1).and_then(|i| i.parse::<usize>().ok()).unwrap_or(0));
            }
            #[cfg(not(feature = "cuda"))]
            panic!("built without the cuda feature")
        }
        s if s.starts_with("wgpu") => {
            #[cfg(feature = "wgpu")]
            {
                return Device::wgpu(DeviceKind::DiscreteGpu(s.split(':').nth(1).and_then(|i| i.parse().ok()).unwrap_or(0)));
            }
            #[cfg(not(feature = "wgpu"))]
            panic!("built without the wgpu feature")
        }
        _ => Device::default(),
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let dev = device(a.get(3).map(String::as_str).unwrap_or("cpu"));
    let t0 = Instant::now();
    let m = EmbedModel::load(Path::new(&a[1]), &dev).expect("load");
    eprintln!("loaded in {:.1} s", t0.elapsed().as_secs_f64());
    let fx: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&a[2]).expect("cases")).expect("json");
    let cases = fx["cases"].as_array().expect("cases array");
    let n = a.get(4).and_then(|s| s.parse().ok()).unwrap_or(cases.len()).min(cases.len());
    let batch: usize = a.get(5).and_then(|s| s.parse().ok()).unwrap_or(0);
    let repeat: usize = a.get(6).and_then(|s| s.parse().ok()).unwrap_or(1).max(1);
    for pass in 0..repeat {
    let quiet = pass + 1 < repeat;
    let (mut tokens, t1) = (0usize, Instant::now());
    let all: Vec<(serde_json::Value, Vec<u32>)> = cases[..n].iter().map(|c| (c["text"].clone(), c["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect())).collect();
    if batch == 0 {
        for (t, ids) in &all {
            tokens += ids.len();
            let v = m.embed(ids).expect("embed");
            if !quiet { println!("{}", serde_json::json!({"text": t, "vec": v})); }
        }
    } else {
        for chunk in all.chunks(batch) {
            let seqs: Vec<Vec<u32>> = chunk.iter().map(|c| c.1.clone()).collect();
            tokens += seqs.iter().map(|s| s.len()).sum::<usize>();
            for ((t, _), v) in chunk.iter().zip(m.embed_batch(&seqs, 64).expect("embed_batch")) {
                if !quiet { println!("{}", serde_json::json!({"text": t, "vec": v})); }
            }
        }
    }
    let s = t1.elapsed().as_secs_f64();
    eprintln!("pass {}: {n} texts, {tokens} tokens in {s:.2} s: {:.0} tokens/s", pass + 1, tokens as f64 / s);
    }
}

//! Compares pictures and tower with values dumped from llama.cpp (`mm-dump`, see docs/QWEN4-PICTURES.md).
//!
//! `vision-check MMPROJ PICTURE [DUMP]`: DUMP.rgb (decoded), DUMP.pix (resized, normalized), DUMP.emb (tower). With `--same-pixels` the tower
//! gets the reference's decoded pixels, so a JPEG decoder's rounding does not count. Device: LB_VISION_CUDA_DEVICE=N (feature cuda), LB_VISION_WGPU_DEVICE=bus:0000:da:00.0 (feature vulkan), else the
//! processors. LB_VISION_KEEP=0: weights from the file for every picture.
use lb_vision::{Limits, Picture, Prepared, Tower, TowerOpts};
use std::time::Instant;

fn floats(p: &str) -> Option<Vec<f32>> {
    Some(std::fs::read(p).ok()?.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect())
}

/// largest difference, root mean square of the difference over that of the reference, smallest cosine of a row
fn compare(name: &str, a: &[f32], r: &[f32], row: usize) {
    assert_eq!(a.len(), r.len(), "{name}: {} values against {}", a.len(), r.len());
    let (mut mx, mut dd, mut rr, mut worst, mut big) = (0f32, 0f64, 0f64, 1f64, 0f32);
    for (x, y) in a.chunks(row).zip(r.chunks(row)) {
        let (mut xy, mut xx, mut yy) = (0f64, 0f64, 0f64);
        for (&x, &y) in x.iter().zip(y) {
            mx = mx.max((x - y).abs());
            big = big.max(y.abs());
            dd += ((x - y) as f64).powi(2);
            xy += x as f64 * y as f64;
            xx += (x as f64).powi(2);
            yy += (y as f64).powi(2);
        }
        rr += yy;
        worst = worst.min(xy / (xx * yy).sqrt().max(1e-300));
    }
    let same = a.iter().zip(r).filter(|(a, b)| a.to_bits() == b.to_bits()).count();
    println!("{name}: {} values, {same} bit-equal, largest difference {mx:.3e} (largest value {big:.3}), relative (rms) {:.3e}, smallest row cosine {worst:.9}", a.len(), (dd / rr).sqrt());
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).filter(|a| !a.starts_with("--")).collect();
    let same = std::env::args().any(|a| a == "--same-pixels");
    let (mm, file) = (&a[0], &a[1]);
    #[allow(unused_mut)]
    let mut dev = burn::tensor::Device::flex();
    #[cfg(feature = "cuda")]
    if let Some(n) = std::env::var("LB_VISION_CUDA_DEVICE").ok().and_then(|v| v.parse::<usize>().ok()) {
        dev = burn::tensor::Device::cuda(n);
    }
    #[cfg(feature = "vulkan")]
    if let Ok(spec) = std::env::var("LB_VISION_WGPU_DEVICE") {
        dev = lb_vision::vulkan_card(&spec).unwrap_or_else(|e| panic!("{e}"));
    }
    let t0 = Instant::now();
    let opts = TowerOpts { keep: std::env::var("LB_VISION_KEEP").as_deref() != Ok("0"), score_bytes: std::env::var("LB_VISION_SCORE_MB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(256) << 20, double: std::env::args().any(|a| a == "--double"), half_pixels: std::env::args().any(|a| a == "--half-pixels"), ..Default::default() };
    let t = Tower::open(std::path::Path::new(mm), dev, opts.clone()).unwrap_or_else(|e| panic!("{e}"));
    println!("tower {} blocks of {}, open {:.2} s, weights {} MB, kept {}, on {:?}", t.n_blocks, t.width, t0.elapsed().as_secs_f64(), t.weight_bytes() >> 20, opts.keep, t.device());
    let t0 = Instant::now();
    let mut p = Picture::decode(&std::fs::read(file).unwrap(), Limits::default()).unwrap_or_else(|e| panic!("{e}"));
    println!("decoded {} x {} in {:.3} s", p.w, p.h, t0.elapsed().as_secs_f64());
    if let Some(r) = a.get(2).and_then(|d| std::fs::read(format!("{d}.rgb")).ok()) {
        assert_eq!(r.len(), p.rgb.len(), "decoded sizes differ");
        let d = r.iter().zip(&p.rgb).map(|(a, b)| a.abs_diff(*b));
        println!("decoded pixels: {} of {} equal, largest difference {} of 255", d.clone().filter(|&d| d == 0).count(), r.len(), d.max().unwrap());
        if same {
            p.rgb = r;
        }
    }
    let t0 = Instant::now();
    let q = Prepared::new(&p, t.rule());
    println!("resized to {} x {}, {} x {} tokens, in {:.3} s", q.w, q.h, q.nx, q.ny, t0.elapsed().as_secs_f64());
    if let Some(r) = a.get(2).and_then(|d| floats(&format!("{d}.pix"))) {
        let v: Vec<f32> = (0..q.pixels.len()).map(|i| t.normalize(q.pixels.at(i), i % 3)).collect();
        compare("pixels for the tower", &v, &r, q.w * 3);
    }
    // STEPS=PREFIX: the values between the steps against PREFIX.<name>
    if let Ok(d) = std::env::var("STEPS") {
        t.embed_traced(&q, Some(&mut |n, v| {
            if let Some(r) = floats(&format!("{d}.{n}")) {
                compare(n, &v, &r, t.width);
            }
        }))
        .unwrap_or_else(|e| panic!("{e}"));
    }
    let mut e = Vec::new();
    for _ in 0..std::env::var("RUNS").ok().and_then(|v| v.parse().ok()).unwrap_or(1) {
        let t0 = Instant::now();
        e = t.embed(&q).unwrap_or_else(|e| panic!("{e}"));
        println!("tower {:.2} s", t0.elapsed().as_secs_f64());
    }
    if let Some(m) = t.device().memory_pool_usage() {
        println!("device memory: {m:?}");
    }
    if let Some(r) = a.get(2).and_then(|d| floats(&format!("{d}.emb"))) {
        compare("tower", &e, &r, t.out_dim);
    }
    if let Ok(o) = std::env::var("OUT") {
        std::fs::write(&o, e.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    }
}

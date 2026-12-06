//! `lb_q4_gpu::lowq` (Q3_K, Q2_K, IQ4_NL matvec at file density) against `lb_gguf` dequantisation.
//! 1. `synthetic_*`: seeded random valid blocks, no model file needed.
//! 2. `real_tensors`: `LOWQ_MODELS=path1:path2:...` (GGUF files, first shard for split files). For each file and each of the three
//!    types, the largest tensor of that type is checked on up to 512 rows and then timed on up to 1 GiB of its rows.
//!    Without `LOWQ_MODELS` the test is skipped.
//! Run: `CUDA_VISIBLE_DEVICES=<uuid> LB_CUDA_DEVICE=0 cargo test --release --features cuda -p lb-q4-gpu --test lowq_matvec -- --nocapture`.
use lb_gguf::{GgmlType, GgufSet, QuantMat};
use lb_q4_gpu::lowq::{qmv, tables, LowqMat};
use lb_q4_gpu::Gpu;
use std::path::Path;
use std::time::Instant;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unit(&mut self) -> f32 {
        ((self.next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

fn f16_bits(v: f32) -> u16 {
    // finite f16 from a small f32 (round to nearest via f32 bits; magnitudes kept in 2^-8 .. 2^2)
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let e = ((b >> 23) & 255) as i32 - 127 + 15;
    let m = ((b >> 13) & 0x3ff) as u16;
    assert!(e > 0 && e < 31);
    sign | ((e as u16) << 10) | m
}

/// Random valid bytes for `rows` rows of `cols`: quants/scales random, f16 fields finite.
fn synth(ty: GgmlType, rows: usize, cols: usize, rng: &mut Rng) -> Vec<u8> {
    let (_, bsz) = ty.block().unwrap();
    let nb = rows * cols / ty.block().unwrap().0;
    let mut v = vec![0u8; nb * bsz];
    for b in v.chunks_mut(bsz) {
        for x in b.iter_mut() {
            *x = rng.next() as u8;
        }
        // f16 fields: Q3_K d @108; Q2_K d,dmin @80,82; IQ4_NL d @0
        let fields: &[usize] = match ty {
            GgmlType::Q3K => &[108],
            GgmlType::Q2K => &[80, 82],
            _ => &[0],
        };
        for &o in fields {
            let h = f16_bits(rng.unit().abs() * 0.5 + 0.004);
            b[o..o + 2].copy_from_slice(&h.to_le_bytes());
        }
    }
    v
}

/// Returns (max |diff|, max diff / sum|w x|).
fn check(gpu: &Gpu, tab: &cubecl::server::Handle, ty: GgmlType, rows: usize, cols: usize, bytes: &[u8], rng: &mut Rng) -> (f64, f64) {
    let m = LowqMat::upload(gpu, ty, rows, cols, bytes).unwrap();
    let x: Vec<f32> = (0..cols).map(|_| rng.unit() * 3.0).collect();
    let xh = gpu.upload_f32(&x);
    let out = gpu.upload_f32(&vec![0f32; rows]);
    qmv(gpu, tab, &m, &xh, cols, 0, &out, rows, 0);
    let got = gpu.read_all(vec![(out, rows)]).unwrap().remove(0);
    let cpu = QuantMat::new(ty, rows, cols, bytes);
    let mut buf = vec![0f32; cols];
    let (mut worst, mut worst_rel) = (0f64, 0f64);
    for r in 0..rows {
        cpu.dequant_row(r, &mut buf);
        let (mut want, mut mag) = (0f64, 0f64);
        for (a, b) in buf.iter().zip(&x) {
            want += *a as f64 * *b as f64;
            mag += (*a as f64 * *b as f64).abs();
        }
        let d = (got[r] as f64 - want).abs();
        worst = worst.max(d);
        worst_rel = worst_rel.max(d / mag.max(1e-30));
    }
    (worst, worst_rel)
}


fn synthetic(ty: GgmlType) {
    let gpu = Gpu::open().expect("device");
    let tab = tables(&gpu);
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15 ^ ty.block().unwrap().1 as u64);
    // IQ4_NL rows are 18 * cols/32 bytes: cols = 32 * odd gives rows not on a 4-byte boundary (18 * odd = 2 mod 4)
    // Q2_K/Q3_K rows are 84/110 * cols/256 bytes: 110 is 2 mod 4, so odd cols/256 misaligns every other row.
    let shapes: &[(usize, usize)] = &[(1, 256), (5, 256), (7, 512), (13, 768), (33, 2048), (130, 1024 + 256), (9, 32), (6, 96), (17, 800), (3, 8192)];
    for &(rows, cols) in shapes {
        if cols % ty.block().unwrap().0 != 0 {
            continue;
        }
        let bytes = synth(ty, rows, cols, &mut rng);
        let (d, rel) = check(&gpu, &tab, ty, rows, cols, &bytes, &mut rng);
        println!("{} synthetic {rows} x {cols}: max |diff| {d:.3e}, max diff / sum|w x| {rel:.3e}", ty.name());
        assert!(rel < 1e-5, "{} {rows}x{cols}: {rel}", ty.name());
    }
}

#[test]
fn synthetic_q3_k() {
    synthetic(GgmlType::Q3K)
}
#[test]
fn synthetic_q2_k() {
    synthetic(GgmlType::Q2K)
}
#[test]
fn synthetic_iq4_nl() {
    synthetic(GgmlType::IQ4NL)
}

#[test]
fn real_tensors() {
    let Ok(list) = std::env::var("LOWQ_MODELS") else { eprintln!("LOWQ_MODELS not set, skipped"); return };
    let gpu = Gpu::open().expect("device");
    let tab = tables(&gpu);
    let mut rng = Rng(0x1234_5678_9abc_def1);
    for p in list.split(':').filter(|s| !s.is_empty()) {
        let g = GgufSet::open(Path::new(p)).unwrap();
        for ty in [GgmlType::Q3K, GgmlType::Q2K, GgmlType::IQ4NL] {
            let Some((f, t)) = g.tensors().filter(|(_, t)| t.ty == ty && t.dims[0] % 32 == 0).max_by_key(|(_, t)| t.n_elems()) else {
                println!("{p}: no {} tensor", ty.name());
                continue;
            };
            let cols = t.dims[0];
            let total_rows = t.n_elems() / cols;
            let all = QuantMat::new(t.ty, total_rows, cols, f.tensor_bytes(t));
            let rb = all.row_bytes();
            // accuracy: up to 512 rows from the middle of the tensor
            let nr = total_rows.min(512);
            let r0 = (total_rows - nr) / 2;
            let (d, rel) = check(&gpu, &tab, ty, nr, cols, &all.bytes[r0 * rb..(r0 + nr) * rb], &mut rng);
            println!("{} [{}] {}: rows {r0}..{} x {cols}: max |diff| {d:.3e}, max diff / sum|w x| {rel:.3e}", ty.name(), p.rsplit('/').next().unwrap(), t.name, r0 + nr);
            assert!(rel < 1e-5, "{}: {rel}", t.name);
            // speed: up to 1 GiB of rows
            let sr = total_rows.min((1usize << 30) / rb);
            let m = LowqMat::upload(&gpu, ty, sr, cols, &all.bytes[..sr * rb]).unwrap();
            let x: Vec<f32> = (0..cols).map(|_| rng.unit()).collect();
            let xh = gpu.upload_f32(&x);
            let out = gpu.upload_f32(&vec![0f32; sr]);
            for _ in 0..5 {
                qmv(&gpu, &tab, &m, &xh, cols, 0, &out, sr, 0);
            }
            gpu.read_all(vec![(out.clone(), sr)]).unwrap();
            let n = 30;
            let t0 = Instant::now();
            for _ in 0..n {
                qmv(&gpu, &tab, &m, &xh, cols, 0, &out, sr, 0);
            }
            gpu.read_all(vec![(out.clone(), sr)]).unwrap();
            let dt = t0.elapsed().as_secs_f64() / n as f64;
            let wb = (sr * rb) as f64;
            println!("{} speed {}: {sr} rows x {cols} ({:.1} MB of weights), {n} launches avg {:.3} ms = {:.1} GB/s", ty.name(), t.name, wb / 1e6, dt * 1e3, wb / dt / 1e9);
        }
    }
}

/// More than 65535 * 4 rows: the launch needs the 2-D grid (wgpu caps one dispatch dimension at 65535 groups).
#[test]
fn synthetic_tall_grid() {
    let gpu = Gpu::open().expect("device");
    let tab = tables(&gpu);
    let mut rng = Rng(0x7a11_6e1d_0000_0001);
    let (rows, cols) = (65535 * 4 + 4093, 32);
    let bytes = synth(GgmlType::IQ4NL, rows, cols, &mut rng);
    let (d, rel) = check(&gpu, &tab, GgmlType::IQ4NL, rows, cols, &bytes, &mut rng);
    println!("IQ4_NL tall {rows} x {cols}: max |diff| {d:.3e}, max diff / sum|w x| {rel:.3e}");
    assert!(rel < 1e-5, "tall: {rel}");
}

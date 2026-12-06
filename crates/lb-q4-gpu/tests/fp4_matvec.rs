//! The MXFP4 / NVFP4 matvec (`lb_q4_gpu::fp4`) against `lb_gguf` dequantisation.
//! `synthetic_*` need no model file. `real_*` read `FP4_MXFP4_MODEL` / `FP4_NVFP4_MODEL` (default: the Qwen3.6 MXFP4 file and
//! the Inkling-2-Mini Q3_K_XL file under /mnt/raid0/models; skipped if absent) and also time the kernel.
//! Run on a card: `LB_CUDA_DEVICE=0 cargo test --release --features cuda -p lb-q4-gpu --test fp4_matvec -- --nocapture --test-threads=1`.
use lb_gguf::{GgmlType, GgufSet, QuantMat};
use lb_q4_gpu::fp4::{qmv, Fp4Mat};
use lb_q4_gpu::Gpu;
use std::path::Path;
use std::time::Instant;

/// Rows whose whole sum|w x| is below this are compared in absolute terms: wgpu/Vulkan flushes f32 subnormals to zero, and real
/// Qwen3.6 MXFP4 rows exist whose scales are E8M0 0/1 (about 1e-35 in magnitude), where a flushed result is 0 against 2e-35.
const MAG_FLOOR: f64 = 1e-20;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn f(&mut self) -> f32 {
        ((self.next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

/// Run the GPU matvec and the CPU reference; returns (max |diff|, max |diff| / sum|w x|).
fn check(gpu: &Gpu, ty: GgmlType, rows: usize, cols: usize, bytes: &[u8], x: &[f32]) -> (f64, f64) {
    let m = Fp4Mat::upload(gpu, ty, rows, cols, bytes).unwrap();
    let xh = gpu.upload_f32(x);
    let out = gpu.upload_f32(&vec![0f32; rows]);
    qmv(gpu, &m, &xh, cols, 0, &out, rows, 0);
    let got = gpu.read_all(vec![(out, rows)]).unwrap().remove(0);
    let cpu = QuantMat::new(ty, rows, cols, bytes);
    let mut buf = vec![0f32; cols];
    let (mut worst, mut worst_rel) = (0f64, 0f64);
    for r in 0..rows {
        cpu.dequant_row(r, &mut buf);
        let (mut want, mut mag) = (0f64, 0f64);
        for (a, b) in buf.iter().zip(x) {
            want += *a as f64 * *b as f64;
            mag += (*a as f64 * *b as f64).abs();
        }
        let d = (got[r] as f64 - want).abs();
        worst = worst.max(d);
        worst_rel = worst_rel.max(d / mag.max(MAG_FLOOR));
    }
    (worst, worst_rel)
}

/// Random blocks. MXFP4: scale byte drawn from `escales` (any byte is valid, but 2^127 products overflow f32, so the
/// default range is moderate). NVFP4: every byte random, including sign bits and the 0x7F NaN code (lb_gguf decodes it as 0).
fn synth(ty: GgmlType, rows: usize, cols: usize, rng: &mut Rng, escales: &[u8]) -> Vec<u8> {
    let (bv, bb) = ty.block().unwrap();
    let n = rows * (cols / bv);
    let mut v = vec![0u8; n * bb];
    for b in v.chunks_mut(bb) {
        for y in b.iter_mut() {
            *y = rng.next() as u8;
        }
        if ty == GgmlType::MXFP4 {
            b[0] = escales[(rng.next() % escales.len() as u64) as usize];
        }
    }
    v
}

fn run_synth(ty: GgmlType, shapes: &[(usize, usize)], escales: &[u8], seed: u64) {
    let gpu = Gpu::open().expect("device");
    let mut rng = Rng(seed);
    for &(rows, cols) in shapes {
        let bytes = synth(ty, rows, cols, &mut rng, escales);
        let x: Vec<f32> = (0..cols).map(|_| rng.f() * 3.0).collect();
        let (d, rel) = check(&gpu, ty, rows, cols, &bytes, &x);
        println!("{} synthetic {rows} x {cols} (row {} B): max |diff| {d:.3e}, max diff / sum|w x| {rel:.3e}", ty.name(), ty.row_bytes(cols).unwrap());
        assert!(rel < 1e-5, "{} {rows}x{cols}: {rel}", ty.name());
    }
}

#[test]
fn synthetic_mxfp4() {
    // 17-byte rows of 1 block start on odd byte offsets; cols = 32 * odd gives rows off the word boundary
    let shapes = [(7, 32), (33, 64), (129, 96), (5, 4096), (4, 32 * 37), (1, 32), (130, 1056)];
    let mid: Vec<u8> = (110u8..=140).collect();
    run_synth(GgmlType::MXFP4, &shapes, &mid, 0x1234_5678_9abc_def1);
}

#[test]
fn synthetic_mxfp4_scale_edges() {
    // E8M0 codes 0, 1 (f32 subnormals), 2 (smallest normal), 127, 128 and a large one
    run_synth(GgmlType::MXFP4, &[(9, 64), (16, 512)], &[0, 1, 2, 3, 127, 128, 200], 0x0bad_cafe_f00d_1234);
}

#[test]
fn synthetic_nvfp4() {
    let shapes = [(7, 64), (33, 128), (129, 192), (5, 4096), (4, 64 * 37), (1, 64), (130, 1088)];
    run_synth(GgmlType::NVFP4, &shapes, &[], 0x9e37_79b9_7f4a_7c15);
}

/// `w_off`, `x_off`, `o_off` honoured: weights start 3 bytes into the buffer, x and out are views.
#[test]
fn synthetic_offsets() {
    let gpu = Gpu::open().expect("device");
    let mut rng = Rng(0x5151_5151_2222_3333);
    for (ty, cols) in [(GgmlType::MXFP4, 96usize), (GgmlType::NVFP4, 128usize)] {
        let rows = 11;
        let mid: Vec<u8> = (110u8..=140).collect();
        let bytes = synth(ty, rows, cols, &mut rng, &mid);
        let mut padded = vec![0xA5u8; 3];
        padded.extend_from_slice(&bytes);
        let mut m = Fp4Mat::upload(&gpu, ty, 1, cols, &bytes[..ty.row_bytes(cols).unwrap()]).unwrap();
        let mut words = vec![0u32; padded.len().div_ceil(4) + 1];
        for (i, c) in padded.chunks(4).enumerate() {
            let mut b = [0u8; 4];
            b[..c.len()].copy_from_slice(c);
            words[i] = u32::from_le_bytes(b);
        }
        m.w_words = words.len();
        m.w = gpu.upload_u32(words);
        m.rows = rows;
        m.w_off = 3;
        let xo = 5;
        let mut xv = vec![7.0f32; xo];
        let x: Vec<f32> = (0..cols).map(|_| rng.f() * 3.0).collect();
        xv.extend_from_slice(&x);
        let xh = gpu.upload_f32(&xv);
        let oo = 4;
        let out = gpu.upload_f32(&vec![-1f32; rows + oo]);
        qmv(&gpu, &m, &xh, xv.len(), xo, &out, rows + oo, oo);
        let got = gpu.read_all(vec![(out, rows + oo)]).unwrap().remove(0);
        let cpu = QuantMat::new(ty, rows, cols, &bytes);
        let mut buf = vec![0f32; cols];
        for r in 0..rows {
            cpu.dequant_row(r, &mut buf);
            let want: f64 = buf.iter().zip(&x).map(|(a, b)| *a as f64 * *b as f64).sum();
            let mag: f64 = buf.iter().zip(&x).map(|(a, b)| (*a as f64 * *b as f64).abs()).sum();
            assert!((got[oo + r] as f64 - want).abs() / mag.max(MAG_FLOOR) < 1e-5, "{} row {r}", ty.name());
        }
        assert!(got[..oo].iter().all(|v| *v == -1.0), "wrote before o_off");
        println!("{} offsets ok", ty.name());
    }
}

fn real(env: &str, default: &str, ty: GgmlType) {
    let p = std::env::var(env).unwrap_or(default.to_string());
    if !Path::new(&p).exists() {
        eprintln!("{p} not found, skipped");
        return;
    }
    let g = GgufSet::open(Path::new(&p)).unwrap();
    let mut cands: Vec<(String, usize, usize, usize)> = g
        .tensors()
        .filter(|(_, t)| t.ty == ty && t.dims.len() >= 2)
        .map(|(f, t)| (t.name.clone(), t.dims[0], t.n_elems() / t.dims[0], f.tensor_bytes(t).len()))
        .collect();
    assert!(!cands.is_empty(), "no {} tensors in {p}", ty.name());
    cands.sort_by_key(|c| std::cmp::Reverse(c.3));
    println!("{}: {} tensors in {p}", ty.name(), cands.len());
    let gpu = Gpu::open().expect("device");
    let mut rng = Rng(0xfeed_beef_1234_5678);
    // largest, a mid-size one, the smallest
    let picks = [0usize, cands.len() / 2, cands.len() - 1];
    let mut seen = vec![];
    for &ci in &picks {
        let (name, cols, trows, _) = cands[ci].clone();
        if seen.contains(&name) {
            continue;
        }
        seen.push(name.clone());
        let (f, t) = g.find(&name).unwrap();
        let all = QuantMat::new(t.ty, trows, cols, f.tensor_bytes(t));
        let rb = all.row_bytes();
        // an odd start row so rows do not begin on a word; up to ~1 GiB of weights
        let nr = (trows - 1).min((1usize << 30) / rb).min(1 << 20);
        let r0 = (trows - nr).min(trows / 3 | 1);
        let bytes = &all.bytes[r0 * rb..(r0 + nr) * rb];
        let m = Fp4Mat::upload(&gpu, t.ty, nr, cols, bytes).unwrap();
        let x: Vec<f32> = (0..cols).map(|_| rng.f() * 3.0).collect();
        let xh = gpu.upload_f32(&x);
        let out = gpu.upload_f32(&vec![0f32; nr]);
        qmv(&gpu, &m, &xh, cols, 0, &out, nr, 0);
        let got = gpu.read_all(vec![(out.clone(), nr)]).unwrap().remove(0);
        // CPU check on up to 4096 rows spread over the slice (all of them if fewer)
        let step = (nr / 4096).max(1);
        let cpu = QuantMat::new(t.ty, nr, cols, bytes);
        let mut buf = vec![0f32; cols];
        let (mut worst, mut worst_rel, mut nchk) = (0f64, 0f64, 0);
        let (mut wr, mut wgot, mut wwant, mut wmag) = (0usize, 0f64, 0f64, 0f64);
        let mut r = 0;
        while r < nr {
            cpu.dequant_row(r, &mut buf);
            let (mut want, mut mag) = (0f64, 0f64);
            for (a, b) in buf.iter().zip(&x) {
                want += *a as f64 * *b as f64;
                mag += (*a as f64 * *b as f64).abs();
            }
            let d = (got[r] as f64 - want).abs();
            worst = worst.max(d);
            if d / mag.max(MAG_FLOOR) > worst_rel {
                (wr, wgot, wwant, wmag) = (r, got[r] as f64, want, mag);
            }
            worst_rel = worst_rel.max(d / mag.max(MAG_FLOOR));
            nchk += 1;
            r += step;
        }
        println!("  worst row {wr}: gpu {wgot:.6e} cpu {wwant:.6e} sum|wx| {wmag:.3e}");
        // speed: 3 warm-up launches, then 50 timed, one sync
        for _ in 0..3 {
            qmv(&gpu, &m, &xh, cols, 0, &out, nr, 0);
        }
        gpu.sync().unwrap();
        let n = 50;
        let t0 = Instant::now();
        for _ in 0..n {
            qmv(&gpu, &m, &xh, cols, 0, &out, nr, 0);
        }
        gpu.sync().unwrap();
        let dt = t0.elapsed().as_secs_f64() / n as f64;
        let gb = (nr * rb) as f64 / 1e9;
        println!(
            "{name} ({}): rows {r0}..{} of {trows} x {cols}, {nchk} rows checked: max |diff| {worst:.3e}, max diff / sum|w x| {worst_rel:.3e}; {gb:.3} GB weights, {:.1} us/launch, {:.1} GB/s",
            t.ty.name(),
            r0 + nr,
            dt * 1e6,
            gb / dt
        );
        assert!(worst_rel < 1e-5, "{name}: {worst_rel}");
    }
}

#[test]
fn real_mxfp4() {
    real("FP4_MXFP4_MODEL", "/mnt/raid0/models/Qwen3.6-35B-A3B-MXFP4_MOE.gguf", GgmlType::MXFP4);
}

#[test]
fn real_nvfp4() {
    real("FP4_NVFP4_MODEL", "/mnt/raid0/models/inkling-2-mini/Inkling-2-Mini-UD-Q3_K_XL.gguf", GgmlType::NVFP4);
}

//! `lb_q4_gpu::nibbles` on a card against exact products of the same bytes. Needs an NVIDIA card with a fast f16:
//! `LB_CUDA_DEVICE=0 cargo test --release --features cuda -p lb-q4-gpu --test nibbles -- --nocapture`. Without such a card it says so and skips.
use lb_gguf::{GgmlType, QuantMat};
use lb_q4_gpu::iq::IqMat;
use lb_q4_gpu::nibbles::{can, fits, launch, Job, Shape};
use lb_q4_gpu::Gpu;

struct Rnd(u64);
impl Rnd {
    fn bits(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unit(&mut self) -> f32 {
        ((self.bits() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

/// Q4_K blocks of any bits, with scales as a file has them: d 1e-3 to 3e-3 a step, minima that centre the weights roughly.
fn matrix(r: &mut Rnd, rows: usize, cols: usize) -> Vec<u8> {
    let mut b = Vec::with_capacity(rows * cols / 256 * 144);
    for _ in 0..rows * cols / 256 {
        for v in [2e-4 + 2e-5 * r.unit(), 1.5e-3 + 1e-4 * r.unit()] {
            b.extend_from_slice(&half::f16::from_f32(v).to_le_bytes());
        }
        for _ in 0..140 {
            b.push((r.bits() >> 32) as u8);
        }
    }
    b
}

/// `x` through the matrix whose blocks of columns are `parts` matrices of their own.
fn exact(parts: &[QuantMat<'_>], x: &[f32], rows: usize) -> Vec<f64> {
    let cols = parts[0].cols;
    let mut out = vec![0f64; rows];
    let mut buf = vec![0f32; cols];
    for (p, w) in parts.iter().enumerate() {
        for (r, o) in out.iter_mut().enumerate() {
            w.dequant_row(r, &mut buf);
            *o += buf.iter().zip(&x[p * cols..]).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>();
        }
    }
    out
}

#[test]
fn products_are_the_exact_ones_but_for_the_rounding_of_an_f16() {
    let gpu = Gpu::open().expect("device");
    let mut r = Rnd(0x1234_5678_9abc_def1);
    let mut worst = 0f64;
    let mut ran = 0;
    // rows, columns a part, parts; row counts that the cubes do not divide
    for (rows, cols, parts) in [(64, 256, 1), (100, 1024, 1), (333, 4096, 1), (512, 6656, 1), (97, 6656, 1), (130, 6656, 3), (31, 2048, 2)] {
        let bytes: Vec<u8> = (0..parts).flat_map(|_| matrix(&mut r, rows, cols)).collect();
        let part = bytes.len() / parts;
        let cpu: Vec<QuantMat<'_>> = bytes.chunks_exact(part).map(|b| QuantMat::new(GgmlType::Q4K, rows, cols, b)).collect();
        let mut m = IqMat::upload(&gpu, GgmlType::Q4K, rows * parts, cols, &bytes).unwrap();
        m.rows = rows;
        if !fits(&gpu, &m) {
            eprintln!("skipped: this card has no fast f16");
            return;
        }
        for toks in 1..=4usize {
            // activations from small to large, a stride and an offset between them
            let (xs, xo) = (cols * parts + 12, 8);
            let x: Vec<f32> = (0..xo + toks * xs).map(|i| r.unit() * [0.02, 1.0, 1.0, 9.0][i % 4]).collect();
            let xh = gpu.upload_f32(&x);
            let want: Vec<Vec<f64>> = (0..toks).map(|t| exact(&cpu, &x[xo + t * xs..], rows)).collect();
            let (os, oo) = (rows + 5, 3);
            let ol = oo + toks * os;
            for s in [(4, 1), (8, 1), (16, 1), (32, 1), (8, 2), (16, 2), (4, 4)].into_iter().flat_map(|(rows, groups)| [false, true].map(|ahead| Shape { rows, groups, ahead })) {
                let out = gpu.upload_f32(&vec![-7f32; ol]);
                let j = Job { x: &xh, x_len: x.len() / 4 * 4, x_off: xo, x_stride: xs, out: &out, out_len: ol, o_off: oo, o_stride: os, toks, parts, part_bytes: part };
                if !can(&gpu, &m, &j, s) {
                    continue;
                }
                launch(&gpu, &m, &j, s);
                let got = gpu.read_all(vec![(out.clone(), ol)]).unwrap().remove(0);
                ran += 1;
                for t in 0..toks {
                    let rms = (want[t].iter().map(|v| v * v).sum::<f64>() / rows as f64).sqrt();
                    for i in 0..rows {
                        let d = (got[oo + t * os + i] as f64 - want[t][i]).abs() / rms;
                        assert!(d < 3e-3, "{rows} x {cols} x {parts}, {toks} tokens, {s:?}: token {t} row {i}: {} for {}", got[oo + t * os + i], want[t][i]);
                        worst = worst.max(d);
                    }
                }
                // nothing beside the rows is written
                for (i, v) in got.iter().enumerate() {
                    let inside = i >= oo && (i - oo) % os < rows && (i - oo) / os < toks;
                    assert!(inside || *v == -7.0, "{s:?}: number {i} is {v}");
                }
            }
        }
    }
    println!("{ran} products, the worst number {worst:.1e} of the output's size off");
    assert!(ran > 200);
}

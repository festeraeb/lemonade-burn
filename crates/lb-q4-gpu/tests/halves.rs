//! `lb_q4_gpu::halves` on a card against exact products. Needs an NVIDIA card with a fast f16:
//! `LB_CUDA_DEVICE=0 cargo test --release --features cuda -p lb-q4-gpu --test halves -- --nocapture`. Without such a card it says so and skips.
use lb_q4_gpu::halves::{fits, mul, HalfMat};
use lb_q4_gpu::nibbles::Job;
use lb_q4_gpu::Gpu;

struct Rnd(u64);
impl Rnd {
    fn unit(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

#[test]
fn products_are_the_exact_ones_but_for_the_rounding_of_an_f16() {
    let gpu = Gpu::open().expect("device");
    if !fits(&gpu, 64) {
        eprintln!("skipped: this card has no fast f16");
        return;
    }
    let mut r = Rnd(0x1234_5678_9abc_def1);
    let mut worst = 0f64;
    // rows the cubes do not divide, one piece of columns and many, small weights and large ones
    for (rows, cols, size) in [(1usize, 64usize, 1.0f32), (37, 256, 0.004), (100, 1024, 30.0), (1664, 6656, 0.02), (333, 4160, 1e-5)] {
        let w: Vec<f32> = (0..rows * cols).map(|i| r.unit() * size * [1.0, 0.1, 0.5, 0.02][i % 4]).collect();
        let m = HalfMat::upload(&gpu, rows, cols, &w).unwrap();
        for toks in 1..=6usize {
            let (xs, xo) = (cols + 12, 8);
            let x: Vec<f32> = (0..xo + toks * xs).map(|i| r.unit() * [0.02, 1.0, 1.0, 9.0][i / 3 % 4]).collect();
            let (os, oo) = (rows + 5, 3);
            let ol = oo + toks * os;
            let out = gpu.upload_f32(&vec![-7f32; ol]);
            mul(&gpu, &m, &Job { x: &gpu.upload_f32(&x), x_len: x.len() / 4 * 4, x_off: xo, x_stride: xs, out: &out, out_len: ol, o_off: oo, o_stride: os, toks, parts: 1, part_bytes: 0 });
            let got = gpu.read_all(vec![(out, ol)]).unwrap().remove(0);
            for t in 0..toks {
                for (i, row) in w.chunks_exact(cols).enumerate() {
                    let terms = || row.iter().zip(&x[xo + t * xs..]).map(|(a, b)| *a as f64 * *b as f64);
                    // rounding grows with the terms: a sum in which they cancel out has the same error as one in which they do not
                    let (want, size) = (terms().sum::<f64>(), terms().map(|v| v * v).sum::<f64>().sqrt());
                    let d = (got[oo + t * os + i] as f64 - want).abs() / size;
                    assert!(d < 3e-3, "{rows} x {cols}, {toks} tokens: token {t} row {i}: {} for {want}, terms of {size}", got[oo + t * os + i]);
                    worst = worst.max(d);
                }
            }
            for (i, v) in got.iter().enumerate() {
                assert!((i >= oo && (i - oo) % os < rows && (i - oo) / os < toks) || *v == -7.0, "number {i} is {v}");
            }
        }
    }
    println!("the worst number {worst:.1e} of its terms' size off");
}

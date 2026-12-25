//! Time the K-quant and i-quant row kernels (`lb_gguf::kernels_k`) this CPU can run, one thread, seeded rows.
//! usage: k_bench [cols=2048] [rows=512] [reps=20]
use lb_gguf::kernels_k::{dot_row, k_level, k_levels, ActF32, KLevel};
use lb_gguf::GgmlType;
use std::time::Instant;

fn main() {
    let arg = |i: usize, d: usize| std::env::args().nth(i).and_then(|v| v.parse().ok()).unwrap_or(d);
    let (cols, rows, reps) = (arg(1, 2048) / 256 * 256, arg(2, 512), arg(3, 20));
    let mut s = 0x9e37_79b9_7f4a_7c15u64;
    let mut rnd = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    println!("best kernel on this CPU: {:?}; {rows} rows x {cols}, best of {reps}", k_level());
    let x: Vec<f32> = (0..cols).map(|_| (rnd() % 20001) as f32 / 10000.0 - 1.0).collect();
    let a = ActF32::new(&x);
    for (ty, per, at) in [(GgmlType::Q4K, 144usize, vec![0usize, 2]), (GgmlType::Q5K, 176, vec![0, 2]), (GgmlType::Q6K, 210, vec![208]), (GgmlType::IQ2S, 82, vec![0]), (GgmlType::IQ3XXS, 98, vec![0]), (GgmlType::IQ3S, 110, vec![0])] {
        let rb = cols / 256 * per;
        let mut bytes: Vec<u8> = (0..rows * rb).map(|_| rnd() as u8).collect();
        for b in bytes.chunks_exact_mut(per) {
            for &o in &at {
                b[o..o + 2].copy_from_slice(&half::f16::from_f32((rnd() % 1000) as f32 * 1e-5 + 1e-4).to_le_bytes());
            }
        }
        let mut scratch = vec![0f32; cols];
        let mut base = 0f64;
        for level in k_levels() {
            let (mut best, mut sum) = (f64::MAX, 0f32);
            for _ in 0..reps {
                let t = Instant::now();
                sum = (0..rows).map(|r| dot_row(level, ty, &bytes[r * rb..(r + 1) * rb], &a, &mut scratch)).sum();
                best = best.min(t.elapsed().as_secs_f64());
            }
            if level == KLevel::Reference {
                base = best;
            }
            println!("{:>5} {:<10} {:8.1} ns/row  {:6.2} GB/s of weights  x{:.1} against the reference  (sum {sum:.4})", ty.name(), format!("{level:?}"), best / rows as f64 * 1e9, (rows * rb) as f64 / best / 1e9, base / best);
        }
    }
}

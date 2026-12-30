//! One thread's time for the two products of a piece of an expert (128 rows of 768, 768 rows of 128, MXFP4), by the number of inputs.
use lb_gguf::{kern, GgmlType};
use std::time::Instant;
fn main() {
    let s = kern::simd();
    for (rows, cols) in [(128usize, 768usize), (768, 128)] {
        let rb = kern::row_bytes(GgmlType::MXFP4, cols);
        let b: Vec<u8> = (0..rows * rb).map(|i| if i % 17 == 0 { 119 } else { (i * 2654435761usize >> 13) as u8 }).collect();
        let m = kern::Rows { ty: GgmlType::MXFP4, ptr: b.as_ptr(), rows, cols, rb };
        for n in [1usize, 2, 3, 4, 8, 32] {
            let x: Vec<f32> = (0..n * cols).map(|i| (i % 13) as f32 * 0.1 - 0.5).collect();
            let mut out = vec![0f32; n * rows];
            let mut best = f64::MAX;
            for _ in 0..300 {
                let t = Instant::now();
                unsafe { kern::rows_mul(s, &m, x.as_ptr(), cols, n, out.as_mut_ptr(), rows) };
                best = best.min(t.elapsed().as_secs_f64());
            }
            println!("{rows} x {cols}, {n:>2} inputs: {:>6.1} us, {:>5.2} us an input", best * 1e6, best * 1e6 / n as f64);
        }
    }
}

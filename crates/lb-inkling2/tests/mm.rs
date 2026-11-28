//! `mm` on a synthetic Q8_0 matrix: a batch equals one-token calls, and matches a
//! dequantise-then-dot reference (with the input rounded as `mm` rounds it).

use lb_gguf::types::quantize_q8_0;
use lb_gguf::{GgmlType, QuantMat};
use lb_inkling2::mm;

fn vals(n: usize, seed: u32) -> Vec<f32> {
    (0..n).map(|i| (((i as u32).wrapping_mul(2654435761).wrapping_add(seed) >> 8) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0).collect()
}

#[test]
fn q8_0_batch_equals_steps_and_dequant_reference() {
    let (rows, cols, m) = (5usize, 96usize, 3usize);
    let w = vals(rows * cols, 7);
    let bytes: Vec<u8> = w.chunks_exact(cols).flat_map(quantize_q8_0).collect();
    let qm = QuantMat::new(GgmlType::Q8_0, rows, cols, &bytes);
    let x = vals(m * cols, 11);

    let batch = mm(qm, &x, m);
    assert_eq!(batch.len(), m * rows);
    let steps: Vec<f32> = (0..m).flat_map(|t| mm(qm, &x[t * cols..(t + 1) * cols], 1)).collect();
    assert_eq!(batch, steps, "m = 3 differs from three m = 1 calls");

    // Reference: dequantised weight rows dotted (f64) with the input rounded as mm rounds it.
    let mut xr = x.clone();
    if lb_inkling2::weights::act_emu() {
        lb_gguf::act::act_round(GgmlType::Q8_0, &mut xr, cols);
    }
    let mut row = vec![0f32; cols];
    for r in 0..rows {
        qm.dequant_row(r, &mut row);
        for t in 0..m {
            let xt = &xr[t * cols..(t + 1) * cols];
            let want: f64 = row.iter().zip(xt).map(|(&a, &b)| a as f64 * b as f64).sum();
            // Relative to the dot's scale (sum of |terms|), so a near-zero dot is not held to 0.
            let scale: f64 = row.iter().zip(xt).map(|(&a, &b)| (a as f64 * b as f64).abs()).sum();
            let got = batch[t * rows + r] as f64;
            assert!((got - want).abs() <= 1e-5 * scale, "row {r} token {t}: {got} vs {want} (scale {scale})");
        }
    }
}

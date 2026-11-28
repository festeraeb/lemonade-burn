use lb_gguf::{GgmlType, QuantMat};
use lb_inkling2::math::situ;
use lb_inkling2::moe::{expert_slice, gate_up_situ, route};

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[test]
fn route_bias_selects_but_does_not_weight() {
    // p order without bias: 0 > 1 > 5 > ...; the bias lifts expert 5 above expert 1.
    let logits = [3.0f32, 2.0, 0.0, -1.0, -2.0, 1.0, -3.0, -4.0];
    let mut bias = [0f32; 8];
    bias[5] = 1.0;
    let (sel, w) = route(&logits, &bias, 2, 8.0);
    let mut chosen = sel.clone();
    chosen.sort();
    assert_eq!(chosen, vec![0, 5]);
    let (p0, p5) = (sigmoid(3.0), sigmoid(1.0));
    for (&e, &we) in sel.iter().zip(&w) {
        let p = if e == 0 { p0 } else { p5 };
        let want = p / (p0 + p5) * 8.0;
        assert!((we - want).abs() < 1e-5, "expert {e}: {we} vs {want}");
    }
    assert!((w.iter().sum::<f32>() - 8.0).abs() < 1e-5);
}

#[test]
fn route_tie_prefers_lower_id() {
    // Expert 0 is clearly first; ids 3 and 7 have equal p + bias at the cut (k = 2).
    let mut logits = [-2.0f32; 8];
    logits[0] = 2.0;
    logits[3] = 0.5;
    logits[7] = 0.5;
    let mut bias = [0f32; 8];
    bias[3] = 0.25;
    bias[7] = 0.25;
    let (sel, _) = route(&logits, &bias, 2, 8.0);
    assert_eq!(sel, vec![0, 3]);
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

#[test]
fn gate_up_first_half_is_gate() {
    // One expert, n_ff = 2, E = 3: rows 0..2 gate, rows 2..4 up. Gate and up rows differ so a
    // swapped split gives a different h.
    let (e, nff) = (3usize, 2usize);
    let w = [
        1.0f32, 0.0, 0.0, // gate 0
        0.0, 2.0, 0.0, // gate 1
        0.0, 0.0, -3.0, // up 0
        0.5, 0.5, 0.5, // up 1
    ];
    let bytes = f32_bytes(&w);
    let gu = QuantMat::new(GgmlType::F32, 2 * nff, e, &bytes);
    let x = [0.7f32, -1.3, 2.1, 1.5, 0.2, -0.4]; // two tokens
    let scale = 1.5f32;
    let h = gate_up_situ(gu, scale, &x, 2, nff, 4.0, 25.0);
    assert_eq!(h.len(), 2 * nff);
    for t in 0..2 {
        let xt = &x[t * e..(t + 1) * e];
        let dot = |r: usize| (0..e).map(|c| w[r * e + c] * xt[c]).sum::<f32>() * scale;
        for i in 0..nff {
            let want = situ(dot(i), dot(nff + i), 4.0, 25.0);
            let got = h[t * nff + i];
            assert!((got - want).abs() <= 1e-6 * want.abs().max(1.0), "t{t} i{i}: {got} vs {want}");
        }
    }
}

#[test]
fn expert_slice_picks_expert_rows() {
    // 3 experts of 2 rows x 2 cols; expert e row r holds [10e + r, -(10e + r)].
    let w: Vec<f32> = (0..3).flat_map(|e| (0..2).flat_map(move |r| [(10 * e + r) as f32, -((10 * e + r) as f32)])).collect();
    let bytes = f32_bytes(&w);
    let all = QuantMat::new(GgmlType::F32, 6, 2, &bytes);
    let s = expert_slice(all, 2, 2);
    assert_eq!((s.rows, s.cols), (2, 2));
    let mut row = [0f32; 2];
    s.dequant_row(1, &mut row);
    assert_eq!(row, [21.0, -21.0]);
}

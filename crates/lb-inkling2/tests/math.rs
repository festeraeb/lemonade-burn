use lb_inkling2::math::*;

#[test]
fn tau_values() {
    assert_eq!(tau(0, 8192.0, 0.1), 1.0);
    assert!((tau(16383, 8192.0, 0.1) - (1.0 + 0.1 * 2f32.ln())).abs() < 1e-6);
}

#[test]
fn rel_bins() {
    assert_eq!(rel_bin(0, 1024), 0);
    assert_eq!(rel_bin(1023, 1024), 1023);
    assert_eq!(rel_bin(1024, 1024), 1024);
    assert_eq!(rel_bin(-1, 1024), 1024);
}

#[test]
fn clip_scales_and_passes_through() {
    let mut v = [30.0f32, 40.0];
    clip_heads(&mut v, 2, None, 22.627417); // norm 50 -> 22.627417
    assert!((v[0] - 13.576450).abs() < 1e-4 && (v[1] - 18.101934).abs() < 1e-4);
    let mut w = [3.0f32, 4.0];
    clip_heads(&mut w, 2, None, 22.627417);
    assert_eq!(w, [3.0, 4.0]);
}

#[test]
fn clip_applies_scale_first() {
    let mut v = [3.0f32, 4.0, 3.0, 4.0];
    clip_heads(&mut v, 2, Some(&[10.0, 10.0, 1.0, 1.0]), 22.627417);
    assert!((v[0] - 13.576450).abs() < 1e-4 && (v[1] - 18.101934).abs() < 1e-4);
    assert_eq!(&v[2..], &[3.0, 4.0]);
}

#[test]
fn situ_values() {
    assert_eq!(situ(0.0, 0.0, 4.0, 25.0), 0.0);
    assert!((situ(100.0, 1.0, 4.0, 25.0) - 4.0 * 25.0 * (0.04f32).tanh()).abs() < 1e-3);
}

#[test]
fn mix_single_state_is_rms() {
    let s = [1.0f32, 2.0, 3.0, 4.0];
    let mut r = s;
    rms_row(&mut r, 1e-6);
    let out = mix(&[&s], &[0.3, -0.2, 0.9, 0.1, 5.0, 5.0, -1.0, 2.0], 2, 4, 1e-6);
    assert_eq!(out.len(), 8);
    for q in 0..2 {
        for i in 0..4 {
            assert!((out[q * 4 + i] - r[i]).abs() < 1e-6);
        }
    }
}

#[test]
fn control_zero_weights_is_identity() {
    let e = 4;
    let rank = 3;
    let cur = [1.0f32, -2.0, 3.0, 0.5];
    let msg = [9.0f32, 8.0, 7.0, 6.0];
    let out = control(
        &cur,
        &msg,
        &vec![0.0; 2 * e * rank],
        &vec![0.0; rank * e],
        &vec![0.0; rank * e],
        rank,
        1e-6,
    );
    assert_eq!(out, cur.to_vec());
}

#[test]
fn convolve_no_dyn() {
    let ch = 3;
    let x = [1.0f32, -2.0, 4.0];
    let mut w = vec![0.0f32; 4 * ch];
    for c in 0..ch {
        w[3 + 4 * c] = 1.0;
    }
    let mut state = vec![0.0f32; 3 * ch];
    let out = convolve_step(&x, &w, None, 3, &mut state);
    for c in 0..ch {
        assert!((out[c] - (x[c] + x[c]) / 5f32.sqrt()).abs() < 1e-6);
    }
    // state: oldest dropped, x appended
    assert_eq!(&state[2 * ch..], &x);
}

#[test]
fn convolve_with_dyn() {
    let ch = 4;
    let hd = 2; // 2 heads
    let x = [1.0f32, -2.0, 4.0, 0.5];
    let w = vec![0.0f32; 4 * ch];
    let mut dyn_taps = vec![0.0f32; 4 * (ch / hd)];
    dyn_taps[0] = 1.0; // lag 0, head 0
    dyn_taps[4] = 2.0; // lag 0, head 1
    let mut state = vec![0.0f32; 3 * ch];
    let out = convolve_step(&x, &w, Some(&dyn_taps), hd, &mut state);
    let d = 9f32.sqrt();
    assert!((out[0] - (x[0] + x[0]) / d).abs() < 1e-6);
    assert!((out[1] - (x[1] + x[1]) / d).abs() < 1e-6);
    assert!((out[2] - (x[2] + 2.0 * x[2]) / d).abs() < 1e-6);
    assert!((out[3] - (x[3] + 2.0 * x[3]) / d).abs() < 1e-6);
}

#[test]
fn softcap_values() {
    let mut l = [60.0f32, -60.0, 0.0];
    softcap(&mut l, 30.0);
    assert!((l[0] - 30.0 * 2f32.tanh()).abs() < 1e-5 && l[2] == 0.0);
}

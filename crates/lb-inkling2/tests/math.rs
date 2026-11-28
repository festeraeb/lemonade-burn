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

/// E=2, rank=1. cur=[1,-1] and msg=[2,2] have rms rows [1,-1] and [1,1] (up to eps), so
/// concat(rms(cur), rms(msg)) = [1,-1,1,1] and g = down . cat = 1-2+3+4 = 6 (msg-first order
/// would give 2). gain/forget rows i at [i*rank..]: gain = [0.1,-0.05]*6, forget = [0.02,0.1]*6.
#[test]
fn control_hand_computed() {
    let cur = [1.0f32, -1.0];
    let msg = [2.0f32, 2.0];
    let down = [1.0f32, 2.0, 3.0, 4.0];
    let gain = [0.1f32, -0.05];
    let forget = [0.02f32, 0.1];
    let out = control(&cur, &msg, &down, &gain, &forget, 1, 1e-6);
    let e0 = 1.0 - 0.12f32.tanh() * 1.0 + 0.6f32.tanh() * 2.0;
    let e1 = -1.0 + 0.6f32.tanh() + (-0.3f32).tanh() * 2.0; // cur1 = -1: -tanh(f)*cur1 = +tanh(0.6)
    assert!((out[0] - e0).abs() < 1e-5, "{} vs {e0}", out[0]);
    assert!((out[1] - e1).abs() < 1e-5, "{} vs {e1}", out[1]);
}

/// Two states whose rms rows are themselves, two query columns; scores divided by sqrt(e) = 2.
#[test]
fn mix_two_states_two_columns() {
    let s0 = [1.0f32, 1.0, 1.0, 1.0];
    let s1 = [1.0f32, -1.0, 1.0, -1.0];
    // column 0 = [1,1,1,1]: dots 4, 0 -> scores 2, 0; column 1 = [0,0,0,2]: dots 2, -2 -> 1, -1.
    let query = [1.0f32, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 2.0];
    let out = mix(&[&s0, &s1], &query, 2, 4, 1e-6);
    let softmax2 = |a: f32, b: f32| (a.exp() / (a.exp() + b.exp()), b.exp() / (a.exp() + b.exp()));
    for (q, (a, b)) in [(2.0f32, 0.0f32), (1.0, -1.0)].into_iter().enumerate() {
        let (w0, w1) = softmax2(a, b);
        for i in 0..4 {
            let want = w0 * s0[i] + w1 * s1[i];
            assert!((out[q * 4 + i] - want).abs() < 1e-5, "q{q} i{i}: {} vs {want}", out[q * 4 + i]);
        }
    }
}

/// Three steps on 2 channels with distinct taps: window = [3 past (oldest first), current], tap
/// k of channel c at w[k + 4c]; state holds the last 3 inputs, oldest first.
#[test]
fn convolve_window_order_and_shift() {
    let ch = 2;
    let w = [0.1f32, 0.2, 0.3, 0.4, 1.0, 2.0, 3.0, 4.0];
    let wt = |k: usize, c: usize| w[k + 4 * c];
    let (x1, x2, x3) = ([1.0f32, 2.0], [3.0f32, 5.0], [-1.0f32, 0.5]);
    let mut state = vec![0.0f32; 3 * ch];
    let d = 5f32.sqrt();
    let o1 = convolve_step(&x1, &w, None, 2, &mut state);
    assert_eq!(state, vec![0.0, 0.0, 0.0, 0.0, 1.0, 2.0]);
    let o2 = convolve_step(&x2, &w, None, 2, &mut state);
    assert_eq!(state, vec![0.0, 0.0, 1.0, 2.0, 3.0, 5.0]);
    let o3 = convolve_step(&x3, &w, None, 2, &mut state);
    assert_eq!(state, vec![1.0, 2.0, 3.0, 5.0, -1.0, 0.5]);
    for c in 0..ch {
        let e1 = (x1[c] + wt(3, c) * x1[c]) / d;
        let e2 = (x2[c] + wt(2, c) * x1[c] + wt(3, c) * x2[c]) / d;
        let e3 = (x3[c] + wt(1, c) * x1[c] + wt(2, c) * x2[c] + wt(3, c) * x3[c]) / d;
        assert!((o1[c] - e1).abs() < 1e-6, "step1 c{c}");
        assert!((o2[c] - e2).abs() < 1e-6, "step2 c{c}");
        assert!((o3[c] - e3).abs() < 1e-6, "step3 c{c}");
    }
}

#[test]
fn softcap_values() {
    let mut l = [60.0f32, -60.0, 0.0];
    softcap(&mut l, 30.0);
    assert!((l[0] - 30.0 * 2f32.tanh()).abs() < 1e-5 && l[2] == 0.0);
}

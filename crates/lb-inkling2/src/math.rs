//! Primitive ops of the inkling2_loop forward pass (scalar reference, per token row).

/// Tap orientation of the short conv. [UNVERIFIED] Task 9 isolated parity decides; flip here
/// only. When true, `w[3]` multiplies the current token and `w[0]` the oldest of the window.
const CUR_TOKEN_IS_LAST_TAP: bool = true;

/// The literal eps of the weightless RMS inside `mix` and `control` (forward spec: `rms(x, 1e-6)`),
/// independent of the file's `layer_norm_rms_epsilon`.
pub const MIX_EPS: f32 = 1e-6;

/// `1 / (1 + exp(-x))` in f32.
#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Weight index for window row `k` (0 = oldest past input .. 3 = current token).
#[inline]
fn tap(k: usize) -> usize {
    if CUR_TOKEN_IS_LAST_TAP { k } else { 3 - k }
}

/// x / sqrt(mean(x^2) + eps), in place. Accumulates as ggml's `rms_norm` does: f32 squares,
/// f64 sum, mean rounded to f32.
pub fn rms_row(x: &mut [f32], eps: f32) {
    let ss: f64 = x.iter().map(|&v| (v * v) as f64).sum();
    let ms = (ss / x.len() as f64) as f32;
    let s = 1.0 / (ms + eps).sqrt();
    for v in x.iter_mut() {
        *v *= s;
    }
}

/// rms(x) * w, in place.
pub fn norm_row(x: &mut [f32], w: &[f32], eps: f32) {
    rms_row(x, eps);
    for (v, g) in x.iter_mut().zip(w) {
        *v *= g;
    }
}

/// Optional element-wise scale, then per-head L2 clip: `x * t / max(|x|, t)`.
/// `x` is `heads * dim`, head h at `x[h*dim..(h+1)*dim]`; `scale` has the same layout.
pub fn clip_heads(x: &mut [f32], dim: usize, scale: Option<&[f32]>, t: f32) {
    if let Some(s) = scale {
        for (v, g) in x.iter_mut().zip(s) {
            *v *= g;
        }
    }
    for h in x.chunks_mut(dim) {
        let n = h.iter().map(|v| v * v).sum::<f32>().sqrt();
        let f = t / n.max(t);
        for v in h.iter_mut() {
            *v *= f;
        }
    }
}

/// Attention over depth. Returns `n_q * e` values; column q at `[q*e..(q+1)*e]`.
pub fn mix(states: &[&[f32]], query: &[f32], n_q: usize, e: usize, eps: f32) -> Vec<f32> {
    let normed: Vec<Vec<f32>> = states
        .iter()
        .map(|s| {
            let mut v = s.to_vec();
            rms_row(&mut v, eps);
            v
        })
        .collect();
    let inv = 1.0 / (e as f32).sqrt();
    let mut out = vec![0.0f32; n_q * e];
    for q in 0..n_q {
        let qv = &query[q * e..(q + 1) * e];
        let sc: Vec<f32> = normed
            .iter()
            .map(|s| s.iter().zip(qv).map(|(a, b)| a * b).sum::<f32>() * inv)
            .collect();
        let m = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let ex: Vec<f32> = sc.iter().map(|s| (s - m).exp()).collect();
        let z: f32 = ex.iter().sum();
        let o = &mut out[q * e..(q + 1) * e];
        for (s, w) in normed.iter().zip(&ex) {
            let w = w / z;
            for (ov, sv) in o.iter_mut().zip(s) {
                *ov += w * sv;
            }
        }
    }
    out
}

/// One-token causal short conv with residual. `state` = 3*ch past pre-conv inputs, oldest
/// first; updated in place. `w` dims [4, ch], element (k, c) at `w[k + 4*c]`.
/// `dyn_taps` = `4*(ch/hd)`, index `lag + 4*h`, lag 0 = current token.
pub fn convolve_step(
    x: &[f32],
    w: &[f32],
    dyn_taps: Option<&[f32]>,
    hd: usize,
    state: &mut [f32],
) -> Vec<f32> {
    let ch = x.len();
    let mut out = vec![0.0f32; ch];
    for c in 0..ch {
        let win = [state[c], state[ch + c], state[2 * ch + c], x[c]];
        let mut conv = 0.0f32;
        for (k, wk) in win.iter().enumerate() {
            conv += wk * w[tap(k) + 4 * c];
        }
        if let Some(d) = dyn_taps {
            let h = c / hd;
            for lag in 0..4 {
                conv += d[lag + 4 * h] * win[3 - lag];
            }
        }
        out[c] = x[c] + conv;
    }
    let taps = if dyn_taps.is_some() { 8.0f32 } else { 4.0 };
    let denom = (taps + 1.0).sqrt();
    for v in out.iter_mut() {
        *v /= denom;
    }
    state.copy_within(ch..3 * ch, 0);
    state[2 * ch..3 * ch].copy_from_slice(x);
    out
}

/// Loop control: `cur - tanh(forget@g)*cur + tanh(gain@g)*msg`, `g = down @ [rms(cur); rms(msg)]`.
/// `down` dims [2E, rank] (row r at `down[r*2E..]`); `gain`/`forget` dims [rank, E] (row i at `[i*rank..]`).
pub fn control(
    cur: &[f32],
    msg: &[f32],
    down: &[f32],
    gain: &[f32],
    forget: &[f32],
    rank: usize,
    eps: f32,
) -> Vec<f32> {
    let e = cur.len();
    let mut cat = cur.to_vec();
    rms_row(&mut cat, eps);
    let mut b = msg.to_vec();
    rms_row(&mut b, eps);
    cat.extend_from_slice(&b);
    let g: Vec<f32> = (0..rank)
        .map(|r| down[r * 2 * e..(r + 1) * 2 * e].iter().zip(&cat).map(|(a, b)| a * b).sum())
        .collect();
    let dot = |m: &[f32], i: usize| -> f32 {
        m[i * rank..(i + 1) * rank].iter().zip(&g).map(|(a, b)| a * b).sum()
    };
    (0..e)
        .map(|i| {
            let f = dot(forget, i).tanh();
            let ga = dot(gain, i).tanh();
            cur[i] - f * cur[i] + ga * msg[i]
        })
        .collect()
}

/// SITU: `beta*tanh(g/beta) * sigmoid(g) * lin_beta*tanh(u/lin_beta)` (sigmoid of the raw gate).
pub fn situ(g: f32, u: f32, beta: f32, lin_beta: f32) -> f32 {
    let sig = sigmoid(g);
    beta * (g / beta).tanh() * sig * (lin_beta * (u / lin_beta).tanh())
}

/// `cap * tanh(x / cap)`, in place.
pub fn softcap(x: &mut [f32], cap: f32) {
    for v in x.iter_mut() {
        *v = cap * (*v / cap).tanh();
    }
}

/// `1 + alpha * ln(max(1, (pos+1)/floor))`.
pub fn tau(pos: usize, floor: f32, alpha: f32) -> f32 {
    1.0 + alpha * ((pos as f32 + 1.0) / floor).max(1.0).ln()
}

/// Relative bin: `d` if `0 <= d < extent`, else `extent` (the zero row).
pub fn rel_bin(d: isize, extent: usize) -> usize {
    if d >= 0 && (d as usize) < extent { d as usize } else { extent }
}

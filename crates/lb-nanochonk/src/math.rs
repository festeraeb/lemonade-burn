//! The arithmetic of a `nemochonk` pass, each piece on plain slices so that it can be tested without a model file.
//! Every function names the llama.cpp / ggml step it stands for (tree of 2026-12-22, `src/models/nemochonk.cpp`,
//! `src/llama-graph.cpp`, `ggml/src/ggml-cpu/ops.cpp`); the code is this engine's own.

use rayon::prelude::*;

pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}
/// ggml `op_softplus`.
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

/// Eight running sums, as the other reference decoders of this engine do.
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let n = a.len().min(b.len());
    let (ca, cb) = (a[..n].chunks_exact(8), b[..n].chunks_exact(8));
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        for i in 0..8 {
            acc[i] += x[i] * y[i];
        }
    }
    let mut s: f32 = acc.iter().sum();
    for (x, y) in ra.iter().zip(rb) {
        s += x * y;
    }
    s
}

/// `ggml_rms_norm` over the whole slice: the squares are summed in f64, the mean and the scale are f32.
pub fn rms_norm(x: &[f32], eps: f32) -> Vec<f32> {
    let sum: f64 = x.iter().map(|v| (v * v) as f64).sum();
    let mean = (sum / x.len() as f64) as f32;
    let scale = 1.0 / (mean + eps).sqrt();
    x.iter().map(|v| v * scale).collect()
}

/// `build_norm(.., LLM_NORM_RMS)`: [`rms_norm`], then the weight.
pub fn rms_norm_w(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    debug_assert_eq!(x.len(), w.len());
    let mut y = rms_norm(x, eps);
    y.iter_mut().zip(w).for_each(|(v, w)| *v *= w);
    y
}

/// `build_norm(.., LLM_NORM)`: `ggml_norm` (mean off, divided by `sqrt(variance + eps)`), weight, bias.
pub fn layer_norm(x: &[f32], w: &[f32], b: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let scale = 1.0 / (var + eps).sqrt();
    x.iter().zip(w).zip(b).map(|((v, w), b)| (v - mean) * scale * w + b).collect()
}

/// `build_gdn_l2_norm`: `rms_norm(x, eps / n) / sqrt(n)`, which is `x / sqrt(sum(x^2) + eps)`.
pub fn l2_norm(x: &mut [f32], eps: f32) {
    let n = x.len() as f32;
    let y = rms_norm(x, eps / n);
    let s = 1.0 / n.sqrt();
    x.iter_mut().zip(y).for_each(|(v, y)| *v = y * s);
}

/// `LLM_FFN_RELU_SQR` with `build_relu_clamp`: `relu(limit * tanh(x / limit))^2`; no clamp when `limit` is 0.
pub fn relu_sqr(x: &mut [f32], limit: f32) {
    for v in x.iter_mut() {
        let c = if limit > 0.0 { (*v * (1.0 / limit)).tanh() * limit } else { *v };
        let r = if c > 0.0 { c } else { 0.0 };
        *v = r * r;
    }
}

/// `sum_j w[j] * x(j)` the way ggml's f32 product adds a short row on this kind of processor: the first product, then one
/// fused multiply-add a term. Found 2026-12-29 by rebuilding the first layer's input for two tokens with several orders:
/// only this one gave the reference's exact bits (3072 of 3072 values); a sum in f64 gave 83 to 85 %. The exact bits matter
/// in the first layer: its input comes straight from 8-bit embeddings, a dozen of its 3072 values lie exactly on a rounding
/// step of the next product, and one bit decides which way they go.
#[inline]
fn fused_row(w: &[f32], x: impl Fn(usize) -> f32) -> f32 {
    let mut s = w[0] * x(0);
    for j in 1..w.len() {
        s = w[j].mul_add(x(j), s);
    }
    s
}

/// The hyper-connection read of `build_trunk` (`read` without its norm): one weight a stream. `streams` holds stream `s` at
/// `[s * n ..][..n]`.
pub fn hc_read(streams: &[f32], w: &[f32], n: usize) -> Vec<f32> {
    let ns = w.len();
    debug_assert_eq!(streams.len(), ns * n);
    (0..n).map(|e| fused_row(w, |s| streams[s * n + e])).collect()
}

/// The hyper-connection write of `build_trunk`: `streams = mix @ streams + w (x) update`. `mix` is row-major as in the file:
/// `mix[i * ns + j]` is how much of stream `j` goes into stream `i`.
pub fn hc_write(streams: &mut [f32], mix: &[f32], w: &[f32], update: &[f32]) {
    let ns = w.len();
    let n = update.len();
    debug_assert_eq!(streams.len(), ns * n);
    debug_assert_eq!(mix.len(), ns * ns);
    let old = streams.to_vec();
    for i in 0..ns {
        for e in 0..n {
            let mixed = fused_row(&mix[i * ns..(i + 1) * ns], |j| old[j * n + e]);
            streams[i * n + e] = mixed + w[i] * update[e];
        }
    }
}

/// `ggml_ssm_conv` for one new column, then SiLU: a causal depthwise convolution over the last `kd` columns. `state` keeps
/// the `kd - 1` columns before `x` (oldest first, `[t * ch + c]`) and is moved on by one. `w[c * kd + t]`.
pub fn conv_step(state: &mut [f32], x: &[f32], w: &[f32], kd: usize) -> Vec<f32> {
    let ch = x.len();
    debug_assert_eq!(state.len(), (kd - 1) * ch);
    debug_assert_eq!(w.len(), kd * ch);
    let mut out = vec![0f32; ch];
    for c in 0..ch {
        let mut sum = 0f32;
        for t in 0..kd - 1 {
            sum += state[t * ch + c] * w[c * kd + t];
        }
        sum += x[c] * w[c * kd + kd - 1];
        out[c] = silu(sum);
    }
    state.copy_within(ch.., 0);
    state[(kd - 2) * ch..].copy_from_slice(x);
    out
}

/// The sizes of one delta-net step.
#[derive(Clone, Copy, Debug)]
pub struct DeltaGeom {
    pub heads: usize,
    /// key width
    pub d: usize,
    /// value width (the op's state is `d x d`; the value is padded with zeros to `d`, so only the first `v` rows ever hold
    /// anything and only those are kept here)
    pub v: usize,
    /// updates a token
    pub r: usize,
}

/// `build_gdp` between the convolution and the output gate, for ONE token: `ggml_gated_delta_net` run over `r` updates.
/// `mixed` is the convolved column: q `[head][d]`, then k `[update][head][d]`, then value `[update][head][v]`. `beta` is
/// `[update][head]`, already a sigmoid; `g` is one decay exponent a head. The state `s` is `[head][v][d]`.
/// The decay applies on the first update only and the read happens after the last (llama.cpp pads `g` and `q` so).
/// Returns `[head][v]`.
pub fn delta_token(geo: &DeltaGeom, mixed: &[f32], beta: &[f32], g: &[f32], s: &mut [f32]) -> Vec<f32> {
    let (h, d, v, r) = (geo.heads, geo.d, geo.v, geo.r);
    debug_assert_eq!(mixed.len(), h * (d + r * (d + v)));
    debug_assert_eq!(beta.len(), h * r);
    debug_assert_eq!(s.len(), h * v * d);
    let mut q = mixed[..h * d].to_vec();
    let mut k = mixed[h * d..h * d * (1 + r)].to_vec();
    let val = &mixed[h * d * (1 + r)..];
    q.chunks_exact_mut(d).for_each(|x| l2_norm(x, 1e-6));
    k.chunks_exact_mut(d).for_each(|x| l2_norm(x, 1e-6));
    let scale = 1.0 / (d as f32).sqrt();
    let mut out = vec![0f32; h * v];
    s.par_chunks_mut(v * d).zip(out.par_chunks_mut(v)).enumerate().for_each(|(hh, (st, oh))| {
        let qh = &q[hh * d..(hh + 1) * d];
        for u in 0..r {
            let kh = &k[(u * h + hh) * d..(u * h + hh + 1) * d];
            let vh = &val[(u * h + hh) * v..(u * h + hh + 1) * v];
            let decay = if u == 0 { g[hh].exp() } else { 1.0 };
            let b = beta[u * h + hh];
            for j in 0..v {
                let row = &mut st[j * d..(j + 1) * d];
                row.iter_mut().for_each(|x| *x *= decay);
                let delta = (vh[j] - dot(row, kh)) * b;
                row.iter_mut().zip(kh).for_each(|(x, kk)| *x += kk * delta);
                if u == r - 1 {
                    oh[j] = dot(row, qh) * scale;
                }
            }
        }
    });
    out
}

/// What the router of `build_moe_ffn` decides for this family: sigmoid scores, the bias added to the scores (or to the
/// logits) for the choice only, the `keep` best, their unbiased scores divided by their sum (not below 2^-14) and scaled.
pub fn route(logits: &[f32], bias: &[f32], keep: usize, bias_on_logits: bool, norm: bool, scale: f32) -> (Vec<usize>, Vec<f32>) {
    let probs: Vec<f32> = logits.iter().map(|&l| sigmoid(l)).collect();
    let sel: Vec<f32> = (0..logits.len()).map(|i| if bias_on_logits { logits[i] } else { probs[i] } + bias[i]).collect();
    let mut ids: Vec<usize> = (0..logits.len()).collect();
    ids.sort_by(|&a, &b| sel[b].partial_cmp(&sel[a]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
    ids.truncate(keep);
    let mut w: Vec<f32> = ids.iter().map(|&i| probs[i]).collect();
    if norm {
        let sum = w.iter().sum::<f32>().max(6.103515625e-5);
        w.iter_mut().for_each(|x| *x /= sum);
    }
    if scale != 0.0 && scale != 1.0 {
        w.iter_mut().for_each(|x| *x *= scale);
    }
    (ids, w)
}

/// `build_attn_mha` without flash attention for ONE query token: every head scores all cached keys (`kc` and `vc` are
/// `[cell][kv_head][dim]`), softmax, weighted values. Head `h` reads key/value head `h / (n_head / n_kv)`.
/// `cells` limits the cells seen (the indexer's choice); `None` = all. `half_weights` rounds the softmax weights to half
/// precision before they weigh the values. llama.cpp does NOT do that on the processor (measured, see `Model::attention`);
/// the switch is kept for a backend that does.
pub fn attend(q: &[f32], kc: &[f32], vc: &[f32], n_head: usize, n_kv: usize, dim: usize, cells: Option<&[usize]>, half_weights: bool) -> Vec<f32> {
    let n = kc.len() / (n_kv * dim);
    let scale = 1.0 / (dim as f32).sqrt();
    let group = n_head / n_kv;
    let mut o = vec![0f32; n_head * dim];
    o.par_chunks_mut(dim).enumerate().for_each(|(hh, oh)| {
        let kvh = hh / group;
        let qh = &q[hh * dim..(hh + 1) * dim];
        let m = cells.map_or(n, |c| c.len());
        let cell = |i: usize| cells.map_or(i, |c| c[i]);
        let mut sc: Vec<f32> = (0..m).map(|i| dot(qh, &kc[(cell(i) * n_kv + kvh) * dim..][..dim]) * scale).collect();
        let top = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0f32;
        for s in sc.iter_mut() {
            *s = (*s - top).exp();
            sum += *s;
        }
        for (i, s) in sc.iter().enumerate() {
            let p = if half_weights { half::f16::from_f32(s / sum).to_f32() } else { s / sum };
            let vv = &vc[(cell(i) * n_kv + kvh) * dim..][..dim];
            oh.iter_mut().zip(vv).for_each(|(o, v)| *o += p * v);
        }
    });
    o
}

/// The largest of `v` and its share under softmax.
pub fn top_share(v: &[f32]) -> (usize, f32) {
    let best = argmax(v);
    let top = v[best];
    let sum: f64 = v.par_chunks(16384).map(|c| c.iter().map(|x| (x - top).exp() as f64).sum::<f64>()).sum();
    (best, (1.0 / sum) as f32)
}

pub fn argmax(v: &[f32]) -> usize {
    let mut best = 0;
    for (i, x) in v.iter().enumerate() {
        if *x > v[best] {
            best = i;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() <= 1e-6 * (1.0 + a.abs().max(b.abs()))
    }

    #[test]
    fn rms_norm_gives_unit_mean_square_and_the_weight_scales_it() {
        let x = [3.0f32, -4.0, 0.0, 12.0];
        let y = rms_norm(&x, 0.0);
        let ms: f32 = y.iter().map(|v| v * v).sum::<f32>() / 4.0;
        assert!(close(ms, 1.0), "{ms}");
        // 9 + 16 + 144 = 169, mean 42.25, root 6.5
        assert!(close(y[0], 3.0 / 6.5) && close(y[3], 12.0 / 6.5));
        let z = rms_norm_w(&x, &[2.0, 2.0, 2.0, 0.5], 0.0);
        assert!(close(z[1], -8.0 / 6.5) && close(z[3], 6.0 / 6.5));
    }

    #[test]
    fn layer_norm_takes_the_mean_off_first() {
        let y = layer_norm(&[1.0, 3.0], &[1.0, 1.0], &[0.5, 0.5], 0.0);
        assert!(close(y[0], -0.5) && close(y[1], 1.5), "{y:?}");
    }

    #[test]
    fn l2_norm_is_the_unit_vector() {
        let mut x = [3.0f32, 4.0];
        l2_norm(&mut x, 0.0);
        assert!(close(x[0], 0.6) && close(x[1], 0.8), "{x:?}");
        // the eps is added to the SUM of squares: sqrt(25 + 11) = 6
        let mut y = [3.0f32, 4.0];
        l2_norm(&mut y, 11.0);
        assert!(close(y[0], 0.5), "{y:?}");
    }

    #[test]
    fn relu_sqr_clamps_through_tanh_before_the_square() {
        let mut x = [-1.0f32, 0.5, 100.0];
        relu_sqr(&mut x, 16.0);
        assert_eq!(x[0], 0.0);
        let c = 16.0 * (0.5f32 / 16.0).tanh();
        assert!(close(x[1], c * c));
        // far above the limit the value ends just under limit^2
        assert!(x[2] > 255.9 && x[2] <= 256.0, "{}", x[2]);
        let mut y = [3.0f32];
        relu_sqr(&mut y, 0.0);
        assert_eq!(y[0], 9.0);
    }

    #[test]
    fn hyper_connections_read_a_weighted_sum_and_write_mix_plus_update() {
        // 3 streams of 2 values
        let mut s = vec![1.0f32, 2.0, 10.0, 20.0, 100.0, 200.0];
        assert_eq!(hc_read(&s, &[1.0, 0.5, 0.25], 2), vec![31.0, 62.0]);
        // stream 0 becomes stream 2, stream 1 keeps itself, stream 2 = stream 0 + stream 1; the update goes into stream 1 twice
        let mix = [0.0f32, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0];
        hc_write(&mut s, &mix, &[0.0, 2.0, 0.0], &[1.0, -1.0]);
        assert_eq!(s, vec![100.0, 200.0, 12.0, 18.0, 11.0, 22.0]);
    }

    /// 1 + 2^-24 is not an f32: a plain product rounds it away before the sum, the fused one does not.
    #[test]
    fn the_read_adds_with_fused_multiply_adds_after_the_first_product() {
        let a = 1.0f32 + f32::EPSILON;
        // a * a = 1 + 2^-22 + 2^-46: the plain product is 1 + 2^-22, and the fused add of -(1 + 2^-22) keeps the 2^-46
        let s = vec![-(1.0f32 + 2.0 * f32::EPSILON), a];
        let got = hc_read(&s, &[1.0, a], 1)[0];
        assert_eq!(got, f32::EPSILON * f32::EPSILON, "{got:e}");
        assert_ne!(got, (a * a) - (1.0 + 2.0 * f32::EPSILON));
    }

    #[test]
    fn the_convolution_is_causal_and_moves_its_window_on() {
        // one channel pair, kernel 3: state holds the two columns before
        let mut state = vec![1.0f32, 10.0, 2.0, 20.0];
        let w = [1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0];
        let out = conv_step(&mut state, &[3.0, 30.0], &w, 3);
        // channel 0 reads the oldest column, channel 1 the new one
        assert!(close(out[0], silu(1.0)) && close(out[1], silu(30.0)), "{out:?}");
        assert_eq!(state, vec![2.0, 20.0, 3.0, 30.0]);
    }

    /// One head, one update a token, d = v = 2: the plain delta rule by hand.
    #[test]
    fn a_delta_step_stores_the_value_under_its_key_and_reads_it_back() {
        let geo = DeltaGeom { heads: 1, d: 2, v: 2, r: 1 };
        let mut s = vec![0f32; 4];
        // q = (1, 0), k = (1, 0), value = (5, 7); beta 1, no decay
        let out = delta_token(&geo, &[1.0, 0.0, 1.0, 0.0, 5.0, 7.0], &[1.0], &[0.0], &mut s);
        let scale = 1.0 / 2f32.sqrt();
        assert!(close(out[0], 5.0 * scale) && close(out[1], 7.0 * scale), "{out:?}");
        assert!(close(s[0], 5.0) && close(s[2], 7.0) && s[1].abs() < 1e-5);
        // the same key again with half the step: the stored value moves halfway to the new one, after the decay
        let out = delta_token(&geo, &[1.0, 0.0, 1.0, 0.0, 9.0, 7.0], &[0.5], &[(0.5f32).ln()], &mut s);
        // row 0: 5 * 0.5 = 2.5, then + (9 - 2.5) * 0.5 = 5.75
        assert!(close(s[0], 5.75), "{s:?}");
        assert!(close(out[0], 5.75 * scale));
    }

    /// Three updates a token: the decay counts once, the query reads after the third.
    #[test]
    fn three_updates_a_token_decay_once_and_read_last() {
        let geo = DeltaGeom { heads: 1, d: 2, v: 1, r: 3 };
        let mut s = vec![4.0f32, 0.0];
        // q = (1, 0); keys (0,1), (0,1), (1,0); values 2, 2, 10; betas 1, 1, 0.5; decay 0.5
        let mixed = [1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 2.0, 2.0, 10.0];
        let out = delta_token(&geo, &mixed, &[1.0, 1.0, 0.5], &[(0.5f32).ln()], &mut s);
        // after the decay: (2, 0); update 1 writes 2 under key (0,1): (2, 2); update 2 finds it there: no change;
        // update 3 moves the value under key (1,0) halfway from 2 to 10: (6, 2)
        assert!(close(s[0], 6.0) && close(s[1], 2.0), "{s:?}");
        assert!(close(out[0], 6.0 / 2f32.sqrt()), "{out:?}");
    }

    #[test]
    fn the_router_chooses_by_the_biased_score_and_weighs_by_the_unbiased_one() {
        let logits = [0.0f32, 2.0, -1.0, 1.0];
        let bias = [1.0f32, 0.0, 0.0, 0.0];
        // scores 0.5, 0.881, 0.269, 0.731; with the bias expert 0 is first
        let (ids, w) = route(&logits, &bias, 2, false, true, 2.0);
        assert_eq!(ids, vec![0, 1]);
        let (p0, p1) = (sigmoid(0.0), sigmoid(2.0));
        assert!(close(w[0], 2.0 * p0 / (p0 + p1)) && close(w[1], 2.0 * p1 / (p0 + p1)), "{w:?}");
        // bias on the logits: 1, 2, -1, 1 -> expert 1 first, then the tie of 0 and 3 goes to the lower id
        let (ids, w) = route(&logits, &bias, 2, true, false, 1.0);
        assert_eq!(ids, vec![1, 0]);
        assert!(close(w[0], p1) && close(w[1], p0));
    }

    #[test]
    fn attention_shares_one_key_head_among_all_query_heads() {
        // 2 query heads, 1 key/value head, width 2, two cells
        let kc = [1.0f32, 0.0, 0.0, 1.0];
        let vc = [10.0f32, 0.0, 0.0, 20.0];
        let q = [50.0f32, 0.0, 0.0, 50.0];
        let o = attend(&q, &kc, &vc, 2, 1, 2, None, false);
        // each head points hard at one cell
        assert!((o[0] - 10.0).abs() < 1e-3 && o[1].abs() < 1e-3 && o[2].abs() < 1e-3 && (o[3] - 20.0).abs() < 1e-3, "{o:?}");
        // limited to cell 0, both heads read its value
        let o = attend(&q, &kc, &vc, 2, 1, 2, Some(&[0]), false);
        assert!((o[0] - 10.0).abs() < 1e-5 && (o[2] - 10.0).abs() < 1e-5, "{o:?}");
        // equal scores give the mean of the values
        let o = attend(&[0.0, 0.0, 0.0, 0.0], &kc, &vc, 2, 1, 2, None, false);
        assert!(close(o[0], 5.0) && close(o[1], 10.0), "{o:?}");
        // three equal cells: a third is not a half-precision number, so the rounded weights no longer add up to one
        let (kc3, vc3) = ([0.0f32; 6], [3.0f32, 0.0, 3.0, 0.0, 3.0, 0.0]);
        let exact = attend(&[0.0, 0.0, 0.0, 0.0], &kc3, &vc3, 2, 1, 2, None, false);
        let half = attend(&[0.0, 0.0, 0.0, 0.0], &kc3, &vc3, 2, 1, 2, None, true);
        assert!(close(exact[0], 3.0));
        let third = half::f16::from_f32(1.0 / 3.0).to_f32();
        assert!(close(half[0], 9.0 * third) && half[0] != exact[0], "{half:?}");
    }
}

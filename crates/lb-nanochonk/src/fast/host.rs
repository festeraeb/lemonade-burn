//! The steps of a pass that stay on the processor when cards do the big products, written for speed where `math.rs` is written to
//! give llama.cpp's exact bits. Each is checked against its `math.rs` twin in the tests below (same values up to the order of
//! f32 sums).

use super::kern::{self, Rows, Simd};
use crate::math::DeltaGeom;
use lb_gguf::QuantMat;
use rayon::prelude::*;

/// Rows a task of [`mv`] takes.
const ROWS_A_TASK: usize = 64;
/// Tasks the heads of a delta-net layer are shared among.
const HEAD_TASKS: usize = 4;

/// `out[r] = W[r] . x` in exact f32.
pub fn mv(s: Simd, w: &QuantMat<'_>, x: &[f32]) -> Vec<f32> {
    assert_eq!(x.len(), w.cols);
    let rows = Rows::of(w);
    let mut out = vec![0f32; w.rows];
    if w.rows <= ROWS_A_TASK {
        // SAFETY: `out` has `rows` values, `x` has `cols`
        unsafe { kern::rows_dot(s, &rows, x.as_ptr(), out.as_mut_ptr()) };
        return out;
    }
    out.par_chunks_mut(ROWS_A_TASK).enumerate().for_each(|(i, o)| {
        let part = rows.part(i * ROWS_A_TASK, o.len());
        // SAFETY: `o` has as many values as `part` has rows
        unsafe { kern::rows_dot(s, &part, x.as_ptr(), o.as_mut_ptr()) };
    });
    out
}

/// `mix @ streams`: row `i` is `sum_j mix[i * ns + j] * streams[j]` (what a write leaves before it adds the update).
pub fn mixed(s: Simd, streams: &[f32], mix: &[f32], ns: usize) -> Vec<f32> {
    let n = streams.len() / ns;
    let mut out = vec![0f32; ns * n];
    for i in 0..ns {
        for j in 0..ns {
            kern::axpy(s, mix[i * ns + j], &streams[j * n..(j + 1) * n], &mut out[i * n..(i + 1) * n]);
        }
    }
    out
}

/// `sum_j w[j] * streams[j]`: a read without its norm, or any other weighted sum of the streams.
pub fn combo(s: Simd, streams: &[f32], w: &[f32]) -> Vec<f32> {
    let n = streams.len() / w.len();
    let mut out = vec![0f32; n];
    for (j, &wj) in w.iter().enumerate() {
        kern::axpy(s, wj, &streams[j * n..(j + 1) * n], &mut out);
    }
    out
}

/// A read: the weighted sum of the streams, the RMS norm, the norm's weight.
pub fn read(s: Simd, streams: &[f32], w: &[f32], norm: &[f32], eps: f32) -> Vec<f32> {
    let mut x = combo(s, streams, w);
    kern::rms_norm_w(s, &mut x, norm, eps);
    x
}

/// A write: `streams = mix @ streams + w (x) update`.
pub fn write(s: Simd, streams: &mut Vec<f32>, mix: &[f32], w: &[f32], update: &[f32]) {
    let ns = w.len();
    let n = update.len();
    let mut out = mixed(s, streams, mix, ns);
    for i in 0..ns {
        kern::axpy(s, w[i], update, &mut out[i * n..(i + 1) * n]);
    }
    *streams = out;
}

/// The weights of a causal convolution with one run of channels a tap (`[tap][channel]`), from the file's `[channel][tap]`.
pub fn conv_taps(w: &[f32], kd: usize) -> Vec<f32> {
    let ch = w.len() / kd;
    let mut out = vec![0f32; w.len()];
    for c in 0..ch {
        for t in 0..kd {
            out[t * ch + c] = w[c * kd + t];
        }
    }
    out
}

/// `math::conv_step` with the weights of [`conv_taps`].
pub fn conv_step(s: Simd, state: &mut [f32], x: &[f32], taps: &[f32], kd: usize) -> Vec<f32> {
    let ch = x.len();
    debug_assert_eq!(state.len(), (kd - 1) * ch);
    let mut out = vec![0f32; ch];
    for t in 0..kd - 1 {
        kern::add_mul(s, &state[t * ch..(t + 1) * ch], &taps[t * ch..(t + 1) * ch], &mut out);
    }
    kern::add_mul(s, x, &taps[(kd - 1) * ch..], &mut out);
    kern::silu(s, &mut out);
    state.copy_within(ch.., 0);
    state[(kd - 2) * ch..].copy_from_slice(x);
    out
}

fn l2_norm(s: Simd, x: &mut [f32], eps: f32) {
    let r = 1.0 / (kern::sum_sq(s, x) + eps).sqrt();
    x.iter_mut().for_each(|v| *v *= r);
}

/// `math::delta_token`: `mixed` is q `[head][d]`, k `[update][head][d]`, value `[update][head][v]`; q and k are normalised in
/// place.
pub fn delta_token(s: Simd, geo: &DeltaGeom, mixed: &mut [f32], beta: &[f32], g: &[f32], st: &mut [f32]) -> Vec<f32> {
    let (h, d, v, r) = (geo.heads, geo.d, geo.v, geo.r);
    debug_assert_eq!(mixed.len(), h * (d + r * (d + v)));
    let (qk, val) = mixed.split_at_mut(h * d * (1 + r));
    qk.chunks_exact_mut(d).for_each(|x| l2_norm(s, x, 1e-6));
    let (q, k) = qk.split_at(h * d);
    let val = &*val;
    let scale = 1.0 / (d as f32).sqrt();
    let mut out = vec![0f32; h * v];
    // a few heads a task: a layer's state (0.8 MB here) is not in a processor's cache when its turn comes, so the work is bound
    // by memory, and four tasks fetch it four times as fast; a task a head would cost more in wake-ups than it saves
    let per = h.div_ceil(HEAD_TASKS).max(1);
    st.par_chunks_mut(per * v * d).zip(out.par_chunks_mut(per * v)).enumerate().for_each(|(c, (sc, oc))| {
        let mut t = vec![0f32; v];
        for (i, (sh, oh)) in sc.chunks_exact_mut(v * d).zip(oc.chunks_exact_mut(v)).enumerate() {
            let hh = c * per + i;
            let ks: Vec<&[f32]> = (0..r).map(|u| &k[(u * h + hh) * d..(u * h + hh + 1) * d]).collect();
            let vs: Vec<&[f32]> = (0..r).map(|u| &val[(u * h + hh) * v..(u * h + hh + 1) * v]).collect();
            let bs: Vec<f32> = (0..r).map(|u| beta[u * h + hh]).collect();
            kern::delta_head(s, sh, &q[hh * d..(hh + 1) * d], &ks, &vs, &bs, g[hh].exp(), scale, oh, &mut t);
        }
    });
    out
}

/// What a gated delta-net layer does between its six products and its output product (`Model::delta`): the convolution over
/// q, k and v, the state's updates, the output gate, the RMS norm of each head and the norm's weight.
#[allow(clippy::too_many_arguments)]
pub fn delta_mid(s: Simd, geo: &DeltaGeom, kd: usize, taps: &[f32], six: [&[f32]; 6], dt_b: &[f32], a: &[f32], decay_min: f32, norm: &[f32], eps: f32, conv: &mut [f32], state: &mut [f32]) -> Vec<f32> {
    let [q, k, v, beta, alpha, gate] = six;
    let mut qkv = Vec::with_capacity(q.len() + k.len() + v.len());
    qkv.extend_from_slice(q);
    qkv.extend_from_slice(k);
    qkv.extend_from_slice(v);
    let mut mixed = conv_step(s, conv, &qkv, taps, kd);
    let mut beta = beta.to_vec();
    kern::sigmoid(s, &mut beta);
    let mut g: Vec<f32> = alpha.iter().zip(dt_b).zip(a).map(|((x, b), sc)| crate::math::softplus(x + b) * sc).collect();
    if decay_min < 0.0 {
        g.iter_mut().for_each(|x| *x = x.clamp(decay_min, 0.0));
    }
    let mut out = delta_token(s, geo, &mut mixed, &beta, &g, state);
    let mut z = gate.to_vec();
    kern::silu(s, &mut z);
    out.iter_mut().zip(&z).for_each(|(o, z)| *o *= z);
    for (head, w) in out.chunks_exact_mut(geo.v).zip(norm.chunks_exact(geo.v)) {
        kern::rms_norm_w(s, head, w, eps);
    }
    out
}

/// Cells a task of [`attend`] takes: their keys (or values) stay in a core's own cache while every head reads them.
const CELLS: usize = 64;

/// `math::attend` for one key/value head shared by all query heads (this family), its sums in another order: every cell is fetched once for
/// all heads, not once a head.
pub fn attend(s: Simd, q: &[f32], kc: &[f32], vc: &[f32], n_head: usize, dim: usize, cells: Option<&[usize]>) -> Vec<f32> {
    let m = cells.map_or(kc.len() / dim, |c| c.len());
    let cell = |i: usize| cells.map_or(i, |c| c[i]);
    let scale = 1.0 / (dim as f32).sqrt();
    // [cell][head]
    let mut p = vec![0f32; m * n_head];
    let score = |(t, o): (usize, &mut [f32])| {
        for (i, o) in o.chunks_exact_mut(n_head).enumerate() {
            let k = &kc[cell(t * CELLS + i) * dim..][..dim];
            for (o, qh) in o.iter_mut().zip(q.chunks_exact(dim)) {
                *o = kern::dot(s, qh, k) * scale;
            }
        }
    };
    let many = m > 2 * CELLS;
    if many {
        p.par_chunks_mut(CELLS * n_head).enumerate().for_each(score);
    } else {
        p.chunks_mut(CELLS * n_head).enumerate().for_each(score);
    }
    let mut top = vec![f32::NEG_INFINITY; n_head];
    p.chunks_exact(n_head).for_each(|r| top.iter_mut().zip(r).for_each(|(t, v)| *t = t.max(*v)));
    p.chunks_exact_mut(n_head).for_each(|r| r.iter_mut().zip(&top).for_each(|(v, t)| *v -= t));
    if many {
        p.par_chunks_mut(CELLS * n_head).for_each(|r| kern::exp(s, r));
    } else {
        kern::exp(s, &mut p);
    }
    let mut sum = vec![0f32; n_head];
    p.chunks_exact(n_head).for_each(|r| sum.iter_mut().zip(r).for_each(|(t, v)| *t += v));
    let gather = |(t, r): (usize, &[f32])| {
        let mut o = vec![0f32; n_head * dim];
        for (i, r) in r.chunks_exact(n_head).enumerate() {
            let v = &vc[cell(t * CELLS + i) * dim..][..dim];
            for ((oh, p), z) in o.chunks_exact_mut(dim).zip(r).zip(&sum) {
                kern::axpy(s, p / z, v, oh);
            }
        }
        o
    };
    let add = |mut a: Vec<f32>, b: Vec<f32>| {
        a.iter_mut().zip(&b).for_each(|(a, b)| *a += b);
        a
    };
    // the parts are added in their order, so that a text is the same every time
    let parts: Vec<Vec<f32>> = if many { p.par_chunks(CELLS * n_head).enumerate().map(gather).collect() } else { p.chunks(CELLS * n_head).enumerate().map(gather).collect() };
    parts.into_iter().reduce(add).unwrap_or_else(|| vec![0f32; n_head * dim])
}

/// `math::route` without sorting all the scores: the `keep` best by the biased score (ties to the lower index), their unbiased
/// scores divided by their sum and scaled.
pub fn route(s: Simd, logits: &[f32], bias: &[f32], keep: usize, bias_on_logits: bool, norm: bool, scale: f32) -> (Vec<usize>, Vec<f32>) {
    let (ids, w, _) = route_near(s, logits, bias, keep, 0, bias_on_logits, norm, scale);
    (ids, w)
}

/// [`route`] with the `near` next best by the same biased score behind it (the runners-up the routing scrape records).
#[allow(clippy::too_many_arguments)]
pub fn route_near(s: Simd, logits: &[f32], bias: &[f32], keep: usize, near: usize, bias_on_logits: bool, norm: bool, scale: f32) -> (Vec<usize>, Vec<f32>, Vec<usize>) {
    let all = keep + near;
    let mut probs = logits.to_vec();
    kern::sigmoid(s, &mut probs);
    // the best so far, best first
    let mut top: Vec<(f32, usize)> = Vec::with_capacity(all + 1);
    for i in 0..logits.len() {
        let v = if bias_on_logits { logits[i] } else { probs[i] } + bias[i];
        if top.len() == all && !(v > top[all - 1].0) {
            continue;
        }
        // behind every entry that is at least as good: an equal score keeps the lower index in front
        let at = top.iter().position(|&(t, _)| v > t).unwrap_or(top.len());
        top.insert(at, (v, i));
        top.truncate(all);
    }
    let ids: Vec<usize> = top.iter().take(keep).map(|x| x.1).collect();
    let runners: Vec<usize> = top.iter().skip(keep).map(|x| x.1).collect();
    let mut w: Vec<f32> = ids.iter().map(|&i| probs[i]).collect();
    if norm {
        let sum = w.iter().sum::<f32>().max(6.103515625e-5);
        w.iter_mut().for_each(|x| *x /= sum);
    }
    if scale != 0.0 && scale != 1.0 {
        w.iter_mut().for_each(|x| *x *= scale);
    }
    (ids, w, runners)
}

/// One routed expert from the bytes of its two matrices: `down(relu_sqr(up(x)))`, its rows shared among the pool's threads.
pub fn expert(s: Simd, up: &QuantMat<'_>, down: &QuantMat<'_>, narrow: &[f32], clamp: f32) -> Vec<f32> {
    let mut h = mv(s, up, narrow);
    kern::relu_sqr(s, &mut h, clamp);
    mv(s, down, &h)
}

/// [`expert`] on the calling thread alone: for several experts at once, one a thread (measured on c4, an expert of 3.34 MB: 0.48 ms
/// on one thread, 0.25 ms shared among 24, so five side by side are done in the time of two shared ones).
pub fn expert_one(s: Simd, up: &QuantMat<'_>, down: &QuantMat<'_>, narrow: &[f32], clamp: f32) -> Vec<f32> {
    assert!(narrow.len() == up.cols && up.rows == down.cols);
    let mut h = vec![0f32; up.rows];
    // SAFETY: `h` has `up.rows` values, `narrow` has `up.cols`
    unsafe { kern::rows_dot(s, &Rows::of(up), narrow.as_ptr(), h.as_mut_ptr()) };
    kern::relu_sqr(s, &mut h, clamp);
    let mut y = vec![0f32; down.rows];
    // SAFETY: `y` has `down.rows` values, `h` has `down.cols`
    unsafe { kern::rows_dot(s, &Rows::of(down), h.as_ptr(), y.as_mut_ptr()) };
    y
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math;

    fn rng(seed: u64) -> impl FnMut() -> f32 {
        let mut x = seed | 1;
        move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            ((x >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        }
    }

    fn near(a: &[f32], b: &[f32], tol: f32) {
        assert_eq!(a.len(), b.len());
        let top = b.iter().fold(1e-30f32, |m, v| m.max(v.abs()));
        let d = a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs())) / top;
        assert!(d < tol, "differs by {d:e}");
    }

    #[test]
    fn attention_is_that_of_math_with_and_without_chosen_cells() {
        let mut r = rng(91);
        let (heads, dim) = (4usize, 32usize);
        for n in [1usize, 5, 130, 700] {
            let q: Vec<f32> = (0..heads * dim).map(|_| r() * 2.0).collect();
            let kc: Vec<f32> = (0..n * dim).map(|_| r()).collect();
            let vc: Vec<f32> = (0..n * dim).map(|_| r()).collect();
            let some: Vec<usize> = (0..n).filter(|i| i % 3 != 1).collect();
            for s in levels() {
                near(&attend(s, &q, &kc, &vc, heads, dim, None), &math::attend(&q, &kc, &vc, heads, 1, dim, None, false), 2e-6);
                near(&attend(s, &q, &kc, &vc, heads, dim, Some(&some)), &math::attend(&q, &kc, &vc, heads, 1, dim, Some(&some), false), 2e-6);
            }
        }
    }

    fn levels() -> Vec<Simd> {
        let mut v = vec![Simd::None];
        match kern::simd() {
            Simd::Avx512 => v.extend([Simd::Avx, Simd::Avx2, Simd::Avx512]),
            Simd::Avx2 => v.extend([Simd::Avx, Simd::Avx2]),
            Simd::Avx => v.push(Simd::Avx),
            Simd::None => {}
        }
        v
    }

    #[test]
    fn reads_and_writes_are_those_of_the_reference() {
        let mut r = rng(7);
        let (ns, n) = (3, 96);
        let streams: Vec<f32> = (0..ns * n).map(|_| r()).collect();
        let (rd, norm): (Vec<f32>, Vec<f32>) = ((0..ns).map(|_| r()).collect(), (0..n).map(|_| r()).collect());
        let (mix, wr, up): (Vec<f32>, Vec<f32>, Vec<f32>) = ((0..ns * ns).map(|_| r()).collect(), (0..ns).map(|_| r()).collect(), (0..n).map(|_| r()).collect());
        for s in levels() {
            near(&read(s, &streams, &rd, &norm, 1e-6), &math::rms_norm_w(&math::hc_read(&streams, &rd, n), &norm, 1e-6), 1e-5);
            let (mut a, mut b) = (streams.clone(), streams.clone());
            write(s, &mut a, &mix, &wr, &up);
            math::hc_write(&mut b, &mix, &wr, &up);
            near(&a, &b, 1e-5);
        }
    }

    #[test]
    fn the_delta_net_between_its_products_is_that_of_the_reference() {
        let mut r = rng(11);
        let geo = DeltaGeom { heads: 3, d: 32, v: 16, r: 3 };
        let (kd, ch) = (4usize, 3 * (32 + 3 * (32 + 16)));
        let w: Vec<f32> = (0..ch * kd).map(|_| r() * 0.5).collect();
        let taps = conv_taps(&w, kd);
        let (dt_b, a): (Vec<f32>, Vec<f32>) = ((0..geo.heads).map(|_| r()).collect(), (0..geo.heads).map(|_| -r().abs()).collect());
        let norm: Vec<f32> = (0..geo.heads * geo.v).map(|_| r()).collect();
        for s in levels() {
            let (mut c1, mut c2) = (vec![0f32; (kd - 1) * ch], vec![0f32; (kd - 1) * ch]);
            let (mut s1, mut s2) = (vec![0f32; geo.heads * geo.v * geo.d], vec![0f32; geo.heads * geo.v * geo.d]);
            // several tokens, so that the convolution's window and the state carry something
            for _ in 0..5 {
                let q: Vec<f32> = (0..geo.heads * geo.d).map(|_| r()).collect();
                let k: Vec<f32> = (0..geo.r * geo.heads * geo.d).map(|_| r()).collect();
                let v: Vec<f32> = (0..geo.r * geo.heads * geo.v).map(|_| r()).collect();
                let beta: Vec<f32> = (0..geo.r * geo.heads).map(|_| r() * 3.0).collect();
                let alpha: Vec<f32> = (0..geo.heads).map(|_| r() * 3.0).collect();
                let gate: Vec<f32> = (0..geo.heads * geo.v).map(|_| r() * 3.0).collect();
                let got = delta_mid(s, &geo, kd, &taps, [&q, &k, &v, &beta, &alpha, &gate], &dt_b, &a, -5.0, &norm, 1e-6, &mut c1, &mut s1);
                // the reference, step by step as `Model::delta` does
                let mut qkv = q.clone();
                qkv.extend(&k);
                qkv.extend(&v);
                let mixed = math::conv_step(&mut c2, &qkv, &w, kd);
                let b: Vec<f32> = beta.iter().map(|x| math::sigmoid(*x)).collect();
                let g: Vec<f32> = alpha.iter().zip(&dt_b).zip(&a).map(|((x, b), sc)| (math::softplus(x + b) * sc).clamp(-5.0, 0.0)).collect();
                let mut want = math::delta_token(&geo, &mixed, &b, &g, &mut s2);
                want.iter_mut().zip(&gate).for_each(|(o, z)| *o *= math::silu(*z));
                let mut normed = Vec::new();
                for head in want.chunks_exact(geo.v) {
                    normed.extend(math::rms_norm(head, 1e-6));
                }
                normed.iter_mut().zip(&norm).for_each(|(o, w)| *o *= w);
                near(&got, &normed, 2e-4);
                near(&s1, &s2, 2e-4);
                near(&c1, &c2, 1e-6);
            }
        }
    }

    #[test]
    fn the_router_picks_what_the_reference_picks() {
        let mut r = rng(23);
        for round in 0..200 {
            let n = 512;
            // some rounds with many equal scores, so that the order among equals is tried
            let logits: Vec<f32> = (0..n).map(|_| if round % 4 == 0 { (r() * 3.0).round() } else { r() * 4.0 }).collect();
            let bias: Vec<f32> = (0..n).map(|_| if round % 4 == 0 { 0.0 } else { r() * 0.1 }).collect();
            for on_logits in [false, true] {
                let (ids, w) = math::route(&logits, &bias, 10, on_logits, true, 3.16);
                for s in levels() {
                    let (i2, w2) = route(s, &logits, &bias, 10, on_logits, true, 3.16);
                    // with equal sigmoid scores the two sigmoids (libm and vector code) may order neighbours differently
                    if round % 4 != 0 || on_logits {
                        assert_eq!(ids, i2, "round {round} {on_logits} {s:?}");
                        near(&w2, &w, 1e-5);
                    } else {
                        let (mut a, mut b) = (w.clone(), w2.clone());
                        a.sort_by(|x, y| x.partial_cmp(y).unwrap());
                        b.sort_by(|x, y| x.partial_cmp(y).unwrap());
                        near(&b, &a, 1e-5);
                    }
                }
            }
        }
    }

    #[test]
    fn a_product_and_an_expert_are_those_of_the_row_reader() {
        use lb_gguf::GgmlType;
        let mut r = rng(5);
        let (rows, cols) = (200usize, 96usize);
        let mut bytes = vec![0u8; rows * cols / 32 * 34];
        for b in bytes.chunks_mut(34) {
            b[..2].copy_from_slice(&half::f16::from_f32(0.01).to_le_bytes());
            b[2..].iter_mut().for_each(|x| *x = (r() * 127.0) as i8 as u8);
        }
        let w = QuantMat::new(GgmlType::Q8_0, rows, cols, &bytes);
        let x: Vec<f32> = (0..cols).map(|_| r()).collect();
        let want: Vec<f32> = (0..rows).map(|i| w.dot(i, &x)).collect();
        for s in levels() {
            near(&mv(s, &w, &x), &want, 1e-5);
        }
        // an expert alone on a thread is the shared one: `up` 96 x 192, `down` 192 x 96
        let q8 = |rows: usize, cols: usize, r: &mut dyn FnMut() -> f32| {
            let mut b = vec![0u8; rows * cols / 32 * 34];
            for blk in b.chunks_mut(34) {
                blk[..2].copy_from_slice(&half::f16::from_f32(0.02).to_le_bytes());
                blk[2..].iter_mut().for_each(|x| *x = (r() * 127.0) as i8 as u8);
            }
            b
        };
        let (b2, b3) = (q8(96, 192, &mut r), q8(192, 96, &mut r));
        let (up, down) = (QuantMat::new(GgmlType::Q8_0, 96, 192, &b2), QuantMat::new(GgmlType::Q8_0, 192, 96, &b3));
        let xin: Vec<f32> = (0..192).map(|_| r()).collect();
        for s in levels() {
            near(&expert_one(s, &up, &down, &xin, 16.0), &expert(s, &up, &down, &xin, 16.0), 1e-6);
        }
    }

    /// Not a check: the time of each step of a delta-net layer at this model's sizes, a level of vector code at a time.
    /// `cargo test --release -p lb-nanochonk --lib -- --ignored --nocapture step_times`
    #[test]
    #[ignore]
    fn step_times() {
        use std::time::Instant;
        let mut r = rng(3);
        let geo = DeltaGeom { heads: 24, d: 128, v: 64, r: 3 };
        let (kd, ch) = (4usize, 24 * (128 + 3 * (128 + 64)));
        let taps: Vec<f32> = (0..ch * kd).map(|_| r() * 0.5).collect();
        let x: Vec<f32> = (0..ch).map(|_| r()).collect();
        let beta: Vec<f32> = (0..72).map(|_| r().abs()).collect();
        let g: Vec<f32> = (0..24).map(|_| -r().abs()).collect();
        let n = 200;
        for s in levels() {
            let mut conv = vec![0.1f32; (kd - 1) * ch];
            let mut st = vec![0.01f32; 24 * 64 * 128];
            let t = Instant::now();
            for _ in 0..n {
                std::hint::black_box(conv_step(s, &mut conv, &x, &taps, kd));
            }
            let t_conv = t.elapsed().as_secs_f64() / n as f64 * 1e6;
            let mut v = x.clone();
            let t = Instant::now();
            for _ in 0..n {
                kern::silu(s, &mut v);
            }
            let t_silu = t.elapsed().as_secs_f64() / n as f64 * 1e6;
            let t = Instant::now();
            for _ in 0..n {
                let mut mixed = x.clone();
                std::hint::black_box(delta_token(s, &geo, &mut mixed, &beta, &g, &mut st));
            }
            let t_delta = t.elapsed().as_secs_f64() / n as f64 * 1e6;
            println!("{s:?}: convolution with its SiLU {t_conv:.0} us (SiLU of {ch} alone {t_silu:.0} us), state updates {t_delta:.0} us");
        }
    }

    /// Not a check: the time of one routed expert of this model's size on the processor, with all of the pool's threads and
    /// with one. `cargo test --release -p lb-nanochonk --lib -- --ignored --nocapture expert_times`
    #[test]
    #[ignore]
    fn expert_times() {
        use lb_gguf::GgmlType;
        use std::time::Instant;
        let mut r = rng(9);
        let (ff, lat) = (4096usize, 768usize);
        let mk = |rows: usize, cols: usize, r: &mut dyn FnMut() -> f32| {
            let mut b = vec![0u8; rows * cols / 32 * 17];
            for blk in b.chunks_mut(17) {
                blk[0] = 118;
                blk[1..].iter_mut().for_each(|x| *x = (r() * 127.0) as i8 as u8);
            }
            b
        };
        let (ub, db) = (mk(ff, lat, &mut r), mk(lat, ff, &mut r));
        let (up, down) = (QuantMat::new(GgmlType::MXFP4, ff, lat, &ub), QuantMat::new(GgmlType::MXFP4, lat, ff, &db));
        let x: Vec<f32> = (0..lat).map(|_| r()).collect();
        let one = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        for s in levels() {
            let n = 20;
            let t = Instant::now();
            for _ in 0..n {
                std::hint::black_box(expert(s, &up, &down, &x, 16.0));
            }
            let all = t.elapsed().as_secs_f64() / n as f64 * 1e6;
            let t = Instant::now();
            one.install(|| {
                for _ in 0..n {
                    std::hint::black_box(expert(s, &up, &down, &x, 16.0));
                }
            });
            let single = t.elapsed().as_secs_f64() / n as f64 * 1e6;
            println!("{s:?}: one expert (3.34 MB) {all:.0} us with {} threads, {single:.0} us with one ({:.2} GB/s a thread)", rayon::current_num_threads(), 3.34e-3 / (single * 1e-6));
        }
    }
}

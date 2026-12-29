//! The pieces of the muse-glimmer forward pass that are not a matmul. Scalar reference code, one token row at a time, written to
//! give ggml's CPU numbers: the comments name the ggml routine each one follows.

pub use lb_inkling2::math::{norm_row, rms_row, sigmoid, softcap};

/// `x * sigmoid(x)`.
#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// f32 -> f16 -> f32: what a value is after llama.cpp's key/value cache (stored as F16) hands it back.
#[inline]
pub fn f16r(x: f32) -> f32 {
    half::f16::from_f32(x).to_f32()
}

/// The (cos, sin) pairs of one position for a head of `n_dims` values: `ggml_rope_cache_init` with no frequency factors and no
/// YaRN (`freq_scale = 1`, `ext_factor = 0`). ggml multiplies the angle down pair by pair in f32; so does this, because computing
/// each angle afresh gives other last bits at high pairs.
pub fn rope_table(pos: usize, n_dims: usize, base: f32) -> Vec<(f32, f32)> {
    let theta_scale = base.powf(-2.0 / n_dims as f32);
    let mut theta = pos as f32;
    (0..n_dims / 2)
        .map(|_| {
            let cs = (theta.cos(), theta.sin());
            theta *= theta_scale;
            cs
        })
        .collect()
}

/// Rotate every head of `x` (`heads * n_dims`) in place: ggml's `GGML_ROPE_TYPE_NORMAL`, neighbours (2i, 2i + 1) form a pair.
pub fn rope(x: &mut [f32], n_dims: usize, table: &[(f32, f32)]) {
    debug_assert_eq!(table.len() * 2, n_dims);
    for head in x.chunks_exact_mut(n_dims) {
        for (pair, &(c, s)) in head.chunks_exact_mut(2).zip(table) {
            let (x0, x1) = (pair[0], pair[1]);
            pair[0] = x0 * c - x1 * s;
            pair[1] = x0 * s + x1 * c;
        }
    }
}

/// The per-head norm of the queries or keys: RMS over each head's `w.len()` values, times `w`.
pub fn norm_heads(x: &mut [f32], w: &[f32], eps: f32) {
    for head in x.chunks_exact_mut(w.len()) {
        norm_row(head, w, eps);
    }
}

/// Softmax as `ggml_vec_soft_max_f32`: exp of (x - max) in f32, the sum in f64.
pub fn softmax(logits: &mut [f32]) {
    let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0f64;
    for l in logits.iter_mut() {
        *l = (*l - mx).exp();
        sum += *l as f64;
    }
    let inv = (1.0 / sum) as f32;
    logits.iter_mut().for_each(|l| *l *= inv);
}

/// Which keys a query at `q_pos` may read: those at or before it, and on a sliding-window layer only the last `window` positions
/// (llama.cpp masks a key when `q_pos - key_pos >= n_swa`).
#[inline]
pub fn visible(key_pos: usize, q_pos: usize, window: Option<usize>) -> bool {
    key_pos <= q_pos && window.is_none_or(|w| q_pos - key_pos < w)
}

/// One query token against the stored keys and values. `q` is `n_head * hd`; `k` and `v` hold `pos.len()` rows of
/// `n_head_kv * hd`. Head `h` reads key/value head `h / (n_head / n_head_kv)`, as ggml's `mul_mat` broadcasts the smaller head
/// count. Scores are `q . k / sqrt(hd)`. Returns `n_head * hd`.
#[allow(clippy::too_many_arguments)]
pub fn attend(q: &[f32], k: &[f32], v: &[f32], pos: &[usize], q_pos: usize, window: Option<usize>, n_head: usize, n_head_kv: usize, hd: usize) -> Vec<f32> {
    let kvd = n_head_kv * hd;
    debug_assert_eq!(q.len(), n_head * hd);
    debug_assert_eq!(k.len(), pos.len() * kvd);
    debug_assert_eq!(v.len(), pos.len() * kvd);
    let group = n_head / n_head_kv;
    let scale = 1.0 / (hd as f32).sqrt();
    let keys: Vec<usize> = (0..pos.len()).filter(|&i| visible(pos[i], q_pos, window)).collect();
    let mut out = vec![0f32; n_head * hd];
    let mut p = vec![0f32; keys.len()];
    for h in 0..n_head {
        let kvh = h / group;
        let qh = &q[h * hd..(h + 1) * hd];
        for (pv, &i) in p.iter_mut().zip(&keys) {
            let ki = &k[i * kvd + kvh * hd..i * kvd + (kvh + 1) * hd];
            *pv = scale * qh.iter().zip(ki).map(|(a, b)| a * b).sum::<f32>();
        }
        softmax(&mut p);
        let o = &mut out[h * hd..(h + 1) * hd];
        for (&w, &i) in p.iter().zip(&keys) {
            let vi = &v[i * kvd + kvh * hd..i * kvd + (kvh + 1) * hd];
            for (ov, vv) in o.iter_mut().zip(vi) {
                *ov += w * vv;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn silu_is_x_times_sigmoid() {
        for x in [-6.0f32, -1.0, 0.0, 0.5, 3.0] {
            assert!((silu(x) - x * sigmoid(x)).abs() < 1e-6, "{x}");
        }
        assert_eq!(silu(0.0), 0.0);
    }

    #[test]
    fn position_0_rotates_nothing_and_a_rotation_keeps_each_pairs_length() {
        let mut x: Vec<f32> = (0..16).map(|i| i as f32 * 0.25 - 1.0).collect();
        let before = x.clone();
        rope(&mut x, 8, &rope_table(0, 8, 10000.0));
        assert_eq!(x, before);
        rope(&mut x, 8, &rope_table(7, 8, 10000.0));
        assert_ne!(x, before);
        for (a, b) in x.chunks_exact(2).zip(before.chunks_exact(2)) {
            assert!(((a[0] * a[0] + a[1] * a[1]) - (b[0] * b[0] + b[1] * b[1])).abs() < 1e-4);
        }
    }

    #[test]
    fn the_first_pair_turns_by_the_position_and_later_pairs_by_less() {
        let t = rope_table(3, 4, 100.0);
        assert!((t[0].0 - 3f32.cos()).abs() < 1e-6 && (t[0].1 - 3f32.sin()).abs() < 1e-6);
        // second pair: 3 * 100^(-2/4) = 0.3
        assert!((t[1].0 - 0.3f32.cos()).abs() < 1e-6 && (t[1].1 - 0.3f32.sin()).abs() < 1e-6);
        // a query and a key rotated by positions p and p + d score the same for every p: only the distance counts
        let (q, k) = ([0.3f32, -1.2, 0.7, 0.1], [1.1f32, 0.4, -0.6, 0.9]);
        let score = |pq: usize, pk: usize| {
            let (mut a, mut b) = (q, k);
            rope(&mut a, 4, &rope_table(pq, 4, 100.0));
            rope(&mut b, 4, &rope_table(pk, 4, 100.0));
            a.iter().zip(&b).map(|(x, y)| x * y).sum::<f32>()
        };
        assert!((score(5, 2) - score(40, 37)).abs() < 1e-4);
    }

    #[test]
    fn each_head_is_normed_by_itself() {
        let mut x = vec![3.0f32, 4.0, 0.0, 0.0, 30.0, 40.0, 0.0, 0.0];
        norm_heads(&mut x, &[1.0, 1.0, 2.0, 2.0], 0.0);
        // rms of (3, 4, 0, 0) is 2.5
        assert!((x[0] - 1.2).abs() < 1e-6 && (x[1] - 1.6).abs() < 1e-6);
        assert!((x[4] - 1.2).abs() < 1e-5 && (x[5] - 1.6).abs() < 1e-5, "a head ten times as large norms to the same values");
    }

    #[test]
    fn softmax_sums_to_one_and_keeps_the_order() {
        let mut p = vec![1.0f32, 3.0, 2.0];
        softmax(&mut p);
        assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert!(p[1] > p[2] && p[2] > p[0]);
    }

    #[test]
    fn a_key_is_seen_at_or_before_the_query_and_inside_the_window() {
        assert!(visible(4, 4, None) && visible(0, 4, None) && !visible(5, 4, None));
        // a window of 3 at position 10 reads positions 8, 9, 10
        assert!(visible(8, 10, Some(3)) && !visible(7, 10, Some(3)) && !visible(11, 10, Some(3)));
    }

    #[test]
    fn one_visible_key_gives_its_value_and_heads_share_key_heads_in_groups() {
        // 4 heads over 2 key/value heads of size 2: heads 0, 1 read kv head 0; heads 2, 3 read kv head 1
        let q = vec![1.0f32; 8];
        let k = vec![0.5f32; 4];
        let v = vec![1.0f32, 2.0, 3.0, 4.0];
        let out = attend(&q, &k, &v, &[0], 0, None, 4, 2, 2);
        assert_eq!(out, vec![1.0, 2.0, 1.0, 2.0, 3.0, 4.0, 3.0, 4.0]);
    }

    #[test]
    fn the_window_hides_old_keys_and_the_future_is_never_read() {
        // one head of size 2; three stored keys at positions 0, 1, 2 with values 10, 20, 30 in the first place
        let q = vec![1.0f32, 0.0];
        let k = vec![1.0f32, 0.0, 1.0, 0.0, 1.0, 0.0];
        let v = vec![10.0f32, 0.0, 20.0, 0.0, 30.0, 0.0];
        let pos = [0usize, 1, 2];
        // query at 1 without a window: equal scores for keys 0 and 1, key 2 is the future
        assert!((attend(&q, &k, &v, &pos, 1, None, 1, 1, 2)[0] - 15.0).abs() < 1e-5);
        // query at 2 with a window of 2: keys 1 and 2
        assert!((attend(&q, &k, &v, &pos, 2, Some(2), 1, 1, 2)[0] - 25.0).abs() < 1e-5);
        // and without: all three
        assert!((attend(&q, &k, &v, &pos, 2, None, 1, 1, 2)[0] - 20.0).abs() < 1e-5);
    }
}

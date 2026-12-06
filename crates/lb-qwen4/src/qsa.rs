//! QSA block selection (llama.cpp `build_qsa_sel` + `llama_memory_hybrid_idx_context::set_input_kpool`, in-order mode).
//!
//! A sequence's cells are grouped in blocks of `kpool` consecutive tokens. The token at position `p` sees the `(p + 1) / kpool`
//! blocks that are complete at or before it, plus the incomplete tail (its own block's tokens up to itself). Each block is
//! scored by one pooled key: the mean of its members' raw indexer keys (`index_k_proj` of the HC-mixed layer input), RMS
//! normed with `index_k_norm`, rotated (NEOX over the first `n_rot` values) to its FIRST member's position. A token's score
//! for a block is `sum_h relu(q_h . pooled) / sqrt(idx_dim)` over the indexer heads, `q_h` being `index_q_proj` per head, RMS
//! normed with `index_q_norm` and rotated to the token's position. The top `idx_top_k / kpool` blocks are kept (all of them
//! while fewer are visible), so up to `idx_top_k` = 2048 tokens attention is dense.

use crate::{Config, IdxW};
use lb_qwen35::{dot, matvec, rms_norm, rope_neox_raw};

/// Pushes this token's raw indexer key (and the pooled key when it completes a block) and returns the cells to attend to,
/// or `None` when that is every cell up to and including `pos`.
pub(crate) fn select(c: &Config, w: &IdxW<'_>, h: &[f32], pos: usize, raw: &mut Vec<f32>, pool: &mut Vec<f32>) -> Option<Vec<usize>> {
    let (kp, d) = (c.kpool, c.idx_dim);
    let mut k = vec![0f32; d];
    matvec(&w.k_proj, h, &mut k);
    raw.extend_from_slice(&k);
    let n = pos + 1;
    if n % kp == 0 {
        let j = n / kp - 1;
        let mut mean = vec![0f32; d];
        for t in j * kp..(j + 1) * kp {
            for (m, r) in mean.iter_mut().zip(&raw[t * d..(t + 1) * d]) {
                *m += r;
            }
        }
        mean.iter_mut().for_each(|m| *m /= kp as f32);
        let mut pk = rms_norm(&mean, &w.k_norm, c.eps);
        rope_neox_raw(&mut pk, j * kp, c.n_rot, c.rope_base);
        pool.extend_from_slice(&pk);
    }
    let n_top = c.idx_top_k / kp;
    let nv = n / kp;
    if nv <= n_top {
        return None;
    }
    let mut q = vec![0f32; c.idx_heads * d];
    matvec(&w.q_proj, h, &mut q);
    for hh in 0..c.idx_heads {
        let qn = rms_norm(&q[hh * d..(hh + 1) * d], &w.q_norm, c.eps);
        q[hh * d..(hh + 1) * d].copy_from_slice(&qn);
        rope_neox_raw(&mut q[hh * d..(hh + 1) * d], pos, c.n_rot, c.rope_base);
    }
    let sc = 1.0 / (d as f32).sqrt();
    let mut scores: Vec<(f32, usize)> = (0..nv)
        .map(|j| {
            let pk = &pool[j * d..(j + 1) * d];
            let s: f32 = (0..c.idx_heads).map(|hh| dot(&q[hh * d..(hh + 1) * d], pk).max(0.0) * sc).sum();
            (s, j)
        })
        .collect();
    scores.select_nth_unstable_by(n_top - 1, |a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    let mut blocks: Vec<usize> = scores[..n_top].iter().map(|x| x.1).collect();
    blocks.sort_unstable();
    let mut cells: Vec<usize> = blocks.iter().flat_map(|&j| j * kp..(j + 1) * kp).collect();
    cells.extend(nv * kp..n);
    Some(cells)
}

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
use lb_qwen35::{dot, matvec, rms_norm};

/// Pushes this token's raw indexer key (and the pooled key when it completes a block) and returns the cells to attend to,
/// or `None` when that is every cell up to and including `pos`.
pub(crate) fn select(c: &Config, w: &IdxW<'_>, h: &[f32], pos: usize, place: &dyn Fn(usize) -> crate::pics::At, raw: &mut Vec<f32>, pool: &mut Vec<f32>) -> Option<Vec<usize>> {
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
        crate::pics::rope(&mut pk, place(j * kp), c.n_rot, c.rope_base);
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
        crate::pics::rope(&mut q[hh * d..(hh + 1) * d], place(pos), c.n_rot, c.rope_base);
    }
    let sc = 1.0 / (d as f32).sqrt();
    let scores: Vec<f32> = (0..nv)
        .map(|j| {
            let pk = &pool[j * d..(j + 1) * d];
            (0..c.idx_heads).map(|hh| dot(&q[hh * d..(hh + 1) * d], pk).max(0.0) * sc).sum()
        })
        .collect();
    cells_from_scores(c, &scores, n)
}

/// The cells a token attends to, from the scores of the `n / kpool` complete blocks (`n` = the token's position + 1): the
/// `idx_top_k / kpool` best blocks (ties: the earlier block), in position order, plus the incomplete tail. `None` = every cell
/// (no more blocks than the budget). Shared by the CPU path above and the device path, which computes the scores on the card.
pub fn cells_from_scores(c: &Config, scores: &[f32], n: usize) -> Option<Vec<usize>> {
    pick_cells(c.kpool, c.idx_top_k, scores, n)
}

/// [`cells_from_scores`] from the two numbers of the geometry alone (`kp` = tokens a block, `top_k` = the cell budget): the
/// reference the card's block pick (`lb_q4_gpu` `qsa_select_kernel`) is checked against.
pub fn pick_cells(kp: usize, top_k: usize, scores: &[f32], n: usize) -> Option<Vec<usize>> {
    let n_top = top_k / kp;
    let nv = n / kp;
    assert_eq!(scores.len(), nv);
    if nv <= n_top {
        return None;
    }
    let mut ranked: Vec<(f32, usize)> = scores.iter().cloned().zip(0..nv).collect();
    ranked.select_nth_unstable_by(n_top - 1, |a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    let mut blocks: Vec<usize> = ranked[..n_top].iter().map(|x| x.1).collect();
    blocks.sort_unstable();
    let mut cells: Vec<usize> = blocks.iter().flat_map(|&j| j * kp..(j + 1) * kp).collect();
    cells.extend(nv * kp..n);
    Some(cells)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn picks_the_best_blocks_in_position_order_plus_the_tail() {
        // budget 8 cells = 2 blocks of 4; 5 complete blocks + a tail of 2
        let c = Config::for_qsa_test(4, 8);
        let got = cells_from_scores(&c, &[0.1, 0.9, 0.0, 0.5, 0.9], 22).unwrap();
        // blocks 1 and 4 score 0.9; then the tail 20, 21
        assert_eq!(got, [4, 5, 6, 7, 16, 17, 18, 19, 20, 21]);
        // a tie at the cut goes to the earlier block
        let got = cells_from_scores(&c, &[0.5, 0.9, 0.5, 0.5, 0.1], 20).unwrap();
        assert_eq!(got, [0, 1, 2, 3, 4, 5, 6, 7]);
        // no more blocks than the budget: every cell
        assert!(cells_from_scores(&c, &[0.3, 0.2], 11).is_none());
    }
}

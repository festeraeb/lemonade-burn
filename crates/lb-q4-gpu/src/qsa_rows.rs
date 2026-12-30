//! Whole-batch (prefill) forms of the QSA kernels in `qwen_ops.rs`: the indexer keys, the indexer queries, the block scores, the block pick and
//! the gather attention for `m` consecutive tokens at positions `p0 ..`, in one launch each instead of one per token. The formulas are those
//! of the one-token kernels; keys, scores and the picked cells are computed with the same operations in the same order, the attention sums with
//! those of `qp_attn_rows_kernel` (`qprefill.rs`). A token whose complete blocks still fit the budget gets the list `0 ..= pos`, so a batch
//! that crosses the budget needs no other path. Needs planes of 32 or 64 for the attention; `hd` = 256, indexer keys of 128.

use crate::lane_sum;
use crate::qwen_ops::{qsa_order_key, qsa_sum128, sigmoid_pub};
use crate::store::Gpu;
use cubecl::prelude::*;

type Handle = cubecl::server::Handle;

/// Pooled keys of the blocks the batch completes. A cube of 128 units a block, from block `p0 / kp`; members before `p0` come from `ring`
/// (filled by the tokens before this batch). `pp` = [p0, m]; `pf` = [eps, theta_scale].
#[cube(launch)]
fn qsr_pool_kernel(kraw: &[f32], kn: &[f32], ring: &[f32], pool: &mut [f32], pp: &[u32], pf: &[f32], #[comptime] kp: usize, #[comptime] half: usize, #[comptime] mrope: bool) {
    let u = UNIT_POS as usize;
    let d = 128usize;
    let p0 = pp[0] as usize;
    let end = p0 + pp[1] as usize;
    let b = p0 / kp + CUBE_POS as usize;
    let first = b * kp;
    let whole = first + kp <= end;
    let mut sm = Shared::<[f32]>::new_slice(128usize);
    let mut sv = Shared::<[f32]>::new_slice(128usize);
    let mut mean = 0.0f32;
    let mut t = 0usize;
    while t < kp {
        let p = first + t;
        if p < p0 {
            mean += ring[t * d + u];
        } else if p < end {
            mean += kraw[(p - p0) * d + u];
        }
        t += 1usize;
    }
    mean = mean / (kp as f32);
    let tot = qsa_sum128(&mut sm, mean * mean);
    let r = 1.0f32 / Sqrt::sqrt(tot / 128.0f32 + pf[0]);
    sv[u] = mean * r * kn[u];
    sync_cube();
    let mut val = sv[u];
    if u < 2usize * half {
        let i = u % half;
        let mut theta = first as f32;
        if mrope {
            theta = pf[3usize + (first - pf[2] as usize) * 3usize + i % 3usize];
        }
        let mut t2 = 0usize;
        while t2 < i {
            theta = theta * pf[1];
            t2 += 1usize;
        }
        let cs = Cos::cos(theta);
        let sn = Sin::sin(theta);
        let x0 = sv[i];
        let x1 = sv[i + half];
        if u < half {
            val = x0 * cs - x1 * sn;
        } else {
            val = x0 * sn + x1 * cs;
        }
    }
    if whole {
        pool[b * d + u] = val;
    }
}

/// The batch's last `kp` raw keys into the ring, each at slot `pos % kp`. Runs after [`qsr_pool_kernel`], which reads the ring as it was.
#[cube(launch)]
fn qsr_ring_kernel(kraw: &[f32], ring: &mut [f32], pp: &[u32], #[comptime] kp: usize) {
    let u = UNIT_POS as usize;
    let d = 128usize;
    let back = CUBE_POS as usize;
    let m = pp[1] as usize;
    if back < m {
        let t = m - 1usize - back;
        ring[((pp[0] as usize + t) % kp) * d + u] = kraw[t * d + u];
    }
}

/// Indexer queries: cube `(head, token)`, 128 units. `iq` and `qo` `[m][nq][128]`.
#[cube(launch)]
fn qsr_query_kernel(iq: &[f32], qn: &[f32], qo: &mut [f32], pp: &[u32], pf: &[f32], #[comptime] nq: usize, #[comptime] half: usize, #[comptime] mrope: bool) {
    let tok = CUBE_POS_Y as usize;
    let u = UNIT_POS as usize;
    let d = 128usize;
    let base = (tok * nq + CUBE_POS_X as usize) * d;
    let pos = pp[0] as usize + tok;
    let mut sm = Shared::<[f32]>::new_slice(128usize);
    let mut sv = Shared::<[f32]>::new_slice(128usize);
    let x = iq[base + u];
    let tot = qsa_sum128(&mut sm, x * x);
    let r = 1.0f32 / Sqrt::sqrt(tot / 128.0f32 + pf[0]);
    sv[u] = x * r * qn[u];
    sync_cube();
    let mut val = sv[u];
    if u < 2usize * half {
        let i = u % half;
        let mut theta = pos as f32;
        if mrope {
            theta = pf[3usize + (pos - pf[2] as usize) * 3usize + i % 3usize];
        }
        let mut t2 = 0usize;
        while t2 < i {
            theta = theta * pf[1];
            t2 += 1usize;
        }
        let cs = Cos::cos(theta);
        let sn = Sin::sin(theta);
        let x0 = sv[i];
        let x1 = sv[i + half];
        if u < half {
            val = x0 * cs - x1 * sn;
        } else {
            val = x0 * sn + x1 * cs;
        }
    }
    qo[base + u] = val;
}

/// Block scores `[m][stride]`: one unit a (token, block), the sum of [`super::qwen_ops`]'s score kernel. Cube `(blocks / 256, token)`.
#[cube(launch)]
fn qsr_score_kernel(qo: &[f32], pool: &[f32], scores: &mut [f32], pp: &[u32], #[comptime] nq: usize, #[comptime] kp: usize, stride: usize) {
    let tok = CUBE_POS_Y as usize;
    let j = CUBE_POS_X as usize * 256usize + UNIT_POS as usize;
    let d = 128usize;
    let nv = (pp[0] as usize + tok + 1usize) / kp;
    if j < nv {
        let sc = 1.0f32 / Sqrt::sqrt(128.0f32);
        let mut s = 0.0f32;
        let mut h = 0usize;
        while h < nq {
            let mut dt = 0.0f32;
            let mut k = 0usize;
            while k < d {
                dt += qo[(tok * nq + h) * d + k] * pool[j * d + k];
                k += 1usize;
            }
            if dt > 0.0f32 {
                s += dt * sc;
            }
            h += 1usize;
        }
        scores[tok * stride + j] = s;
    }
}

/// The block pick of `qsa_select_kernel`, a cube a token: `sel` `[m][smax]`. A token with no more than `n_top` complete blocks gets `0 ..= pos`.
#[cube(launch)]
fn qsr_select_kernel(scores: &[f32], sel: &mut [u32], pp: &[u32], #[comptime] kp: usize, #[comptime] n_top: usize, #[comptime] smax: usize, stride: usize) {
    let tok = CUBE_POS_Y as usize;
    let u = UNIT_POS as usize;
    let n = pp[0] as usize + tok + 1usize;
    let nv = n / kp;
    let sb = tok * stride;
    let ob = tok * smax;
    let picks = nv > n_top;
    // the barriers below run for every cube; a token that attends to every cell walks over no blocks
    let mut nb = nv;
    if !picks {
        nb = 0usize;
        let mut i = u;
        while i < n {
            sel[ob + i] = i as u32;
            i += 256usize;
        }
    }
    let mut cn = Shared::<[u32]>::new_slice(256usize);
    let mut ce = Shared::<[u32]>::new_slice(256usize);
    let mut thr = 0u32;
    let mut bit = 0u32;
    while bit < 32u32 {
        let cand = thr | (1u32 << (31u32 - bit));
        let mut c = 0u32;
        let mut j = u;
        while j < nb {
            if qsa_order_key(scores[sb + j]) >= cand {
                c += 1u32;
            }
            j += 256usize;
        }
        cn[u] = c;
        sync_cube();
        let mut st = 128usize;
        while st > 0usize {
            if u < st {
                cn[u] += cn[u + st];
            }
            sync_cube();
            st = st / 2usize;
        }
        let total = cn[0usize];
        sync_cube();
        if total >= n_top as u32 {
            thr = cand;
        }
        bit += 1u32;
    }
    let run = (nb + 255usize) / 256usize;
    let mut lo = u * run;
    if lo > nb {
        lo = nb;
    }
    let mut hi = lo + run;
    if hi > nb {
        hi = nb;
    }
    let mut above = 0u32;
    let mut equal = 0u32;
    let mut j = lo;
    while j < hi {
        let k = qsa_order_key(scores[sb + j]);
        if k > thr {
            above += 1u32;
        } else if k == thr {
            equal += 1u32;
        }
        j += 1usize;
    }
    cn[u] = above;
    ce[u] = equal;
    sync_cube();
    if picks {
        let mut above_before = 0u32;
        let mut equal_before = 0u32;
        let mut above_all = 0u32;
        let mut i = 0usize;
        while i < 256usize {
            if i < u {
                above_before += cn[i];
                equal_before += ce[i];
            }
            above_all += cn[i];
            i += 1usize;
        }
        let need = n_top as u32 - above_all;
        let mut seen_above = above_before;
        let mut seen_equal = equal_before;
        let mut j = lo;
        while j < hi {
            let k = qsa_order_key(scores[sb + j]);
            let mut take = false;
            if k > thr {
                take = true;
            } else if k == thr {
                if seen_equal < need {
                    take = true;
                }
            }
            if take {
                let mut kept_equal = seen_equal;
                if kept_equal > need {
                    kept_equal = need;
                }
                let at = (seen_above + kept_equal) as usize;
                let mut r = 0usize;
                while r < kp {
                    sel[ob + at * kp + r] = (j * kp + r) as u32;
                    r += 1usize;
                }
            }
            if k > thr {
                seen_above += 1u32;
            } else if k == thr {
                seen_equal += 1u32;
            }
            j += 1usize;
        }
        let n_tail = n - nv * kp;
        if u < n_tail {
            sel[ob + n_top * kp + u] = (nv * kp + u) as u32;
        }
    }
}

/// Gather attention for the batch: a cube (256 units, planes of `pw` lanes) a (query head, token) over the token's list in `sel`, the scores in shared
/// memory; then `* sigmoid(gate)`. The dense twin is `qp_attn_rows_kernel`; one tile is enough here, a list has at most `smax` cells.
#[cube(launch)]
fn qsr_attn_kernel(
    q: &[f32], kc: &[f32], vc: &[f32], gate: &[f32], out: &mut [f32], sel: &[u32], pp: &[u32],
    #[comptime] nh: usize, #[comptime] nkv: usize, #[comptime] hd: usize, #[comptime] kp: usize, #[comptime] n_top: usize, #[comptime] smax: usize, #[comptime] pw: usize, #[comptime] pc: usize,
) {
    let h = CUBE_POS_X as usize;
    let tok = CUBE_POS_Y as usize;
    let u = UNIT_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let w = (UNIT_POS / PLANE_DIM) as usize;
    let nw = (CUBE_DIM_X / PLANE_DIM) as usize;
    let pos1 = pp[0] as usize + tok + 1usize;
    let nv = pos1 / kp;
    let mut n = pos1;
    if nv > n_top {
        n = n_top * kp + (pos1 - nv * kp);
    }
    let kvh = h / (nh / nkv);
    let scale = 1.0f32 / Sqrt::sqrt(hd as f32);
    let sb = tok * smax;
    let qb = (tok * nh + h) * hd;
    let mut sm = Shared::<[f32]>::new_slice(256usize);
    let mut sc = Shared::<[f32]>::new_slice(smax);
    let mut qr = Array::<f32>::new(pc);
    #[unroll]
    for mm in 0..pc {
        qr[mm] = q[qb + lane + pw * mm];
    }
    let mut i = w;
    while i < n {
        let kb = (sel[sb + i] as usize * nkv + kvh) * hd;
        let mut part = 0.0f32;
        #[unroll]
        for mm in 0..pc {
            part += qr[mm] * kc[kb + lane + pw * mm];
        }
        let s = plane_sum(part) * scale;
        if lane == 0usize {
            sc[i] = s;
        }
        i += nw;
    }
    sync_cube();
    let mut mx = q[0usize] * 0.0f32 - 3.0e38f32;
    let mut i = u;
    while i < n {
        if sc[i] > mx {
            mx = sc[i];
        }
        i += 256usize;
    }
    sm[u] = mx;
    sync_cube();
    let mut st = 128usize;
    while st > 0usize {
        if u < st {
            let o = sm[u + st];
            if o > sm[u] {
                sm[u] = o;
            }
        }
        sync_cube();
        st = st / 2usize;
    }
    let m = sm[0usize];
    sync_cube();
    let mut sum = 0.0f32;
    let mut i = u;
    while i < n {
        let e = Exp::exp(sc[i] - m);
        sc[i] = e;
        sum += e;
        i += 256usize;
    }
    let total = lane_sum(&mut sm, sum, false);
    sync_cube();
    let mut o0 = 0.0f32;
    let mut o1 = 0.0f32;
    let mut o2 = 0.0f32;
    let mut o3 = 0.0f32;
    let mut i = 0usize;
    while i + 3usize < n {
        o0 += sc[i] * vc[(sel[sb + i] as usize * nkv + kvh) * hd + u];
        o1 += sc[i + 1usize] * vc[(sel[sb + i + 1usize] as usize * nkv + kvh) * hd + u];
        o2 += sc[i + 2usize] * vc[(sel[sb + i + 2usize] as usize * nkv + kvh) * hd + u];
        o3 += sc[i + 3usize] * vc[(sel[sb + i + 3usize] as usize * nkv + kvh) * hd + u];
        i += 4usize;
    }
    while i < n {
        o0 += sc[i] * vc[(sel[sb + i] as usize * nkv + kvh) * hd + u];
        i += 1usize;
    }
    out[qb + u] = (o0 + o1 + o2 + o3) / total * sigmoid_pub(gate[qb + u]);
}

/// The sizes the batch kernels need. `blocks` = entries of the pool, `smax` = `n_top * kp + kp`.
#[derive(Clone, Copy, Debug)]
pub struct QsaGeom {
    pub kp: usize,
    pub n_top: usize,
    pub blocks: usize,
    pub nq: usize,
    pub half: usize,
    pub eps: f32,
    pub theta_scale: f32,
}

impl QsaGeom {
    pub fn smax(&self) -> usize {
        (self.n_top + 1) * self.kp
    }
}

impl Gpu {
    /// Whether the batch forms run on this card: planes of 32 or of 64, as the attention kernel needs.
    pub fn qsa_rows_ok(&self) -> bool {
        self.use_plane && matches!(self.plane_size, (32, 32) | (64, 64))
    }

    /// The indexer keys of `m` tokens at `p0 ..` (`kraw` `[m][128]`, `pp` = [p0, m] as a u32 buffer): completed blocks into `pool`, the last keys into `ring`.
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_keys_rows(&self, kraw: &Handle, kn: &Handle, ring: &Handle, pool: &Handle, pp: &Handle, p0: usize, m: usize, ge: QsaGeom) {
        let (pf, n_pf, mrope) = self.rope_args(ge.eps, ge.theta_scale);
        // only blocks that end inside the batch
        let done = (p0 + m) / ge.kp - p0 / ge.kp;
        unsafe {
            if done > 0 {
                qsr_pool_kernel::launch(
                    &self.client, CubeCount::Static(done as u32, 1, 1), CubeDim::new_1d(128),
                    BufferArg::from_raw_parts(kraw.clone(), m * 128), BufferArg::from_raw_parts(kn.clone(), 128), BufferArg::from_raw_parts(ring.clone(), ge.kp * 128),
                    BufferArg::from_raw_parts(pool.clone(), ge.blocks * 128), BufferArg::from_raw_parts(pp.clone(), 2), BufferArg::from_raw_parts(pf, n_pf), ge.kp, ge.half, mrope,
                );
                self.tr("qsr_pool", 0);
            }
            qsr_ring_kernel::launch(
                &self.client, CubeCount::Static(ge.kp.min(m) as u32, 1, 1), CubeDim::new_1d(128),
                BufferArg::from_raw_parts(kraw.clone(), m * 128), BufferArg::from_raw_parts(ring.clone(), ge.kp * 128), BufferArg::from_raw_parts(pp.clone(), 2), ge.kp,
            );
            self.tr("qsr_ring", 0);
        }
    }

    /// The cells each of the `m` tokens attends to, `[m][smax]` in scratch. `iq` `[m][nq][128]`; may be `None` when no token of the batch is past the budget.
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_select_rows(&self, iq: Option<&Handle>, qn: &Handle, pool: &Handle, pp: &Handle, p0: usize, m: usize, ge: QsaGeom) -> Handle {
        let nv = ((p0 + m) / ge.kp).max(1);
        // the row length is a multiple of a cube's 256 blocks; it is a run-time number, so a growing context compiles nothing new
        let stride = nv.div_ceil(256) * 256;
        assert!(ge.blocks >= (p0 + m) / ge.kp, "pool too short for the batch");
        let scores = self.scratch(m * stride * 4);
        let smax = ge.smax();
        let sel = self.scratch(m * smax * 4);
        unsafe {
            if let Some(iq) = iq {
                let (pf, n_pf, mrope) = self.rope_args(ge.eps, ge.theta_scale);
                let qo = self.scratch(m * ge.nq * 128 * 4);
                qsr_query_kernel::launch(
                    &self.client, CubeCount::Static(ge.nq as u32, m as u32, 1), CubeDim::new_1d(128),
                    BufferArg::from_raw_parts(iq.clone(), m * ge.nq * 128), BufferArg::from_raw_parts(qn.clone(), 128), BufferArg::from_raw_parts(qo.clone(), m * ge.nq * 128),
                    BufferArg::from_raw_parts(pp.clone(), 2), BufferArg::from_raw_parts(pf, n_pf), ge.nq, ge.half, mrope,
                );
                self.tr("qsr_query", 0);
                if self.qsa_heads_scores() {
                    self.qsa_scores_tiled(qo, pool, &scores, pp, m, stride, ge);
                } else {
                    qsr_score_kernel::launch(
                        &self.client, CubeCount::Static((stride / 256) as u32, m as u32, 1), CubeDim::new_1d(256),
                        BufferArg::from_raw_parts(qo, m * ge.nq * 128), BufferArg::from_raw_parts(pool.clone(), ge.blocks * 128), BufferArg::from_raw_parts(scores.clone(), m * stride),
                        BufferArg::from_raw_parts(pp.clone(), 2), ge.nq, ge.kp, stride,
                    );
                }
                self.tr("qsr_score", 0);
            } else {
                assert!((p0 + m) / ge.kp <= ge.n_top, "tokens past the budget need their queries");
            }
            qsr_select_kernel::launch(
                &self.client, CubeCount::Static(1, m as u32, 1), CubeDim::new_1d(256),
                BufferArg::from_raw_parts(scores, m * stride), BufferArg::from_raw_parts(sel.clone(), m * smax), BufferArg::from_raw_parts(pp.clone(), 2), ge.kp, ge.n_top, smax, stride,
            );
            self.tr("qsr_select", 0);
        }
        sel
    }

    /// The attention of `m` tokens over their lists `sel` (from [`Gpu::qsa_select_rows`]), `[m][nh * hd]` in scratch, gated. `qo` and `gate` `[m][nh][hd]` and
    /// the caches as `qp_attn_prep_rows` leaves them: every token's K and V are in the cache, `end` of them.
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_attention_rows(&self, qo: &Handle, gate: &Handle, kc: &Handle, vc: &Handle, sel: &Handle, pp: &Handle, end: usize, m: usize, (nh, nkv, hd, cap): (usize, usize, usize, usize), ge: QsaGeom) -> Handle {
        assert!(hd == 256 && self.qsa_rows_ok() && end <= cap);
        if self.qsa_heads_ok(nh, nkv, hd) {
            // half precision keeps a packed copy of one layer's cache in scratch: not for very long contexts, where that is a gigabyte
            if self.half_read() && self.half_skip & 16 == 0 && cap <= 1 << 17 {
                return self.qsa_half(qo, gate, kc, vc, sel, pp, end, m, (nh, nkv, cap), ge);
            }
            return self.qsa_heads(qo, gate, kc, vc, sel, pp, m, (nh, nkv, cap), ge);
        }
        let smax = ge.smax();
        let out = self.scratch(m * nh * hd * 4);
        unsafe {
            qsr_attn_kernel::launch(
                &self.client, CubeCount::Static(nh as u32, m as u32, 1), CubeDim::new_1d(256),
                BufferArg::from_raw_parts(qo.clone(), m * nh * hd), BufferArg::from_raw_parts(kc.clone(), cap * nkv * hd), BufferArg::from_raw_parts(vc.clone(), cap * nkv * hd),
                BufferArg::from_raw_parts(gate.clone(), m * nh * hd), BufferArg::from_raw_parts(out.clone(), m * nh * hd), BufferArg::from_raw_parts(sel.clone(), m * smax),
                BufferArg::from_raw_parts(pp.clone(), 2), nh, nkv, hd, ge.kp, ge.n_top, smax, self.plane_size.1 as usize, hd / self.plane_size.1 as usize,
            );
            self.tr("qsr_attn", 0);
        }
        out
    }
}

//! The two QSA kernels of a prompt batch that read the caches, in forms that read them once for several queries. `qsa_rows.rs` has the plain
//! forms (one query a cube): there every query head reads its keys and values again, and the card's memory sets the speed. Qwen 4 has 16 query
//! heads on 2 key/value heads, and a token's heads share one list of cells, so eight heads can use every key and value row that is read; the block
//! scores of eight tokens (32 indexer queries) use every pooled key. Same lists, same scores (the same sums in the same order); the attention
//! adds in another order, so its last bits differ.

use crate::qsa_rows::QsaGeom;
use crate::qwen_ops::sigmoid_pub;
use crate::store::Gpu;
use cubecl::prelude::*;

type Handle = cubecl::server::Handle;
type V4F = Vector<f32, Const<4>>;

/// Keys whose scores are in shared memory at a time (8 heads each).
const KT: usize = 512;
/// Tokens a cube of the block scores takes.
const ST: usize = 8;

/// One halving step of eight sums over a plane: the lanes with bit `mask` clear keep the first half of `p[.. 2 n]`, the others the second, each
/// with its partner's part added; the result is `p[.. n]`.
#[cube]
pub(crate) fn halve(p: &mut Array<f32>, #[comptime] n: usize, #[comptime] mask: u32) {
    let low = (UNIT_POS_PLANE & mask) == 0u32;
    #[unroll]
    for i in 0..n {
        let keep = select(low, p[i], p[i + n]);
        let give = select(low, p[i + n], p[i]);
        p[i] = keep + plane_shuffle_xor(give, mask);
    }
}

/// Gather attention, a cube (256 units, planes of 32) a (key/value head, token) for its eight query heads: scores in tiles of `KT` keys, joined by an
/// online softmax, then `* sigmoid(gate)`.
#[cube(launch_unchecked)]
fn qsa_heads_kernel(
    q: &[f32], kc: &[f32], vc: &[f32], gate: &[f32], out: &mut [f32], sel: &[u32], pp: &[u32],
    #[comptime] nh: usize, #[comptime] nkv: usize, #[comptime] kp: usize, #[comptime] n_top: usize, #[comptime] smax: usize,
) {
    let hd = 256usize;
    let kvh = CUBE_POS_X as usize;
    let tok = CUBE_POS_Y as usize;
    let u = UNIT_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let w = u / 32usize;
    let pos1 = pp[0] as usize + tok + 1usize;
    let nv = pos1 / kp;
    let mut n = pos1;
    if nv > n_top {
        n = n_top * kp + (pos1 - nv * kp);
    }
    let sb = tok * smax;
    let qb = (tok * nh + kvh * 8usize) * hd;
    let mut sc = Shared::<[V4F]>::new_slice(comptime!(2usize * KT));
    let mut sm = Shared::<[V4F]>::new_slice(256usize);
    let mut qr = Array::<f32>::new(64usize);
    #[unroll]
    for j in 0..64usize {
        qr[j] = q[qb + (j / 8usize) * hd + lane + 32usize * (j % 8usize)] * 0.0625f32;
    }
    let least = V4F::new(q[0usize] * 0.0f32 - 3.0e38f32);
    let zero = V4F::new(0.0f32);
    let (mut m0, mut m1, mut l0, mut l1, mut o0, mut o1) = (least, least, zero, zero, zero, zero);
    let mut p = Array::<f32>::new(8usize);
    let mut t0 = 0usize;
    while t0 < n {
        let mut tn = n - t0;
        if tn > KT {
            tn = KT;
        }
        let mut t = w;
        while t < tn {
            let kb = (sel[sb + t0 + t] as usize * nkv + kvh) * hd + lane;
            #[unroll]
            for h in 0..8usize {
                p[h] = 0.0f32;
            }
            #[unroll]
            for mm in 0..8usize {
                let k = kc[kb + 32usize * mm];
                #[unroll]
                for h in 0..8usize {
                    p[h] += qr[h * 8usize + mm] * k;
                }
            }
            halve(&mut p, 4usize, 1u32);
            halve(&mut p, 2usize, 2u32);
            halve(&mut p, 1usize, 4u32);
            let mut v = p[0usize];
            v += plane_shuffle_xor(v, 8u32);
            v += plane_shuffle_xor(v, 16u32);
            // lane bits 1, 2, 4 = bits 4, 2, 1 of the head: lanes 0 and 1 gather heads 0-3 and 4-7
            let mut s = V4F::new(v);
            s.insert(1usize, plane_shuffle_xor(v, 4u32));
            s.insert(2usize, plane_shuffle_xor(v, 2u32));
            s.insert(3usize, plane_shuffle_xor(v, 6u32));
            if lane < 2usize {
                sc[2usize * t + lane] = s;
            }
            t += 8usize;
        }
        sync_cube();
        // even units take heads 0-3, odd ones 4-7
        let mut mx = least;
        let mut i = u;
        while i < 2usize * tn {
            mx = max(mx, sc[i]);
            i += 256usize;
        }
        sm[u] = mx;
        sync_cube();
        let mut st = 128usize;
        while st > 1usize {
            if u < st {
                sm[u] = max(sm[u], sm[u + st]);
            }
            sync_cube();
            st = st / 2usize;
        }
        let n0 = max(m0, sm[0usize]);
        let n1 = max(m1, sm[1usize]);
        sync_cube();
        let f0 = Exp::exp(m0 - n0);
        let f1 = Exp::exp(m1 - n1);
        o0 = o0 * f0;
        o1 = o1 * f1;
        l0 = l0 * f0;
        l1 = l1 * f1;
        m0 = n0;
        m1 = n1;
        let mut mine = m0;
        if u % 2usize == 1usize {
            mine = m1;
        }
        let mut sum = zero;
        let mut i = u;
        while i < 2usize * tn {
            let e = Exp::exp(sc[i] - mine);
            sc[i] = e;
            sum += e;
            i += 256usize;
        }
        sm[u] = sum;
        sync_cube();
        let mut st = 128usize;
        while st > 1usize {
            if u < st {
                sm[u] = sm[u] + sm[u + st];
            }
            sync_cube();
            st = st / 2usize;
        }
        l0 += sm[0usize];
        l1 += sm[1usize];
        let mut t = 0usize;
        while t < tn {
            let v = V4F::new(vc[(sel[sb + t0 + t] as usize * nkv + kvh) * hd + u]);
            o0 += sc[2usize * t] * v;
            o1 += sc[2usize * t + 1usize] * v;
            t += 1usize;
        }
        sync_cube();
        t0 += KT;
    }
    let r0 = o0 / l0;
    let r1 = o1 / l1;
    #[unroll]
    for h in 0..4usize {
        out[qb + h * hd + u] = r0.extract(h) * sigmoid_pub(gate[qb + h * hd + u]);
        out[qb + (h + 4usize) * hd + u] = r1.extract(h) * sigmoid_pub(gate[qb + (h + 4usize) * hd + u]);
    }
}

/// Block scores `[m][stride]` of `ST` tokens a cube, a unit a block. The sums of `qsr_score_kernel`, in its order.
#[cube(launch_unchecked)]
fn qsa_scores_kernel(qo: &[V4F], pool: &[V4F], scores: &mut [f32], pp: &[u32], #[comptime] nq: usize, #[comptime] kp: usize, stride: usize) {
    let u = UNIT_POS as usize;
    let j = CUBE_POS_X as usize * 256usize + u;
    let t0 = CUBE_POS_Y as usize * ST;
    let m = pp[1] as usize;
    let nqs = comptime!(ST * nq);
    let mut qs = Shared::<[V4F]>::new_slice(comptime!(ST * nq * 32usize));
    let mut i = u;
    while i < nqs * 32usize {
        if t0 + i / (32usize * nq) < m {
            qs[i] = qo[t0 * nq * 32usize + i];
        } else {
            qs[i] = V4F::new(0.0f32);
        }
        i += 256usize;
    }
    sync_cube();
    // the last token of the tile sees the most blocks
    if j < (pp[0] as usize + t0 + ST) / kp && j < (pp[0] as usize + m) / kp {
        let mut dt = Array::<f32>::new(nqs);
        #[unroll]
        for a in 0..nqs {
            dt[a] = 0.0f32;
        }
        let mut k = 0usize;
        while k < 32usize {
            let p = pool[j * 32usize + k];
            #[unroll]
            for a in 0..nqs {
                let q = qs[a * 32usize + k];
                #[unroll]
                for c in 0..4usize {
                    dt[a] += q.extract(c) * p.extract(c);
                }
            }
            k += 1usize;
        }
        let sc = 1.0f32 / Sqrt::sqrt(128.0f32);
        #[unroll]
        for t in 0..ST {
            let tok = t0 + t;
            if tok < m && j < (pp[0] as usize + tok + 1usize) / kp {
                let mut s = 0.0f32;
                #[unroll]
                for h in 0..nq {
                    if dt[t * nq + h] > 0.0f32 {
                        s += dt[t * nq + h] * sc;
                    }
                }
                scores[tok * stride + j] = s;
            }
        }
    }
}

/// `LB_Q4_QSA_HEADS=0`: the plain forms of `qsa_rows.rs`.
fn wanted() -> bool {
    static W: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *W.get_or_init(|| std::env::var("LB_Q4_QSA_HEADS").map_or(true, |v| v != "0"))
}

impl Gpu {
    /// Whether the shared-read forms run: planes of 32 and eight query heads a key/value head.
    pub(crate) fn qsa_heads_ok(&self, nh: usize, nkv: usize, hd: usize) -> bool {
        wanted() && self.is_cuda() && self.use_plane && self.plane_size == (32, 32) && nh == 8 * nkv && hd == 256
    }

    pub(crate) fn qsa_heads_scores(&self) -> bool {
        wanted() && self.is_cuda()
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn qsa_heads(&self, qo: &Handle, gate: &Handle, kc: &Handle, vc: &Handle, sel: &Handle, pp: &Handle, m: usize, (nh, nkv, cap): (usize, usize, usize), ge: QsaGeom) -> Handle {
        let hd = 256;
        let smax = ge.smax();
        let out = self.scratch(m * nh * hd * 4);
        unsafe {
            qsa_heads_kernel::launch_unchecked(
                &self.client, CubeCount::Static(nkv as u32, m as u32, 1), CubeDim::new_1d(256),
                BufferArg::from_raw_parts(qo.clone(), m * nh * hd), BufferArg::from_raw_parts(kc.clone(), cap * nkv * hd), BufferArg::from_raw_parts(vc.clone(), cap * nkv * hd),
                BufferArg::from_raw_parts(gate.clone(), m * nh * hd), BufferArg::from_raw_parts(out.clone(), m * nh * hd), BufferArg::from_raw_parts(sel.clone(), m * smax),
                BufferArg::from_raw_parts(pp.clone(), 2), nh, nkv, ge.kp, ge.n_top, smax,
            );
            self.tr("qsa_heads", 0);
        }
        out
    }

    pub(crate) fn qsa_scores_tiled(&self, qo: Handle, pool: &Handle, scores: &Handle, pp: &Handle, m: usize, stride: usize, ge: QsaGeom) {
        unsafe {
            qsa_scores_kernel::launch_unchecked(
                &self.client, CubeCount::Static((stride / 256) as u32, m.div_ceil(ST) as u32, 1), CubeDim::new_1d(256),
                BufferArg::from_raw_parts(qo, m * ge.nq * 32), BufferArg::from_raw_parts(pool.clone(), ge.blocks * 32), BufferArg::from_raw_parts(scores.clone(), m * stride),
                BufferArg::from_raw_parts(pp.clone(), 2), ge.nq, ge.kp, stride,
            );
            self.tr("qsa_scores", 0);
        }
    }
}

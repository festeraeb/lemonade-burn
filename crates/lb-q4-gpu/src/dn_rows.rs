//! The delta rule over a prompt batch with several state rows a plane. `qp_dn_rec_kernel` (`qprefill.rs`) gives a plane one row: each of a head's 128
//! rows reads the token's key and query again and takes two sums across the plane, one after the other. Here a plane keeps `R` rows, reads the
//! key and query once, and takes all its sums together. The output needs the state after the token's own update, `(S + d k) . q`; that is
//! `S . q + d (k . q)`, so both sums come from the state before it and `k . q` is one number a (head, token). Same recurrence, another order of
//! adding: the last bits differ from the one-row form.

use crate::store::Gpu;
use cubecl::prelude::*;

type Handle = cubecl::server::Handle;
type V4F = Vector<f32, Const<4>>;

/// `k . q` of every (token, key head): a cube (128 units) a pair.
#[cube(launch_unchecked)]
fn dn_kq_kernel(conv: &[V4F], kq: &mut [f32], #[comptime] nk: usize, #[comptime] hk: usize, #[comptime] ch: usize) {
    let at = CUBE_POS_X as usize * 32usize + (UNIT_POS / 32u32) as usize;
    let n = kq.len();
    if at < n {
        let (t, h) = (at / nk, at % nk);
        let l = UNIT_POS_PLANE as usize;
        let q = conv[(t * ch + h * hk) / 4usize + l];
        let k = conv[(t * ch + (nk + h) * hk) / 4usize + l];
        let p = q * k;
        let s = plane_sum(p.extract(0usize) + p.extract(1usize) + p.extract(2usize) + p.extract(3usize));
        if l == 0usize {
            kq[at] = s;
        }
    }
}

/// A plane (32 lanes) a group of `r` rows of one head's state, four numbers of each row a lane, for the whole batch.
/// `lr` = log2(r). After the halving steps lane bit 0 says which sum a lane has (0: with the key, 1: with the query), the next `lr` bits its row.
#[cube(launch_unchecked)]
fn dn_group_kernel(
    s: &mut [V4F], conv: &[V4F], vals: &[f32], beta: &[f32], g: &[f32], kq: &[f32], raw: &mut [f32], mtok: &[u32],
    #[comptime] nk: usize, #[comptime] nv: usize, #[comptime] hk: usize, #[comptime] ch: usize, #[comptime] r: usize, #[comptime] lr: u32,
) {
    let plane = CUBE_POS as usize * 4usize + (UNIT_POS / 32u32) as usize;
    let per_head = comptime!(hk / r);
    let hh = plane / per_head;
    let row0 = (plane % per_head) * r;
    let lane = UNIT_POS_PLANE;
    let l = lane as usize;
    let kh = hh % nk;
    let m = mtok[0] as usize;
    let base = (hh * hk + row0) * hk / 4usize + l;
    let mine = ((lane >> 1u32) & comptime!(r as u32 - 1u32)) as usize;
    let q_lane = (lane & 1u32) == 1u32;
    // the one lane that writes a row's output
    let writes = q_lane && (lane >> comptime!(lr + 1u32)) == 0u32;
    let mut sr = Array::<V4F>::new(r);
    #[unroll]
    for i in 0..r {
        sr[i] = s[base + i * comptime!(hk / 4usize)];
    }
    let qscale = 1.0f32 / Sqrt::sqrt(hk as f32);
    let mut tok = 0usize;
    while tok < m {
        let cb = tok * ch;
        let q = conv[(cb + kh * hk) / 4usize + l];
        let k = conv[(cb + (nk + kh) * hk) / 4usize + l];
        let decay = Exp::exp(g[tok * nv + hh]);
        let bt = beta[tok * nv + hh];
        let x = kq[tok * nk + kh];
        let v = vals[cb + 2usize * nk * hk + hh * hk + row0 + mine];
        // sums [i] with the key, [r + i] with the query
        let mut p = Array::<f32>::new(comptime!(2usize * r));
        #[unroll]
        for i in 0..r {
            let a = sr[i];
            let mut sk = a.extract(0usize) * k.extract(0usize);
            let mut sq = a.extract(0usize) * q.extract(0usize);
            #[unroll]
            for c in 1..4usize {
                sk = fma(a.extract(c), k.extract(c), sk);
                sq = fma(a.extract(c), q.extract(c), sq);
            }
            p[i] = sk;
            p[r + i] = sq;
        }
        // bit 0 picks key or query, then the highest row bit first
        crate::qsa_heads::halve(&mut p, r, 1u32);
        #[unroll]
        for b in 0..lr {
            crate::qsa_heads::halve(&mut p, comptime!(r >> (b as usize + 1usize)), comptime!(1u32 << (lr - b)));
        }
        let mut sum = p[0];
        #[unroll]
        for b in comptime!(lr + 1u32)..5u32 {
            sum += plane_shuffle_xor(sum, comptime!(1u32 << b));
        }
        sum *= decay;
        // d of the lane's own row: made by the key lane, handed to its query lane
        let dk = (v - sum) * bt;
        let dq = plane_shuffle_xor(dk, 1u32);
        let own = select(q_lane, dq, dk);
        if writes {
            raw[tok * nv * hk + hh * hk + row0 + mine] = fma(own, x, sum) * qscale;
        }
        // every lane needs the d of all rows of the plane: doubling, lowest row bit first
        let mut d = Array::<f32>::new(r);
        d[0] = own;
        #[unroll]
        for b in 0..lr {
            let n = comptime!(1usize << b as usize);
            let mask = comptime!(2u32 << b);
            let low = (lane & mask) == 0u32;
            #[unroll]
            for i in 0..n {
                let a = d[i];
                let o = plane_shuffle_xor(a, mask);
                d[i] = select(low, a, o);
                d[n + i] = select(low, o, a);
            }
        }
        #[unroll]
        for i in 0..r {
            sr[i] = fma(k, V4F::new(d[i]), sr[i] * V4F::new(decay));
        }
        tok += 1usize;
    }
    #[unroll]
    for i in 0..r {
        s[base + i * comptime!(hk / 4usize)] = sr[i];
    }
}

/// `LB_Q4_DN_GROUP`: state rows a plane keeps (4 or 8); 0 = the one-row form.
pub(crate) fn group_wanted() -> usize {
    static W: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *W.get_or_init(|| match std::env::var("LB_Q4_DN_GROUP").ok().and_then(|v| v.parse().ok()) {
        Some(n @ (0 | 4 | 8)) => n,
        _ => 8,
    })
}

impl Gpu {
    /// Whether the grouped form runs: CUDA, planes of 32, heads of 128.
    pub fn dn_group_ok(&self, hk: usize) -> bool {
        self.is_cuda() && self.use_plane && self.plane_size == (32, 32) && hk == 128
    }

    /// The recurrence over `m` tokens, `r` (4 or 8) rows a plane: `conv` `[m, ch]` normed, `beta` and `g` `[m, nv]`; `s` updated in place, `raw` `[m, nv * hk]` written.
    #[allow(clippy::too_many_arguments)]
    pub fn dn_group_rows(&self, s: &Handle, conv: &Handle, beta: &Handle, g: &Handle, raw: &Handle, m: usize, (ch, nk, nv, hk): (usize, usize, usize, usize), r: usize) {
        assert!(matches!(r, 4 | 8) && ch % 4 == 0, "delta rule: 4 or 8 rows a plane");
        let kq = self.scratch(m * nk * 4);
        let mh = self.const_u32(&[m as u32]);
        unsafe {
            dn_kq_kernel::launch_unchecked(&self.client, CubeCount::Static((m * nk).div_ceil(32) as u32, 1, 1), CubeDim::new_1d(1024), BufferArg::from_raw_parts(conv.clone(), m * ch / 4), BufferArg::from_raw_parts(kq.clone(), m * nk), nk, hk, ch);
            dn_group_kernel::launch_unchecked(
                &self.client, CubeCount::Static((nv * hk / r / 4) as u32, 1, 1), CubeDim::new_1d(128),
                BufferArg::from_raw_parts(s.clone(), nv * hk * hk / 4), BufferArg::from_raw_parts(conv.clone(), m * ch / 4), BufferArg::from_raw_parts(conv.clone(), m * ch),
                BufferArg::from_raw_parts(beta.clone(), m * nv), BufferArg::from_raw_parts(g.clone(), m * nv), BufferArg::from_raw_parts(kq, m * nk),
                BufferArg::from_raw_parts(raw.clone(), m * nv * hk), BufferArg::from_raw_parts(mh, 1), nk, nv, hk, ch, r, r.trailing_zeros(),
            );
        }
    }
}

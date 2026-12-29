//! The steps of an Inkling 2 layer that depend on the position, for ONE token, with the position in a buffer (`at[0]`) instead of a launch parameter.
//! Their parameters are then the same for every token: none is uploaded anew (CubeCL keeps parameter blocks it has seen), and a card can record a whole token once
//! and replay it. The other steps of a token (`inkling_ops.rs`) have no position among their parameters.
//!
//! The conv states are moved on by the launch that reads them: with one token each channel's three rows belong to one unit.

use crate::inkling_ops::{gate_kernel, sum128, sum256, NO_PUSH, VCHUNK};
use crate::store::Gpu;
use cubecl::prelude::*;
use cubecl::server::Handle;

/// `kv_kernel` for one token, then `shift_kernel` for both of its states: cube x = K heads `0..nkv`, then V heads.
#[cube(launch)]
fn kv_one_kernel(pre: &[f32], w: &[f32], dy: &[f32], st: &mut [f32], kv: &mut [f32], at: &[u32], nkv: u32, cap: u32, dynamic: u32, clip: f32, eps: f32) {
    let mut sm = Shared::<[f32]>::new_slice(128usize);
    let hh = CUBE_POS_X as usize;
    let u = UNIT_POS as usize;
    let nk = nkv as usize;
    let ch = nk * 128usize;
    let kind = hh / nk;
    let c = (hh % nk) * 128usize + u;
    let s0 = kind * 3usize * ch + c;
    let x = pre[kind * ch + c];
    let a0 = st[s0];
    let a1 = st[s0 + ch];
    let a2 = st[s0 + 2usize * ch];
    st[s0] = a1;
    st[s0 + ch] = a2;
    st[s0 + 2usize * ch] = x;
    let wb = (kind * ch + c) * 4usize;
    let mut s = a0 * w[wb] + a1 * w[wb + 1usize] + a2 * w[wb + 2usize] + x * w[wb + 3usize];
    let mut den = 5.0f32;
    if dynamic == 1u32 {
        let d = hh * 4usize;
        s += dy[d] * x + dy[d + 1usize] * a2 + dy[d + 2usize] * a1 + dy[d + 3usize] * a0;
        den = 9.0f32;
    }
    let y = (x + s) / Sqrt::sqrt(den);
    let ss = sum128(&mut sm, y * y);
    let mut f = 1.0f32;
    if kind == 0usize {
        let nn = Sqrt::sqrt(ss);
        if nn > clip {
            f = clip / nn;
        }
    } else {
        f = 1.0f32 / Sqrt::sqrt(ss / 128.0f32 + eps);
    }
    let col = (at[0usize] % cap) as usize;
    kv[(hh * cap as usize + col) * 128usize + u] = y * f;
}

/// `conv_add_kernel` for one token, then `shift_kernel`.
#[cube(launch)]
fn conv_add_one_kernel(x: &[f32], w: &[f32], st: &mut [f32], cur: &mut [f32], blk: &mut [f32], ch: u32, st_off: u32, push: u32) {
    let c = ABSOLUTE_POS;
    let n = ch as usize;
    if c < n {
        let so = st_off as usize + c;
        let v = x[c];
        let a0 = st[so];
        let a1 = st[so + n];
        let a2 = st[so + 2usize * n];
        st[so] = a1;
        st[so + n] = a2;
        st[so + 2usize * n] = v;
        let s = a0 * w[4usize * c] + a1 * w[4usize * c + 1usize] + a2 * w[4usize * c + 2usize] + v * w[4usize * c + 3usize];
        let y = (v + s) * 0.447_213_6f32;
        if push == 0xffff_ffffu32 {
            cur[c] += y;
        } else {
            blk[push as usize + c] = cur[c];
            cur[c] = y;
        }
    }
}

/// Keys written so far, the token's own included.
#[cube]
fn written(at: &[u32], cap: u32) -> usize {
    let n = at[0usize] + 1u32;
    let mut r = cap;
    if n < cap {
        r = n;
    }
    r as usize
}

/// `logits_kernel` for one token: cube (x = 256 keys, y = head), `lg[head][span]`.
#[cube(launch)]
fn logits_one_kernel(q: &[f32], kv: &[f32], r: &[f32], rb: &[f32], sink: &[f32], lg: &mut [f32], at: &[u32], span: u32, cap: u32, extent: u32, window: u32, rl: u32, group: u32) {
    let mut qsh = Shared::<[f32]>::new_slice(128usize);
    let here = at[0usize] as usize;
    let last = here % cap as usize;
    let h = CUBE_POS_Y as usize;
    let u = UNIT_POS as usize;
    if u < 128usize {
        qsh[u] = q[h * 128usize + u];
    }
    sync_cube();
    let key = CUBE_POS_X as usize * 256usize + u;
    if key < written(at, cap) {
        let kb = ((h / group as usize) * cap as usize + key) * 128usize;
        let mut a = 0.0f32;
        #[unroll]
        for c in 0..128usize {
            a += qsh[c] * kv[kb + c];
        }
        a = a * 0.088_388_35f32;
        let mut d = last + cap as usize - key;
        if key <= last {
            d = last - key;
        }
        if d < extent as usize {
            let mut b = 0.0f32;
            for j in 0..rl as usize {
                b += rb[d * rl as usize + j] * r[h * rl as usize + j];
            }
            a += b;
        }
        a = a - sink[h];
        if d >= window as usize || d > here {
            a = f32::new(-1.0e30);
        }
        lg[h * span as usize + key] = a;
    }
}

/// `softmax_kernel` for one token: one cube of 256 per head.
#[cube(launch)]
fn softmax_one_kernel(lg: &mut [f32], at: &[u32], span: u32, cap: u32) {
    let mut sm = Shared::<[f32]>::new_slice(256usize);
    let u = UNIT_POS as usize;
    let nn = written(at, cap);
    let b = CUBE_POS_X as usize * span as usize;
    let mut m = 0.0f32;
    let mut i = u;
    while i < nn {
        let v = lg[b + i];
        if v > m {
            m = v;
        }
        i += 256usize;
    }
    sm[u] = m;
    sync_cube();
    let mut s = 128usize;
    while s > 0usize {
        if u < s {
            let o = sm[u + s];
            if o > sm[u] {
                sm[u] = o;
            }
        }
        sync_cube();
        s = s / 2usize;
    }
    let mx = sm[0usize];
    sync_cube();
    let mut acc = 0.0f32;
    let mut i = u;
    while i < nn {
        let v = Exp::exp(lg[b + i] - mx);
        lg[b + i] = v;
        acc += v;
        i += 256usize;
    }
    let inv = 1.0f32 / (sum256(&mut sm, acc) + Exp::exp(-mx));
    let mut i = u;
    while i < nn {
        lg[b + i] = lg[b + i] * inv;
        i += 256usize;
    }
}

/// `vsum_kernel` for one token: cube (x = chunk of keys, y = head); chunks past the keys written give zeros.
#[cube(launch)]
fn vsum_one_kernel(wt: &[f32], kv: &[f32], part: &mut [f32], at: &[u32], span: u32, cap: u32, nkv: u32, group: u32, #[comptime] chunk: usize) {
    let h = CUBE_POS_Y as usize;
    let x = CUBE_POS_X as usize;
    let u = UNIT_POS as usize;
    let vb = (nkv as usize + h / group as usize) * cap as usize;
    let nn = written(at, cap);
    let mut a = 0.0f32;
    for j in 0..chunk {
        let key = x * chunk + j;
        if key < nn {
            a += wt[h * span as usize + key] * kv[(vb + key) * 128usize + u];
        }
    }
    part[(h * CUBE_COUNT_X as usize + x) * 128usize + u] = a;
}

macro_rules! b {
    ($h:expr, $n:expr) => {
        BufferArg::from_raw_parts($h.clone(), $n)
    };
}

#[allow(clippy::too_many_arguments)]
impl Gpu {
    /// [`Gpu::ik_kv`] for one token at position `at[0]`.
    pub fn ik_kv_one(&self, (pre, pre_len): (&Handle, usize), w: &Handle, dy: &Handle, dynamic: bool, st: &Handle, st_len: usize, kv: &Handle, nkv: usize, cap: usize, at: &Handle, clip: f32, eps: f32) {
        let ch = nkv * 128;
        unsafe {
            kv_one_kernel::launch(&self.client, CubeCount::Static(2 * nkv as u32, 1, 1), CubeDim::new_1d(128), b!(pre, pre_len), b!(w, 8 * ch), b!(dy, 8 * nkv), b!(st, st_len), b!(kv, 2 * ch * cap), b!(at, 1), nkv as u32, cap as u32, dynamic as u32, clip, eps);
        }
        self.tr("ik_kv", 1);
    }

    /// [`Gpu::ik_attend`] for one token at position `at[0]` below `span` (or any position, when `span` is the whole ring of `cap` columns). `lg` holds
    /// `nh * span` floats, `part` `nh * ik_chunks(span) * 128`.
    pub fn ik_attend_one(&self, (q, q_len): (&Handle, usize), (r, r_len): (&Handle, usize), (gate, g_len): (&Handle, usize), sink: &Handle, kv: &Handle, rb: &Handle, lg: &Handle, part: &Handle, out: &Handle, (nh, nkv, rl): (usize, usize, usize), at: &Handle, (span, cap): (usize, usize), (extent, window): (usize, usize)) {
        assert!(span <= cap);
        let ch = span.div_ceil(VCHUNK);
        let (group, sp, cp) = ((nh / nkv) as u32, span as u32, cap as u32);
        unsafe {
            logits_one_kernel::launch(&self.client, CubeCount::Static(span.div_ceil(256) as u32, nh as u32, 1), CubeDim::new_1d(256), b!(q, q_len), b!(kv, 2 * nkv * 128 * cap), b!(r, r_len), b!(rb, extent * rl), b!(sink, nh), b!(lg, nh * span), b!(at, 1), sp, cp, extent as u32, window as u32, rl as u32, group);
            self.tr("ik_logits", span);
            softmax_one_kernel::launch(&self.client, CubeCount::Static(nh as u32, 1, 1), CubeDim::new_1d(256), b!(lg, nh * span), b!(at, 1), sp, cp);
            self.tr("ik_softmax", span);
            vsum_one_kernel::launch(&self.client, CubeCount::Static(ch as u32, nh as u32, 1), CubeDim::new_1d(128), b!(lg, nh * span), b!(kv, 2 * nkv * 128 * cap), b!(part, nh * ch * 128), b!(at, 1), sp, cp, nkv as u32, group, VCHUNK);
            self.tr("ik_vsum", span);
            gate_kernel::launch(&self.client, CubeCount::Static((nh as u32).div_ceil(2), 1, 1), CubeDim::new_1d(256), b!(part, nh * ch * 128), b!(gate, g_len), b!(out, nh * 128), ch as u32, (nh * 128) as u32, 1, 0);
        }
        self.tr("ik_gate", span);
    }

    /// [`Gpu::ik_conv_add`] for one token.
    pub fn ik_conv_add_one(&self, x: &Handle, w: &Handle, st: &Handle, st_len: usize, st_off: usize, cur: &Handle, blk: &Handle, blk_len: usize, push: usize, ch: usize) {
        assert!(push == NO_PUSH || push + ch <= blk_len);
        unsafe {
            conv_add_one_kernel::launch(&self.client, CubeCount::Static(ch.div_ceil(256) as u32, 1, 1), CubeDim::new_1d(256), b!(x, ch), b!(w, 4 * ch), b!(st, st_len), b!(cur, ch), b!(blk, blk_len), ch as u32, st_off as u32, push as u32);
        }
        self.tr("ik_conv_add", 1);
    }
}

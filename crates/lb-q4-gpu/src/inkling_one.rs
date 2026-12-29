//! The steps of an Inkling 2 layer that depend on the position, for ONE token, with the position in a buffer (`at[0]`) instead of a launch parameter.
//! Their parameters are then the same for every token: none is uploaded anew (CubeCL keeps parameter blocks it has seen), and a card can record a whole token once
//! and replay it. The other steps of a token (`inkling_ops.rs`) have no position among their parameters.
//!
//! The conv states are moved on by the launch that reads them: with one token each channel's three rows belong to one unit.

use crate::inkling_ops::{sum128, sum256, MIX_MAX, NO_PUSH};
use crate::store::Gpu;
use cubecl::prelude::*;
use cubecl::server::Handle;

type V4F = Vector<f32, Const<4>>;

/// Most parts the value sum of a head is split into.
const PARTS: usize = 16;

/// Rounds of 64 keys a cube of the value sum takes, and parts, for up to `keys` keys.
fn parts(keys: usize) -> (usize, usize) {
    let rounds = keys.div_ceil(64 * PARTS);
    (rounds, keys.div_ceil(64 * rounds))
}

/// Floats of the value sums of a token that sees up to `keys` keys.
pub fn one_part_floats(nh: usize, keys: usize) -> usize {
    nh * parts(keys).1 * 128
}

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

#[cube]
fn least(a: u32, b: u32) -> u32 {
    select(a < b, a, b)
}

/// Keys the token sees: its own and the ones before it, at most `window` (which is no longer than the ring).
#[cube]
fn seen(at: &[u32], window: u32) -> u32 {
    least(at[0usize] + 1u32, window)
}

/// Scores of one token against 64 keys (cube x) of one key head (cube y), for the `group` query heads that share it: `lg[head][span]`, key `j` being the `j`-th
/// one the token sees. `q.k / sqrt(128) + bias(distance) - sink`, no bias from `extent` on. The keys go through shared memory: read once, in whole rows.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
fn scores_one_kernel(q: &[V4F], kv: &[V4F], r: &[V4F], rb: &[V4F], sink: &[f32], lg: &mut [f32], at: &[u32], span: u32, cap: u32, extent: u32, window: u32, #[comptime] rw: usize, #[comptime] group: usize) {
    let mut ks = Shared::<[V4F]>::new_slice(2048usize); // [64 keys][32]
    let mut qs = Shared::<[V4F]>::new_slice(comptime!(group * 32usize));
    let mut ps = Shared::<[f32]>::new_slice(comptime!(group * 256usize)); // [head][64 keys][4 parts]
    let u = UNIT_POS as usize;
    let head = CUBE_POS_Y as usize;
    let n = seen(at, window);
    let c0 = (at[0usize] + 1u32 - n) % cap;
    let k0 = CUBE_POS_X * 64u32;
    let work = k0 < n;
    if work {
        #[unroll]
        for j in 0..8usize {
            let i = u + 256usize * j;
            // a key past the last one is read as the last one, and its score is not written
            let key = least(k0 + (i / 32usize) as u32, n - 1u32);
            let mut col = c0 + key;
            if col >= cap {
                col -= cap;
            }
            ks[i] = kv[(head * cap as usize + col as usize) * 32usize + i % 32usize];
        }
        if u < comptime!(group * 32usize) {
            qs[u] = q[head * comptime!(group * 32usize) + u];
        }
    }
    sync_cube();
    let k = u / 4usize;
    let part = u % 4usize;
    if work {
        #[unroll]
        for h in 0..group {
            let mut a = V4F::new(0.0f32);
            #[unroll]
            for c in 0..8usize {
                a = fma(ks[k * 32usize + part * 8usize + c], qs[h * 32usize + part * 8usize + c], a);
            }
            ps[h * 256usize + u] = (a.extract(0usize) + a.extract(1usize)) + (a.extract(2usize) + a.extract(3usize));
        }
    }
    sync_cube();
    let key = k0 + k as u32;
    if part < group && key < n {
        let b = part * 256usize + 4usize * k;
        let h = head * group + part;
        let mut a = ((ps[b] + ps[b + 1usize]) + (ps[b + 2usize] + ps[b + 3usize])) * 0.088_388_35f32 - sink[h];
        let d = n - 1u32 - key;
        if d < extent {
            let mut e = rb[d as usize * rw] * r[h * rw];
            #[unroll]
            for j in 1..rw {
                e = fma(rb[d as usize * rw + j], r[h * rw + j], e);
            }
            a += (e.extract(0usize) + e.extract(1usize)) + (e.extract(2usize) + e.extract(3usize));
        }
        lg[h * span as usize + key as usize] = a;
    }
}

/// `softmax_kernel` for one token: one cube of 256 per head.
#[cube(launch)]
fn softmax_one_kernel(lg: &mut [f32], at: &[u32], span: u32, window: u32) {
    let mut sm = Shared::<[f32]>::new_slice(256usize);
    let u = UNIT_POS as usize;
    let nn = seen(at, window) as usize;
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

/// Weights times values: cube x = `rounds` times 64 keys, y = key head; `part[head][x][32]` for its `group` query heads. A row of 32 units takes every eighth
/// key, a unit four channels of it, so that a value is read once and in one piece.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
fn values_one_kernel(wt: &[f32], kv: &[V4F], part: &mut [V4F], at: &[u32], span: u32, cap: u32, window: u32, nkv: u32, #[comptime] rounds: usize, #[comptime] group: usize) {
    let mut sm = Shared::<[V4F]>::new_slice(comptime!(group * 256usize));
    let u = UNIT_POS as usize;
    let lane = u % 32usize;
    let head = CUBE_POS_Y as usize;
    let n = seen(at, window);
    let c0 = (at[0usize] + 1u32 - n) % cap;
    let vb = (nkv as usize + head) * cap as usize;
    let mut acc = Array::<V4F>::new(group);
    #[unroll]
    for h in 0..group {
        acc[h] = V4F::new(0.0f32);
    }
    let mut k0 = CUBE_POS_X * comptime!(64 * rounds as u32) + (u / 32usize) as u32;
    for _ in 0..rounds {
        if k0 < n {
            #[unroll]
            for i in 0..8usize {
                // a key past the last one is read as the last one, with weight 0
                let key = k0 + 8u32 * i as u32;
                let near = least(key, n - 1u32);
                let mut col = c0 + near;
                if col >= cap {
                    col -= cap;
                }
                let v = kv[(vb + col as usize) * 32usize + lane];
                #[unroll]
                for h in 0..group {
                    let w = select(key < n, wt[(head * group + h) * span as usize + near as usize], 0.0f32);
                    acc[h] = fma(V4F::new(w), v, acc[h]);
                }
            }
        }
        k0 += 64u32;
    }
    #[unroll]
    for h in 0..group {
        sm[h * 256usize + u] = acc[h];
    }
    sync_cube();
    if u < comptime!(group * 32usize) {
        let h = u / 32usize;
        let mut a = sm[h * 256usize + lane];
        #[unroll]
        for r in 1..8usize {
            a += sm[h * 256usize + r * 32usize + lane];
        }
        part[((head * group + h) * CUBE_COUNT_X as usize + CUBE_POS_X as usize) * 32usize + lane] = a;
    }
}

/// Sum of the `chunks` parts, times `sigmoid(gate)`.
#[cube(launch)]
fn gate_one_kernel(part: &[V4F], gate: &[V4F], out: &mut [V4F], n: u32, #[comptime] chunks: usize) {
    let p = ABSOLUTE_POS;
    if p < n as usize {
        let h = p / 32usize;
        let c = p % 32usize;
        let mut a = part[h * chunks * 32usize + c];
        #[unroll]
        for x in 1..chunks {
            a += part[(h * chunks + x) * 32usize + c];
        }
        let one = V4F::new(1.0f32);
        out[p] = a * (one / (one + Exp::exp(-gate[p])));
    }
}

/// Depth mix of one token: `mix_kernel` with every state read once, four channels at a time. One cube per query row.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
fn mix_one_kernel(blk: &[V4F], cur: &[V4F], query: &[V4F], out: &mut [V4F], e4: u32, s0: u32, ns: u32, eps: f32, #[comptime] turns: usize) {
    let mut sm = Shared::<[f32]>::new_slice(3072usize); // [6 states][norm, product][256]
    let mut v = Array::<V4F>::new(comptime!(6usize * turns));
    let mut wt = Array::<f32>::new(6usize);
    let u = UNIT_POS as usize;
    let n = e4 as usize;
    let nb = ns as usize;
    let row = CUBE_POS_X as usize * n;
    #[unroll]
    for s in 0..6usize {
        let mut ss = V4F::new(0.0f32);
        let mut dq = V4F::new(0.0f32);
        if s <= nb {
            #[unroll]
            for j in 0..turns {
                let i = u + 256usize * j;
                let mut x = V4F::new(0.0f32);
                if i < n {
                    if s < nb {
                        x = blk[(s0 as usize + s) * n + i];
                    } else {
                        x = cur[i];
                    }
                    ss = fma(x, x, ss);
                    dq = fma(x, query[row + i], dq);
                }
                v[s * turns + j] = x;
            }
        }
        sm[s * 512usize + u] = (ss.extract(0usize) + ss.extract(1usize)) + (ss.extract(2usize) + ss.extract(3usize));
        sm[s * 512usize + 256usize + u] = (dq.extract(0usize) + dq.extract(1usize)) + (dq.extract(2usize) + dq.extract(3usize));
    }
    sync_cube();
    // 256 -> 16 -> 1, for the twelve sums at once
    let k = u / 16usize;
    if k < 12usize {
        let i = u % 16usize;
        let mut a = 0.0f32;
        #[unroll]
        for j in 0..16usize {
            a += sm[k * 256usize + i + 16usize * j];
        }
        sm[k * 256usize + i] = a;
    }
    sync_cube();
    if u < 12usize {
        let mut a = 0.0f32;
        #[unroll]
        for j in 0..16usize {
            a += sm[u * 256usize + j];
        }
        sm[u * 256usize + 16usize] = a;
    }
    sync_cube();
    let len = (n * 4usize) as f32;
    let inv = 1.0f32 / Sqrt::sqrt(len);
    let mut rs = Array::<f32>::new(6usize);
    let mut mx = f32::new(-1.0e30_f32);
    #[unroll]
    for s in 0..6usize {
        rs[s] = 0.0f32;
        wt[s] = f32::new(-1.0e30_f32);
        if s <= nb {
            rs[s] = 1.0f32 / Sqrt::sqrt(sm[s * 512usize + 16usize] / len + eps);
            wt[s] = sm[s * 512usize + 272usize] * rs[s] * inv;
        }
        mx = select(wt[s] > mx, wt[s], mx);
    }
    let mut z = 0.0f32;
    #[unroll]
    for s in 0..6usize {
        wt[s] = Exp::exp(wt[s] - mx);
        z += wt[s];
    }
    #[unroll]
    for j in 0..turns {
        let i = u + 256usize * j;
        if i < n {
            let mut a = V4F::new(0.0f32);
            #[unroll]
            for s in 0..6usize {
                if s <= nb {
                    a = fma(v[s * turns + j], V4F::new(rs[s] * (wt[s] / z)), a);
                }
            }
            out[row + i] = a;
        }
    }
}

/// `cap * tanh(x / cap)`, in place.
#[cube(launch)]
fn softcap_kernel(x: &mut [f32], n: u32, cap: f32) {
    let p = ABSOLUTE_POS;
    if p < n as usize {
        x[p] = cap * Tanh::tanh(x[p] / cap);
    }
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

    /// [`Gpu::ik_attend`] for one token at position `at[0]`, which sees at most `span` keys: the window, or for a position below a smaller `span` that. Keys and values
    /// are read once for all heads that share them. `lg` holds `nh * span` floats, `part` [`one_part_floats`].
    pub fn ik_attend_one(&self, (q, q_len): (&Handle, usize), (r, r_len): (&Handle, usize), (gate, g_len): (&Handle, usize), sink: &Handle, kv: &Handle, rb: &Handle, lg: &Handle, part: &Handle, out: &Handle, (nh, nkv, rl): (usize, usize, usize), at: &Handle, (span, cap): (usize, usize), extent: usize) {
        let group = nh / nkv;
        assert!(span <= cap && group <= 4 && rl % 4 == 0);
        let (rounds, ch) = parts(span);
        let (sp, cp, kv4) = (span as u32, cap as u32, 2 * nkv * 32 * cap);
        let dim = CubeDim::new_1d(256);
        unsafe {
            scores_one_kernel::launch(&self.client, CubeCount::Static(span.div_ceil(64) as u32, nkv as u32, 1), dim, b!(q, q_len / 4), b!(kv, kv4), b!(r, r_len / 4), b!(rb, extent * rl / 4), b!(sink, nh), b!(lg, nh * span), b!(at, 1), sp, cp, extent as u32, sp, rl / 4, group);
            self.tr("ik_scores", span);
            softmax_one_kernel::launch(&self.client, CubeCount::Static(nh as u32, 1, 1), dim, b!(lg, nh * span), b!(at, 1), sp, sp);
            self.tr("ik_softmax", span);
            values_one_kernel::launch(&self.client, CubeCount::Static(ch as u32, nkv as u32, 1), dim, b!(lg, nh * span), b!(kv, kv4), b!(part, nh * ch * 32), b!(at, 1), sp, cp, sp, nkv as u32, rounds, group);
            self.tr("ik_values", span);
            gate_one_kernel::launch(&self.client, crate::cube_count(nh * 32, 256), dim, b!(part, nh * ch * 32), b!(gate, g_len / 4), b!(out, nh * 32), (nh * 32) as u32, ch);
        }
        self.tr("ik_gate", span);
    }

    /// [`Gpu::ik_mix`] for one token.
    pub fn ik_mix_one(&self, blk: &Handle, blk_len: usize, (s0, ns): (usize, usize), cur: &Handle, query: &Handle, out: &Handle, rows: usize, e: usize, eps: f32) {
        assert!(ns < MIX_MAX && (s0 + ns) * e <= blk_len && e % 4 == 0, "ik_mix_one: {ns} blocks from {s0}");
        unsafe {
            mix_one_kernel::launch(&self.client, CubeCount::Static(rows as u32, 1, 1), CubeDim::new_1d(256), b!(blk, blk_len / 4), b!(cur, e / 4), b!(query, rows * e / 4), b!(out, rows * e / 4), (e / 4) as u32, s0 as u32, ns as u32, eps, e.div_ceil(1024));
        }
        self.tr("ik_mix", rows);
    }

    /// `x = cap * tanh(x / cap)` for `n` floats.
    pub fn ik_softcap(&self, x: &Handle, n: usize, cap: f32) {
        unsafe {
            softcap_kernel::launch(&self.client, crate::cube_count(n, 256), CubeDim::new_1d(256), b!(x, n), n as u32, cap);
        }
        self.tr("ik_softcap", n);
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

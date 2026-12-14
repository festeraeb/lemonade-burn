//! Device ops of the inkling2_loop block (Inkling-2-Mini), one token at a time. Each transcribes one op of the CPU reference crate
//! `lb-inkling2` (`math.rs`, `attn.rs`, `moe.rs`), which stays the yardstick: `lb-inkling2/tests/dev_ops.rs` compares them.
//! All buffers belong to the caller; nothing is allocated per token. The matrix products are the generic ones of `iq.rs` / `fp4.rs`.

use crate::qwen_ops::sigmoid_f;
use crate::store::Gpu;
use cubecl::prelude::*;
use cubecl::server::Handle;

/// Depth states one mix can take (blocks + the current one).
pub const MIX_MAX: usize = 6;
/// Keys one cube of the value sum walks.
const VCHUNK: usize = 256;
/// `push` of [`Gpu::ik_conv_add`] when nothing is pushed.
pub const NO_PUSH: usize = u32::MAX as usize;

/// Sum over the 256 units of a cube; every unit gets the total.
#[cube]
fn sum256(sm: &mut Shared<[f32]>, v: f32) -> f32 {
    let t = UNIT_POS as usize;
    sm[t] = v;
    sync_cube();
    let mut s = 128usize;
    while s > 0usize {
        if t < s {
            sm[t] += sm[t + s];
        }
        sync_cube();
        s = s / 2usize;
    }
    let r = sm[0usize];
    sync_cube();
    r
}

/// Sum over the 128 units of a cube; every unit gets the total.
#[cube]
fn sum128(sm: &mut Shared<[f32]>, v: f32) -> f32 {
    let t = UNIT_POS as usize;
    sm[t] = v;
    sync_cube();
    let mut s = 64usize;
    while s > 0usize {
        if t < s {
            sm[t] += sm[t + s];
        }
        sync_cube();
        s = s / 2usize;
    }
    let r = sm[0usize];
    sync_cube();
    r
}

/// `math::mix`: one cube per query row. States = rows `s0 .. s0+ns` of `blk`, then `cur`; `out[c] = sum_s softmax(rms(s).q_c/sqrt(e))_s rms(s)`.
#[cube(launch)]
fn mix_kernel(blk: &[f32], cur: &[f32], query: &[f32], out: &mut [f32], e: u32, s0: u32, ns: u32, eps: f32) {
    let mut sm = Shared::<[f32]>::new_slice(3072usize); // 2 * MIX_MAX * 256
    let mut rs = Array::<f32>::new(6usize);
    let mut sc = Array::<f32>::new(6usize);
    let n = e as usize;
    let u = UNIT_POS as usize;
    let row = CUBE_POS_X as usize * n;
    let nb = ns as usize;
    for s in 0..6usize {
        let mut ss = 0.0f32;
        let mut dq = 0.0f32;
        if s <= nb {
            let b = (s0 as usize + s) * n;
            let mut i = u;
            while i < n {
                let mut v = 0.0f32;
                if s < nb {
                    v = blk[b + i];
                } else {
                    v = cur[i];
                }
                ss += v * v;
                dq += v * query[row + i];
                i += 256usize;
            }
        }
        sm[s * 512usize + u] = ss;
        sm[s * 512usize + 256usize + u] = dq;
    }
    sync_cube();
    let mut st = 128usize;
    while st > 0usize {
        if u < st {
            #[unroll]
            for k in 0..12usize {
                sm[k * 256usize + u] += sm[k * 256usize + u + st];
            }
        }
        sync_cube();
        st = st / 2usize;
    }
    let mut mx = f32::new(-1.0e30);
    let inv = 1.0f32 / Sqrt::sqrt(n as f32);
    for s in 0..6usize {
        rs[s] = 0.0f32;
        sc[s] = 0.0f32;
        if s <= nb {
            let r = 1.0f32 / Sqrt::sqrt(sm[s * 512usize] / (n as f32) + eps);
            let d = sm[s * 512usize + 256usize] * r * inv;
            rs[s] = r;
            sc[s] = d;
            if d > mx {
                mx = d;
            }
        }
    }
    let mut z = 0.0f32;
    for s in 0..6usize {
        if s <= nb {
            let x = Exp::exp(sc[s] - mx);
            sc[s] = x;
            z += x;
        }
    }
    let mut i = u;
    while i < n {
        let mut acc = cur[i] * rs[nb] * (sc[nb] / z);
        for s in 0..6usize {
            if s < nb {
                acc += blk[(s0 as usize + s) * n + i] * rs[s] * (sc[s] / z);
            }
        }
        out[row + i] = acc;
        i += 256usize;
    }
}

/// `math::control`, first half: one cube per (head, rank row): `g = down @ [rms(cur); rms(msg)]`. Head `h` of this launch uses the
/// weights of head `h0 + h`, message row `m0 + h`, and `cur` row `h` (or row 0 for all with `c_stride` 0).
#[cube(launch)]
fn ctl_down_kernel(cur: &[f32], msg: &[f32], down: &[f32], g: &mut [f32], e: u32, rank: u32, h0: u32, m0: u32, c_stride: u32, eps: f32) {
    let mut sm = Shared::<[f32]>::new_slice(1024usize);
    let n = e as usize;
    let u = UNIT_POS as usize;
    let h = CUBE_POS_Y as usize;
    let r = CUBE_POS_X as usize;
    let cb = h * c_stride as usize;
    let mb = (m0 as usize + h) * n;
    let wb = ((h0 as usize + h) * rank as usize + r) * 2usize * n;
    let mut a = 0.0f32;
    let mut b = 0.0f32;
    let mut c = 0.0f32;
    let mut d = 0.0f32;
    let mut i = u;
    while i < n {
        let x = cur[cb + i];
        let y = msg[mb + i];
        a += x * x;
        b += y * y;
        c += x * down[wb + i];
        d += y * down[wb + n + i];
        i += 256usize;
    }
    sm[u] = a;
    sm[256usize + u] = b;
    sm[512usize + u] = c;
    sm[768usize + u] = d;
    sync_cube();
    let mut s = 128usize;
    while s > 0usize {
        if u < s {
            #[unroll]
            for k in 0..4usize {
                sm[k * 256usize + u] += sm[k * 256usize + u + s];
            }
        }
        sync_cube();
        s = s / 2usize;
    }
    if u == 0usize {
        let ra = 1.0f32 / Sqrt::sqrt(sm[0usize] / (n as f32) + eps);
        let rb = 1.0f32 / Sqrt::sqrt(sm[256usize] / (n as f32) + eps);
        g[h * rank as usize + r] = sm[512usize] * ra + sm[768usize] * rb;
    }
}

/// `math::control`, second half: `out = cur - tanh(forget @ g) * cur + tanh(gain @ g) * msg`, one unit per (head, channel).
#[cube(launch)]
fn ctl_apply_kernel(cur: &[f32], msg: &[f32], gain: &[f32], forget: &[f32], g: &[f32], out: &mut [f32], e: u32, rank: u32, h0: u32, m0: u32, c_stride: u32, heads: u32) {
    let p = ABSOLUTE_POS;
    let n = e as usize;
    if p < n * heads as usize {
        let h = p / n;
        let i = p % n;
        let k = rank as usize;
        let wb = ((h0 as usize + h) * n + i) * k;
        let mut f = 0.0f32;
        let mut a = 0.0f32;
        for r in 0..k {
            let gr = g[h * k + r];
            f += forget[wb + r] * gr;
            a += gain[wb + r] * gr;
        }
        let x = cur[h * c_stride as usize + i];
        out[p] = x - Tanh::tanh(f) * x + Tanh::tanh(a) * msg[(m0 as usize + h) * n + i];
    }
}

/// K and V of one token: per kv head one cube of `hd` = 128 units; cubes `0..nkv` are K (conv, then L2 clip at `clip`), `nkv..2*nkv`
/// V (conv, then RMS norm). Writes the result into key column `pos` of the slot's cache `[2*nkv][cap][128]` and shifts the conv state
/// (`st[3*ch]` for K, then for V). `dy` = the dynamic taps `[2*nkv][4]` (lag order), read when `dynamic` is 1.
#[cube(launch)]
fn kv_kernel(pre: &[f32], w: &[f32], dy: &[f32], st: &mut [f32], kv: &mut [f32], nkv: u32, cap: u32, pos: u32, dynamic: u32, clip: f32, eps: f32) {
    let mut sm = Shared::<[f32]>::new_slice(128usize);
    let hh = CUBE_POS_X as usize;
    let u = UNIT_POS as usize;
    let nk = nkv as usize;
    let ch = nk * 128usize;
    let kind = hh / nk;
    let c = (hh % nk) * 128usize + u;
    let sb = kind * 3usize * ch + c;
    let x = pre[kind * ch + c];
    let a0 = st[sb];
    let a1 = st[sb + ch];
    let a2 = st[sb + 2usize * ch];
    let wb = (kind * ch + c) * 4usize;
    let mut s = a0 * w[wb] + a1 * w[wb + 1usize] + a2 * w[wb + 2usize] + x * w[wb + 3usize];
    let mut den = 5.0f32;
    if dynamic == 1u32 {
        let d = hh * 4usize;
        s += dy[d] * x + dy[d + 1usize] * a2 + dy[d + 2usize] * a1 + dy[d + 3usize] * a0;
        den = 9.0f32;
    }
    st[sb] = a1;
    st[sb + ch] = a2;
    st[sb + 2usize * ch] = x;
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
    kv[(hh * cap as usize + pos as usize) * 128usize + u] = y * f;
}

/// Q and R of one token in place, one cube of 128 per head: element-wise scale, L2 clip, times `tau`. R has `rl` <= 128 per head.
#[cube(launch)]
fn q_kernel(q: &mut [f32], r: &mut [f32], qs: &[f32], rs: &[f32], rl: u32, qclip: f32, rclip: f32, tau: f32) {
    let mut sm = Shared::<[f32]>::new_slice(128usize);
    let h = CUBE_POS_X as usize;
    let u = UNIT_POS as usize;
    let qi = h * 128usize + u;
    let y = q[qi] * qs[qi];
    let n = Sqrt::sqrt(sum128(&mut sm, y * y));
    let mut f = tau;
    if n > qclip {
        f = tau * (qclip / n);
    }
    q[qi] = y * f;
    let ri = h * rl as usize + u;
    let mut z = 0.0f32;
    if u < rl as usize {
        z = r[ri] * rs[ri];
    }
    let n = Sqrt::sqrt(sum128(&mut sm, z * z));
    let mut f = tau;
    if n > rclip {
        f = tau * (rclip / n);
    }
    if u < rl as usize {
        r[ri] = z * f;
    }
}

/// Attention logits of one token: cube (x = 256 keys, y = head). `lg[h*n + key] = q_h.k/sqrt(128) + bias(h, d) - sink[h]`, with
/// `d` = distance from column `last` (the query's own) backwards round the ring of `cap` columns; `d >= extent` has no bias, `d >= window` is masked.
#[cube(launch)]
fn logits_kernel(q: &[f32], kv: &[f32], r: &[f32], rb: &[f32], sink: &[f32], lg: &mut [f32], n: u32, cap: u32, last: u32, extent: u32, window: u32, rl: u32, group: u32) {
    let mut qsh = Shared::<[f32]>::new_slice(128usize);
    let h = CUBE_POS_Y as usize;
    let u = UNIT_POS as usize;
    if u < 128usize {
        qsh[u] = q[h * 128usize + u];
    }
    sync_cube();
    let key = CUBE_POS_X as usize * 256usize + u;
    if key < n as usize {
        let kb = ((h / group as usize) * cap as usize + key) * 128usize;
        let mut a = 0.0f32;
        #[unroll]
        for c in 0..128usize {
            a += qsh[c] * kv[kb + c];
        }
        a = a * 0.088_388_35f32;
        let mut d = last as usize + cap as usize - key;
        if key <= last as usize {
            d = last as usize - key;
        }
        if d < extent as usize {
            let mut b = 0.0f32;
            for j in 0..rl as usize {
                b += rb[d * rl as usize + j] * r[h * rl as usize + j];
            }
            a += b;
        }
        a = a - sink[h];
        if d >= window as usize {
            a = f32::new(-1.0e30);
        }
        lg[h * n as usize + key] = a;
    }
}

/// `attn::sink_softmax` in place, one cube of 256 per head.
#[cube(launch)]
fn softmax_kernel(lg: &mut [f32], n: u32) {
    let mut sm = Shared::<[f32]>::new_slice(256usize);
    let h = CUBE_POS_X as usize;
    let u = UNIT_POS as usize;
    let nn = n as usize;
    let b = h * nn;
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

/// Weighted value sum over one chunk of keys: cube (x = chunk, y = head), one unit per channel; `part[h][chunk][c]`.
#[cube(launch)]
fn vsum_kernel(wt: &[f32], kv: &[f32], part: &mut [f32], n: u32, cap: u32, nkv: u32, group: u32, #[comptime] chunk: usize) {
    let h = CUBE_POS_Y as usize;
    let x = CUBE_POS_X as usize;
    let u = UNIT_POS as usize;
    let vb = (nkv as usize + h / group as usize) * cap as usize;
    let mut a = 0.0f32;
    for j in 0..chunk {
        let key = x * chunk + j;
        if key < n as usize {
            a += wt[h * n as usize + key] * kv[(vb + key) * 128usize + u];
        }
    }
    part[(h * CUBE_COUNT_X as usize + x) * 128usize + u] = a;
}

/// Sum of the chunks, times `sigmoid(gate)`.
#[cube(launch)]
fn gate_kernel(part: &[f32], gate: &[f32], out: &mut [f32], chunks: u32, n: u32) {
    let p = ABSOLUTE_POS;
    if p < n as usize {
        let h = p / 128usize;
        let c = p % 128usize;
        let mut a = 0.0f32;
        for x in 0..chunks as usize {
            a += part[(h * chunks as usize + x) * 128usize + c];
        }
        out[p] = a * sigmoid_f(gate[p]);
    }
}

/// `math::convolve_step` without dynamic taps plus the residual, one unit per channel; state at `st[st_off .. + 3*ch]`. With
/// `push != NO_PUSH` the old `cur` becomes depth state `blk[push ..]` and `cur` restarts from the conv output alone.
#[cube(launch)]
fn conv_add_kernel(x: &[f32], w: &[f32], st: &mut [f32], cur: &mut [f32], blk: &mut [f32], ch: u32, st_off: u32, push: u32) {
    let c = ABSOLUTE_POS;
    let n = ch as usize;
    if c < n {
        let o = st_off as usize + c;
        let v = x[c];
        let a0 = st[o];
        let a1 = st[o + n];
        let a2 = st[o + 2usize * n];
        let s = a0 * w[4usize * c] + a1 * w[4usize * c + 1usize] + a2 * w[4usize * c + 2usize] + v * w[4usize * c + 3usize];
        st[o] = a1;
        st[o + n] = a2;
        st[o + 2usize * n] = v;
        let y = (v + s) * 0.447_213_6f32;
        if push == 0xffff_ffffu32 {
            cur[c] += y;
        } else {
            blk[push as usize + c] = cur[c];
            cur[c] = y;
        }
    }
}

/// `moe::route`: sigmoid, the `k` largest of `p + bias` (ties: lower id), weights `p / (sum + 1e-20) * scale`. `ids` = `[id, 0]` pairs,
/// the order every routed matvec here reads.
#[cube(launch)]
fn route_kernel(logits: &[f32], bias: &[f32], ids: &mut [u32], wts: &mut [f32], scale: f32, #[comptime] ne: usize, #[comptime] k: usize) {
    let mut key = Shared::<[f32]>::new_slice(ne);
    let mut sel = Shared::<[f32]>::new_slice(k);
    let t = UNIT_POS as usize;
    let p = sigmoid_f(logits[t]);
    let mine = p + bias[t];
    key[t] = mine;
    sync_cube();
    let mut rank = 0usize;
    for j in 0..ne {
        let o = key[j];
        if o > mine || (o == mine && j < t) {
            rank += 1usize;
        }
    }
    if rank < k {
        sel[rank] = p;
        ids[2usize * rank] = t as u32;
        ids[2usize * rank + 1usize] = 0u32;
    }
    sync_cube();
    if t < k {
        let mut sum = 0.0f32;
        for j in 0..k {
            sum += sel[j];
        }
        wts[t] = sel[t] / (sum + 1.0e-20f32) * scale;
    }
}

/// `math::situ` of each routed expert's `[gate | up]` output times the expert's scale.
#[cube(launch)]
fn situ_kernel(gu: &[f32], ids: &[u32], sc: &[f32], out: &mut [f32], nff: u32, k: u32, beta: f32, lin: f32) {
    let p = ABSOLUTE_POS;
    let f = nff as usize;
    if p < f * k as usize {
        let j = p / f;
        let i = p % f;
        let s = sc[ids[2usize * j] as usize];
        let g = gu[j * 2usize * f + i] * s;
        let u = gu[(j * 2usize + 1usize) * f + i] * s;
        out[p] = beta * Tanh::tanh(g / beta) * sigmoid_f(g) * (lin * Tanh::tanh(u / lin));
    }
}

/// `y = sum_j w_j * scale[id_j] * outs[j]`.
#[cube(launch)]
fn wsum_kernel(outs: &[f32], wts: &[f32], ids: &[u32], sc: &[f32], y: &mut [f32], e: u32, k: u32) {
    let c = ABSOLUTE_POS;
    let n = e as usize;
    if c < n {
        let mut a = 0.0f32;
        for j in 0..k as usize {
            a += outs[j * n + c] * sc[ids[2usize * j] as usize] * wts[j];
        }
        y[c] = a;
    }
}

/// `dst[d ..] = src[s ..]`, `n` floats.
#[cube(launch)]
fn copy_kernel(src: &[f32], dst: &mut [f32], n: u32, s: u32, d: u32) {
    let i = ABSOLUTE_POS;
    if i < n as usize {
        dst[d as usize + i] = src[s as usize + i];
    }
}

fn blocks(n: usize) -> CubeCount {
    CubeCount::Static(n.div_ceil(256).max(1) as u32, 1, 1)
}

macro_rules! b {
    ($h:expr, $n:expr) => {
        BufferArg::from_raw_parts($h.clone(), $n)
    };
}

#[allow(clippy::too_many_arguments)]
impl Gpu {
    /// `rows` depth mixes of `[blk rows s0..s0+ns | cur]` with the query rows `query[rows][e]` into `out[rows][e]`. `blk_rows` = rows of `blk`.
    pub fn ik_mix(&self, blk: &Handle, blk_rows: usize, (s0, ns): (usize, usize), cur: &Handle, query: &Handle, out: &Handle, rows: usize, e: usize, eps: f32) {
        assert!(ns < MIX_MAX && s0 + ns <= blk_rows, "ik_mix: {ns} blocks from {s0} of {blk_rows}");
        unsafe {
            mix_kernel::launch(&self.client, CubeCount::Static(rows as u32, 1, 1), CubeDim::new_1d(256), b!(blk, blk_rows * e), b!(cur, e), b!(query, rows * e), b!(out, rows * e), e as u32, s0 as u32, ns as u32, eps);
        }
        self.tr("ik_mix", rows);
    }

    /// Loop control for `heads` heads (weights `[4][..]` from head `h0`; messages `[msg_rows][e]` from row `m0`); `g` = scratch `[4*rank]`.
    pub fn ik_control(&self, cur: &Handle, one_cur: bool, msg: &Handle, msg_rows: usize, m0: usize, (down, gain, forget): (&Handle, &Handle, &Handle), h0: usize, heads: usize, g: &Handle, out: &Handle, e: usize, rank: usize, eps: f32) {
        let cs = if one_cur { 0 } else { e };
        let cn = if one_cur { e } else { heads * e };
        unsafe {
            ctl_down_kernel::launch(&self.client, CubeCount::Static(rank as u32, heads as u32, 1), CubeDim::new_1d(256), b!(cur, cn), b!(msg, msg_rows * e), b!(down, 8 * rank * e), b!(g, 4 * rank), e as u32, rank as u32, h0 as u32, m0 as u32, cs as u32, eps);
            ctl_apply_kernel::launch(&self.client, blocks(heads * e), CubeDim::new_1d(256), b!(cur, cn), b!(msg, msg_rows * e), b!(gain, 4 * rank * e), b!(forget, 4 * rank * e), b!(g, 4 * rank), b!(out, heads * e), e as u32, rank as u32, h0 as u32, m0 as u32, cs as u32, heads as u32);
        }
        self.tr("ik_control", heads);
    }

    /// K/V of one token into column `pos` of `kv` (`[2*nkv][cap][128]`), see `kv_kernel`. `st_len` = floats of the slot's conv state.
    pub fn ik_kv(&self, pre: &Handle, w: &Handle, dy: &Handle, dynamic: bool, st: &Handle, st_len: usize, kv: &Handle, nkv: usize, cap: usize, pos: usize, clip: f32, eps: f32) {
        assert!(pos < cap);
        let ch = nkv * 128;
        unsafe {
            kv_kernel::launch(&self.client, CubeCount::Static(2 * nkv as u32, 1, 1), CubeDim::new_1d(128), b!(pre, 2 * ch), b!(w, 8 * ch), b!(dy, 8 * nkv), b!(st, st_len), b!(kv, 2 * ch * cap), nkv as u32, cap as u32, pos as u32, dynamic as u32, clip, eps);
        }
        self.tr("ik_kv", 0);
    }

    pub fn ik_q(&self, q: &Handle, r: &Handle, qs: &Handle, rs: &Handle, nh: usize, rl: usize, qclip: f32, rclip: f32, tau: f32) {
        unsafe {
            q_kernel::launch(&self.client, CubeCount::Static(nh as u32, 1, 1), CubeDim::new_1d(128), b!(q, nh * 128), b!(r, nh * rl), b!(qs, nh * 128), b!(rs, nh * rl), rl as u32, qclip, rclip, tau);
        }
        self.tr("ik_q", 0);
    }

    /// Gated attention of one token over the `n` filled columns of `kv` (ring of `cap`, own column `last`) into `out[nh*128]`.
    /// `lg` holds at least `nh * cap` floats, `part` at least `nh * ik_chunks(cap) * 128`.
    pub fn ik_attend(&self, q: &Handle, r: &Handle, sink: &Handle, gate: &Handle, kv: &Handle, rb: &Handle, lg: &Handle, part: &Handle, out: &Handle, (nh, nkv, rl): (usize, usize, usize), (n, cap, last, extent, window): (usize, usize, usize, usize, usize)) {
        let ch = ik_chunks(n);
        let group = (nh / nkv) as u32;
        unsafe {
            logits_kernel::launch(&self.client, CubeCount::Static(n.div_ceil(256) as u32, nh as u32, 1), CubeDim::new_1d(256), b!(q, nh * 128), b!(kv, 2 * nkv * 128 * cap), b!(r, nh * rl), b!(rb, extent * rl), b!(sink, nh), b!(lg, nh * n), n as u32, cap as u32, last as u32, extent as u32, window as u32, rl as u32, group);
            self.tr("ik_logits", n);
            softmax_kernel::launch(&self.client, CubeCount::Static(nh as u32, 1, 1), CubeDim::new_1d(256), b!(lg, nh * n), n as u32);
            self.tr("ik_softmax", n);
            vsum_kernel::launch(&self.client, CubeCount::Static(ch as u32, nh as u32, 1), CubeDim::new_1d(128), b!(lg, nh * n), b!(kv, 2 * nkv * 128 * cap), b!(part, nh * ch * 128), n as u32, cap as u32, nkv as u32, group, VCHUNK);
            self.tr("ik_vsum", n);
            gate_kernel::launch(&self.client, blocks(nh * 128), CubeDim::new_1d(256), b!(part, nh * ch * 128), b!(gate, nh * 128), b!(out, nh * 128), ch as u32, (nh * 128) as u32);
        }
        self.tr("ik_gate", n);
    }

    pub fn ik_conv_add(&self, x: &Handle, w: &Handle, st: &Handle, st_len: usize, st_off: usize, cur: &Handle, blk: &Handle, blk_len: usize, push: usize, ch: usize) {
        unsafe {
            conv_add_kernel::launch(&self.client, blocks(ch), CubeDim::new_1d(256), b!(x, ch), b!(w, 4 * ch), b!(st, st_len), b!(cur, ch), b!(blk, blk_len), ch as u32, st_off as u32, push as u32);
        }
        self.tr("ik_conv_add", 0);
    }

    pub fn ik_route(&self, logits: &Handle, bias: &Handle, ids: &Handle, wts: &Handle, ne: usize, k: usize, scale: f32) {
        assert!(ne <= 256, "ik_route: one unit an expert");
        unsafe {
            route_kernel::launch(&self.client, CubeCount::Static(1, 1, 1), CubeDim::new_1d(ne as u32), b!(logits, ne), b!(bias, ne), b!(ids, 2 * k), b!(wts, k), scale, ne, k);
        }
        self.tr("ik_route", 0);
    }

    pub fn ik_situ(&self, gu: &Handle, ids: &Handle, sc: &Handle, out: &Handle, ne: usize, k: usize, nff: usize, beta: f32, lin: f32) {
        unsafe {
            situ_kernel::launch(&self.client, blocks(k * nff), CubeDim::new_1d(256), b!(gu, 2 * k * nff), b!(ids, 2 * k), b!(sc, ne), b!(out, k * nff), nff as u32, k as u32, beta, lin);
        }
        self.tr("ik_situ", k);
    }

    pub fn ik_wsum(&self, outs: &Handle, wts: &Handle, ids: &Handle, sc: &Handle, y: &Handle, ne: usize, k: usize, e: usize) {
        unsafe {
            wsum_kernel::launch(&self.client, blocks(e), CubeDim::new_1d(256), b!(outs, k * e), b!(wts, k), b!(ids, 2 * k), b!(sc, ne), b!(y, e), e as u32, k as u32);
        }
        self.tr("ik_wsum", k);
    }

    pub fn ik_copy(&self, src: &Handle, (s_len, s): (usize, usize), dst: &Handle, (d_len, d): (usize, usize), n: usize) {
        assert!(s + n <= s_len && d + n <= d_len);
        unsafe {
            copy_kernel::launch(&self.client, blocks(n), CubeDim::new_1d(256), b!(src, s_len), b!(dst, d_len), n as u32, s as u32, d as u32);
        }
        self.tr("ik_copy", 0);
    }
}

/// Value-sum chunks for `n` keys.
pub fn ik_chunks(n: usize) -> usize {
    n.div_ceil(VCHUNK)
}

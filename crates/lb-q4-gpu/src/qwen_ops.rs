//! Device kernels for the `qwen35moe` family that are not matrix products: RMS norms, the gated delta-net pieces (causal conv,
//! per-head L2 norm, the recurrent state update, gated norm), partial-rotary attention with a per-head output gate, the router
//! (softmax, top-k, renormalised), and the MoE combine. Each mirrors the CPU decoder (`lb-qwen35`) operation for operation.
//! All buffers are f32 unless named `routes`/`pos`; sizes are comptime.

use crate::kquant::GpuQ5KNative;
use crate::store::Gpu;
use crate::{cube_count, lane_sum};
use cubecl::prelude::*;

type Handle = cubecl::server::Handle;

#[cube]
pub(crate) fn silu_pub(x: f32) -> f32 {
    x / (1.0f32 + Exp::exp(-x))
}

#[cube]
pub(crate) fn sigmoid_pub(x: f32) -> f32 {
    1.0f32 / (1.0f32 + Exp::exp(-x))
}

#[cube]
fn silu_f(x: f32) -> f32 {
    x / (1.0f32 + Exp::exp(-x))
}

pub(crate) fn _marker() {}

/// Index of value `i` in the 16-value-permuted order of `perm16_kernel` (`y[16a + 4j + i'] = x[16a + 4i' + j]`).
#[cube]
fn perm16_idx(i: usize) -> usize {
    let rem = i % 16usize;
    (i / 16usize) * 16usize + (rem % 4usize) * 4usize + rem / 4usize
}

#[cube]
pub(crate) fn sigmoid_f(x: f32) -> f32 {
    1.0f32 / (1.0f32 + Exp::exp(-x))
}

/// `out[row] = x[row] * rsqrt(mean(x[row]^2) + eps) * w`, one cube (256 units) per row of `n`.
#[cube(launch)]
fn qw_rms_kernel(x: &[f32], w: &[f32], out: &mut [f32], outp: &mut [f32], eps: &[f32], #[comptime] n: usize) {
    let mut sm = Shared::<[f32]>::new_slice(256usize);
    let row = CUBE_POS as usize;
    let mut ss = 0.0f32;
    let mut i = UNIT_POS as usize;
    while i < n {
        let v = x[row * n + i];
        ss += v * v;
        i += CUBE_DIM_X as usize;
    }
    let tot = lane_sum(&mut sm, ss, false);
    let r = 1.0f32 / Sqrt::sqrt(tot / (n as f32) + eps[0]);
    let mut i = UNIT_POS as usize;
    while i < n {
        let v = x[row * n + i] * r * w[i];
        out[row * n + i] = v;
        outp[row * n + perm16_idx(i)] = v;
        i += CUBE_DIM_X as usize;
    }
}

/// `out[o] = sum_c w[o, c] x[c]` for f32 matrices (router, beta/alpha, shared gate); a plane (or cube) per row.
#[cube(launch)]
fn qw_f32_matvec_kernel(w: &[f32], x: &[f32], out: &mut [f32], #[comptime] cols: usize, #[comptime] use_plane: bool) {
    let mut sm = Shared::<[f32]>::new_slice(256usize);
    let mut width = CUBE_DIM_X as usize;
    let mut plane_id = 0usize;
    let mut lane = UNIT_POS as usize;
    if use_plane {
        width = PLANE_DIM as usize;
        plane_id = (UNIT_POS / PLANE_DIM) as usize;
        lane = UNIT_POS_PLANE as usize;
    }
    let ppc = CUBE_DIM_X as usize / width;
    let step = CUBE_COUNT as usize * ppc;
    let mut o = CUBE_POS as usize * ppc + plane_id;
    while o < out.len() {
        let mut part = 0.0f32;
        let mut c = lane;
        while c < cols {
            part += w[o * cols + c] * x[c];
            c += width;
        }
        let tot = lane_sum(&mut sm, part, use_plane);
        if lane == 0usize {
            out[o] = tot;
        }
        o += step;
    }
}

/// `sum = x + y`, `h = rms(sum) * w` (one row of `n`, one cube of 256 units).
#[cube(launch)]
fn qw_add_rms_kernel(x: &[f32], y: &[f32], w: &[f32], sum: &mut [f32], h: &mut [f32], hp: &mut [f32], eps: &[f32], #[comptime] n: usize) {
    let mut sm = Shared::<[f32]>::new_slice(256usize);
    let mut ss = 0.0f32;
    let mut i = UNIT_POS as usize;
    while i < n {
        let v = x[i] + y[i];
        sum[i] = v;
        ss += v * v;
        i += CUBE_DIM_X as usize;
    }
    let tot = lane_sum(&mut sm, ss, false);
    let r = 1.0f32 / Sqrt::sqrt(tot / (n as f32) + eps[0]);
    let mut i = UNIT_POS as usize;
    while i < n {
        let v = sum[i] * r * w[i];
        h[i] = v;
        hp[perm16_idx(i)] = v;
        i += CUBE_DIM_X as usize;
    }
}

#[cube(launch)]
fn qw_add_kernel(a: &[f32], b: &[f32], out: &mut [f32]) {
    let i = ABSOLUTE_POS as usize;
    if i < out.len() {
        out[i] = a[i] + b[i];
    }
}

#[cube(launch)]
fn qw_copy_kernel(src: &[f32], dst: &mut [f32]) {
    let i = ABSOLUTE_POS as usize;
    if i < dst.len() {
        dst[i] = src[i];
    }
}

#[cube(launch)]
fn qw_silu_mul_kernel(g: &[f32], u: &[f32], out: &mut [f32]) {
    let i = ABSOLUTE_POS as usize;
    if i < out.len() {
        out[i] = silu_f(g[i]) * u[i];
    }
}

/// Causal depthwise conv of width `kd` over [`kd-1` stored columns | new column], SiLU; the state keeps the last `kd-1` columns.
#[cube(launch)]
fn qw_dn_conv_kernel(qkv: &[f32], cw: &[f32], state: &mut [f32], out: &mut [f32], #[comptime] ch: usize, #[comptime] kd: usize) {
    let c = ABSOLUTE_POS as usize;
    if c < ch {
        let mut sum = 0.0f32;
        let mut t = 0usize;
        while t < kd - 1usize {
            sum += state[t * ch + c] * cw[c * kd + t];
            t += 1usize;
        }
        sum += qkv[c] * cw[c * kd + kd - 1usize];
        out[c] = silu_f(sum);
        let mut t = 0usize;
        while t + 2usize < kd {
            state[t * ch + c] = state[(t + 1usize) * ch + c];
            t += 1usize;
        }
        state[(kd - 2usize) * ch + c] = qkv[c];
    }
}

/// `x / sqrt(sum(x^2) + eps)` per head of `hk`, in place; one cube (128 units) per head.
#[cube(launch)]
fn qw_l2_kernel(x: &mut [f32], eps: &[f32], #[comptime] hk: usize) {
    let mut sm = Shared::<[f32]>::new_slice(256usize);
    let hh = CUBE_POS as usize;
    let mut ss = 0.0f32;
    let mut i = UNIT_POS as usize;
    while i < hk {
        let v = x[hh * hk + i];
        ss += v * v;
        i += CUBE_DIM_X as usize;
    }
    let tot = lane_sum(&mut sm, ss, false);
    let r = 1.0f32 / Sqrt::sqrt(tot + eps[0]);
    let mut i = UNIT_POS as usize;
    while i < hk {
        x[hh * hk + i] = x[hh * hk + i] * r;
        i += CUBE_DIM_X as usize;
    }
}

/// `beta = sigmoid(braw)`, `g = softplus(araw + dt_bias) * a` per v head.
#[cube(launch)]
fn qw_dn_scalars_kernel(ba: &[f32], dt: &[f32], a: &[f32], beta: &mut [f32], g: &mut [f32], #[comptime] nv: usize) {
    let i = ABSOLUTE_POS as usize;
    if i < beta.len() {
        beta[i] = sigmoid_f(ba[i]);
        let x = ba[nv + i] + dt[i];
        let mut sp = x;
        if x <= 20.0f32 {
            sp = Log1p::log1p(Exp::exp(x));
        }
        g[i] = sp * a[i];
    }
}

/// The delta rule, one cube (4 planes of 32) per v head, one plane per state row, lanes along the row so every state access is
/// coalesced: `S *= exp(g); d = (v - S k) beta; S += d k^T; o = S q / sqrt(hk)`. `hk` = 128 (four columns a lane). `conv` is the
/// post-conv, L2-normalised row `[q (nk*hk) | k (nk*hk) | v (nv*hv)]`; v head `h` uses q/k head `h % nk`. Needs plane ops (CUDA).
#[cube(launch)]
fn qw_dn_recur_kernel(s: &mut [f32], conv: &[f32], beta: &[f32], g: &[f32], out: &mut [f32], #[comptime] nk: usize, #[comptime] hv: usize, #[comptime] hk: usize) {
    let hh = CUBE_POS as usize;
    let kh = hh % nk;
    let lane = UNIT_POS_PLANE as usize;
    let w = (UNIT_POS / PLANE_DIM) as usize;
    let nw = (CUBE_DIM_X / PLANE_DIM) as usize;
    let decay = Exp::exp(g[hh]);
    let bt = beta[hh];
    let mut kr = Array::<f32>::new(4usize);
    let mut qr = Array::<f32>::new(4usize);
    #[unroll]
    for m in 0..4usize {
        kr[m] = conv[nk * hk + kh * hk + lane + 32usize * m];
        qr[m] = conv[kh * hk + lane + 32usize * m];
    }
    let qscale = 1.0f32 / Sqrt::sqrt(hk as f32);
    let mut i = w;
    while i < hv {
        let base = hh * hv * hk + i * hk;
        let mut vr = Array::<f32>::new(4usize);
        let mut ps = 0.0f32;
        #[unroll]
        for m in 0..4usize {
            let v = s[base + lane + 32usize * m] * decay;
            vr[m] = v;
            ps += v * kr[m];
        }
        let sk = plane_sum(ps);
        let d = (conv[2usize * nk * hk + hh * hv + i] - sk) * bt;
        let mut po = 0.0f32;
        #[unroll]
        for m in 0..4usize {
            let v = vr[m] + kr[m] * d;
            s[base + lane + 32usize * m] = v;
            po += v * qr[m];
        }
        let o = plane_sum(po);
        if lane == 0usize {
            out[hh * hv + i] = o * qscale;
        }
        i += nw;
    }
}

/// The whole delta-net core of one token in one launch (CUDA, plane ops): a cube (4 planes) per v head `hh` does the causal conv + SiLU
/// of its q/k head's channels (`hh % nk`) and its own v channels, the L2 norms, beta and g, the delta rule (a plane a state row, lanes along the
/// row), and the gated RMS norm; it writes the result natural and in the 16-value-permuted order. The conv state is double buffered
/// (`st2` = two copies, the token's position parity picks the one to read; the cubes sharing a q/k head write identical values), so
/// no cube reads a column another has already shifted. `nk` = 16 q/k heads, `hk` = `hv` = 128, conv width 4.
#[cube(launch)]
fn qw_dn_fused_kernel(
    qkv: &[f32], z: &[f32], ba: &[f32], cw: &[f32], dt: &[f32], a: &[f32], nw: &[f32],
    st2: &mut [f32], s: &mut [f32], out: &mut [f32], outp: &mut [f32], pp: &[u32], eps: &[f32],
    #[comptime] nk: usize, #[comptime] nv: usize, #[comptime] hk: usize, #[comptime] ch: usize, #[comptime] sigmoid_gate: bool, #[comptime] pw: usize, #[comptime] pc: usize,
) {
    let hh = CUBE_POS as usize;
    let t = UNIT_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let w = (UNIT_POS / PLANE_DIM) as usize;
    let nwp = (CUBE_DIM_X / PLANE_DIM) as usize;
    let kh = hh % nk;
    let par = (pp[0] % 2u32) as usize;
    let rd = par * 3usize * ch;
    let wr = (1usize - par) * 3usize * ch;
    let mut qs = Shared::<[f32]>::new_slice(128usize);
    let mut ks = Shared::<[f32]>::new_slice(128usize);
    let mut vs = Shared::<[f32]>::new_slice(128usize);
    let mut os = Shared::<[f32]>::new_slice(128usize);
    let mut sm = Shared::<[f32]>::new_slice(256usize);
    // conv + SiLU of the three channels this thread owns (q, k of head kh; v of head hh), and the state shift
    let cq = kh * hk + t;
    let ck = nk * hk + kh * hk + t;
    let cv = 2usize * nk * hk + hh * hk + t;
    let mut sum = cw[cq * 4usize + 3usize] * qkv[cq];
    sum += st2[rd + cq] * cw[cq * 4usize];
    sum += st2[rd + ch + cq] * cw[cq * 4usize + 1usize];
    sum += st2[rd + 2usize * ch + cq] * cw[cq * 4usize + 2usize];
    qs[t] = silu_f(sum);
    st2[wr + cq] = st2[rd + ch + cq];
    st2[wr + ch + cq] = st2[rd + 2usize * ch + cq];
    st2[wr + 2usize * ch + cq] = qkv[cq];
    let mut sumk = cw[ck * 4usize + 3usize] * qkv[ck];
    sumk += st2[rd + ck] * cw[ck * 4usize];
    sumk += st2[rd + ch + ck] * cw[ck * 4usize + 1usize];
    sumk += st2[rd + 2usize * ch + ck] * cw[ck * 4usize + 2usize];
    ks[t] = silu_f(sumk);
    st2[wr + ck] = st2[rd + ch + ck];
    st2[wr + ch + ck] = st2[rd + 2usize * ch + ck];
    st2[wr + 2usize * ch + ck] = qkv[ck];
    let mut sumv = cw[cv * 4usize + 3usize] * qkv[cv];
    sumv += st2[rd + cv] * cw[cv * 4usize];
    sumv += st2[rd + ch + cv] * cw[cv * 4usize + 1usize];
    sumv += st2[rd + 2usize * ch + cv] * cw[cv * 4usize + 2usize];
    vs[t] = silu_f(sumv);
    st2[wr + cv] = st2[rd + ch + cv];
    st2[wr + ch + cv] = st2[rd + 2usize * ch + cv];
    st2[wr + 2usize * ch + cv] = qkv[cv];
    sync_cube();
    // L2 norms of q and k
    let qv = qs[t];
    let kv = ks[t];
    let sq = lane_sum(&mut sm, qv * qv, false);
    let sk = lane_sum(&mut sm, kv * kv, false);
    let rq = 1.0f32 / Sqrt::sqrt(sq + eps[0]);
    let rk = 1.0f32 / Sqrt::sqrt(sk + eps[0]);
    qs[t] = qv * rq;
    ks[t] = kv * rk;
    sync_cube();
    let beta = sigmoid_f(ba[hh]);
    let xg = ba[nv + hh] + dt[hh];
    let mut sp = xg;
    if xg <= 20.0f32 {
        sp = Log1p::log1p(Exp::exp(xg));
    }
    let decay = Exp::exp(sp * a[hh]);
    let mut kr = Array::<f32>::new(pc);
    let mut qr = Array::<f32>::new(pc);
    #[unroll]
    for m in 0..pc {
        kr[m] = ks[lane + pw * m];
        qr[m] = qs[lane + pw * m];
    }
    let qscale = 1.0f32 / Sqrt::sqrt(hk as f32);
    let mut i = w;
    while i < hk {
        let base = hh * hk * hk + i * hk;
        let mut vr = Array::<f32>::new(pc);
        let mut ps = 0.0f32;
        #[unroll]
        for m in 0..pc {
            let v = s[base + lane + pw * m] * decay;
            vr[m] = v;
            ps += v * kr[m];
        }
        let skv = plane_sum(ps);
        let d = (vs[i] - skv) * beta;
        let mut po = 0.0f32;
        #[unroll]
        for m in 0..pc {
            let v = vr[m] + kr[m] * d;
            s[base + lane + pw * m] = v;
            po += v * qr[m];
        }
        let o = plane_sum(po);
        if lane == 0usize {
            os[i] = o * qscale;
        }
        i += nwp;
    }
    sync_cube();
    // gated RMS norm of the head's output
    let ov = os[t];
    let so = lane_sum(&mut sm, ov * ov, false);
    let r = 1.0f32 / Sqrt::sqrt(so / (hk as f32) + eps[0]);
    let zv = z[hh * hk + t];
    // qwen35moe gates the normed output with SiLU(z), qwen4exp with sigmoid(z): the one numerical difference between the two blocks
    let mut gz = silu_f(zv);
    if sigmoid_gate {
        gz = sigmoid_f(zv);
    }
    let val = ov * r * nw[t] * gz;
    out[hh * hk + t] = val;
    outp[hh * hk + perm16_idx(t)] = val;
}

/// `out = rms(o) * w * silu(z)` per head of `hv`; one cube per head.
#[cube(launch)]
fn qw_dn_gnorm_kernel(o: &[f32], z: &[f32], w: &[f32], out: &mut [f32], outp: &mut [f32], eps: &[f32], #[comptime] hv: usize) {
    let mut sm = Shared::<[f32]>::new_slice(256usize);
    let hh = CUBE_POS as usize;
    let mut ss = 0.0f32;
    let mut i = UNIT_POS as usize;
    while i < hv {
        let v = o[hh * hv + i];
        ss += v * v;
        i += CUBE_DIM_X as usize;
    }
    let tot = lane_sum(&mut sm, ss, false);
    let r = 1.0f32 / Sqrt::sqrt(tot / (hv as f32) + eps[0]);
    let mut i = UNIT_POS as usize;
    while i < hv {
        let v = o[hh * hv + i] * r * w[i] * silu_f(z[hh * hv + i]);
        out[hh * hv + i] = v;
        outp[hh * hv + perm16_idx(i)] = v;
        i += CUBE_DIM_X as usize;
    }
}

/// Per-head RMS norm + partial NEOX rotary (`2*half` of `hd` values, pairs `(i, i + half)`, `theta_i = pos * ts^i` accumulated in f32; with `mrope` pair `i` starts from part `i % 3` of the cell's place, see [`Gpu::set_places`])
/// for `nh` query heads (cubes `0..nh`, `qf` = `[head][q | gate]`) and `nkv` key heads (cubes `nh..`), and the KV-cache append
/// (`[pos][kv head][hd]`). `hd` units a cube. `pp` = [pos]; `pf` = [eps, ts].
#[cube(launch)]
fn qw_attn_prep_kernel(
    qf: &[f32], kraw: &[f32], vraw: &[f32], qn: &[f32], kn: &[f32],
    qo: &mut [f32], gate: &mut [f32], kc: &mut [f32], vc: &mut [f32], pp: &[u32], pf: &[f32],
    #[comptime] nh: usize, #[comptime] nkv: usize, #[comptime] hd: usize, #[comptime] half: usize, #[comptime] mrope: bool,
) {
    let c = CUBE_POS as usize;
    let d = UNIT_POS as usize;
    let pos = pp[0] as usize;
    let mut sm = Shared::<[f32]>::new_slice(256usize);
    let mut sv = Shared::<[f32]>::new_slice(256usize);
    let mut src = 0.0f32;
    let mut wn = 0.0f32;
    if c < nh {
        src = qf[c * 2usize * hd + d];
        wn = qn[d];
        gate[c * hd + d] = qf[c * 2usize * hd + hd + d];
    } else {
        let j = c - nh;
        src = kraw[j * hd + d];
        wn = kn[d];
        vc[(pos * nkv + j) * hd + d] = vraw[j * hd + d];
    }
    let tot = lane_sum(&mut sm, src * src, false);
    let r = 1.0f32 / Sqrt::sqrt(tot / (hd as f32) + pf[0]);
    sv[d] = src * r * wn;
    sync_cube();
    let mut val = sv[d];
    if d < 2usize * half {
        let i = d % half;
        let mut theta = pos as f32;
        if mrope {
            theta = pf[3usize + (pos - pf[2] as usize) * 3usize + i % 3usize];
        }
        let mut t = 0usize;
        while t < i {
            theta = theta * pf[1];
            t += 1usize;
        }
        let cs = Cos::cos(theta);
        let sn = Sin::sin(theta);
        let x0 = sv[i];
        let x1 = sv[i + half];
        if d < half {
            val = x0 * cs - x1 * sn;
        } else {
            val = x0 * sn + x1 * cs;
        }
    }
    if c < nh {
        qo[c * hd + d] = val;
    } else {
        kc[(pos * nkv + (c - nh)) * hd + d] = val;
    }
}

/// Softmax attention for one token over `pos + 1` cached positions, then `* sigmoid(gate)`; one cube (256 units) per query head.
/// `scores` is scratch `[nh][cap]`.
#[cube(launch)]
fn qw_attn_decode_kernel(
    q: &[f32], kc: &[f32], vc: &[f32], gate: &[f32], out: &mut [f32], scores: &mut [f32], pp: &[u32],
    #[comptime] nh: usize, #[comptime] nkv: usize, #[comptime] hd: usize, #[comptime] cap: usize,
) {
    let h = CUBE_POS as usize;
    let u = UNIT_POS as usize;
    let n = pp[0] as usize + 1usize;
    let kvh = h / (nh / nkv);
    let scale = 1.0f32 / Sqrt::sqrt(hd as f32);
    let mut sm = Shared::<[f32]>::new_slice(256usize);
    let mut mx = q[0usize] * 0.0f32 - 3.0e38f32;
    let mut t = u;
    while t < n {
        let mut s = 0.0f32;
        let mut k = 0usize;
        while k < hd {
            s += q[h * hd + k] * kc[(t * nkv + kvh) * hd + k];
            k += 1usize;
        }
        s = s * scale;
        scores[h * cap + t] = s;
        if s > mx {
            mx = s;
        }
        t += CUBE_DIM_X as usize;
    }
    // max reduce
    sm[u] = mx;
    sync_cube();
    let mut st = CUBE_DIM_X / 2u32;
    while st > 0u32 {
        if UNIT_POS < st {
            let o2 = sm[u + st as usize];
            if o2 > sm[u] {
                sm[u] = o2;
            }
        }
        sync_cube();
        st = st / 2u32;
    }
    let m = sm[0usize];
    sync_cube();
    let mut sum = 0.0f32;
    let mut t = u;
    while t < n {
        let e = Exp::exp(scores[h * cap + t] - m);
        scores[h * cap + t] = e;
        sum += e;
        t += CUBE_DIM_X as usize;
    }
    let total = lane_sum(&mut sm, sum, false);
    let mut d = u;
    while d < hd {
        let mut o = 0.0f32;
        let mut t = 0usize;
        while t < n {
            o += scores[h * cap + t] / total * vc[(t * nkv + kvh) * hd + d];
            t += 1usize;
        }
        out[h * hd + d] = o * sigmoid_f(gate[h * hd + d]);
        d += CUBE_DIM_X as usize;
    }
}

/// Plane-wide attention for one token (CUDA): the scores are computed a position per plane with the lanes along the head dimension
/// (coalesced reads of K, one `plane_sum` a position), `p = e / sum` is stored once, and the output loop is a plain FMA over positions.
/// One cube of 256 units (`256 / pw` planes of `pw` lanes, `pc = hd / pw` columns a lane) per query head; `hd` = 256. Then `* sigmoid(gate)`.
#[cube(launch)]
fn qw_attn_decode_wide_kernel(
    q: &[f32], kc: &[f32], vc: &[f32], gate: &[f32], out: &mut [f32], scores: &mut [f32], pp: &[u32],
    #[comptime] nh: usize, #[comptime] nkv: usize, #[comptime] hd: usize, #[comptime] cap: usize,
    #[comptime] pw: usize, #[comptime] pc: usize,
) {
    let h = CUBE_POS as usize;
    let u = UNIT_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let w = (UNIT_POS / PLANE_DIM) as usize;
    let nw = (CUBE_DIM_X / PLANE_DIM) as usize;
    let n = pp[0] as usize + 1usize;
    let kvh = h / (nh / nkv);
    let scale = 1.0f32 / Sqrt::sqrt(hd as f32);
    let mut sm = Shared::<[f32]>::new_slice(256usize);
    let mut qr = Array::<f32>::new(pc);
    #[unroll]
    for m in 0..pc {
        qr[m] = q[h * hd + lane + pw * m];
    }
    let mut t = w;
    while t < n {
        let kb = (t * nkv + kvh) * hd;
        let mut part = 0.0f32;
        #[unroll]
        for m in 0..pc {
            part += qr[m] * kc[kb + lane + pw * m];
        }
        let s = plane_sum(part) * scale;
        if lane == 0usize {
            scores[h * cap + t] = s;
        }
        t += nw;
    }
    sync_cube();
    // max over positions
    let mut mx = q[0usize] * 0.0f32 - 3.0e38f32;
    let mut t = u;
    while t < n {
        let sv = scores[h * cap + t];
        if sv > mx {
            mx = sv;
        }
        t += CUBE_DIM_X as usize;
    }
    sm[u] = mx;
    sync_cube();
    let mut st = CUBE_DIM_X / 2u32;
    while st > 0u32 {
        if UNIT_POS < st {
            let o2 = sm[u + st as usize];
            if o2 > sm[u] {
                sm[u] = o2;
            }
        }
        sync_cube();
        st = st / 2u32;
    }
    let m = sm[0usize];
    sync_cube();
    let mut sum = 0.0f32;
    let mut t = u;
    while t < n {
        let e = Exp::exp(scores[h * cap + t] - m);
        scores[h * cap + t] = e;
        sum += e;
        t += CUBE_DIM_X as usize;
    }
    let total = lane_sum(&mut sm, sum, false);
    let mut t = u;
    while t < n {
        scores[h * cap + t] = scores[h * cap + t] / total;
        t += CUBE_DIM_X as usize;
    }
    sync_cube();
    // output: unit d owns dimension d (hd == cube size); positions in groups of four for independent loads
    let mut o0 = 0.0f32;
    let mut o1 = 0.0f32;
    let mut o2 = 0.0f32;
    let mut o3 = 0.0f32;
    let mut t = 0usize;
    while t + 3usize < n {
        o0 += scores[h * cap + t] * vc[(t * nkv + kvh) * hd + u];
        o1 += scores[h * cap + t + 1usize] * vc[((t + 1usize) * nkv + kvh) * hd + u];
        o2 += scores[h * cap + t + 2usize] * vc[((t + 2usize) * nkv + kvh) * hd + u];
        o3 += scores[h * cap + t + 3usize] * vc[((t + 3usize) * nkv + kvh) * hd + u];
        t += 4usize;
    }
    while t < n {
        o0 += scores[h * cap + t] * vc[(t * nkv + kvh) * hd + u];
        t += 1usize;
    }
    out[h * hd + u] = (o0 + o1 + o2 + o3) * sigmoid_f(gate[h * hd + u]);
}

// ---- `LB_QW_ATTN_SPLIT`: the wide kernel's arithmetic in three launches that fill the card (P100 tuning, 2026-11-21).
// The wide kernel runs one cube per query head (16 cubes: 16 of a P100's 56 SMs), every head re-reads its KV head's whole K and V, and the
// output loop walks all positions serially; at 4k context it costs ~0.8 ms a layer. Every value below is computed with exactly the
// operations, operands and order of the wide kernel (per-position scores with the same lane split and `plane_sum`; the max/exp/total code
// unchanged; the four output chains o0..o3, split by position mod 4 with the tail folded into o0, as separate threads, combined as
// ((o0 + o1) + o2) + o3), so the output is bit-identical; only the work is spread over many more cubes.

/// Scores of one token for all query heads: a plane takes one position of one KV head and serves the `nh / nkv` query heads that share it
/// (K read once). `hd` = 256; planes of `pw` lanes (32 or 64), `pc` = `hd / pw` values a lane. Grid: any number of 256-unit cubes, a multiple of `nkv` planes.
#[cube(launch)]
fn qw_attn_scores_split_kernel(q: &[f32], kc: &[f32], scores: &mut [f32], pp: &[u32], #[comptime] nh: usize, #[comptime] nkv: usize, #[comptime] hd: usize, #[comptime] cap: usize, #[comptime] pw: usize, #[comptime] pc: usize) {
    let g = nh / nkv;
    let lane = UNIT_POS_PLANE as usize;
    let ppc = (CUBE_DIM_X / PLANE_DIM) as usize;
    let planes = CUBE_COUNT as usize * ppc;
    let per_kv = planes / nkv;
    let p = CUBE_POS as usize * ppc + (UNIT_POS / PLANE_DIM) as usize;
    let kvh = p / per_kv;
    let n = pp[0] as usize + 1usize;
    let scale = 1.0f32 / Sqrt::sqrt(hd as f32);
    if kvh < nkv {
        let mut qr = Array::<f32>::new(64usize);
        #[unroll]
        for j in 0..g {
            #[unroll]
            for m in 0..pc {
                qr[j * pc + m] = q[(kvh * g + j) * hd + lane + pw * m];
            }
        }
        let mut t = p % per_kv;
        while t < n {
            let kb = (t * nkv + kvh) * hd;
            let mut kr = Array::<f32>::new(8usize);
            #[unroll]
            for m in 0..pc {
                kr[m] = kc[kb + lane + pw * m];
            }
            #[unroll]
            for j in 0..g {
                let mut part = 0.0f32;
                #[unroll]
                for m in 0..pc {
                    part += qr[j * pc + m] * kr[m];
                }
                let s = plane_sum(part) * scale;
                if lane == 0usize {
                    scores[(kvh * g + j) * cap + t] = s;
                }
            }
            t += per_kv;
        }
    }
}

/// Softmax of the scores in place (`p = exp(s - max) / sum`), one cube of 256 units per query head: the wide kernel's code verbatim.
#[cube(launch)]
fn qw_attn_softmax_split_kernel(scores: &mut [f32], pp: &[u32], #[comptime] cap: usize) {
    let h = CUBE_POS as usize;
    let u = UNIT_POS as usize;
    let n = pp[0] as usize + 1usize;
    let mut sm = Shared::<[f32]>::new_slice(256usize);
    let mut mx = scores[0usize] * 0.0f32 - 3.0e38f32;
    let mut t = u;
    while t < n {
        let sv = scores[h * cap + t];
        if sv > mx {
            mx = sv;
        }
        t += CUBE_DIM_X as usize;
    }
    sm[u] = mx;
    sync_cube();
    let mut st = CUBE_DIM_X / 2u32;
    while st > 0u32 {
        if UNIT_POS < st {
            let o2 = sm[u + st as usize];
            if o2 > sm[u] {
                sm[u] = o2;
            }
        }
        sync_cube();
        st = st / 2u32;
    }
    let m = sm[0usize];
    sync_cube();
    let mut sum = 0.0f32;
    let mut t = u;
    while t < n {
        let e = Exp::exp(scores[h * cap + t] - m);
        scores[h * cap + t] = e;
        sum += e;
        t += CUBE_DIM_X as usize;
    }
    let total = lane_sum(&mut sm, sum, false);
    let mut t = u;
    while t < n {
        scores[h * cap + t] = scores[h * cap + t] / total;
        t += CUBE_DIM_X as usize;
    }
}

/// Output of one token: cube `(dim chunk of 64, query head)`, 256 units = 4 chains x 64 dimensions; chain `r` sums positions `t = r mod 4`
/// below `4 * floor(n / 4)` (chain 0 also takes the tail), as the wide kernel's o0..o3. Loads of four chain steps are issued before their
/// FMAs (the sums keep their order). Heads sharing a KV head are adjacent cubes, so their V reads meet in the cache.
#[cube(launch)]
fn qw_attn_out_split_kernel(p: &[f32], vc: &[f32], gate: &[f32], out: &mut [f32], pp: &[u32], #[comptime] nh: usize, #[comptime] nkv: usize, #[comptime] hd: usize, #[comptime] cap: usize) {
    let h = CUBE_POS as usize % nh;
    let chunk = CUBE_POS as usize / nh;
    let u = UNIT_POS as usize;
    let r = u / 64usize;
    let d = chunk * 64usize + u % 64usize;
    let n = pp[0] as usize + 1usize;
    let n4 = (n / 4usize) * 4usize;
    let kvh = h / (nh / nkv);
    let mut sm = Shared::<[f32]>::new_slice(256usize);
    let pb = h * cap;
    let mut o = 0.0f32;
    let mut t = r;
    while t + 12usize < n4 {
        let p0 = p[pb + t];
        let v0 = vc[(t * nkv + kvh) * hd + d];
        let p1 = p[pb + t + 4usize];
        let v1 = vc[((t + 4usize) * nkv + kvh) * hd + d];
        let p2 = p[pb + t + 8usize];
        let v2 = vc[((t + 8usize) * nkv + kvh) * hd + d];
        let p3 = p[pb + t + 12usize];
        let v3 = vc[((t + 12usize) * nkv + kvh) * hd + d];
        o += p0 * v0;
        o += p1 * v1;
        o += p2 * v2;
        o += p3 * v3;
        t += 16usize;
    }
    while t < n4 {
        o += p[pb + t] * vc[(t * nkv + kvh) * hd + d];
        t += 4usize;
    }
    if r == 0usize {
        let mut t = n4;
        while t < n {
            o += p[pb + t] * vc[(t * nkv + kvh) * hd + d];
            t += 1usize;
        }
    }
    sm[u] = o;
    sync_cube();
    if r == 0usize {
        let dl = u % 64usize;
        out[h * hd + d] = (o + sm[64usize + dl] + sm[128usize + dl] + sm[192usize + dl]) * sigmoid_f(gate[h * hd + d]);
    }
}

// ---- q8_0 KV cache ----------------------------------------------------------------------------------------------------------------
// K and V are stored per (position, kv head) as `hd` signed bytes (packed 4 to a u32 word) plus one f32 scale per 32 values
// (`scale = max|x| / 127`, `q = round(x / scale)`: ggml's q8_0 blocks with an f32 instead of an f16 scale). Words `[pos][kv head][hd / 4]`,
// scales `[pos][kv head][hd / 32]`. 8.5 bits a value against 32 (f32) or 16 (f16).

/// One value of a q8_0 cache.
#[cube]
fn q8_at(words: &[u32], scales: &[f32], idx: usize) -> f32 {
    let w = words[idx / 4usize];
    let sh = ((idx % 4usize) * 8usize) as u32;
    let b = ((w >> sh) & 255u32) as f32;
    let mut v = b;
    if b >= 128.0f32 {
        v = b - 256.0f32;
    }
    v * scales[idx / 32usize]
}

/// Quantise the 256 values in `sk` (one per unit, `hd` = 256) into `qw` words / `qs` scales at element offset `base` (multiple of 256).
/// Every unit calls it (it syncs the cube).
#[cube]
fn q8_store(sk: &mut Shared<[f32]>, sinv: &mut Shared<[f32]>, qw: &mut [u32], qs: &mut [f32], base: usize) {
    let d = UNIT_POS as usize;
    sync_cube();
    if d % 32usize == 0usize {
        let mut amax = 0.0f32;
        let mut i = 0usize;
        while i < 32usize {
            let a = Abs::abs(sk[d + i]);
            if a > amax {
                amax = a;
            }
            i += 1usize;
        }
        let sc = amax / 127.0f32;
        let mut inv = 0.0f32;
        if amax > 0.0f32 {
            inv = 127.0f32 / amax;
        }
        sinv[d / 32usize] = inv;
        qs[base / 32usize + d / 32usize] = sc;
    }
    sync_cube();
    if d % 4usize == 0usize {
        let inv = sinv[d / 32usize];
        let mut word = 0u32;
        let mut i = 0usize;
        while i < 4usize {
            let r = Floor::floor(sk[d + i] * inv + 0.5f32);
            let mut b = r;
            if r < 0.0f32 {
                b = r + 256.0f32;
            }
            word = word | ((b as u32) << ((i * 8usize) as u32));
            i += 1usize;
        }
        qw[base / 4usize + d / 4usize] = word;
    }
    sync_cube();
}

/// `qw_attn_prep_kernel` with a q8_0 cache: rms norm + rotary as there, then K and V of the new position are quantised into the cache.
#[cube(launch)]
fn qw_attn_prep_q8_kernel(
    qf: &[f32], kraw: &[f32], vraw: &[f32], qn: &[f32], kn: &[f32],
    qo: &mut [f32], gate: &mut [f32], kq: &mut [u32], ks: &mut [f32], vq: &mut [u32], vs: &mut [f32], pp: &[u32], pf: &[f32],
    #[comptime] nh: usize, #[comptime] nkv: usize, #[comptime] hd: usize, #[comptime] half: usize, #[comptime] mrope: bool,
) {
    let c = CUBE_POS as usize;
    let d = UNIT_POS as usize;
    let pos = pp[0] as usize;
    let mut sm = Shared::<[f32]>::new_slice(256usize);
    let mut sv = Shared::<[f32]>::new_slice(256usize);
    let mut sk = Shared::<[f32]>::new_slice(256usize);
    let mut sinv = Shared::<[f32]>::new_slice(8usize);
    let mut src = 0.0f32;
    let mut wn = 0.0f32;
    if c < nh {
        src = qf[c * 2usize * hd + d];
        wn = qn[d];
        gate[c * hd + d] = qf[c * 2usize * hd + hd + d];
    } else {
        src = kraw[(c - nh) * hd + d];
        wn = kn[d];
    }
    let tot = lane_sum(&mut sm, src * src, false);
    let r = 1.0f32 / Sqrt::sqrt(tot / (hd as f32) + pf[0]);
    sv[d] = src * r * wn;
    sync_cube();
    let mut val = sv[d];
    if d < 2usize * half {
        let i = d % half;
        let mut theta = pos as f32;
        if mrope {
            theta = pf[3usize + (pos - pf[2] as usize) * 3usize + i % 3usize];
        }
        let mut t = 0usize;
        while t < i {
            theta = theta * pf[1];
            t += 1usize;
        }
        let cs = Cos::cos(theta);
        let sn = Sin::sin(theta);
        let x0 = sv[i];
        let x1 = sv[i + half];
        if d < half {
            val = x0 * cs - x1 * sn;
        } else {
            val = x0 * sn + x1 * cs;
        }
    }
    if c < nh {
        qo[c * hd + d] = val;
    } else {
        let j = c - nh;
        let base = (pos * nkv + j) * hd;
        sk[d] = val;
        q8_store(&mut sk, &mut sinv, kq, ks, base);
        sk[d] = vraw[j * hd + d];
        q8_store(&mut sk, &mut sinv, vq, vs, base);
    }
}

/// `qw_attn_scores_split_kernel` reading a q8_0 K cache.
#[cube(launch)]
fn qw_attn_scores_split_q8_kernel(q: &[f32], kq: &[u32], ks: &[f32], scores: &mut [f32], pp: &[u32], #[comptime] nh: usize, #[comptime] nkv: usize, #[comptime] hd: usize, #[comptime] cap: usize) {
    let g = nh / nkv;
    let lane = UNIT_POS_PLANE as usize;
    let ppc = (CUBE_DIM_X / PLANE_DIM) as usize;
    let planes = CUBE_COUNT as usize * ppc;
    let per_kv = planes / nkv;
    let p = CUBE_POS as usize * ppc + (UNIT_POS / PLANE_DIM) as usize;
    let kvh = p / per_kv;
    let n = pp[0] as usize + 1usize;
    let scale = 1.0f32 / Sqrt::sqrt(hd as f32);
    if kvh < nkv {
        let mut qr = Array::<f32>::new(64usize);
        #[unroll]
        for j in 0..g {
            #[unroll]
            for m in 0..8usize {
                qr[j * 8usize + m] = q[(kvh * g + j) * hd + lane + 32usize * m];
            }
        }
        let mut t = p % per_kv;
        while t < n {
            let kb = (t * nkv + kvh) * hd;
            let mut kr = Array::<f32>::new(8usize);
            #[unroll]
            for m in 0..8usize {
                kr[m] = q8_at(kq, ks, kb + lane + 32usize * m);
            }
            #[unroll]
            for j in 0..g {
                let mut part = 0.0f32;
                #[unroll]
                for m in 0..8usize {
                    part += qr[j * 8usize + m] * kr[m];
                }
                let s = plane_sum(part) * scale;
                if lane == 0usize {
                    scores[(kvh * g + j) * cap + t] = s;
                }
            }
            t += per_kv;
        }
    }
}

/// `qw_attn_out_split_kernel` reading a q8_0 V cache.
#[cube(launch)]
fn qw_attn_out_split_q8_kernel(p: &[f32], vq: &[u32], vs: &[f32], gate: &[f32], out: &mut [f32], pp: &[u32], #[comptime] nh: usize, #[comptime] nkv: usize, #[comptime] hd: usize, #[comptime] cap: usize) {
    let h = CUBE_POS as usize % nh;
    let chunk = CUBE_POS as usize / nh;
    let u = UNIT_POS as usize;
    let r = u / 64usize;
    let d = chunk * 64usize + u % 64usize;
    let n = pp[0] as usize + 1usize;
    let n4 = (n / 4usize) * 4usize;
    let kvh = h / (nh / nkv);
    let mut sm = Shared::<[f32]>::new_slice(256usize);
    let pb = h * cap;
    let mut o = 0.0f32;
    let mut t = r;
    while t < n4 {
        o += p[pb + t] * q8_at(vq, vs, (t * nkv + kvh) * hd + d);
        t += 4usize;
    }
    if r == 0usize {
        let mut t = n4;
        while t < n {
            o += p[pb + t] * q8_at(vq, vs, (t * nkv + kvh) * hd + d);
            t += 1usize;
        }
    }
    sm[u] = o;
    sync_cube();
    if r == 0usize {
        let dl = u % 64usize;
        out[h * hd + d] = (o + sm[64usize + dl] + sm[128usize + dl] + sm[192usize + dl]) * sigmoid_f(gate[h * hd + d]);
    }
}

/// `qw_attn_decode_kernel` reading q8_0 caches (any subgroup width).
#[cube(launch)]
fn qw_attn_decode_q8_kernel(
    q: &[f32], kq: &[u32], ks: &[f32], vq: &[u32], vs: &[f32], gate: &[f32], out: &mut [f32], scores: &mut [f32], pp: &[u32],
    #[comptime] nh: usize, #[comptime] nkv: usize, #[comptime] hd: usize, #[comptime] cap: usize,
) {
    let h = CUBE_POS as usize;
    let u = UNIT_POS as usize;
    let n = pp[0] as usize + 1usize;
    let kvh = h / (nh / nkv);
    let scale = 1.0f32 / Sqrt::sqrt(hd as f32);
    let mut sm = Shared::<[f32]>::new_slice(256usize);
    let mut mx = q[0usize] * 0.0f32 - 3.0e38f32;
    let mut t = u;
    while t < n {
        let mut s = 0.0f32;
        let mut k = 0usize;
        while k < hd {
            s += q[h * hd + k] * q8_at(kq, ks, (t * nkv + kvh) * hd + k);
            k += 1usize;
        }
        s = s * scale;
        scores[h * cap + t] = s;
        if s > mx {
            mx = s;
        }
        t += CUBE_DIM_X as usize;
    }
    sm[u] = mx;
    sync_cube();
    let mut st = CUBE_DIM_X / 2u32;
    while st > 0u32 {
        if UNIT_POS < st {
            let o2 = sm[u + st as usize];
            if o2 > sm[u] {
                sm[u] = o2;
            }
        }
        sync_cube();
        st = st / 2u32;
    }
    let m = sm[0usize];
    sync_cube();
    let mut sum = 0.0f32;
    let mut t = u;
    while t < n {
        let e = Exp::exp(scores[h * cap + t] - m);
        scores[h * cap + t] = e;
        sum += e;
        t += CUBE_DIM_X as usize;
    }
    let total = lane_sum(&mut sm, sum, false);
    let mut d = u;
    while d < hd {
        let mut o = 0.0f32;
        let mut t = 0usize;
        while t < n {
            o += scores[h * cap + t] / total * q8_at(vq, vs, (t * nkv + kvh) * hd + d);
            t += 1usize;
        }
        out[h * hd + d] = o * sigmoid_f(gate[h * hd + d]);
        d += CUBE_DIM_X as usize;
    }
}

/// Index of the largest of `n` values (ties: the lowest index), one cube of 256 units; the index is written as the bits of a u32 in `out[0]`.
#[cube(launch)]
fn qw_argmax_kernel(x: &[f32], out: &mut [f32], #[comptime] n: usize) {
    let t = UNIT_POS as usize;
    let mut sv = Shared::<[f32]>::new_slice(256usize);
    let mut si = Shared::<[u32]>::new_slice(256usize);
    let mut bv = x[0usize] * 0.0f32 - 3.0e38f32;
    let mut bi = 0u32;
    let mut i = t;
    while i < n {
        let v = x[i];
        if v > bv {
            bv = v;
            bi = i as u32;
        }
        i += 256usize;
    }
    sv[t] = bv;
    si[t] = bi;
    sync_cube();
    let mut st = 128usize;
    while st > 0usize {
        if t < st {
            let ov = sv[t + st];
            let oi = si[t + st];
            if ov > sv[t] || (ov == sv[t] && oi < si[t]) {
                sv[t] = ov;
                si[t] = oi;
            }
        }
        sync_cube();
        st = st / 2usize;
    }
    if t == 0usize {
        out[0usize] = f32::reinterpret(si[0usize]);
    }
}

/// The index of the largest of `n` values and its softmax probability: `out = [index bits, p]`. One cube.
#[cube(launch)]
fn qw_argmax_p_kernel(x: &[f32], out: &mut [f32], #[comptime] n: usize) {
    let t = UNIT_POS as usize;
    let mut sv = Shared::<[f32]>::new_slice(256usize);
    let mut si = Shared::<[u32]>::new_slice(256usize);
    let mut bv = x[0usize] * 0.0f32 - 3.0e38f32;
    let mut bi = 0u32;
    let mut i = t;
    while i < n {
        let v = x[i];
        if v > bv {
            bv = v;
            bi = i as u32;
        }
        i += 256usize;
    }
    sv[t] = bv;
    si[t] = bi;
    sync_cube();
    let mut st = 128usize;
    while st > 0usize {
        if t < st {
            let ov = sv[t + st];
            let oi = si[t + st];
            if ov > sv[t] || (ov == sv[t] && oi < si[t]) {
                sv[t] = ov;
                si[t] = oi;
            }
        }
        sync_cube();
        st = st / 2usize;
    }
    let mx = sv[0usize];
    let ix = si[0usize];
    sync_cube();
    let mut sum = 0.0f32;
    let mut i = t;
    while i < n {
        sum += Exp::exp(x[i] - mx);
        i += 256usize;
    }
    sv[t] = sum;
    sync_cube();
    let mut st = 128usize;
    while st > 0usize {
        if t < st {
            sv[t] += sv[t + st];
        }
        sync_cube();
        st = st / 2usize;
    }
    if t == 0usize {
        out[0usize] = f32::reinterpret(ix);
        out[1usize] = 1.0f32 / sv[0usize];
    }
}

/// [`qw_argmax_kernel`] over the `m` rows of an `[m, n]` matrix, one cube a row; row `r`'s index is written in `out[r]`.
#[cube(launch)]
fn qw_argmax_rows_kernel(x: &[f32], out: &mut [f32], #[comptime] n: usize) {
    let t = UNIT_POS as usize;
    let base = CUBE_POS_X as usize * n;
    let mut sv = Shared::<[f32]>::new_slice(256usize);
    let mut si = Shared::<[u32]>::new_slice(256usize);
    let mut bv = x[base] * 0.0f32 - 3.0e38f32;
    let mut bi = 0u32;
    let mut i = t;
    while i < n {
        let v = x[base + i];
        if v > bv {
            bv = v;
            bi = i as u32;
        }
        i += 256usize;
    }
    sv[t] = bv;
    si[t] = bi;
    sync_cube();
    let mut st = 128usize;
    while st > 0usize {
        if t < st {
            let ov = sv[t + st];
            let oi = si[t + st];
            if ov > sv[t] || (ov == sv[t] && oi < si[t]) {
                sv[t] = ov;
                si[t] = oi;
            }
        }
        sync_cube();
        st = st / 2usize;
    }
    if t == 0usize {
        out[CUBE_POS_X as usize] = f32::reinterpret(si[0usize]);
    }
}

/// Softmax over `ne` (<= 512) router logits, top `k` by probability (ties: lowest index), weights renormalised; writes `[expert, 0]`
/// pairs. One cube of 256 units (`ne` <= 256): max and sum reductions, then every expert counts how many outrank it.
#[cube(launch)]
fn qw_route_kernel(logits: &[f32], routes: &mut [u32], weights: &mut [f32], l_stride: u32, r_stride: u32, w_stride: u32, #[comptime] ne: usize, #[comptime] k: usize) {
    let lb = CUBE_POS_X as usize * l_stride as usize;
    let rbs = CUBE_POS_X as usize * r_stride as usize;
    let wbs = CUBE_POS_X as usize * w_stride as usize;
    let t = UNIT_POS as usize;
    let mut sm = Shared::<[f32]>::new_slice(256usize);
    let mut p = Shared::<[f32]>::new_slice(512usize);
    let mut mx = logits[lb + 0usize] * 0.0f32 - 3.0e38f32;
    let mut i = t;
    while i < ne {
        if logits[lb + i] > mx {
            mx = logits[lb + i];
        }
        i += 256usize;
    }
    sm[t] = mx;
    sync_cube();
    let mut st = 128usize;
    while st > 0usize {
        if t < st {
            let o2 = sm[t + st];
            if o2 > sm[t] {
                sm[t] = o2;
            }
        }
        sync_cube();
        st = st / 2usize;
    }
    let m = sm[0usize];
    sync_cube();
    let mut ss = 0.0f32;
    let mut i = t;
    while i < ne {
        let e = Exp::exp(logits[lb + i] - m);
        p[i] = e;
        ss += e;
        i += 256usize;
    }
    let total = lane_sum(&mut sm, ss, false);
    let mut i = t;
    while i < ne {
        p[i] = p[i] / total;
        i += 256usize;
    }
    sync_cube();
    // rank of every expert by (probability desc, index asc), one pass; the top k write themselves out in rank order
    if t < ne {
        let pt = p[t];
        let mut rank = 0usize;
        let mut j = 0usize;
        while j < ne {
            let pj = p[j];
            if pj > pt || (pj == pt && j < t) {
                rank += 1usize;
            }
            j += 1usize;
        }
        if rank < k {
            routes[rbs + 2usize * rank] = t as u32;
            routes[rbs + 2usize * rank + 1usize] = 0u32;
            weights[wbs + rank] = pt;
        }
    }
    sync_cube();
    if t == 0usize {
        let mut sel_sum = 0.0f32;
        let mut r = 0usize;
        while r < k {
            sel_sum += weights[wbs + r];
            r += 1usize;
        }
        let mut r = 0usize;
        while r < k {
            weights[wbs + r] = weights[wbs + r] / sel_sum;
            r += 1usize;
        }
    }
}

/// `out = x + (sum_r w_r down_r) + sigmoid(sgate) * shared`, in the CPU decoder's order.
#[cube(launch)]
fn qw_moe_combine_kernel(x: &[f32], down: &[f32], weights: &[f32], shared: &[f32], sgate: &[f32], out: &mut [f32], #[comptime] n: usize, #[comptime] k: usize, #[comptime] sg_off: usize) {
    let i = ABSOLUTE_POS as usize;
    if i < n {
        let mut acc = 0.0f32;
        let mut r = 0usize;
        while r < k {
            acc += weights[r] * down[r * n + i];
            r += 1usize;
        }
        acc += sigmoid_f(sgate[sg_off]) * shared[i];
        out[i] = x[i] + acc;
    }
}

/// Where the routed experts of a layer are: `pos[2r] = table[routes[2r]]`, the list `iq::qmv_multi` takes.
#[cube(launch)]
fn qw_slots_kernel(routes: &[u32], table: &[u32], pos: &mut [u32], #[comptime] k: usize) {
    let r = ABSOLUTE_POS as usize;
    if r < k {
        pos[2usize * r] = table[routes[2usize * r] as usize];
        pos[2usize * r + 1usize] = 0u32;
    }
}

/// What the CPU needs of a layer behind its router, into a buffer it looks at (`bar::Mail`): the experts' input, the routing, and which of the
/// routed experts the card has.
#[cube(launch)]
fn qw_tell_kernel(x: &[f32], routes: &[u32], pos: &[u32], mail: &mut [u32], #[comptime] n: usize, #[comptime] k: usize) {
    let i = ABSOLUTE_POS as usize;
    if i < n {
        mail[i] = u32::reinterpret(x[i]);
    } else if i < n + 2usize * k {
        mail[i] = routes[i - n];
    } else if i < n + 4usize * k {
        mail[i] = pos[i - n - 2usize * k];
    }
}

/// The word that says that the rest is there.
#[cube(launch)]
fn qw_seal_kernel(mail: &mut [u32], #[comptime] at: usize) {
    if ABSOLUTE_POS == 0usize {
        mail[at] = 1u32;
    }
}

/// As `qw_moe_combine_kernel`; the row of an expert the card does not have (`ids[2r] == NO_EXPERT`) comes from `cpu`.
#[cube(launch)]
fn qw_moe_combine_from_kernel(x: &[f32], down: &[f32], cpu: &[f32], ids: &[u32], weights: &[f32], shared: &[f32], sgate: &[f32], out: &mut [f32], #[comptime] n: usize, #[comptime] k: usize, #[comptime] sg_off: usize) {
    let i = ABSOLUTE_POS as usize;
    if i < n {
        let mut acc = 0.0f32;
        let mut r = 0usize;
        while r < k {
            let v = if ids[2usize * r] == crate::iq::NO_EXPERT { cpu[r * n + i] } else { down[r * n + i] };
            acc += weights[r] * v;
            r += 1usize;
        }
        acc += sigmoid_f(sgate[sg_off]) * shared[i];
        out[i] = x[i] + acc;
    }
}

/// Launchers. Buffer arguments count f32 elements (u32 for `routes`/`pos`).
impl Gpu {
    fn qw_cubes(&self, n: usize) -> CubeCount {
        cube_count(n, self.cube_dim)
    }

    /// Returns (`rms(x) * w`, the same values in the 16-value-permuted order the native Q5_K/Q6_K kernels read; `n` a multiple of 16).
    pub fn qw_rms(&self, x: &Handle, w: &Handle, rows: usize, n: usize, eps: f32) -> (Handle, Handle) {
        let out = self.scratch(rows * n * 4);
        let outp = self.scratch(rows * n * 4);
        let e = self.const_f32(&[eps]);
        unsafe {
            qw_rms_kernel::launch(&self.client, CubeCount::Static(rows as u32, 1, 1), CubeDim::new_1d(256), BufferArg::from_raw_parts(x.clone(), rows * n), BufferArg::from_raw_parts(w.clone(), n), BufferArg::from_raw_parts(out.clone(), rows * n), BufferArg::from_raw_parts(outp.clone(), rows * n), BufferArg::from_raw_parts(e, 1), n);
            self.tr("qw_rms", 0);
        }
        (out, outp)
    }

    /// `w` is `rows x cols` f32 on the device.
    pub fn qw_f32_matvec(&self, w: &Handle, x: &Handle, rows: usize, cols: usize) -> Handle {
        let out = self.scratch(rows * 4);
        unsafe {
            qw_f32_matvec_kernel::launch(&self.client, cube_count(rows, self.per_cube()), CubeDim::new_1d(self.cube_dim as u32), BufferArg::from_raw_parts(w.clone(), rows * cols), BufferArg::from_raw_parts(x.clone(), cols), BufferArg::from_raw_parts(out.clone(), rows), cols, self.use_plane);
            self.tr("qw_f32_matvec", 0);
        }
        out
    }

    /// Returns (`x + y`, `rms(x + y) * w`, the latter permuted).
    pub fn qw_add_rms(&self, x: &Handle, y: &Handle, w: &Handle, n: usize, eps: f32) -> (Handle, Handle, Handle) {
        let sum = self.scratch(n * 4);
        let h = self.scratch(n * 4);
        let hp = self.scratch(n * 4);
        let e = self.const_f32(&[eps]);
        unsafe {
            qw_add_rms_kernel::launch(&self.client, CubeCount::Static(1, 1, 1), CubeDim::new_1d(256), BufferArg::from_raw_parts(x.clone(), n), BufferArg::from_raw_parts(y.clone(), n), BufferArg::from_raw_parts(w.clone(), n), BufferArg::from_raw_parts(sum.clone(), n), BufferArg::from_raw_parts(h.clone(), n), BufferArg::from_raw_parts(hp.clone(), n), BufferArg::from_raw_parts(e, 1), n);
            self.tr("qw_add_rms", 0);
        }
        (sum, h, hp)
    }

    pub fn qw_add(&self, a: &Handle, b: &Handle, n: usize) -> Handle {
        let out = self.scratch(n * 4);
        unsafe {
            qw_add_kernel::launch(&self.client, self.qw_cubes(n), CubeDim::new_1d(self.cube_dim as u32), BufferArg::from_raw_parts(a.clone(), n), BufferArg::from_raw_parts(b.clone(), n), BufferArg::from_raw_parts(out.clone(), n));
            self.tr("qw_add", 0);
        }
        out
    }

    /// Device-to-device copy of the first `n` f32 of `src` into `dst` (both persistent or scratch; `dst` may be larger).
    pub fn qw_copy(&self, src: &Handle, dst: &Handle, n: usize) {
        unsafe {
            qw_copy_kernel::launch(&self.client, self.qw_cubes(n), CubeDim::new_1d(self.cube_dim as u32), BufferArg::from_raw_parts(src.clone(), n), BufferArg::from_raw_parts(dst.clone(), n));
            self.tr("qw_copy", 0);
        }
    }

    pub fn qw_silu_mul(&self, g: &Handle, u: &Handle, n: usize) -> Handle {
        let out = self.scratch(n * 4);
        unsafe {
            qw_silu_mul_kernel::launch(&self.client, self.qw_cubes(n), CubeDim::new_1d(self.cube_dim as u32), BufferArg::from_raw_parts(g.clone(), n), BufferArg::from_raw_parts(u.clone(), n), BufferArg::from_raw_parts(out.clone(), n));
            self.tr("qw_silu_mul", 0);
        }
        out
    }

    /// Delta-net core for one token, one launch. `qkv` `[ch]`, `z` `[d_inner]`, `ba` `[2 nv]` (beta logits then alpha logits); `conv_state` is
    /// `2 * (kd-1) * ch` (double buffered, see the kernel) and `s` `[nv * hv * hk]`, both persistent (`upload_f32`), updated in place;
    /// `pos_h` holds the token position (its parity picks the conv-state buffer). Returns the gated-normed `[d_inner]` (natural, permuted).
    #[allow(clippy::too_many_arguments)]
    pub fn qw_delta_net(&self, qkv: &Handle, z: &Handle, ba: &Handle, conv_w: &Handle, dt: &Handle, a: &Handle, norm_w: &Handle, conv_state: &Handle, s: &Handle, pos_h: &Handle, dims: (usize, usize, usize, usize, usize, usize), eps: f32) -> (Handle, Handle) {
        self.qw_delta_net_gate(qkv, z, ba, conv_w, dt, a, norm_w, conv_state, s, pos_h, dims, eps, false)
    }

    /// As [`qw_delta_net`](Self::qw_delta_net); `sigmoid_gate` selects the output gate of the gated norm (qwen4exp: sigmoid, qwen35moe: SiLU).
    #[allow(clippy::too_many_arguments)]
    pub fn qw_delta_net_gate(&self, qkv: &Handle, z: &Handle, ba: &Handle, conv_w: &Handle, dt: &Handle, a: &Handle, norm_w: &Handle, conv_state: &Handle, s: &Handle, pos_h: &Handle, (ch, kd, nk, nv, hk, hv): (usize, usize, usize, usize, usize, usize), eps: f32, sigmoid_gate: bool) -> (Handle, Handle) {
        assert!(kd == 4 && hk == 128 && hv == 128, "fused delta-net kernel is written for conv width 4 and 128-wide heads");
        let out = self.scratch(nv * hv * 4);
        let outp = self.scratch(nv * hv * 4);
        let e = self.const_f32(&[eps]);
        unsafe {
            qw_dn_fused_kernel::launch(
                &self.client, CubeCount::Static(nv as u32, 1, 1), CubeDim::new_1d(128),
                BufferArg::from_raw_parts(qkv.clone(), ch), BufferArg::from_raw_parts(z.clone(), nv * hv), BufferArg::from_raw_parts(ba.clone(), 2 * nv),
                BufferArg::from_raw_parts(conv_w.clone(), ch * kd), BufferArg::from_raw_parts(dt.clone(), nv), BufferArg::from_raw_parts(a.clone(), nv),
                BufferArg::from_raw_parts(norm_w.clone(), hv), BufferArg::from_raw_parts(conv_state.clone(), 2 * (kd - 1) * ch), BufferArg::from_raw_parts(s.clone(), nv * hv * hk),
                BufferArg::from_raw_parts(out.clone(), nv * hv), BufferArg::from_raw_parts(outp.clone(), nv * hv), BufferArg::from_raw_parts(pos_h.clone(), 1), BufferArg::from_raw_parts(e, 1),
                nk, nv, hk, ch, sigmoid_gate, self.plane_size.1 as usize, hk / self.plane_size.1 as usize,
            );
            self.tr("qw_dn_fused", 0);
        }
        (out, outp)
    }

    /// Gated attention core for one token at `pos` (`pos_h` = a u32 buffer holding it, rewritten by the caller each token with
    /// [`qw_write_u32`](Self::qw_write_u32)). `kc`/`vc` are persistent `[cap][nkv][hd]`. Returns `[nh * hd]` already multiplied
    /// by `sigmoid(gate)`.
    #[allow(clippy::too_many_arguments)]
    pub fn qw_attention(&self, qf: &Handle, kraw: &Handle, vraw: &Handle, qn: &Handle, kn: &Handle, kc: &Handle, vc: &Handle, pos_h: &Handle, (nh, nkv, hd, half, cap): (usize, usize, usize, usize, usize), eps: f32, theta_scale: f32) -> Handle {
        let qo = self.scratch(nh * hd * 4);
        let gate = self.scratch(nh * hd * 4);
        let scores = self.scratch(nh * cap * 4);
        let out = self.scratch(nh * hd * 4);
        let (pf, n_pf, mrope) = self.rope_args(eps, theta_scale);
        unsafe {
            qw_attn_prep_kernel::launch(
                &self.client, CubeCount::Static((nh + nkv) as u32, 1, 1), CubeDim::new_1d(hd as u32),
                BufferArg::from_raw_parts(qf.clone(), nh * 2 * hd), BufferArg::from_raw_parts(kraw.clone(), nkv * hd), BufferArg::from_raw_parts(vraw.clone(), nkv * hd),
                BufferArg::from_raw_parts(qn.clone(), hd), BufferArg::from_raw_parts(kn.clone(), hd),
                BufferArg::from_raw_parts(qo.clone(), nh * hd), BufferArg::from_raw_parts(gate.clone(), nh * hd),
                BufferArg::from_raw_parts(kc.clone(), cap * nkv * hd), BufferArg::from_raw_parts(vc.clone(), cap * nkv * hd),
                BufferArg::from_raw_parts(pos_h.clone(), 1), BufferArg::from_raw_parts(pf, n_pf), nh, nkv, hd, half, mrope,
            );
            self.tr("qw_attn_prep", 0);
            let wide = self.use_plane && matches!(self.plane_size, (32, 32) | (64, 64)) && hd == 256 && std::env::var("LB_QW_ATTN_OLD").is_err();
            let (pw, pc) = (self.plane_size.1 as usize, hd / (self.plane_size.1 as usize).max(1));
            if wide && self.kq.attn_split && nh % nkv == 0 && nh / nkv <= 8 {
                let cubes = self.kq.attn_cubes.div_ceil(nkv).max(1) * nkv;
                qw_attn_scores_split_kernel::launch(
                    &self.client, CubeCount::Static(cubes as u32, 1, 1), CubeDim::new_1d(256),
                    BufferArg::from_raw_parts(qo, nh * hd), BufferArg::from_raw_parts(kc.clone(), cap * nkv * hd), BufferArg::from_raw_parts(scores.clone(), nh * cap),
                    BufferArg::from_raw_parts(pos_h.clone(), 1), nh, nkv, hd, cap, pw, pc,
                );
                self.tr("qw_attn_scores_split", 0);
                qw_attn_softmax_split_kernel::launch(
                    &self.client, CubeCount::Static(nh as u32, 1, 1), CubeDim::new_1d(256),
                    BufferArg::from_raw_parts(scores.clone(), nh * cap), BufferArg::from_raw_parts(pos_h.clone(), 1), cap,
                );
                self.tr("qw_attn_softmax_split", 0);
                qw_attn_out_split_kernel::launch(
                    &self.client, CubeCount::Static((nh * hd / 64) as u32, 1, 1), CubeDim::new_1d(256),
                    BufferArg::from_raw_parts(scores, nh * cap), BufferArg::from_raw_parts(vc.clone(), cap * nkv * hd), BufferArg::from_raw_parts(gate, nh * hd),
                    BufferArg::from_raw_parts(out.clone(), nh * hd), BufferArg::from_raw_parts(pos_h.clone(), 1), nh, nkv, hd, cap,
                );
                self.tr("qw_attn_out_split", 0);
                return out;
            }
            if wide {
                qw_attn_decode_wide_kernel::launch(
                    &self.client, CubeCount::Static(nh as u32, 1, 1), CubeDim::new_1d(256),
                    BufferArg::from_raw_parts(qo, nh * hd), BufferArg::from_raw_parts(kc.clone(), cap * nkv * hd), BufferArg::from_raw_parts(vc.clone(), cap * nkv * hd),
                    BufferArg::from_raw_parts(gate, nh * hd), BufferArg::from_raw_parts(out.clone(), nh * hd), BufferArg::from_raw_parts(scores, nh * cap),
                    BufferArg::from_raw_parts(pos_h.clone(), 1), nh, nkv, hd, cap, pw, pc,
                );
                self.tr("qw_attn_decode_wide", 0);
                return out;
            }
            qw_attn_decode_kernel::launch(
                &self.client, CubeCount::Static(nh as u32, 1, 1), CubeDim::new_1d(256),
                BufferArg::from_raw_parts(qo, nh * hd), BufferArg::from_raw_parts(kc.clone(), cap * nkv * hd), BufferArg::from_raw_parts(vc.clone(), cap * nkv * hd),
                BufferArg::from_raw_parts(gate, nh * hd), BufferArg::from_raw_parts(out.clone(), nh * hd), BufferArg::from_raw_parts(scores, nh * cap),
                BufferArg::from_raw_parts(pos_h.clone(), 1), nh, nkv, hd, cap,
            );
            self.tr("qw_attn_decode", 0);
        }
        out
    }

    /// [`Gpu::qw_attention`] over a q8_0 KV cache: `kq`/`vq` are `[cap][nkv][hd / 4]` words, `ks`/`vs` `[cap][nkv][hd / 32]` scales
    /// (see [`Gpu::q8_kv_bytes`]). Same outputs within the q8_0 rounding of K and V.
    #[allow(clippy::too_many_arguments)]
    pub fn qw_attention_q8(&self, qf: &Handle, kraw: &Handle, vraw: &Handle, qn: &Handle, kn: &Handle, kv: (&Handle, &Handle, &Handle, &Handle), pos_h: &Handle, (nh, nkv, hd, half, cap): (usize, usize, usize, usize, usize), eps: f32, theta_scale: f32) -> Handle {
        let (kq, ks, vq, vs) = kv;
        assert!(hd == 256, "q8_0 KV: head_dim 256 only");
        let qo = self.scratch(nh * hd * 4);
        let gate = self.scratch(nh * hd * 4);
        let scores = self.scratch(nh * cap * 4);
        let out = self.scratch(nh * hd * 4);
        let (pf, n_pf, mrope) = self.rope_args(eps, theta_scale);
        let (nw, ns) = (cap * nkv * hd / 4, cap * nkv * hd / 32);
        unsafe {
            qw_attn_prep_q8_kernel::launch(
                &self.client, CubeCount::Static((nh + nkv) as u32, 1, 1), CubeDim::new_1d(hd as u32),
                BufferArg::from_raw_parts(qf.clone(), nh * 2 * hd), BufferArg::from_raw_parts(kraw.clone(), nkv * hd), BufferArg::from_raw_parts(vraw.clone(), nkv * hd),
                BufferArg::from_raw_parts(qn.clone(), hd), BufferArg::from_raw_parts(kn.clone(), hd),
                BufferArg::from_raw_parts(qo.clone(), nh * hd), BufferArg::from_raw_parts(gate.clone(), nh * hd),
                BufferArg::from_raw_parts(kq.clone(), nw), BufferArg::from_raw_parts(ks.clone(), ns), BufferArg::from_raw_parts(vq.clone(), nw), BufferArg::from_raw_parts(vs.clone(), ns),
                BufferArg::from_raw_parts(pos_h.clone(), 1), BufferArg::from_raw_parts(pf, n_pf), nh, nkv, hd, half, mrope,
            );
            self.tr("qw_attn_prep_q8", 0);
            let wide = self.use_plane && self.plane_size.1 == 32 && nh % nkv == 0 && nh / nkv <= 8;
            if wide {
                let cubes = self.kq.attn_cubes.div_ceil(nkv).max(1) * nkv;
                qw_attn_scores_split_q8_kernel::launch(
                    &self.client, CubeCount::Static(cubes as u32, 1, 1), CubeDim::new_1d(256),
                    BufferArg::from_raw_parts(qo, nh * hd), BufferArg::from_raw_parts(kq.clone(), nw), BufferArg::from_raw_parts(ks.clone(), ns), BufferArg::from_raw_parts(scores.clone(), nh * cap),
                    BufferArg::from_raw_parts(pos_h.clone(), 1), nh, nkv, hd, cap,
                );
                self.tr("qw_attn_scores_split_q8", 0);
                qw_attn_softmax_split_kernel::launch(
                    &self.client, CubeCount::Static(nh as u32, 1, 1), CubeDim::new_1d(256),
                    BufferArg::from_raw_parts(scores.clone(), nh * cap), BufferArg::from_raw_parts(pos_h.clone(), 1), cap,
                );
                self.tr("qw_attn_softmax_split", 0);
                qw_attn_out_split_q8_kernel::launch(
                    &self.client, CubeCount::Static((nh * hd / 64) as u32, 1, 1), CubeDim::new_1d(256),
                    BufferArg::from_raw_parts(scores, nh * cap), BufferArg::from_raw_parts(vq.clone(), nw), BufferArg::from_raw_parts(vs.clone(), ns), BufferArg::from_raw_parts(gate, nh * hd),
                    BufferArg::from_raw_parts(out.clone(), nh * hd), BufferArg::from_raw_parts(pos_h.clone(), 1), nh, nkv, hd, cap,
                );
                self.tr("qw_attn_out_split_q8", 0);
                return out;
            }
            qw_attn_decode_q8_kernel::launch(
                &self.client, CubeCount::Static(nh as u32, 1, 1), CubeDim::new_1d(256),
                BufferArg::from_raw_parts(qo, nh * hd), BufferArg::from_raw_parts(kq.clone(), nw), BufferArg::from_raw_parts(ks.clone(), ns), BufferArg::from_raw_parts(vq.clone(), nw), BufferArg::from_raw_parts(vs.clone(), ns),
                BufferArg::from_raw_parts(gate, nh * hd), BufferArg::from_raw_parts(out.clone(), nh * hd), BufferArg::from_raw_parts(scores, nh * cap),
                BufferArg::from_raw_parts(pos_h.clone(), 1), nh, nkv, hd, cap,
            );
            self.tr("qw_attn_decode_q8", 0);
        }
        out
    }

    /// Bytes of one q8_0 KV cache (K and V together) for `cap` positions: words + scales.
    pub fn q8_kv_bytes(cap: usize, nkv: usize, hd: usize) -> usize {
        2 * (cap * nkv * hd + cap * nkv * hd / 8)
    }

    /// Overwrite a persistent u32 buffer (a position) in place.
    pub fn qw_write_u32(&self, h: &Handle, v: &[u32]) {
        let b: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.client.write(h, cubecl::bytes::Bytes::from_bytes_vec(b));
    }

    /// Router: `logits` `[ne]` -> (`routes` `[2k]` u32, `weights` `[k]`).
    pub fn qw_route(&self, logits: &Handle, ne: usize, k: usize) -> (Handle, Handle) {
        let routes = self.scratch(2 * k * 4);
        let weights = self.scratch(k * 4);
        unsafe {
            qw_route_kernel::launch(&self.client, CubeCount::Static(1, 1, 1), CubeDim::new_1d(256), BufferArg::from_raw_parts(logits.clone(), ne), BufferArg::from_raw_parts(routes.clone(), 2 * k), BufferArg::from_raw_parts(weights.clone(), k), 0, 0, 0, ne, k);
            self.tr("qw_route", 0);
        }
        (routes, weights)
    }

    /// As [`qw_route`](Self::qw_route) for `n` tokens into caller-owned buffers: token `t` reads `logits[t*l_stride ..]` and writes
    /// `routes[t*r_stride ..]` / `weights[t*w_stride ..]`. The `*_len` arguments are the buffer lengths.
    #[allow(clippy::too_many_arguments)]
    pub fn qw_route_into(&self, logits: &Handle, l_len: usize, routes: &Handle, r_len: usize, weights: &Handle, w_len: usize, n: usize, l_stride: usize, r_stride: usize, w_stride: usize, ne: usize, k: usize) {
        unsafe {
            qw_route_kernel::launch(&self.client, CubeCount::Static(n as u32, 1, 1), CubeDim::new_1d(256), BufferArg::from_raw_parts(logits.clone(), l_len), BufferArg::from_raw_parts(routes.clone(), r_len), BufferArg::from_raw_parts(weights.clone(), w_len), l_stride as u32, r_stride as u32, w_stride as u32, ne, k);
            self.tr("qw_route", 0);
        }
    }

    /// The card looks up itself where the `k` experts its router named are: `table` (`[n_expert]`) has the slot of each expert, or
    /// `NO_EXPERT`; `pos` (`[2k]`) gets what `iq::qmv_multi` takes as `ids`.
    pub fn qw_slots(&self, routes: &Handle, table: &Handle, n_expert: usize, pos: &Handle, k: usize) {
        unsafe {
            qw_slots_kernel::launch(&self.client, CubeCount::Static(1, 1, 1), CubeDim::new_1d(k.next_power_of_two().max(32) as u32), BufferArg::from_raw_parts(routes.clone(), 2 * k), BufferArg::from_raw_parts(table.clone(), n_expert), BufferArg::from_raw_parts(pos.clone(), 2 * k), k);
            self.tr("qw_slots", 0);
        }
    }

    /// `x` (`[n]`), `routes` and `pos` (`[2k]` each) one behind the other into `mail`, then its seal.
    pub fn qw_tell(&self, x: &Handle, routes: &Handle, pos: &Handle, mail: &crate::bar::Mail, n: usize, k: usize) {
        assert!(n + 4 * k <= mail.seal());
        let words = mail.words();
        unsafe {
            qw_tell_kernel::launch(&self.client, self.qw_cubes(n + 4 * k), CubeDim::new_1d(self.cube_dim as u32), BufferArg::from_raw_parts(x.clone(), n), BufferArg::from_raw_parts(routes.clone(), 2 * k), BufferArg::from_raw_parts(pos.clone(), 2 * k), BufferArg::from_raw_parts(mail.h.clone(), words), n, k);
            self.tr("qw_tell", 0);
            qw_seal_kernel::launch(&self.client, CubeCount::Static(1, 1, 1), CubeDim::new_1d(32), BufferArg::from_raw_parts(mail.h.clone(), words), mail.seal());
            self.tr("qw_seal", 0);
        }
    }

    /// [`qw_moe_combine`](Self::qw_moe_combine) where the experts marked `NO_EXPERT` in `ids` (`[2k]`, as for `iq::qmv_multi`) were computed by
    /// the CPU: their rows come from `cpu` (`[k][n]`).
    #[allow(clippy::too_many_arguments)]
    pub fn qw_moe_combine_from(&self, x: &Handle, down: &Handle, cpu: &Handle, ids: &Handle, weights: &Handle, shared: &Handle, sgate: &Handle, sg_len: usize, sg_off: usize, n: usize, k: usize) -> Handle {
        let out = self.scratch(n * 4);
        unsafe {
            qw_moe_combine_from_kernel::launch(&self.client, self.qw_cubes(n), CubeDim::new_1d(self.cube_dim as u32), BufferArg::from_raw_parts(x.clone(), n), BufferArg::from_raw_parts(down.clone(), k * n), BufferArg::from_raw_parts(cpu.clone(), k * n), BufferArg::from_raw_parts(ids.clone(), 2 * k), BufferArg::from_raw_parts(weights.clone(), k), BufferArg::from_raw_parts(shared.clone(), n), BufferArg::from_raw_parts(sgate.clone(), sg_len), BufferArg::from_raw_parts(out.clone(), n), n, k, sg_off);
            self.tr("qw_moe_combine_from", 0);
        }
        out
    }

    /// `sgate` is a buffer whose element `sg_off` is the shared-expert gate logit (the router matvec's extra row).
    pub fn qw_moe_combine(&self, x: &Handle, down: &Handle, weights: &Handle, shared: &Handle, sgate: &Handle, sg_len: usize, sg_off: usize, n: usize, k: usize) -> Handle {
        let out = self.scratch(n * 4);
        unsafe {
            qw_moe_combine_kernel::launch(&self.client, self.qw_cubes(n), CubeDim::new_1d(self.cube_dim as u32), BufferArg::from_raw_parts(x.clone(), n), BufferArg::from_raw_parts(down.clone(), k * n), BufferArg::from_raw_parts(weights.clone(), k), BufferArg::from_raw_parts(shared.clone(), n), BufferArg::from_raw_parts(sgate.clone(), sg_len), BufferArg::from_raw_parts(out.clone(), n), n, k, sg_off);
            self.tr("qw_moe_combine", 0);
        }
        out
    }

    /// Argmax index of `n` f32 on the device, as a 1-element f32 buffer holding the u32 bits.
    pub fn qw_argmax(&self, x: &Handle, n: usize) -> Handle {
        let out = self.scratch(4);
        unsafe {
            qw_argmax_kernel::launch(&self.client, CubeCount::Static(1, 1, 1), CubeDim::new_1d(256), BufferArg::from_raw_parts(x.clone(), n), BufferArg::from_raw_parts(out.clone(), 1), n);
            self.tr("qw_argmax", 0);
        }
        out
    }

    /// `[index bits, softmax probability]` of the largest of the first `n` values of `x`.
    pub fn qw_argmax_p(&self, x: &Handle, n: usize) -> Handle {
        let out = self.scratch(8);
        unsafe {
            qw_argmax_p_kernel::launch(&self.client, CubeCount::Static(1, 1, 1), CubeDim::new_1d(256), BufferArg::from_raw_parts(x.clone(), n), BufferArg::from_raw_parts(out.clone(), 2), n);
            self.tr("qw_argmax_p", 0);
        }
        out
    }

    /// Argmax of each of the `m` rows of `[m, n]`: `m` u32 bit patterns in an f32 buffer.
    pub fn qw_argmax_rows(&self, x: &Handle, m: usize, n: usize) -> Handle {
        let out = self.scratch(m * 4);
        unsafe {
            qw_argmax_rows_kernel::launch(&self.client, CubeCount::Static(m as u32, 1, 1), CubeDim::new_1d(256), BufferArg::from_raw_parts(x.clone(), m * n), BufferArg::from_raw_parts(out.clone(), m), n);
            self.tr("qw_argmax_rows", 0);
        }
        out
    }

    pub fn qw_permute_x(&self, x: &Handle, n: usize) -> Handle {
        GpuQ5KNative::permute_x(self, x, n)
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------
// QSA (qwen4exp sparse attention) on the device: the indexer keys, the block scores, and attention over a LIST of cells.
//
// llama.cpp applies the selection as a mask over the whole K/V cache (`kq_mask_qsa` in qwen4exp.cpp), so every token still reads
// every cached cell. Here the selected cells are gathered: the attention kernel reads `sel[0..n]` cells and nothing else, so its cost
// does not grow with the context (operator rule 2026-12-10). The selection itself (top blocks by score) runs on the card
// ([`qsa_select_kernel`]) or, as the reference, on the host from the scores this file computes; see `lb_qwen4::qsa`. All kernels here are
// portable (no plane / subgroup ops). Indexer key length 128 only.

/// Sum over the 128 units of a cube; every unit gets the total.
#[cube]
pub(crate) fn qsa_sum128(sm: &mut Shared<[f32]>, v: f32) -> f32 {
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

/// One token's indexer key. `kraw` `[128]` = `index_k_proj` of the layer input. The key goes into `ring` `[kp][128]` at slot
/// `pos % kp`; when the token completes a block (`pos % kp == kp - 1`) the block's pooled key is written to `pool[pos / kp]`: the mean
/// of the block's raw keys in token order, RMS-normed with `kn`, NEOX-rotated (first `2 * half` values, pairs `(i, i + half)`) to the
/// block's FIRST position. One cube of 128 units. `pp` = [pos]; `pf` = [eps, theta_scale]. The barriers run for every token; only the
/// last write depends on the slot.
#[cube(launch)]
fn qsa_key_kernel(kraw: &[f32], kn: &[f32], ring: &mut [f32], pool: &mut [f32], pp: &[u32], pf: &[f32], #[comptime] kp: usize, #[comptime] half: usize, #[comptime] mrope: bool) {
    let u = UNIT_POS as usize;
    let d = 128usize;
    let pos = pp[0] as usize;
    let slot = pos % kp;
    let mut sm = Shared::<[f32]>::new_slice(128usize);
    let mut sv = Shared::<[f32]>::new_slice(128usize);
    ring[slot * d + u] = kraw[u];
    let mut mean = 0.0f32;
    let mut t = 0usize;
    while t < kp {
        let mut r = ring[t * d + u];
        if t == slot {
            r = kraw[u];
        }
        mean += r;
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
        let mut theta = (pos - slot) as f32;
        if mrope {
            theta = pf[3usize + ((pos - slot) - pf[2] as usize) * 3usize + i % 3usize];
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
    if slot == kp - 1usize {
        pool[(pos / kp) * d + u] = val;
    }
}

/// The token's indexer queries: `iq` `[nq][128]` = `index_q_proj` of the layer input; per head RMS norm with `qn` and NEOX rotation to
/// the token's position, into `qo` `[nq][128]`. One cube of 128 units per head.
#[cube(launch)]
fn qsa_query_kernel(iq: &[f32], qn: &[f32], qo: &mut [f32], pp: &[u32], pf: &[f32], #[comptime] half: usize, #[comptime] mrope: bool) {
    let h = CUBE_POS as usize;
    let u = UNIT_POS as usize;
    let d = 128usize;
    let pos = pp[0] as usize;
    let mut sm = Shared::<[f32]>::new_slice(128usize);
    let mut sv = Shared::<[f32]>::new_slice(128usize);
    let x = iq[h * d + u];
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
    qo[h * d + u] = val;
}

/// Block scores: `scores[j] = sum over the nq heads of relu(q_h . pool[j]) / sqrt(128)` for the `cnt[0]` complete blocks. One unit a block.
#[cube(launch)]
fn qsa_score_kernel(qo: &[f32], pool: &[f32], scores: &mut [f32], cnt: &[u32], #[comptime] nq: usize) {
    let j = ABSOLUTE_POS;
    let d = 128usize;
    if j < cnt[0] as usize {
        let sc = 1.0f32 / Sqrt::sqrt(128.0f32);
        let mut s = 0.0f32;
        let mut h = 0usize;
        while h < nq {
            let mut dt = 0.0f32;
            let mut k = 0usize;
            while k < d {
                dt += qo[h * d + k] * pool[j * d + k];
                k += 1usize;
            }
            if dt > 0.0f32 {
                s += dt * sc;
            }
            h += 1usize;
        }
        scores[j] = s;
    }
}

/// Softmax attention of one token over the `cnt[1]` cells listed in `sel` (cache positions, ascending), then `* sigmoid(gate)`.
/// The gather twin of [`qw_attn_decode_kernel`]: one cube (256 units) per query head; `scores` is scratch `[nh][smax]`.
#[cube(launch)]
fn qsa_attn_sel_kernel(
    q: &[f32], kc: &[f32], vc: &[f32], gate: &[f32], out: &mut [f32], scores: &mut [f32], sel: &[u32], cnt: &[u32],
    #[comptime] nh: usize, #[comptime] nkv: usize, #[comptime] hd: usize, #[comptime] smax: usize,
) {
    let h = CUBE_POS as usize;
    let u = UNIT_POS as usize;
    let n = cnt[1] as usize;
    let kvh = h / (nh / nkv);
    let scale = 1.0f32 / Sqrt::sqrt(hd as f32);
    let mut sm = Shared::<[f32]>::new_slice(256usize);
    let mut mx = q[0usize] * 0.0f32 - 3.0e38f32;
    let mut i = u;
    while i < n {
        let t = sel[i] as usize;
        let mut s = 0.0f32;
        let mut k = 0usize;
        while k < hd {
            s += q[h * hd + k] * kc[(t * nkv + kvh) * hd + k];
            k += 1usize;
        }
        s = s * scale;
        scores[h * smax + i] = s;
        if s > mx {
            mx = s;
        }
        i += CUBE_DIM_X as usize;
    }
    sm[u] = mx;
    sync_cube();
    let mut st = CUBE_DIM_X / 2u32;
    while st > 0u32 {
        if UNIT_POS < st {
            let o2 = sm[u + st as usize];
            if o2 > sm[u] {
                sm[u] = o2;
            }
        }
        sync_cube();
        st = st / 2u32;
    }
    let m = sm[0usize];
    sync_cube();
    let mut sum = 0.0f32;
    let mut i = u;
    while i < n {
        let e = Exp::exp(scores[h * smax + i] - m);
        scores[h * smax + i] = e;
        sum += e;
        i += CUBE_DIM_X as usize;
    }
    let total = lane_sum(&mut sm, sum, false);
    let mut d = u;
    while d < hd {
        let mut o = 0.0f32;
        let mut i = 0usize;
        while i < n {
            let t = sel[i] as usize;
            o += scores[h * smax + i] / total * vc[(t * nkv + kvh) * hd + d];
            i += 1usize;
        }
        out[h * hd + d] = o * sigmoid_f(gate[h * hd + d]);
        d += CUBE_DIM_X as usize;
    }
}

/// [`qsa_attn_sel_kernel`] reading q8_0 K and V caches (see the q8_0 KV section above): the same gather, 8.5 bits a cached value.
#[cube(launch)]
fn qsa_attn_sel_q8_kernel(
    q: &[f32], kq: &[u32], ks: &[f32], vq: &[u32], vs: &[f32], gate: &[f32], out: &mut [f32], scores: &mut [f32], sel: &[u32], cnt: &[u32],
    #[comptime] nh: usize, #[comptime] nkv: usize, #[comptime] hd: usize, #[comptime] smax: usize,
) {
    let h = CUBE_POS as usize;
    let u = UNIT_POS as usize;
    let n = cnt[1] as usize;
    let kvh = h / (nh / nkv);
    let scale = 1.0f32 / Sqrt::sqrt(hd as f32);
    let mut sm = Shared::<[f32]>::new_slice(256usize);
    let mut mx = q[0usize] * 0.0f32 - 3.0e38f32;
    let mut i = u;
    while i < n {
        let t = sel[i] as usize;
        let mut s = 0.0f32;
        let mut k = 0usize;
        while k < hd {
            s += q[h * hd + k] * q8_at(kq, ks, (t * nkv + kvh) * hd + k);
            k += 1usize;
        }
        s = s * scale;
        scores[h * smax + i] = s;
        if s > mx {
            mx = s;
        }
        i += CUBE_DIM_X as usize;
    }
    sm[u] = mx;
    sync_cube();
    let mut st = CUBE_DIM_X / 2u32;
    while st > 0u32 {
        if UNIT_POS < st {
            let o2 = sm[u + st as usize];
            if o2 > sm[u] {
                sm[u] = o2;
            }
        }
        sync_cube();
        st = st / 2u32;
    }
    let m = sm[0usize];
    sync_cube();
    let mut sum = 0.0f32;
    let mut i = u;
    while i < n {
        let e = Exp::exp(scores[h * smax + i] - m);
        scores[h * smax + i] = e;
        sum += e;
        i += CUBE_DIM_X as usize;
    }
    let total = lane_sum(&mut sm, sum, false);
    let mut d = u;
    while d < hd {
        let mut o = 0.0f32;
        let mut i = 0usize;
        while i < n {
            let t = sel[i] as usize;
            o += scores[h * smax + i] / total * q8_at(vq, vs, (t * nkv + kvh) * hd + d);
            i += 1usize;
        }
        out[h * hd + d] = o * sigmoid_f(gate[h * hd + d]);
        d += CUBE_DIM_X as usize;
    }
}

// ---- The gather over a LIST of cells with the arithmetic of the plane-wide dense kernels (`qw_attn_decode_wide_kernel` and its three
// launch split, above). [`qsa_attn_sel_kernel`] is the portable form (one cube a head, no plane ops); on a card with 32-wide planes it
// cost 12 ms a token more than the dense path at the same number of cells (T10, 2026-12-10: 26.9 against 39.4 tok/s), because the
// dense path there is these wide kernels. Each twin below is its dense kernel with position `t` replaced by `sel[i]` for K and V and by
// `i` for the scores, and `n = cnt[1]`: with `sel = 0..n` every value is computed with the same operations in the same order, so the
// output is bit-identical to the dense kernel's (checked on the card by `qwen4-pick-check`).

/// Gather twin of [`qw_attn_decode_wide_kernel`]: one cube of 256 units (planes of `pw` lanes, `pc` = `hd / pw` values a lane) per query
/// head; `hd` = 256.
#[cube(launch)]
fn qsa_attn_sel_wide_kernel(
    q: &[f32], kc: &[f32], vc: &[f32], gate: &[f32], out: &mut [f32], scores: &mut [f32], sel: &[u32], cnt: &[u32],
    #[comptime] nh: usize, #[comptime] nkv: usize, #[comptime] hd: usize, #[comptime] smax: usize, #[comptime] pw: usize, #[comptime] pc: usize,
) {
    let h = CUBE_POS as usize;
    let u = UNIT_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let w = (UNIT_POS / PLANE_DIM) as usize;
    let nw = (CUBE_DIM_X / PLANE_DIM) as usize;
    let n = cnt[1] as usize;
    let kvh = h / (nh / nkv);
    let scale = 1.0f32 / Sqrt::sqrt(hd as f32);
    let mut sm = Shared::<[f32]>::new_slice(256usize);
    let mut qr = Array::<f32>::new(pc);
    #[unroll]
    for m in 0..pc {
        qr[m] = q[h * hd + lane + pw * m];
    }
    let mut i = w;
    while i < n {
        let kb = (sel[i] as usize * nkv + kvh) * hd;
        let mut part = 0.0f32;
        #[unroll]
        for m in 0..pc {
            part += qr[m] * kc[kb + lane + pw * m];
        }
        let s = plane_sum(part) * scale;
        if lane == 0usize {
            scores[h * smax + i] = s;
        }
        i += nw;
    }
    sync_cube();
    let mut mx = q[0usize] * 0.0f32 - 3.0e38f32;
    let mut i = u;
    while i < n {
        let sv = scores[h * smax + i];
        if sv > mx {
            mx = sv;
        }
        i += CUBE_DIM_X as usize;
    }
    sm[u] = mx;
    sync_cube();
    let mut st = CUBE_DIM_X / 2u32;
    while st > 0u32 {
        if UNIT_POS < st {
            let o2 = sm[u + st as usize];
            if o2 > sm[u] {
                sm[u] = o2;
            }
        }
        sync_cube();
        st = st / 2u32;
    }
    let m = sm[0usize];
    sync_cube();
    let mut sum = 0.0f32;
    let mut i = u;
    while i < n {
        let e = Exp::exp(scores[h * smax + i] - m);
        scores[h * smax + i] = e;
        sum += e;
        i += CUBE_DIM_X as usize;
    }
    let total = lane_sum(&mut sm, sum, false);
    let mut i = u;
    while i < n {
        scores[h * smax + i] = scores[h * smax + i] / total;
        i += CUBE_DIM_X as usize;
    }
    sync_cube();
    let mut o0 = 0.0f32;
    let mut o1 = 0.0f32;
    let mut o2 = 0.0f32;
    let mut o3 = 0.0f32;
    let mut i = 0usize;
    while i + 3usize < n {
        o0 += scores[h * smax + i] * vc[(sel[i] as usize * nkv + kvh) * hd + u];
        o1 += scores[h * smax + i + 1usize] * vc[(sel[i + 1usize] as usize * nkv + kvh) * hd + u];
        o2 += scores[h * smax + i + 2usize] * vc[(sel[i + 2usize] as usize * nkv + kvh) * hd + u];
        o3 += scores[h * smax + i + 3usize] * vc[(sel[i + 3usize] as usize * nkv + kvh) * hd + u];
        i += 4usize;
    }
    while i < n {
        o0 += scores[h * smax + i] * vc[(sel[i] as usize * nkv + kvh) * hd + u];
        i += 1usize;
    }
    out[h * hd + u] = (o0 + o1 + o2 + o3) * sigmoid_f(gate[h * hd + u]);
}

/// Gather twin of [`qw_attn_scores_split_kernel`]: scores of the `cnt[1]` listed cells for all query heads.
#[cube(launch)]
fn qsa_scores_split_kernel(q: &[f32], kc: &[f32], scores: &mut [f32], sel: &[u32], cnt: &[u32], #[comptime] nh: usize, #[comptime] nkv: usize, #[comptime] hd: usize, #[comptime] smax: usize, #[comptime] pw: usize, #[comptime] pc: usize) {
    let g = nh / nkv;
    let lane = UNIT_POS_PLANE as usize;
    let ppc = (CUBE_DIM_X / PLANE_DIM) as usize;
    let planes = CUBE_COUNT as usize * ppc;
    let per_kv = planes / nkv;
    let p = CUBE_POS as usize * ppc + (UNIT_POS / PLANE_DIM) as usize;
    let kvh = p / per_kv;
    let n = cnt[1] as usize;
    let scale = 1.0f32 / Sqrt::sqrt(hd as f32);
    if kvh < nkv {
        let mut qr = Array::<f32>::new(64usize);
        #[unroll]
        for j in 0..g {
            #[unroll]
            for m in 0..pc {
                qr[j * pc + m] = q[(kvh * g + j) * hd + lane + pw * m];
            }
        }
        let mut i = p % per_kv;
        while i < n {
            let kb = (sel[i] as usize * nkv + kvh) * hd;
            let mut kr = Array::<f32>::new(8usize);
            #[unroll]
            for m in 0..pc {
                kr[m] = kc[kb + lane + pw * m];
            }
            #[unroll]
            for j in 0..g {
                let mut part = 0.0f32;
                #[unroll]
                for m in 0..pc {
                    part += qr[j * pc + m] * kr[m];
                }
                let s = plane_sum(part) * scale;
                if lane == 0usize {
                    scores[(kvh * g + j) * smax + i] = s;
                }
            }
            i += per_kv;
        }
    }
}

/// Gather twin of [`qw_attn_softmax_split_kernel`]: softmax in place over the first `cnt[1]` scores of each head.
#[cube(launch)]
fn qsa_softmax_split_kernel(scores: &mut [f32], cnt: &[u32], #[comptime] smax: usize) {
    let h = CUBE_POS as usize;
    let u = UNIT_POS as usize;
    let n = cnt[1] as usize;
    let mut sm = Shared::<[f32]>::new_slice(256usize);
    let mut mx = scores[0usize] * 0.0f32 - 3.0e38f32;
    let mut i = u;
    while i < n {
        let sv = scores[h * smax + i];
        if sv > mx {
            mx = sv;
        }
        i += CUBE_DIM_X as usize;
    }
    sm[u] = mx;
    sync_cube();
    let mut st = CUBE_DIM_X / 2u32;
    while st > 0u32 {
        if UNIT_POS < st {
            let o2 = sm[u + st as usize];
            if o2 > sm[u] {
                sm[u] = o2;
            }
        }
        sync_cube();
        st = st / 2u32;
    }
    let m = sm[0usize];
    sync_cube();
    let mut sum = 0.0f32;
    let mut i = u;
    while i < n {
        let e = Exp::exp(scores[h * smax + i] - m);
        scores[h * smax + i] = e;
        sum += e;
        i += CUBE_DIM_X as usize;
    }
    let total = lane_sum(&mut sm, sum, false);
    let mut i = u;
    while i < n {
        scores[h * smax + i] = scores[h * smax + i] / total;
        i += CUBE_DIM_X as usize;
    }
}

/// Gather twin of [`qw_attn_out_split_kernel`]: cube `(dim chunk of 64, query head)`, four chains by list index mod 4.
#[cube(launch)]
fn qsa_out_split_kernel(p: &[f32], vc: &[f32], gate: &[f32], out: &mut [f32], sel: &[u32], cnt: &[u32], #[comptime] nh: usize, #[comptime] nkv: usize, #[comptime] hd: usize, #[comptime] smax: usize) {
    let h = CUBE_POS as usize % nh;
    let chunk = CUBE_POS as usize / nh;
    let u = UNIT_POS as usize;
    let r = u / 64usize;
    let d = chunk * 64usize + u % 64usize;
    let n = cnt[1] as usize;
    let n4 = (n / 4usize) * 4usize;
    let kvh = h / (nh / nkv);
    let mut sm = Shared::<[f32]>::new_slice(256usize);
    let pb = h * smax;
    let mut o = 0.0f32;
    let mut i = r;
    while i + 12usize < n4 {
        let p0 = p[pb + i];
        let v0 = vc[(sel[i] as usize * nkv + kvh) * hd + d];
        let p1 = p[pb + i + 4usize];
        let v1 = vc[(sel[i + 4usize] as usize * nkv + kvh) * hd + d];
        let p2 = p[pb + i + 8usize];
        let v2 = vc[(sel[i + 8usize] as usize * nkv + kvh) * hd + d];
        let p3 = p[pb + i + 12usize];
        let v3 = vc[(sel[i + 12usize] as usize * nkv + kvh) * hd + d];
        o += p0 * v0;
        o += p1 * v1;
        o += p2 * v2;
        o += p3 * v3;
        i += 16usize;
    }
    while i < n4 {
        o += p[pb + i] * vc[(sel[i] as usize * nkv + kvh) * hd + d];
        i += 4usize;
    }
    if r == 0usize {
        let mut i = n4;
        while i < n {
            o += p[pb + i] * vc[(sel[i] as usize * nkv + kvh) * hd + d];
            i += 1usize;
        }
    }
    sm[u] = o;
    sync_cube();
    if r == 0usize {
        let dl = u % 64usize;
        out[h * hd + d] = (o + sm[64usize + dl] + sm[128usize + dl] + sm[192usize + dl]) * sigmoid_f(gate[h * hd + d]);
    }
}

/// A score's place in the total order of f32 (`f32::total_cmp`) as an unsigned number: larger score, larger key.
#[cube]
pub(crate) fn qsa_order_key(v: f32) -> u32 {
    let b = u32::reinterpret(v);
    let mut k = b | 0x8000_0000u32;
    if (b >> 31u32) == 1u32 {
        k = !b;
    }
    k
}

/// The QSA block pick on the card: the same cells, in the same order, as `lb_qwen4::qsa::cells_from_scores` gives on the host, with
/// no read-back. `scores` holds the `cnt[0]` complete blocks' scores; `sel` gets the `n_top` best blocks' cells (a tie goes to the
/// earlier block) in position order, then the incomplete tail (`cnt[1] - n_top * kp` cells from `cnt[0] * kp`). Needs `cnt[0] > n_top`.
///
/// One cube of 256 units. (1) The key of the `n_top`-th best score, bit by bit from the top: 32 counts over all blocks. (2) Each unit
/// takes a run of consecutive blocks and counts those above the key and those equal to it; from the counts of the units before it a
/// unit knows where its first kept block goes, so the list comes out in position order without a sort. Work: 33 passes over the
/// scores, whatever the budget, so it stays cheap at any context length.
#[cube(launch)]
fn qsa_select_kernel(scores: &[f32], sel: &mut [u32], cnt: &[u32], #[comptime] kp: usize, #[comptime] n_top: usize) {
    let u = UNIT_POS as usize;
    let nv = cnt[0] as usize;
    let mut cn = Shared::<[u32]>::new_slice(256usize);
    let mut ce = Shared::<[u32]>::new_slice(256usize);
    let mut thr = 0u32;
    let mut bit = 0u32;
    while bit < 32u32 {
        let cand = thr | (1u32 << (31u32 - bit));
        let mut c = 0u32;
        let mut j = u;
        while j < nv {
            if qsa_order_key(scores[j]) >= cand {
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
    // runs of consecutive blocks: unit u has [lo, hi)
    let run = (nv + 255usize) / 256usize;
    let mut lo = u * run;
    if lo > nv {
        lo = nv;
    }
    let mut hi = lo + run;
    if hi > nv {
        hi = nv;
    }
    let mut above = 0u32;
    let mut equal = 0u32;
    let mut j = lo;
    while j < hi {
        let k = qsa_order_key(scores[j]);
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
    // blocks equal to the key that are kept: the first `need` of them in position order
    let need = n_top as u32 - above_all;
    let mut seen_above = above_before;
    let mut seen_equal = equal_before;
    let mut j = lo;
    while j < hi {
        let k = qsa_order_key(scores[j]);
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
                sel[at * kp + r] = (j * kp + r) as u32;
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
    // the incomplete tail
    let n_tail = cnt[1] as usize - n_top * kp;
    if u < n_tail {
        sel[n_top * kp + u] = (nv * kp + u) as u32;
    }
}

/// [`qsa_select_kernel`] for planes of `256 / nw` lanes: the same list. The key of the `n_top`-th best score comes four bits a round: every
/// unit counts its keys that agree with the digits found so far by their next digit (sixteen counters of 16 bits), the planes add up, and all
/// units walk the sixteen totals from the top. Eight rounds with two barriers each, where the form above takes 32 with nine. The places of
/// the kept blocks come from plane-wide running sums. For fewer than 65,536 blocks (the counters).
#[cube(launch)]
fn qsa_select_wide_kernel(scores: &[f32], sel: &mut [u32], cnt: &[u32], #[comptime] kp: usize, #[comptime] n_top: usize, #[comptime] nw: usize) {
    let u = UNIT_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let w = (UNIT_POS / PLANE_DIM) as usize;
    let nv = cnt[0] as usize;
    let mut sm = Shared::<[u32]>::new_slice(64usize);
    let mut thr = 0u32;
    let mut left = comptime!(n_top as u32).runtime();
    let mut round = 0u32;
    while round < 8u32 {
        let shift = 28u32 - 4u32 * round;
        let mut c = Array::<u32>::new(8usize);
        #[unroll]
        for i in 0..8usize {
            c[i] = 0u32;
        }
        let mut j = u;
        while j < nv {
            let k = qsa_order_key(scores[j]);
            // the digits above this one, compared in two steps (a shift by 32 is not defined)
            if ((k ^ thr) >> shift) >> 4u32 == 0u32 {
                let d = (k >> shift) & 15u32;
                let one = 1u32 << (16u32 * (d & 1u32));
                let at = d >> 1u32;
                #[unroll]
                for i in 0..8usize {
                    if at == i as u32 {
                        c[i] += one;
                    }
                }
            }
            j += 256usize;
        }
        #[unroll]
        for i in 0..8usize {
            let s = plane_sum(c[i]);
            if lane == 0usize {
                sm[w * 8usize + i] = s;
            }
        }
        sync_cube();
        let mut digit = 0u32;
        let mut open = true;
        #[unroll]
        for r in 0..8usize {
            let i = 7usize - r;
            let mut t = 0u32;
            #[unroll]
            for p in 0..nw {
                t += sm[p * 8usize + i];
            }
            let (odd, even) = (t >> 16u32, t & 0xFFFFu32);
            if open {
                if odd >= left {
                    digit = 2u32 * i as u32 + 1u32;
                    open = false;
                } else {
                    left -= odd;
                    if even >= left {
                        digit = 2u32 * i as u32;
                        open = false;
                    } else {
                        left -= even;
                    }
                }
            }
        }
        thr = thr | (digit << shift);
        sync_cube();
        round += 1u32;
    }
    // runs of consecutive blocks: unit u has [lo, hi)
    let run = (nv + 255usize) / 256usize;
    let mut lo = u * run;
    if lo > nv {
        lo = nv;
    }
    let mut hi = lo + run;
    if hi > nv {
        hi = nv;
    }
    let mut above = 0u32;
    let mut equal = 0u32;
    let mut j = lo;
    while j < hi {
        let k = qsa_order_key(scores[j]);
        if k > thr {
            above += 1u32;
        } else if k == thr {
            equal += 1u32;
        }
        j += 1usize;
    }
    let mut above_before = plane_exclusive_sum(above);
    let mut equal_before = plane_exclusive_sum(equal);
    let (above_plane, equal_plane) = (plane_sum(above), plane_sum(equal));
    if lane == 0usize {
        sm[2usize * w] = above_plane;
        sm[2usize * w + 1usize] = equal_plane;
    }
    sync_cube();
    let mut above_all = 0u32;
    #[unroll]
    for p in 0..nw {
        if p < w {
            above_before += sm[2usize * p];
            equal_before += sm[2usize * p + 1usize];
        }
        above_all += sm[2usize * p];
    }
    // blocks equal to the key that are kept: the first `need` of them in position order
    let need = n_top as u32 - above_all;
    let mut seen_above = above_before;
    let mut seen_equal = equal_before;
    let mut j = lo;
    while j < hi {
        let k = qsa_order_key(scores[j]);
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
            #[unroll]
            for r in 0..kp {
                sel[at * kp + r] = (j * kp + r) as u32;
            }
        }
        if k > thr {
            seen_above += 1u32;
        } else if k == thr {
            seen_equal += 1u32;
        }
        j += 1usize;
    }
    let n_tail = cnt[1] as usize - n_top * kp;
    if u < n_tail {
        sel[n_top * kp + u] = (nv * kp + u) as u32;
    }
}

impl Gpu {
    /// The QSA block pick on the card (see [`qsa_select_kernel`]): fills `sel` `[smax]` from `scores` (as [`Gpu::qsa_scores`] returns
    /// them) for the token whose counts are in `cnt` = [complete blocks, selected cells]. Nothing is read back.
    pub fn qsa_select(&self, scores: &Handle, sel: &Handle, cnt: &Handle, (kp, n_top, blocks, smax): (usize, usize, usize, usize)) {
        assert!(kp <= 256, "the tail of a block is written by one unit a cell");
        let wide = self.use_plane && matches!(self.plane_size, (32, 32) | (64, 64)) && blocks < 65_536 && std::env::var("LB_Q4_QSA_PICK").map(|v| v != "portable").unwrap_or(true);
        if wide {
            unsafe {
                qsa_select_wide_kernel::launch(
                    &self.client, CubeCount::Static(1, 1, 1), CubeDim::new_1d(256),
                    BufferArg::from_raw_parts(scores.clone(), blocks), BufferArg::from_raw_parts(sel.clone(), smax), BufferArg::from_raw_parts(cnt.clone(), 2), kp, n_top, 256 / self.plane_size.1 as usize,
                );
            }
            self.tr("qsa_select_wide", 0);
            return;
        }
        unsafe {
            qsa_select_kernel::launch(
                &self.client, CubeCount::Static(1, 1, 1), CubeDim::new_1d(256),
                BufferArg::from_raw_parts(scores.clone(), blocks), BufferArg::from_raw_parts(sel.clone(), smax), BufferArg::from_raw_parts(cnt.clone(), 2), kp, n_top,
            );
            self.tr("qsa_select", 0);
        }
    }

    /// [`Gpu::qsa_attn_prep`] with a q8_0 cache (`kv` = words and scales of K, then of V, as in [`Gpu::qw_attention_q8`]).
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_attn_prep_q8(&self, qf: &Handle, kraw: &Handle, vraw: &Handle, qn: &Handle, kn: &Handle, kv: (&Handle, &Handle, &Handle, &Handle), pos_h: &Handle, (nh, nkv, hd, half, cap): (usize, usize, usize, usize, usize), eps: f32, theta_scale: f32) -> (Handle, Handle) {
        let (kq, ks, vq, vs) = kv;
        assert!(hd == 256, "q8_0 KV: head_dim 256 only");
        let qo = self.scratch(nh * hd * 4);
        let gate = self.scratch(nh * hd * 4);
        let (pf, n_pf, mrope) = self.rope_args(eps, theta_scale);
        let (nw, ns) = (cap * nkv * hd / 4, cap * nkv * hd / 32);
        unsafe {
            qw_attn_prep_q8_kernel::launch(
                &self.client, CubeCount::Static((nh + nkv) as u32, 1, 1), CubeDim::new_1d(hd as u32),
                BufferArg::from_raw_parts(qf.clone(), nh * 2 * hd), BufferArg::from_raw_parts(kraw.clone(), nkv * hd), BufferArg::from_raw_parts(vraw.clone(), nkv * hd),
                BufferArg::from_raw_parts(qn.clone(), hd), BufferArg::from_raw_parts(kn.clone(), hd),
                BufferArg::from_raw_parts(qo.clone(), nh * hd), BufferArg::from_raw_parts(gate.clone(), nh * hd),
                BufferArg::from_raw_parts(kq.clone(), nw), BufferArg::from_raw_parts(ks.clone(), ns), BufferArg::from_raw_parts(vq.clone(), nw), BufferArg::from_raw_parts(vs.clone(), ns),
                BufferArg::from_raw_parts(pos_h.clone(), 1), BufferArg::from_raw_parts(pf, n_pf), nh, nkv, hd, half, mrope,
            );
            self.tr("qw_attn_prep_q8", 0);
        }
        (qo, gate)
    }

    /// [`Gpu::qsa_attention_sel`] over q8_0 caches.
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_attention_sel_q8(&self, qo: &Handle, gate: &Handle, kv: (&Handle, &Handle, &Handle, &Handle), sel: &Handle, cnt: &Handle, (nh, nkv, hd, cap, smax): (usize, usize, usize, usize, usize)) -> Handle {
        let (kq, ks, vq, vs) = kv;
        let scores = self.scratch(nh * smax * 4);
        let out = self.scratch(nh * hd * 4);
        let (nw, ns) = (cap * nkv * hd / 4, cap * nkv * hd / 32);
        unsafe {
            qsa_attn_sel_q8_kernel::launch(
                &self.client, CubeCount::Static(nh as u32, 1, 1), CubeDim::new_1d(256),
                BufferArg::from_raw_parts(qo.clone(), nh * hd), BufferArg::from_raw_parts(kq.clone(), nw), BufferArg::from_raw_parts(ks.clone(), ns), BufferArg::from_raw_parts(vq.clone(), nw), BufferArg::from_raw_parts(vs.clone(), ns),
                BufferArg::from_raw_parts(gate.clone(), nh * hd), BufferArg::from_raw_parts(out.clone(), nh * hd), BufferArg::from_raw_parts(scores, nh * smax),
                BufferArg::from_raw_parts(sel.clone(), smax), BufferArg::from_raw_parts(cnt.clone(), 2), nh, nkv, hd, smax,
            );
            self.tr("qsa_attn_sel_q8", 0);
        }
        out
    }

    /// One token's indexer key into `ring` / `pool` (see [`qsa_key_kernel`]). `kraw` `[128]`, `ring` `[kp][128]`, `pool` `[blocks][128]`.
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_key(&self, kraw: &Handle, kn: &Handle, ring: &Handle, pool: &Handle, pos_h: &Handle, (kp, half, blocks): (usize, usize, usize), eps: f32, theta_scale: f32) {
        let (pf, n_pf, mrope) = self.rope_args(eps, theta_scale);
        unsafe {
            qsa_key_kernel::launch(
                &self.client, CubeCount::Static(1, 1, 1), CubeDim::new_1d(128),
                BufferArg::from_raw_parts(kraw.clone(), 128), BufferArg::from_raw_parts(kn.clone(), 128), BufferArg::from_raw_parts(ring.clone(), kp * 128),
                BufferArg::from_raw_parts(pool.clone(), blocks * 128), BufferArg::from_raw_parts(pos_h.clone(), 1), BufferArg::from_raw_parts(pf, n_pf), kp, half, mrope,
            );
            self.tr("qsa_key", 0);
        }
    }

    /// Scores of the `cnt[0]` complete blocks for the token at `pos_h` (see [`qsa_score_kernel`]); returns scratch `[blocks]`.
    /// `iq` `[nq][128]`, `cnt` = [complete blocks, selected cells] (u32, written by the caller).
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_scores(&self, iq: &Handle, qn: &Handle, pool: &Handle, pos_h: &Handle, cnt: &Handle, n_blocks: usize, (nq, half, blocks): (usize, usize, usize), eps: f32, theta_scale: f32) -> Handle {
        let (pf, n_pf, mrope) = self.rope_args(eps, theta_scale);
        let qo = self.scratch(nq * 128 * 4);
        let scores = self.scratch(blocks * 4);
        unsafe {
            qsa_query_kernel::launch(
                &self.client, CubeCount::Static(nq as u32, 1, 1), CubeDim::new_1d(128),
                BufferArg::from_raw_parts(iq.clone(), nq * 128), BufferArg::from_raw_parts(qn.clone(), 128), BufferArg::from_raw_parts(qo.clone(), nq * 128),
                BufferArg::from_raw_parts(pos_h.clone(), 1), BufferArg::from_raw_parts(pf, n_pf), half, mrope,
            );
            self.tr("qsa_query", 0);
            qsa_score_kernel::launch(
                &self.client, CubeCount::Static(n_blocks.div_ceil(256).max(1) as u32, 1, 1), CubeDim::new_1d(256),
                BufferArg::from_raw_parts(qo, nq * 128), BufferArg::from_raw_parts(pool.clone(), blocks * 128), BufferArg::from_raw_parts(scores.clone(), blocks),
                BufferArg::from_raw_parts(cnt.clone(), 2), nq,
            );
            self.tr("qsa_score", 0);
        }
        scores
    }

    /// The K/V append and query preparation of [`Gpu::qw_attention`] alone (f32 cache): returns (`q` normed and rotated `[nh][hd]`,
    /// `gate` `[nh][hd]`). The token's K and V are in the cache at `pos` when this has run.
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_attn_prep(&self, qf: &Handle, kraw: &Handle, vraw: &Handle, qn: &Handle, kn: &Handle, kc: &Handle, vc: &Handle, pos_h: &Handle, (nh, nkv, hd, half, cap): (usize, usize, usize, usize, usize), eps: f32, theta_scale: f32) -> (Handle, Handle) {
        let qo = self.scratch(nh * hd * 4);
        let gate = self.scratch(nh * hd * 4);
        let (pf, n_pf, mrope) = self.rope_args(eps, theta_scale);
        unsafe {
            qw_attn_prep_kernel::launch(
                &self.client, CubeCount::Static((nh + nkv) as u32, 1, 1), CubeDim::new_1d(hd as u32),
                BufferArg::from_raw_parts(qf.clone(), nh * 2 * hd), BufferArg::from_raw_parts(kraw.clone(), nkv * hd), BufferArg::from_raw_parts(vraw.clone(), nkv * hd),
                BufferArg::from_raw_parts(qn.clone(), hd), BufferArg::from_raw_parts(kn.clone(), hd),
                BufferArg::from_raw_parts(qo.clone(), nh * hd), BufferArg::from_raw_parts(gate.clone(), nh * hd),
                BufferArg::from_raw_parts(kc.clone(), cap * nkv * hd), BufferArg::from_raw_parts(vc.clone(), cap * nkv * hd),
                BufferArg::from_raw_parts(pos_h.clone(), 1), BufferArg::from_raw_parts(pf, n_pf), nh, nkv, hd, half, mrope,
            );
            self.tr("qw_attn_prep", 0);
        }
        (qo, gate)
    }

    /// Attention over the `cnt[1]` cells listed in `sel` (see [`qsa_attn_sel_kernel`]), after [`Gpu::qsa_attn_prep`]. Returns `[nh * hd]`
    /// already multiplied by `sigmoid(gate)`. `sel` is a u32 buffer of `smax` entries.
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_attention_sel(&self, qo: &Handle, gate: &Handle, kc: &Handle, vc: &Handle, sel: &Handle, cnt: &Handle, (nh, nkv, hd, cap, smax): (usize, usize, usize, usize, usize)) -> Handle {
        let scores = self.scratch(nh * smax * 4);
        let out = self.scratch(nh * hd * 4);
        // the same choice of kernel as the dense attention (`qw_attention`): the plane-wide forms on a card with planes of 32 or of 64,
        // split over the card when the card's profile says so; `LB_Q4_QSA_ATTN=portable` (or LB_QW_ATTN_OLD) keeps the portable form
        let wide = self.use_plane && matches!(self.plane_size, (32, 32) | (64, 64)) && hd == 256 && std::env::var("LB_QW_ATTN_OLD").is_err() && std::env::var("LB_Q4_QSA_ATTN").map(|v| v != "portable").unwrap_or(true);
        let (pw, pc) = (self.plane_size.1 as usize, hd / (self.plane_size.1 as usize).max(1));
        unsafe {
            if wide && self.kq.attn_split && nh % nkv == 0 && nh / nkv <= 8 {
                let cubes = self.kq.attn_cubes.div_ceil(nkv).max(1) * nkv;
                qsa_scores_split_kernel::launch(
                    &self.client, CubeCount::Static(cubes as u32, 1, 1), CubeDim::new_1d(256),
                    BufferArg::from_raw_parts(qo.clone(), nh * hd), BufferArg::from_raw_parts(kc.clone(), cap * nkv * hd), BufferArg::from_raw_parts(scores.clone(), nh * smax),
                    BufferArg::from_raw_parts(sel.clone(), smax), BufferArg::from_raw_parts(cnt.clone(), 2), nh, nkv, hd, smax, pw, pc,
                );
                self.tr("qsa_scores_split", 0);
                qsa_softmax_split_kernel::launch(
                    &self.client, CubeCount::Static(nh as u32, 1, 1), CubeDim::new_1d(256),
                    BufferArg::from_raw_parts(scores.clone(), nh * smax), BufferArg::from_raw_parts(cnt.clone(), 2), smax,
                );
                self.tr("qsa_softmax_split", 0);
                qsa_out_split_kernel::launch(
                    &self.client, CubeCount::Static((nh * hd / 64) as u32, 1, 1), CubeDim::new_1d(256),
                    BufferArg::from_raw_parts(scores, nh * smax), BufferArg::from_raw_parts(vc.clone(), cap * nkv * hd), BufferArg::from_raw_parts(gate.clone(), nh * hd),
                    BufferArg::from_raw_parts(out.clone(), nh * hd), BufferArg::from_raw_parts(sel.clone(), smax), BufferArg::from_raw_parts(cnt.clone(), 2), nh, nkv, hd, smax,
                );
                self.tr("qsa_out_split", 0);
                return out;
            }
            if wide {
                qsa_attn_sel_wide_kernel::launch(
                    &self.client, CubeCount::Static(nh as u32, 1, 1), CubeDim::new_1d(256),
                    BufferArg::from_raw_parts(qo.clone(), nh * hd), BufferArg::from_raw_parts(kc.clone(), cap * nkv * hd), BufferArg::from_raw_parts(vc.clone(), cap * nkv * hd),
                    BufferArg::from_raw_parts(gate.clone(), nh * hd), BufferArg::from_raw_parts(out.clone(), nh * hd), BufferArg::from_raw_parts(scores, nh * smax),
                    BufferArg::from_raw_parts(sel.clone(), smax), BufferArg::from_raw_parts(cnt.clone(), 2), nh, nkv, hd, smax, pw, pc,
                );
                self.tr("qsa_attn_sel_wide", 0);
                return out;
            }
            qsa_attn_sel_kernel::launch(
                &self.client, CubeCount::Static(nh as u32, 1, 1), CubeDim::new_1d(256),
                BufferArg::from_raw_parts(qo.clone(), nh * hd), BufferArg::from_raw_parts(kc.clone(), cap * nkv * hd), BufferArg::from_raw_parts(vc.clone(), cap * nkv * hd),
                BufferArg::from_raw_parts(gate.clone(), nh * hd), BufferArg::from_raw_parts(out.clone(), nh * hd), BufferArg::from_raw_parts(scores, nh * smax),
                BufferArg::from_raw_parts(sel.clone(), smax), BufferArg::from_raw_parts(cnt.clone(), 2), nh, nkv, hd, smax,
            );
            self.tr("qsa_attn_sel", 0);
        }
        out
    }
}

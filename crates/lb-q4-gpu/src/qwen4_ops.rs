//! Device ops of the qwen4exp block that qwen35moe does not have: hyper-connection mixer pieces, the PLE block, small helpers.
//! Everything works on persistent buffers the caller owns (no allocation per token). The delta-net, attention, router and
//! expert-combine kernels are the qwen35 ones in `qwen_ops.rs` (the delta-net core takes the output gate as a flag).

use crate::qwen_ops::sigmoid_f;
use crate::store::Gpu;
use cubecl::prelude::*;
use cubecl::server::Handle;

/// Sum over the 256 units of a cube; every unit gets the total.
#[cube]
fn cube_sum256(sm: &mut Shared<[f32]>, v: f32) -> f32 {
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
fn cube_sum128(sm: &mut Shared<[f32]>, v: f32) -> f32 {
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

/// Delta-net, step 1 of the portable path (no subgroup ops: the fused qwen35 kernel assumes 32-wide planes): the causal conv over
/// `[state(3 columns) | new column]` + SiLU for every channel, and the state shift. One unit per channel; state `[3][ch]`.
#[cube(launch)]
fn dn_conv_kernel(qkv: &[f32], cw: &[f32], st: &mut [f32], out: &mut [f32], ch: u32) {
    let c = ABSOLUTE_POS;
    if c < ch as usize {
        let n = ch as usize;
        let mut sum = cw[c * 4usize + 3usize] * qkv[c];
        sum += st[c] * cw[c * 4usize];
        sum += st[n + c] * cw[c * 4usize + 1usize];
        sum += st[2usize * n + c] * cw[c * 4usize + 2usize];
        out[c] = sum / (1.0f32 + Exp::exp(-sum));
        st[c] = st[n + c];
        st[n + c] = st[2usize * n + c];
        st[2usize * n + c] = qkv[c];
    }
}

/// Delta-net, step 2: per v head (one cube of 128): L2-normalise the head's q and k, the delta rule on the head's `[128][128]`
/// state (unit `i` owns row `i`), gated RMS norm with `sigmoid(z)`. `conv` = the step-1 output `[q | k | v]`.
#[cube(launch)]
fn dn_head_kernel(conv: &[f32], z: &[f32], ba: &[f32], a: &[f32], dt: &[f32], nw: &[f32], s: &mut [f32], out: &mut [f32], nk: u32, nv: u32, eps: f32) {
    let mut sm = Shared::<[f32]>::new_slice(128usize);
    let mut qs = Shared::<[f32]>::new_slice(128usize);
    let mut ks = Shared::<[f32]>::new_slice(128usize);
    let hh = CUBE_POS_X as usize;
    let t = UNIT_POS as usize;
    let kh = hh % nk as usize;
    let qv = conv[kh * 128usize + t];
    let kv = conv[nk as usize * 128usize + kh * 128usize + t];
    let sq = cube_sum128(&mut sm, qv * qv);
    let sk = cube_sum128(&mut sm, kv * kv);
    qs[t] = qv / Sqrt::sqrt(sq + eps);
    ks[t] = kv / Sqrt::sqrt(sk + eps);
    sync_cube();
    let beta = sigmoid_f(ba[hh]);
    let xg = ba[nv as usize + hh] + dt[hh];
    let mut sp = xg;
    if xg <= 20.0f32 {
        sp = Log1p::log1p(Exp::exp(xg));
    }
    let decay = Exp::exp(sp * a[hh]);
    // state layout [head][j][i] (unit i = row i): neighbouring units touch neighbouring words (coalesced); the sums run over j in the same order as before
    let base = hh * 128usize * 128usize + t;
    let vi = conv[2usize * nk as usize * 128usize + hh * 128usize + t];
    let mut skv = 0.0f32;
    for j in 0..128usize {
        let r = s[base + j * 128usize] * decay;
        s[base + j * 128usize] = r;
        skv += r * ks[j];
    }
    let d = (vi - skv) * beta;
    let mut o = 0.0f32;
    for j in 0..128usize {
        let r = s[base + j * 128usize] + ks[j] * d;
        s[base + j * 128usize] = r;
        o += r * qs[j];
    }
    let ov = o / Sqrt::sqrt(128.0f32);
    let so = cube_sum128(&mut sm, ov * ov);
    let r = 1.0f32 / Sqrt::sqrt(so / 128.0f32 + eps);
    out[hh * 128usize + t] = ov * r * nw[t] * sigmoid_f(z[hh * 128usize + t]);
}

/// `out[row*n + e] = x[row*n + e] * rsqrt(mean(x[row]^2) + eps) * w[row*w_stride + e]`; one cube of 256 per row.
#[cube(launch)]
fn rms_rows_kernel(x: &[f32], w: &[f32], out: &mut [f32], n: u32, w_stride: u32, w_rows: u32, eps: f32) {
    let mut sm = Shared::<[f32]>::new_slice(256usize);
    let row = CUBE_POS_X as usize;
    let nn = n as usize;
    let mut ss = 0.0f32;
    let mut e = UNIT_POS as usize;
    while e < nn {
        let v = x[row * nn + e];
        ss += v * v;
        e += 256usize;
    }
    let tot = cube_sum256(&mut sm, ss);
    let r = 1.0f32 / Sqrt::sqrt(tot / (nn as f32) + eps);
    let mut e = UNIT_POS as usize;
    while e < nn {
        out[row * nn + e] = x[row * nn + e] * r * w[(row % w_rows as usize) * w_stride as usize + e];
        e += 256usize;
    }
}

/// `v[i] = silu(v[i] * scale)`
#[cube(launch)]
fn silu_scale_kernel(v: &mut [f32], n: u32, scale: f32) {
    let i = ABSOLUTE_POS;
    if i < n as usize {
        let a = v[i] * scale;
        v[i] = a / (1.0f32 + Exp::exp(-a));
    }
}

/// `out[k*ff + r] = silu(gu[k*2ff + r]) * gu[k*2ff + ff + r]` for the routed experts when gate and up come out of one launch
#[cube(launch)]
fn silu_mul_gu_kernel(gu: &[f32], out: &mut [f32], ff: u32, n: u32) {
    let i = ABSOLUTE_POS;
    if i < n as usize {
        let k = i / ff as usize;
        let r = i % ff as usize;
        let a = gu[k * 2usize * ff as usize + r];
        out[i] = a / (1.0f32 + Exp::exp(-a)) * gu[k * 2usize * ff as usize + ff as usize + r];
    }
}

/// `out[i] = silu(g[i]) * u[i]`
#[cube(launch)]
fn silu_mul_kernel(g: &[f32], u: &[f32], out: &mut [f32], n: u32) {
    let i = ABSOLUTE_POS;
    if i < n as usize {
        let a = g[i];
        out[i] = a / (1.0f32 + Exp::exp(-a)) * u[i];
    }
}

/// `mixed[e] = inv * sum_s xn[s*ne + e] * sigmoid(gate[s*ne + e])`
#[cube(launch)]
fn hc_mix_kernel(xn: &[f32], gate: &[f32], mixed: &mut [f32], ne: u32, hc: u32, inv: f32) {
    let e = ABSOLUTE_POS;
    if e < ne as usize {
        let mut acc = 0.0f32;
        for s in 0..hc as usize {
            acc += xn[s * ne as usize + e] * sigmoid_f(gate[s * ne as usize + e]);
        }
        mixed[e] = acc * inv;
    }
}

/// `res[s*ne + e] += block[e] * 2 * sigmoid(inject[s] * inv)`
#[cube(launch)]
fn hc_combine_kernel(res: &mut [f32], block: &[f32], inject: &[f32], ne: u32, hc: u32, inv: f32) {
    let i = ABSOLUTE_POS;
    if i < (ne * hc) as usize {
        let s = i / ne as usize;
        let e = i % ne as usize;
        res[i] += block[e] * 2.0f32 * sigmoid_f(inject[s] * inv);
    }
}


/// Batched `hc_mix_kernel`: token `t` of `n`, `xn` / `gate` are `[t][hc*ne]`, `mixed` is `[t][ne]`.
#[cube(launch)]
fn b_hc_mix_kernel(xn: &[f32], gate: &[f32], mixed: &mut [f32], ne: u32, hc: u32, inv: f32, n: u32) {
    let i = ABSOLUTE_POS;
    if i < (n * ne) as usize {
        let t = i / ne as usize;
        let e = i % ne as usize;
        let mut acc = 0.0f32;
        for s in 0..hc as usize {
            let o = t * hc as usize * ne as usize + s * ne as usize + e;
            acc += xn[o] * sigmoid_f(gate[o]);
        }
        mixed[i] = acc * inv;
    }
}

/// Batched `hc_combine_kernel`: `res[t][s*ne + e] += block[t*blk_stride + e] * 2 sigmoid(inject[inj_off + t*inj_stride + s] * inv)`.
#[cube(launch)]
fn b_hc_combine_kernel(res: &mut [f32], block: &[f32], inject: &[f32], ne: u32, hc: u32, inv: f32, n: u32, inj_off: u32, inj_stride: u32, blk_stride: u32) {
    let i = ABSOLUTE_POS;
    let per = (ne * hc) as usize;
    if i < n as usize * per {
        let t = i / per;
        let r = i % per;
        let s = r / ne as usize;
        let e = r % ne as usize;
        res[i] += block[t * blk_stride as usize + e] * 2.0f32 * sigmoid_f(inject[inj_off as usize + t * inj_stride as usize + s] * inv);
    }
}

/// `out[t*s_out + k*ff + r] = silu(gu[t*s_in + k*2ff + r]) * gu[t*s_in + k*2ff + ff + r]` for `t < n`, `k < kk`.
#[cube(launch)]
fn b_silu_gu_kernel(gu: &[f32], out: &mut [f32], ff: u32, kk: u32, s_in: u32, s_out: u32, n: u32) {
    let i = ABSOLUTE_POS;
    let per = (kk * ff) as usize;
    if i < n as usize * per {
        let t = i / per;
        let j = i % per;
        let k = j / ff as usize;
        let r = j % ff as usize;
        let o = t * s_in as usize + k * 2usize * ff as usize + r;
        let a = gu[o];
        out[t * s_out as usize + j] = a / (1.0f32 + Exp::exp(-a)) * gu[o + ff as usize];
    }
}

/// Batched `qw_moe_combine_kernel` (without the zero `x`): `out[t*ne + e] = sum_r w[t*w_stride + r] * down[t*d_stride + r*ne + e] + sigmoid(sgate[t*sg_stride + sg_off]) * shared[t*sh_stride + e]`.
#[cube(launch)]
fn b_moe_combine_kernel(down: &[f32], weights: &[f32], shared: &[f32], sgate: &[f32], out: &mut [f32], ne: u32, k: u32, n: u32, w_stride: u32, d_stride: u32, sh_stride: u32, sg_stride: u32, sg_off: u32) {
    let i = ABSOLUTE_POS;
    if i < (n * ne) as usize {
        let t = i / ne as usize;
        let e = i % ne as usize;
        let mut acc = 0.0f32;
        for r in 0..k as usize {
            acc += weights[t * w_stride as usize + r] * down[t * d_stride as usize + r * ne as usize + e];
        }
        acc += sigmoid_f(sgate[t * sg_stride as usize + sg_off as usize]) * shared[t * sh_stride as usize + e];
        out[i] = acc;
    }
}

/// MTP input: `out[(t*hc + s)*2ne + e] = en[t*ne + e]` for `e < ne`, `hn[t*hc*ne + s*ne + (e - ne)]` otherwise.
#[cube(launch)]
fn b_mtp_cat_kernel(en: &[f32], hn: &[f32], out: &mut [f32], ne: u32, hc: u32, n: u32) {
    let i = ABSOLUTE_POS;
    let per = 2usize * ne as usize;
    if i < n as usize * hc as usize * per {
        let row = i / per;
        let e = i % per;
        let t = row / hc as usize;
        let s = row % hc as usize;
        if e < ne as usize {
            out[i] = en[t * ne as usize + e];
        } else {
            out[i] = hn[t * hc as usize * ne as usize + s * ne as usize + (e - ne as usize)];
        }
    }
}

/// `dst[o + i] = src[i]`
#[cube(launch)]
fn copy_kernel(src: &[f32], dst: &mut [f32], n: u32, o: u32) {
    let i = ABSOLUTE_POS;
    if i < n as usize {
        dst[o as usize + i] = src[i];
    }
}

/// `res[s*ne + e] = emb[e]` for every stream.
#[cube(launch)]
fn hc_init_kernel(emb: &[f32], res: &mut [f32], ne: u32, hc: u32) {
    let i = ABSOLUTE_POS;
    if i < (ne * hc) as usize {
        res[i] = emb[i % ne as usize];
    }
}

/// [`ple_a_kernel`] for a batch: a cube a (stream, token), every array one row a token.
#[cube(launch)]
fn ple_a_rows_kernel(key: &[f32], value: &[f32], res: &[f32], nk: &[f32], nq: &[f32], nc: &[f32], gated: &mut [f32], normalized: &mut [f32], ne: u32, eps: f32) {
    let mut sm = Shared::<[f32]>::new_slice(256usize);
    let s = CUBE_POS_X as usize;
    let n = ne as usize;
    let tok = CUBE_POS_Y as usize;
    let at = tok * CUBE_COUNT_X as usize * n + s * n;
    let o = s * n;
    let mut kk = 0.0f32;
    let mut qq = 0.0f32;
    let mut e = UNIT_POS as usize;
    while e < n {
        kk += key[at + e] * key[at + e];
        qq += res[at + e] * res[at + e];
        e += 256usize;
    }
    let kt = cube_sum256(&mut sm, kk);
    let qt = cube_sum256(&mut sm, qq);
    let kr = 1.0f32 / Sqrt::sqrt(kt / (n as f32) + eps);
    let qr = 1.0f32 / Sqrt::sqrt(qt / (n as f32) + eps);
    let mut dd = 0.0f32;
    let mut e = UNIT_POS as usize;
    while e < n {
        dd += (key[at + e] * kr * nk[o + e]) * (res[at + e] * qr * nq[o + e]);
        e += 256usize;
    }
    let d = cube_sum256(&mut sm, dd) / Sqrt::sqrt(n as f32);
    let mut mag = Abs::abs(d);
    if mag < 1.0e-6f32 {
        mag = 1.0e-6f32;
    }
    mag = Sqrt::sqrt(mag);
    let mut sg = 0.0f32;
    if d > 0.0f32 {
        sg = 1.0f32;
    }
    if d < 0.0f32 {
        sg = -1.0f32;
    }
    let gate = sigmoid_f(sg * mag);
    let mut gg = 0.0f32;
    let mut e = UNIT_POS as usize;
    while e < n {
        let g = value[tok * n + e] * gate;
        gated[at + e] = g;
        gg += g * g;
        e += 256usize;
    }
    let gt = cube_sum256(&mut sm, gg);
    let gr = 1.0f32 / Sqrt::sqrt(gt / (n as f32) + eps);
    let mut e = UNIT_POS as usize;
    while e < n {
        normalized[at + e] = gated[at + e] * gr * nc[o + e];
        e += 256usize;
    }
}

/// [`ple_b_kernel`] for a batch, a cube a (256 channels, token): a column the batch holds comes from `normalized`, an earlier one from the ring.
#[cube(launch)]
fn ple_b_rows_kernel(res: &mut [f32], gated: &[f32], normalized: &[f32], cw: &[f32], hist: &[f32], n: u32, t0: u32, kern: u32, dil: u32) {
    let ch = CUBE_POS_X as usize * 256usize + UNIT_POS as usize;
    let tok = CUBE_POS_Y as usize;
    let nh = ((kern - 1u32) * dil) as usize;
    let n = n as usize;
    if ch < n {
        let mut sum = 0.0f32;
        for k in 0..kern as usize {
            let back = (kern as usize - 1usize - k) * dil as usize;
            let mut xv = 0.0f32;
            if back <= tok {
                xv = normalized[(tok - back) * n + ch];
            } else {
                xv = hist[((t0 as usize + tok + nh - back) % nh) * n + ch];
            }
            sum += cw[ch * kern as usize + k] * xv;
        }
        let c = sum / (1.0f32 + Exp::exp(-sum));
        res[tok * n + ch] += gated[tok * n + ch] + c;
    }
}

/// The batch's last columns into the ring (after [`ple_b_rows_kernel`], which reads it as it was). Cube `(256 channels, how far from the end)`.
#[cube(launch)]
fn ple_ring_kernel(normalized: &[f32], hist: &mut [f32], n: u32, t0: u32, m: u32, nh: u32) {
    let ch = CUBE_POS_X as usize * 256usize + UNIT_POS as usize;
    let tok = (m - 1u32 - CUBE_POS_Y) as usize;
    if ch < n as usize {
        hist[((t0 as usize + tok) % nh as usize) * n as usize + ch] = normalized[tok * n as usize + ch];
    }
}

/// [`hc_init_kernel`] for a batch.
#[cube(launch)]
fn hc_init_rows_kernel(emb: &[f32], res: &mut [f32], ne: u32, hc: u32) {
    let i = CUBE_POS_X as usize * 256usize + UNIT_POS as usize;
    let tok = CUBE_POS_Y as usize;
    if i < (ne * hc) as usize {
        res[tok * (ne * hc) as usize + i] = emb[tok * ne as usize + i % ne as usize];
    }
}

/// PLE, first half, one cube of 256 per stream `s`: `gated[s] = value * gate_s` with
/// `gate_s = sigmoid(sgn(d) sqrt(max(|d|, 1e-6)))`, `d = (rms(key_s) * nk_s) . (rms(res_s) * nq_s) / sqrt(ne)`, and
/// `normalized[s] = rms(gated[s]) * nc_s`.
#[cube(launch)]
fn ple_a_kernel(key: &[f32], value: &[f32], res: &[f32], nk: &[f32], nq: &[f32], nc: &[f32], gated: &mut [f32], normalized: &mut [f32], ne: u32, eps: f32) {
    let mut sm = Shared::<[f32]>::new_slice(256usize);
    let s = CUBE_POS_X as usize;
    let n = ne as usize;
    let o = s * n;
    let mut kk = 0.0f32;
    let mut qq = 0.0f32;
    let mut e = UNIT_POS as usize;
    while e < n {
        kk += key[o + e] * key[o + e];
        qq += res[o + e] * res[o + e];
        e += 256usize;
    }
    let kt = cube_sum256(&mut sm, kk);
    let qt = cube_sum256(&mut sm, qq);
    let kr = 1.0f32 / Sqrt::sqrt(kt / (n as f32) + eps);
    let qr = 1.0f32 / Sqrt::sqrt(qt / (n as f32) + eps);
    let mut dd = 0.0f32;
    let mut e = UNIT_POS as usize;
    while e < n {
        dd += (key[o + e] * kr * nk[o + e]) * (res[o + e] * qr * nq[o + e]);
        e += 256usize;
    }
    let d = cube_sum256(&mut sm, dd) / Sqrt::sqrt(n as f32);
    let mut mag = Abs::abs(d);
    if mag < 1.0e-6f32 {
        mag = 1.0e-6f32;
    }
    mag = Sqrt::sqrt(mag);
    let mut sg = 0.0f32;
    if d > 0.0f32 {
        sg = 1.0f32;
    }
    if d < 0.0f32 {
        sg = -1.0f32;
    }
    let gate = sigmoid_f(sg * mag);
    let mut gg = 0.0f32;
    let mut e = UNIT_POS as usize;
    while e < n {
        let g = value[e] * gate;
        gated[o + e] = g;
        gg += g * g;
        e += 256usize;
    }
    let gt = cube_sum256(&mut sm, gg);
    let gr = 1.0f32 / Sqrt::sqrt(gt / (n as f32) + eps);
    let mut e = UNIT_POS as usize;
    while e < n {
        normalized[o + e] = gated[o + e] * gr * nc[o + e];
        e += 256usize;
    }
}

/// PLE, second half, one unit per channel of `hc_dim`: the dilated depthwise causal conv over tokens with a 9-column ring `hist`
/// (column of token `t` at `t % 9`), then `res += gated + silu(conv)`.
#[cube(launch)]
fn ple_b_kernel(res: &mut [f32], gated: &[f32], normalized: &[f32], cw: &[f32], hist: &mut [f32], n: u32, t: u32, kern: u32, dil: u32) {
    let ch = ABSOLUTE_POS;
    let nh = ((kern - 1u32) * dil + 1u32 - 1u32) as usize; // columns kept: (kern-1)*dil
    if ch < n as usize {
        let mut sum = 0.0f32;
        for k in 0..kern as usize {
            let back = (kern as usize - 1usize - k) * dil as usize;
            let mut xv = normalized[ch];
            if back > 0usize {
                let slot = (t as usize + nh - back % nh) % nh;
                xv = hist[slot * n as usize + ch];
            }
            sum += cw[ch * kern as usize + k] * xv;
        }
        let slot = t as usize % nh;
        hist[slot * n as usize + ch] = normalized[ch];
        let c = sum / (1.0f32 + Exp::exp(-sum));
        res[ch] += gated[ch] + c;
    }
}

type V4F = Vector<f32, Const<4>>;

// The batch steps between the matrix products touch every number of the four residual streams (8192 a token) several times a layer. These forms take
// four numbers a unit, have the sizes as constants (no 64-bit divisions by a run-time number) and clamp no index: the launchers check the lengths.
// The same sums in the same order as the plain forms above.

/// `rms_rows_kernel`, a cube of 64 units a row.
#[cube(launch_unchecked)]
fn rms_rows4_kernel(x: &[V4F], w: &[V4F], out: &mut [V4F], eps: f32, #[comptime] n: usize, #[comptime] w_stride: usize, #[comptime] w_rows: usize) {
    let mut sm = Shared::<[V4F]>::new_slice(64usize);
    let row = CUBE_POS_X as usize;
    let u = UNIT_POS as usize;
    let nn = comptime!(n / 4usize);
    let mut ss = V4F::new(0.0f32);
    let mut e = u;
    while e < nn {
        let v = x[row * nn + e];
        ss += v * v;
        e += 64usize;
    }
    sm[u] = ss;
    sync_cube();
    let mut st = 32usize;
    while st > 0usize {
        if u < st {
            sm[u] = sm[u] + sm[u + st];
        }
        sync_cube();
        st = st / 2usize;
    }
    let t = sm[0usize];
    let tot = (t.extract(0usize) + t.extract(2usize)) + (t.extract(1usize) + t.extract(3usize));
    let r = V4F::new(1.0f32 / Sqrt::sqrt(tot / (n as f32) + eps));
    let wb = (row % w_rows) * comptime!(w_stride / 4usize);
    let mut e = u;
    while e < nn {
        out[row * nn + e] = x[row * nn + e] * r * w[wb + e];
        e += 64usize;
    }
}

#[cube]
fn sigmoid4(x: V4F) -> V4F {
    V4F::new(1.0f32) / (V4F::new(1.0f32) + Exp::exp(-x))
}

/// `b_hc_mix_kernel`.
#[cube(launch_unchecked)]
fn b_hc_mix4_kernel(xn: &[V4F], gate: &[V4F], mixed: &mut [V4F], inv: f32, n: u32, #[comptime] ne: usize, #[comptime] hc: usize) {
    let i = ABSOLUTE_POS;
    let q = comptime!(ne / 4usize);
    if i < n as usize * q {
        let o = (i / q) * comptime!(hc * ne / 4usize) + i % q;
        let mut acc = V4F::new(0.0f32);
        #[unroll]
        for s in 0..hc {
            acc += xn[o + s * q] * sigmoid4(gate[o + s * q]);
        }
        mixed[i] = acc * V4F::new(inv);
    }
}

#[cube]
fn halves(a: V4F, b: V4F) -> Vector<u32, Const<4>> {
    let mut v = Vector::<u32, Const<4>>::new(u32::reinterpret(crate::qsa_half::pair(a.extract(0usize), a.extract(1usize))));
    v.insert(1usize, u32::reinterpret(crate::qsa_half::pair(a.extract(2usize), a.extract(3usize))));
    v.insert(2usize, u32::reinterpret(crate::qsa_half::pair(b.extract(0usize), b.extract(1usize))));
    v.insert(3usize, u32::reinterpret(crate::qsa_half::pair(b.extract(2usize), b.extract(3usize))));
    v
}

/// `rms_rows4_kernel` with the result in half precision, eight numbers a word: what [`crate::iqgemm::iq_gemm_ready`] takes.
#[cube(launch_unchecked)]
fn rms_rows_half_kernel(x: &[V4F], w: &[V4F], out: &mut [Vector<u32, Const<4>>], eps: f32, #[comptime] n: usize, #[comptime] w_stride: usize, #[comptime] w_rows: usize) {
    let mut sm = Shared::<[V4F]>::new_slice(64usize);
    let row = CUBE_POS_X as usize;
    let u = UNIT_POS as usize;
    let nn = comptime!(n / 8usize);
    let xb = row * comptime!(n / 4usize);
    let mut ss = V4F::new(0.0f32);
    let mut e = u;
    while e < nn {
        let (a, b) = (x[xb + 2usize * e], x[xb + 2usize * e + 1usize]);
        ss += a * a;
        ss += b * b;
        e += 64usize;
    }
    sm[u] = ss;
    sync_cube();
    let mut st = 32usize;
    while st > 0usize {
        if u < st {
            sm[u] = sm[u] + sm[u + st];
        }
        sync_cube();
        st = st / 2usize;
    }
    let t = sm[0usize];
    let tot = (t.extract(0usize) + t.extract(2usize)) + (t.extract(1usize) + t.extract(3usize));
    let r = V4F::new(1.0f32 / Sqrt::sqrt(tot / (n as f32) + eps));
    let wb = (row % w_rows) * comptime!(w_stride / 4usize);
    let mut e = u;
    while e < nn {
        out[row * nn + e] = halves(x[xb + 2usize * e] * r * w[wb + 2usize * e], x[xb + 2usize * e + 1usize] * r * w[wb + 2usize * e + 1usize]);
        e += 64usize;
    }
}

/// `b_hc_mix_kernel` from half-precision `xn`; the result as f32 and, for the products that follow, as f16.
#[cube(launch_unchecked)]
fn b_hc_mix_half_kernel(xn: &[Vector<u32, Const<4>>], gate: &[V4F], mixed: &mut [V4F], mixed_h: &mut [Vector<u32, Const<4>>], inv: f32, n: u32, #[comptime] ne: usize, #[comptime] hc: usize) {
    let i = ABSOLUTE_POS;
    let q = comptime!(ne / 8usize);
    if i < n as usize * q {
        let o = (i / q) * comptime!(hc * ne / 8usize) + i % q;
        let mut a = V4F::new(0.0f32);
        let mut b = V4F::new(0.0f32);
        #[unroll]
        for s in 0..hc {
            let v = xn[o + s * q];
            let x = Vector::<f32, Const<2>>::cast_from(Vector::<half::f16, Const<2>>::reinterpret(v.extract(0usize)));
            let y = Vector::<f32, Const<2>>::cast_from(Vector::<half::f16, Const<2>>::reinterpret(v.extract(1usize)));
            let mut f = V4F::new(x.extract(0usize));
            f.insert(1usize, x.extract(1usize));
            f.insert(2usize, y.extract(0usize));
            f.insert(3usize, y.extract(1usize));
            a += f * sigmoid4(gate[2usize * (o + s * q)]);
            let x = Vector::<f32, Const<2>>::cast_from(Vector::<half::f16, Const<2>>::reinterpret(v.extract(2usize)));
            let y = Vector::<f32, Const<2>>::cast_from(Vector::<half::f16, Const<2>>::reinterpret(v.extract(3usize)));
            let mut f = V4F::new(x.extract(0usize));
            f.insert(1usize, x.extract(1usize));
            f.insert(2usize, y.extract(0usize));
            f.insert(3usize, y.extract(1usize));
            b += f * sigmoid4(gate[2usize * (o + s * q) + 1usize]);
        }
        let (a, b) = (a * V4F::new(inv), b * V4F::new(inv));
        mixed[2usize * i] = a;
        mixed[2usize * i + 1usize] = b;
        mixed_h[i] = halves(a, b);
    }
}

/// `b_hc_combine_kernel`.
#[cube(launch_unchecked)]
fn b_hc_combine4_kernel(res: &mut [V4F], block: &[V4F], inject: &[f32], inv: f32, n: u32, inj_off: u32, #[comptime] ne: usize, #[comptime] hc: usize, #[comptime] inj_stride: usize, #[comptime] blk_stride: usize) {
    let i = ABSOLUTE_POS;
    let per = comptime!(ne * hc / 4usize);
    if i < n as usize * per {
        let t = i / per;
        let r = i % per;
        let s = r / comptime!(ne / 4usize);
        let e = r % comptime!(ne / 4usize);
        let f = sigmoid_f(inject[inj_off as usize + t * inj_stride + s] * inv);
        res[i] += block[t * comptime!(blk_stride / 4usize) + e] * V4F::new(2.0f32) * V4F::new(f);
    }
}

/// `b_silu_gu_kernel`.
#[cube(launch_unchecked)]
fn b_silu_gu4_kernel(gu: &[V4F], out: &mut [V4F], n: u32, #[comptime] ff: usize, #[comptime] kk: usize, #[comptime] s_in: usize, #[comptime] s_out: usize) {
    let i = ABSOLUTE_POS;
    let per = comptime!(kk * ff / 4usize);
    let q = comptime!(ff / 4usize);
    if i < n as usize * per {
        let t = i / per;
        let j = i % per;
        let o = t * comptime!(s_in / 4usize) + (j / q) * comptime!(2usize * ff / 4usize) + j % q;
        let a = gu[o];
        out[t * comptime!(s_out / 4usize) + j] = a / (V4F::new(1.0f32) + Exp::exp(-a)) * gu[o + q];
    }
}

/// `b_moe_combine_kernel`.
#[cube(launch_unchecked)]
fn b_moe_combine4_kernel(down: &[V4F], weights: &[f32], shared: &[V4F], sgate: &[f32], out: &mut [V4F], n: u32, sg_off: u32, #[comptime] ne: usize, #[comptime] k: usize, #[comptime] w_stride: usize, #[comptime] d_stride: usize, #[comptime] sh_stride: usize, #[comptime] sg_stride: usize) {
    let i = ABSOLUTE_POS;
    let q = comptime!(ne / 4usize);
    if i < n as usize * q {
        let t = i / q;
        let e = i % q;
        let mut acc = V4F::new(0.0f32);
        let db = t * comptime!(d_stride / 4usize) + e;
        #[unroll]
        for r in 0..k {
            acc += V4F::new(weights[t * w_stride + r]) * down[db + r * q];
        }
        acc += V4F::new(sigmoid_f(sgate[t * sg_stride + sg_off as usize])) * shared[t * comptime!(sh_stride / 4usize) + e];
        out[i] = acc;
    }
}

/// Whether the four-wide forms can run: sizes and strides in whole fours, buffers that start on 16 bytes. `LB_Q4_WIDE=0`: never.
fn by4(sizes: &[usize], bufs: &[&Handle]) -> bool {
    static W: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *W.get_or_init(|| std::env::var("LB_Q4_WIDE").map_or(true, |v| v != "0")) && sizes.iter().all(|v| v % 4 == 0) && bufs.iter().all(|h| h.offset_start.unwrap_or(0) % 16 == 0)
}

fn blocks(n: usize) -> CubeCount {
    CubeCount::Static(n.div_ceil(256).max(1) as u32, 1, 1)
}

impl Gpu {
    /// The portable delta-net of qwen4exp for one token (see [`dn_conv_kernel`]); `st` = `[3][ch]` conv state, `s` = `[nv][128][128]`,
    /// `conv` = scratch `[ch]`, result `[nv*128]` into `out`.
    #[allow(clippy::too_many_arguments)]
    pub fn q4_delta_net_simple(&self, qkv: &Handle, z: &Handle, ba: &Handle, cw: &Handle, dt: &Handle, a: &Handle, nw: &Handle, st: &Handle, s: &Handle, conv: &Handle, out: &Handle, ch: usize, nk: usize, nv: usize, eps: f32) {
        unsafe {
            dn_conv_kernel::launch(&self.client, blocks(ch), CubeDim::new_1d(256), BufferArg::from_raw_parts(qkv.clone(), ch), BufferArg::from_raw_parts(cw.clone(), ch * 4), BufferArg::from_raw_parts(st.clone(), 3 * ch), BufferArg::from_raw_parts(conv.clone(), ch), ch as u32);
            self.tr("dn_conv", 0);
            dn_head_kernel::launch(&self.client, CubeCount::Static(nv as u32, 1, 1), CubeDim::new_1d(128), BufferArg::from_raw_parts(conv.clone(), ch), BufferArg::from_raw_parts(z.clone(), nv * 128), BufferArg::from_raw_parts(ba.clone(), 2 * nv), BufferArg::from_raw_parts(a.clone(), nv), BufferArg::from_raw_parts(dt.clone(), nv), BufferArg::from_raw_parts(nw.clone(), 128), BufferArg::from_raw_parts(s.clone(), nv * 128 * 128), BufferArg::from_raw_parts(out.clone(), nv * 128), nk as u32, nv as u32, eps);
            self.tr("dn_head", 0);
        }
    }
    pub fn q4_rms_rows(&self, x: &Handle, w: &Handle, out: &Handle, rows: usize, n: usize, w_len: usize, w_stride: usize, eps: f32) {
        self.q4_rms_rows_b(x, w, out, rows, n, w_len, w_stride, rows, eps)
    }
    /// `rows` rows, row `r` scaled by gamma row `r % w_rows` (a batch of tokens x `w_rows` streams).
    #[allow(clippy::too_many_arguments)]
    pub fn q4_rms_rows_b(&self, x: &Handle, w: &Handle, out: &Handle, rows: usize, n: usize, w_len: usize, w_stride: usize, w_rows: usize, eps: f32) {
        if by4(&[n, w_stride], &[x, w, out]) && w_len >= (w_rows - 1) * w_stride + n {
            unsafe {
                rms_rows4_kernel::launch_unchecked(&self.client, CubeCount::Static(rows as u32, 1, 1), CubeDim::new_1d(64), BufferArg::from_raw_parts(x.clone(), rows * n / 4), BufferArg::from_raw_parts(w.clone(), w_len / 4), BufferArg::from_raw_parts(out.clone(), rows * n / 4), eps, n, w_stride, w_rows);
            }
            self.tr("rms_rows", 0);
            return;
        }
        unsafe {
            rms_rows_kernel::launch(&self.client, CubeCount::Static(rows as u32, 1, 1), CubeDim::new_1d(256), BufferArg::from_raw_parts(x.clone(), rows * n), BufferArg::from_raw_parts(w.clone(), w_len), BufferArg::from_raw_parts(out.clone(), rows * n), n as u32, w_stride as u32, w_rows as u32, eps);
            self.tr("rms_rows", 0);
        }
    }

    /// Whether the half-precision forms of the hyper-connection steps run for these sizes.
    pub fn hc_half_ok(&self, ne: usize) -> bool {
        self.half_read() && self.half_skip & 32 == 0 && ne % 64 == 0 && by4(&[ne], &[])
    }

    /// [`Self::q4_rms_rows_b`] into f16 rows. `x` `[rows][n]`, `w` `[w_rows][w_stride]`.
    pub fn hc_rms_half(&self, x: &Handle, w: &Handle, out: &Handle, rows: usize, n: usize, w_stride: usize, w_rows: usize, eps: f32) {
        unsafe {
            rms_rows_half_kernel::launch_unchecked(&self.client, CubeCount::Static(rows as u32, 1, 1), CubeDim::new_1d(64), BufferArg::from_raw_parts(x.clone(), rows * n / 4), BufferArg::from_raw_parts(w.clone(), ((w_rows - 1) * w_stride + n) / 4), BufferArg::from_raw_parts(out.clone(), rows * n / 8), eps, n, w_stride, w_rows);
        }
        self.tr("rms_rows", 0);
    }

    /// [`Self::q4_b_hc_mix`] from f16 rows; `mixed` in f32 and `mixed_h` in f16.
    pub fn hc_mix_half(&self, xn: &Handle, gate: &Handle, mixed: &Handle, mixed_h: &Handle, ne: usize, hc: usize, n: usize) {
        unsafe {
            b_hc_mix_half_kernel::launch_unchecked(&self.client, blocks(ne * n / 8), CubeDim::new_1d(256), BufferArg::from_raw_parts(xn.clone(), ne * hc * n / 8), BufferArg::from_raw_parts(gate.clone(), ne * hc * n / 4), BufferArg::from_raw_parts(mixed.clone(), ne * n / 4), BufferArg::from_raw_parts(mixed_h.clone(), ne * n / 8), 1.0 / hc as f32, n as u32, ne, hc);
        }
        self.tr("b_hc_mix", 0);
    }

    pub fn q4_b_hc_mix(&self, xn: &Handle, gate: &Handle, mixed: &Handle, ne: usize, hc: usize, n: usize) {
        if by4(&[ne], &[xn, gate, mixed]) {
            let l = ne * hc * n / 4;
            unsafe {
                b_hc_mix4_kernel::launch_unchecked(&self.client, blocks(ne * n / 4), CubeDim::new_1d(256), BufferArg::from_raw_parts(xn.clone(), l), BufferArg::from_raw_parts(gate.clone(), l), BufferArg::from_raw_parts(mixed.clone(), ne * n / 4), 1.0 / hc as f32, n as u32, ne, hc);
            }
            self.tr("b_hc_mix", 0);
            return;
        }
        unsafe {
            b_hc_mix_kernel::launch(&self.client, blocks(ne * n), CubeDim::new_1d(256), BufferArg::from_raw_parts(xn.clone(), ne * hc * n), BufferArg::from_raw_parts(gate.clone(), ne * hc * n), BufferArg::from_raw_parts(mixed.clone(), ne * n), ne as u32, hc as u32, 1.0 / hc as f32, n as u32);
            self.tr("b_hc_mix", 0);
        }
    }
    #[allow(clippy::too_many_arguments)]
    pub fn q4_b_hc_combine(&self, res: &Handle, block: &Handle, blk_len: usize, inject: &Handle, inj_len: usize, ne: usize, hc: usize, n: usize, inj_off: usize, inj_stride: usize, blk_stride: usize) {
        if by4(&[ne, blk_stride], &[res, block]) && blk_len >= (n - 1) * blk_stride + ne && inj_len >= inj_off + (n - 1) * inj_stride + hc {
            unsafe {
                b_hc_combine4_kernel::launch_unchecked(&self.client, blocks(ne * hc * n / 4), CubeDim::new_1d(256), BufferArg::from_raw_parts(res.clone(), ne * hc * n / 4), BufferArg::from_raw_parts(block.clone(), blk_len / 4), BufferArg::from_raw_parts(inject.clone(), inj_len), 1.0 / hc as f32, n as u32, inj_off as u32, ne, hc, inj_stride, blk_stride);
            }
            self.tr("b_hc_combine", 0);
            return;
        }
        unsafe {
            b_hc_combine_kernel::launch(&self.client, blocks(ne * hc * n), CubeDim::new_1d(256), BufferArg::from_raw_parts(res.clone(), ne * hc * n), BufferArg::from_raw_parts(block.clone(), blk_len), BufferArg::from_raw_parts(inject.clone(), inj_len), ne as u32, hc as u32, 1.0 / hc as f32, n as u32, inj_off as u32, inj_stride as u32, blk_stride as u32);
            self.tr("b_hc_combine", 0);
        }
    }
    #[allow(clippy::too_many_arguments)]
    pub fn q4_b_silu_gu(&self, gu: &Handle, gu_len: usize, out: &Handle, out_len: usize, ff: usize, kk: usize, s_in: usize, s_out: usize, n: usize) {
        if by4(&[ff, s_in, s_out], &[gu, out]) && gu_len >= (n - 1) * s_in + 2 * kk * ff && out_len >= (n - 1) * s_out + kk * ff {
            unsafe {
                b_silu_gu4_kernel::launch_unchecked(&self.client, blocks(ff * kk * n / 4), CubeDim::new_1d(256), BufferArg::from_raw_parts(gu.clone(), gu_len / 4), BufferArg::from_raw_parts(out.clone(), out_len / 4), n as u32, ff, kk, s_in, s_out);
            }
            self.tr("b_silu_gu", 0);
            return;
        }
        unsafe {
            b_silu_gu_kernel::launch(&self.client, blocks(ff * kk * n), CubeDim::new_1d(256), BufferArg::from_raw_parts(gu.clone(), gu_len), BufferArg::from_raw_parts(out.clone(), out_len), ff as u32, kk as u32, s_in as u32, s_out as u32, n as u32);
            self.tr("b_silu_gu", 0);
        }
    }
    #[allow(clippy::too_many_arguments)]
    pub fn q4_b_moe_combine(&self, down: &Handle, d_len: usize, weights: &Handle, w_len: usize, shared: &Handle, sh_len: usize, sgate: &Handle, sg_len: usize, out: &Handle, ne: usize, k: usize, n: usize, w_stride: usize, d_stride: usize, sh_stride: usize, sg_stride: usize, sg_off: usize) {
        if by4(&[ne, d_stride, sh_stride], &[down, shared, out])
            && d_len >= (n - 1) * d_stride + k * ne && w_len >= (n - 1) * w_stride + k && sh_len >= (n - 1) * sh_stride + ne && sg_len >= (n - 1) * sg_stride + sg_off + 1
        {
            unsafe {
                b_moe_combine4_kernel::launch_unchecked(&self.client, blocks(ne * n / 4), CubeDim::new_1d(256), BufferArg::from_raw_parts(down.clone(), d_len / 4), BufferArg::from_raw_parts(weights.clone(), w_len), BufferArg::from_raw_parts(shared.clone(), sh_len / 4), BufferArg::from_raw_parts(sgate.clone(), sg_len), BufferArg::from_raw_parts(out.clone(), ne * n / 4), n as u32, sg_off as u32, ne, k, w_stride, d_stride, sh_stride, sg_stride);
            }
            self.tr("b_moe_combine", 0);
            return;
        }
        unsafe {
            b_moe_combine_kernel::launch(&self.client, blocks(ne * n), CubeDim::new_1d(256), BufferArg::from_raw_parts(down.clone(), d_len), BufferArg::from_raw_parts(weights.clone(), w_len), BufferArg::from_raw_parts(shared.clone(), sh_len), BufferArg::from_raw_parts(sgate.clone(), sg_len), BufferArg::from_raw_parts(out.clone(), ne * n), ne as u32, k as u32, n as u32, w_stride as u32, d_stride as u32, sh_stride as u32, sg_stride as u32, sg_off as u32);
            self.tr("b_moe_combine", 0);
        }
    }
    pub fn q4_mtp_cat(&self, en: &Handle, hn: &Handle, out: &Handle, ne: usize, hc: usize, n: usize) {
        unsafe {
            b_mtp_cat_kernel::launch(&self.client, blocks(n * hc * 2 * ne), CubeDim::new_1d(256), BufferArg::from_raw_parts(en.clone(), n * ne), BufferArg::from_raw_parts(hn.clone(), n * hc * ne), BufferArg::from_raw_parts(out.clone(), n * hc * 2 * ne), ne as u32, hc as u32, n as u32);
            self.tr("b_mtp_cat", 0);
        }
    }
    pub fn q4_silu_scale(&self, v: &Handle, n: usize, scale: f32) {
        unsafe {
            silu_scale_kernel::launch(&self.client, blocks(n), CubeDim::new_1d(256), BufferArg::from_raw_parts(v.clone(), n), n as u32, scale);
            self.tr("silu_scale", 0);
        }
    }
    pub fn q4_silu_mul_gu(&self, gu: &Handle, out: &Handle, ff: usize, kk: usize) {
        let n = ff * kk;
        unsafe {
            silu_mul_gu_kernel::launch(&self.client, blocks(n), CubeDim::new_1d(256), BufferArg::from_raw_parts(gu.clone(), 2 * n), BufferArg::from_raw_parts(out.clone(), n), ff as u32, n as u32);
            self.tr("silu_mul_gu", 0);
        }
    }
    pub fn q4_silu_mul(&self, g: &Handle, u: &Handle, out: &Handle, n: usize) {
        unsafe {
            silu_mul_kernel::launch(&self.client, blocks(n), CubeDim::new_1d(256), BufferArg::from_raw_parts(g.clone(), n), BufferArg::from_raw_parts(u.clone(), n), BufferArg::from_raw_parts(out.clone(), n), n as u32);
            self.tr("silu_mul", 0);
        }
    }
    pub fn q4_hc_mix(&self, xn: &Handle, gate: &Handle, mixed: &Handle, ne: usize, hc: usize) {
        unsafe {
            hc_mix_kernel::launch(&self.client, blocks(ne), CubeDim::new_1d(256), BufferArg::from_raw_parts(xn.clone(), ne * hc), BufferArg::from_raw_parts(gate.clone(), ne * hc), BufferArg::from_raw_parts(mixed.clone(), ne), ne as u32, hc as u32, 1.0 / hc as f32);
            self.tr("hc_mix", 0);
        }
    }
    pub fn q4_hc_combine(&self, res: &Handle, block: &Handle, inject: &Handle, ne: usize, hc: usize) {
        unsafe {
            hc_combine_kernel::launch(&self.client, blocks(ne * hc), CubeDim::new_1d(256), BufferArg::from_raw_parts(res.clone(), ne * hc), BufferArg::from_raw_parts(block.clone(), ne), BufferArg::from_raw_parts(inject.clone(), hc), ne as u32, hc as u32, 1.0 / hc as f32);
            self.tr("hc_combine", 0);
        }
    }
    pub fn q4_copy(&self, src: &Handle, dst: &Handle, n: usize, dst_len: usize, o: usize) {
        unsafe {
            copy_kernel::launch(&self.client, blocks(n), CubeDim::new_1d(256), BufferArg::from_raw_parts(src.clone(), n), BufferArg::from_raw_parts(dst.clone(), dst_len), n as u32, o as u32);
            self.tr("copy", 0);
        }
    }
    pub fn q4_hc_init(&self, emb: &Handle, res: &Handle, ne: usize, hc: usize) {
        unsafe {
            hc_init_kernel::launch(&self.client, blocks(ne * hc), CubeDim::new_1d(256), BufferArg::from_raw_parts(emb.clone(), ne), BufferArg::from_raw_parts(res.clone(), ne * hc), ne as u32, hc as u32);
            self.tr("hc_init", 0);
        }
    }
    #[allow(clippy::too_many_arguments)]
    pub fn q4_ple_a(&self, key: &Handle, value: &Handle, res: &Handle, nk: &Handle, nq: &Handle, nc: &Handle, gated: &Handle, normalized: &Handle, ne: usize, hc: usize, eps: f32) {
        let hcd = ne * hc;
        unsafe {
            ple_a_kernel::launch(&self.client, CubeCount::Static(hc as u32, 1, 1), CubeDim::new_1d(256), BufferArg::from_raw_parts(key.clone(), hcd), BufferArg::from_raw_parts(value.clone(), ne), BufferArg::from_raw_parts(res.clone(), hcd), BufferArg::from_raw_parts(nk.clone(), hcd), BufferArg::from_raw_parts(nq.clone(), hcd), BufferArg::from_raw_parts(nc.clone(), hcd), BufferArg::from_raw_parts(gated.clone(), hcd), BufferArg::from_raw_parts(normalized.clone(), hcd), ne as u32, eps);
            self.tr("ple_a", 0);
        }
    }
    #[allow(clippy::too_many_arguments)]
    pub fn q4_ple_b(&self, res: &Handle, gated: &Handle, normalized: &Handle, cw: &Handle, hist: &Handle, hcd: usize, t: usize, kern: usize, dil: usize) {
        let nh = (kern - 1) * dil;
        unsafe {
            ple_b_kernel::launch(&self.client, blocks(hcd), CubeDim::new_1d(256), BufferArg::from_raw_parts(res.clone(), hcd), BufferArg::from_raw_parts(gated.clone(), hcd), BufferArg::from_raw_parts(normalized.clone(), hcd), BufferArg::from_raw_parts(cw.clone(), hcd * kern), BufferArg::from_raw_parts(hist.clone(), nh * hcd), hcd as u32, t as u32, kern as u32, dil as u32);
            self.tr("ple_b", 0);
        }
    }
    /// The n-gram step of a whole batch at positions `t0 ..`: every array one row a token, `hist` the ring of the tokens before.
    #[allow(clippy::too_many_arguments)]
    pub fn q4_ple_rows(&self, key: &Handle, value: &Handle, res: &Handle, (nk, nq, nc): (&Handle, &Handle, &Handle), gated: &Handle, normalized: &Handle, cw: &Handle, hist: &Handle, (ne, hc): (usize, usize), t0: usize, m: usize, kern: usize, dil: usize, eps: f32) {
        let hcd = ne * hc;
        let nh = (kern - 1) * dil;
        let b = |h: &Handle, n: usize| unsafe { BufferArg::from_raw_parts(h.clone(), n) };
        let rows = |m: usize| CubeCount::Static(hcd.div_ceil(256) as u32, m as u32, 1);
        let d = CubeDim::new_1d(256);
        unsafe {
            ple_a_rows_kernel::launch(&self.client, CubeCount::Static(hc as u32, m as u32, 1), d, b(key, m * hcd), b(value, m * ne), b(res, m * hcd), b(nk, hcd), b(nq, hcd), b(nc, hcd), b(gated, m * hcd), b(normalized, m * hcd), ne as u32, eps);
            self.tr("ple_a_rows", 0);
            ple_b_rows_kernel::launch(&self.client, rows(m), d, b(res, m * hcd), b(gated, m * hcd), b(normalized, m * hcd), b(cw, hcd * kern), b(hist, nh * hcd), hcd as u32, t0 as u32, kern as u32, dil as u32);
            self.tr("ple_b_rows", 0);
            ple_ring_kernel::launch(&self.client, rows(m.min(nh)), d, b(normalized, m * hcd), b(hist, nh * hcd), hcd as u32, t0 as u32, m as u32, nh as u32);
            self.tr("ple_ring", 0);
        }
    }
    /// The streams of a batch from its embeddings.
    pub fn q4_hc_init_rows(&self, emb: &Handle, res: &Handle, ne: usize, hc: usize, m: usize) {
        unsafe {
            hc_init_rows_kernel::launch(&self.client, CubeCount::Static((ne * hc).div_ceil(256) as u32, m as u32, 1), CubeDim::new_1d(256), BufferArg::from_raw_parts(emb.clone(), m * ne), BufferArg::from_raw_parts(res.clone(), m * ne * hc), ne as u32, hc as u32);
            self.tr("hc_init_rows", 0);
        }
    }
}

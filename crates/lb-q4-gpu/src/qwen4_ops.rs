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
fn rms_rows_kernel(x: &[f32], w: &[f32], out: &mut [f32], n: u32, w_stride: u32, eps: f32) {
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
        out[row * nn + e] = x[row * nn + e] * r * w[row * w_stride as usize + e];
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
            dn_head_kernel::launch(&self.client, CubeCount::Static(nv as u32, 1, 1), CubeDim::new_1d(128), BufferArg::from_raw_parts(conv.clone(), ch), BufferArg::from_raw_parts(z.clone(), nv * 128), BufferArg::from_raw_parts(ba.clone(), 2 * nv), BufferArg::from_raw_parts(a.clone(), nv), BufferArg::from_raw_parts(dt.clone(), nv), BufferArg::from_raw_parts(nw.clone(), 128), BufferArg::from_raw_parts(s.clone(), nv * 128 * 128), BufferArg::from_raw_parts(out.clone(), nv * 128), nk as u32, nv as u32, eps);
        }
    }
    pub fn q4_rms_rows(&self, x: &Handle, w: &Handle, out: &Handle, rows: usize, n: usize, w_len: usize, w_stride: usize, eps: f32) {
        unsafe {
            rms_rows_kernel::launch(&self.client, CubeCount::Static(rows as u32, 1, 1), CubeDim::new_1d(256), BufferArg::from_raw_parts(x.clone(), rows * n), BufferArg::from_raw_parts(w.clone(), w_len), BufferArg::from_raw_parts(out.clone(), rows * n), n as u32, w_stride as u32, eps);
        }
    }
    pub fn q4_silu_scale(&self, v: &Handle, n: usize, scale: f32) {
        unsafe {
            silu_scale_kernel::launch(&self.client, blocks(n), CubeDim::new_1d(256), BufferArg::from_raw_parts(v.clone(), n), n as u32, scale);
        }
    }
    pub fn q4_silu_mul_gu(&self, gu: &Handle, out: &Handle, ff: usize, kk: usize) {
        let n = ff * kk;
        unsafe {
            silu_mul_gu_kernel::launch(&self.client, blocks(n), CubeDim::new_1d(256), BufferArg::from_raw_parts(gu.clone(), 2 * n), BufferArg::from_raw_parts(out.clone(), n), ff as u32, n as u32);
        }
    }
    pub fn q4_silu_mul(&self, g: &Handle, u: &Handle, out: &Handle, n: usize) {
        unsafe {
            silu_mul_kernel::launch(&self.client, blocks(n), CubeDim::new_1d(256), BufferArg::from_raw_parts(g.clone(), n), BufferArg::from_raw_parts(u.clone(), n), BufferArg::from_raw_parts(out.clone(), n), n as u32);
        }
    }
    pub fn q4_hc_mix(&self, xn: &Handle, gate: &Handle, mixed: &Handle, ne: usize, hc: usize) {
        unsafe {
            hc_mix_kernel::launch(&self.client, blocks(ne), CubeDim::new_1d(256), BufferArg::from_raw_parts(xn.clone(), ne * hc), BufferArg::from_raw_parts(gate.clone(), ne * hc), BufferArg::from_raw_parts(mixed.clone(), ne), ne as u32, hc as u32, 1.0 / hc as f32);
        }
    }
    pub fn q4_hc_combine(&self, res: &Handle, block: &Handle, inject: &Handle, ne: usize, hc: usize) {
        unsafe {
            hc_combine_kernel::launch(&self.client, blocks(ne * hc), CubeDim::new_1d(256), BufferArg::from_raw_parts(res.clone(), ne * hc), BufferArg::from_raw_parts(block.clone(), ne), BufferArg::from_raw_parts(inject.clone(), hc), ne as u32, hc as u32, 1.0 / hc as f32);
        }
    }
    pub fn q4_copy(&self, src: &Handle, dst: &Handle, n: usize, dst_len: usize, o: usize) {
        unsafe {
            copy_kernel::launch(&self.client, blocks(n), CubeDim::new_1d(256), BufferArg::from_raw_parts(src.clone(), n), BufferArg::from_raw_parts(dst.clone(), dst_len), n as u32, o as u32);
        }
    }
    pub fn q4_hc_init(&self, emb: &Handle, res: &Handle, ne: usize, hc: usize) {
        unsafe {
            hc_init_kernel::launch(&self.client, blocks(ne * hc), CubeDim::new_1d(256), BufferArg::from_raw_parts(emb.clone(), ne), BufferArg::from_raw_parts(res.clone(), ne * hc), ne as u32, hc as u32);
        }
    }
    #[allow(clippy::too_many_arguments)]
    pub fn q4_ple_a(&self, key: &Handle, value: &Handle, res: &Handle, nk: &Handle, nq: &Handle, nc: &Handle, gated: &Handle, normalized: &Handle, ne: usize, hc: usize, eps: f32) {
        let hcd = ne * hc;
        unsafe {
            ple_a_kernel::launch(&self.client, CubeCount::Static(hc as u32, 1, 1), CubeDim::new_1d(256), BufferArg::from_raw_parts(key.clone(), hcd), BufferArg::from_raw_parts(value.clone(), ne), BufferArg::from_raw_parts(res.clone(), hcd), BufferArg::from_raw_parts(nk.clone(), hcd), BufferArg::from_raw_parts(nq.clone(), hcd), BufferArg::from_raw_parts(nc.clone(), hcd), BufferArg::from_raw_parts(gated.clone(), hcd), BufferArg::from_raw_parts(normalized.clone(), hcd), ne as u32, eps);
        }
    }
    #[allow(clippy::too_many_arguments)]
    pub fn q4_ple_b(&self, res: &Handle, gated: &Handle, normalized: &Handle, cw: &Handle, hist: &Handle, hcd: usize, t: usize, kern: usize, dil: usize) {
        let nh = (kern - 1) * dil;
        unsafe {
            ple_b_kernel::launch(&self.client, blocks(hcd), CubeDim::new_1d(256), BufferArg::from_raw_parts(res.clone(), hcd), BufferArg::from_raw_parts(gated.clone(), hcd), BufferArg::from_raw_parts(normalized.clone(), hcd), BufferArg::from_raw_parts(cw.clone(), hcd * kern), BufferArg::from_raw_parts(hist.clone(), nh * hcd), hcd as u32, t as u32, kern as u32, dil as u32);
        }
    }
}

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

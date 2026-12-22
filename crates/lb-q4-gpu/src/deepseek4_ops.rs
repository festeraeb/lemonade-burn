//! Device ops for DeepSeek V4.1 Flash (`deepseek41`), portable across wgpu (RADV/Mesa) and CUDA.
//!
//! All kernels operate on persistent caller-owned device buffers with no per-token allocations and no subgroup assumptions.
//! Formulas match `lb-deepseek4` / llama.cpp `src/models/deepseek41.cpp` + `deepseek4.cpp` up to f32 summation order.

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

/// Hyper-connection mixes for 1 token (4 streams): from `mixes [24]` (= `hc_fn * rms_norm(x)`), `scale [3]`, `base [24]`,
/// computes `out[0..4] = pre`, `out[4..8] = post`, `out[8..24] = comb` (`dst + 4*src`, Sinkhorn `iters` iterations).
/// Launched as 1 cube of 16 units.
#[cube(launch)]
fn hc_mix_params_kernel(
    mixes: &[f32],
    scale: &[f32],
    base: &[f32],
    out: &mut [f32],
    eps: f32,
    iters: u32,
) {
    let mut c = Shared::<[f32]>::new_slice(16usize);
    let t = UNIT_POS as usize;
    if t < 4usize {
        out[t] = sigmoid_f(mixes[t] * scale[0usize] + base[t]) + eps;
        out[4usize + t] = sigmoid_f(mixes[4usize + t] * scale[1usize] + base[4usize + t]) * 2.0f32;
    }
    c[t] = mixes[8usize + t] * scale[2usize] + base[8usize + t];
    sync_cube();
    // Row softmax (row = src = t / 4, col = dst = t % 4) + eps
    let src = t / 4usize;
    let dst = t % 4usize;
    let r0 = src * 4usize;
    let mut mx = c[r0];
    if c[r0 + 1usize] > mx {
        mx = c[r0 + 1usize];
    }
    if c[r0 + 2usize] > mx {
        mx = c[r0 + 2usize];
    }
    if c[r0 + 3usize] > mx {
        mx = c[r0 + 3usize];
    }
    let ev = Exp::exp(c[t] - mx);
    sync_cube();
    c[t] = ev;
    sync_cube();
    let rsum = c[r0] + c[r0 + 1usize] + c[r0 + 2usize] + c[r0 + 3usize];
    let rv = c[t] / rsum + eps;
    sync_cube();
    c[t] = rv;
    sync_cube();
    // Sinkhorn: norm_cols, then (iters - 1) x (norm_rows, norm_cols)
    let csum0 = c[dst] + c[dst + 4usize] + c[dst + 8usize] + c[dst + 12usize] + eps;
    let cv0 = c[t] / csum0;
    sync_cube();
    c[t] = cv0;
    sync_cube();
    let mut it = 1u32;
    while it < iters {
        let rs = c[r0] + c[r0 + 1usize] + c[r0 + 2usize] + c[r0 + 3usize] + eps;
        let v_r = c[t] / rs;
        sync_cube();
        c[t] = v_r;
        sync_cube();
        let cs = c[dst] + c[dst + 4usize] + c[dst + 8usize] + c[dst + 12usize] + eps;
        let v_c = c[t] / cs;
        sync_cube();
        c[t] = v_c;
        sync_cube();
        it += 1u32;
    }
    out[8usize + t] = c[t];
}

/// `out[i] = sum_{s=0..4} x[s * d + i] * pre[pre_off + s]`.
#[cube(launch)]
fn hc_pre_kernel(x: &[f32], pre: &[f32], out: &mut [f32], d: u32, pre_off: u32) {
    let i = ABSOLUTE_POS;
    let dd = d as usize;
    if i < dd {
        let po = pre_off as usize;
        out[i] = x[i] * pre[po]
            + x[dd + i] * pre[po + 1usize]
            + x[2usize * dd + i] * pre[po + 2usize]
            + x[3usize * dd + i] * pre[po + 3usize];
    }
}

/// `out[dst * d + i] = sub_out[i] * mix[4 + dst] + sum_{src=0..4} res[src * d + i] * mix[8 + dst + 4 * src]`.
#[cube(launch)]
fn hc_post_kernel(sub_out: &[f32], res: &[f32], mix: &[f32], out: &mut [f32], d: u32) {
    let idx = ABSOLUTE_POS;
    let dd = d as usize;
    if idx < 4usize * dd {
        let dst = idx / dd;
        let i = idx % dd;
        let s = sub_out[i] * mix[4usize + dst]
            + res[i] * mix[8usize + dst]
            + res[dd + i] * mix[8usize + dst + 4usize]
            + res[2usize * dd + i] * mix[8usize + dst + 8usize]
            + res[3usize * dd + i] * mix[8usize + dst + 12usize];
        out[idx] = s;
    }
}

/// In-place Engram gate + value add across 4 hyper-connection streams.
/// `x`: `[4 * d]` in-place; `kv`: `[5 * d]` (4 keys + 1 value); `gate_w`: `[4 * d]`.
/// Launched as 4 cubes of 256 units (one cube per stream).
#[cube(launch)]
fn engram_apply_kernel(x: &mut [f32], kv: &[f32], gate_w: &[f32], d: u32, eps: f32) {
    let mut sm = Shared::<[f32]>::new_slice(256usize);
    let s = CUBE_POS_X as usize;
    let dd = d as usize;
    let base = s * dd;
    let mut sx = 0.0f32;
    let mut sk = 0.0f32;
    let mut i = UNIT_POS as usize;
    while i < dd {
        let xv = x[base + i];
        let kvv = kv[base + i];
        sx += xv * xv;
        sk += kvv * kvv;
        i += 256usize;
    }
    let rx = 1.0f32 / Sqrt::sqrt(cube_sum256(&mut sm, sx) / (d as f32) + eps);
    let rk = 1.0f32 / Sqrt::sqrt(cube_sum256(&mut sm, sk) / (d as f32) + eps);
    let mut dot_p = 0.0f32;
    let mut j = UNIT_POS as usize;
    while j < dd {
        dot_p += (x[base + j] * rx) * (kv[base + j] * rk) * gate_w[base + j];
        j += 256usize;
    }
    let dot = cube_sum256(&mut sm, dot_p) / Sqrt::sqrt(d as f32);
    let ad = Abs::abs(dot);
    let clamped = if ad > 1.0e-6f32 { ad } else { 1.0e-6f32 };
    let mag = Sqrt::sqrt(clamped);
    let sign = if -dot > 0.0f32 { -1.0f32 } else { 1.0f32 };
    let g = sigmoid_f(mag * sign);
    let vbase = 4usize * dd;
    let mut k = UNIT_POS as usize;
    while k < dd {
        x[base + k] += kv[vbase + k] * g;
        k += 256usize;
    }
}

/// Adjacent-pair NORM RoPE in place on `x [n_heads * hd]` over channels `offset .. offset + n_rot`.
/// `cos_sin` holds `n_rot` floats: `[cos_0, sin_0, cos_1, sin_1, ...]` (pass `-sin` for de-rope).
#[cube(launch)]
fn rope_norm_kernel(x: &mut [f32], cos_sin: &[f32], n_heads: u32, hd: u32, offset: u32, n_rot: u32) {
    let idx = ABSOLUTE_POS;
    let pairs = (n_rot / 2u32) as usize;
    let total = n_heads as usize * pairs;
    if idx < total {
        let h = idx / pairs;
        let p = idx % pairs;
        let c = cos_sin[2usize * p];
        let s = cos_sin[2usize * p + 1usize];
        let o = h * hd as usize + offset as usize + 2usize * p;
        let x0 = x[o];
        let x1 = x[o + 1usize];
        x[o] = x0 * c - x1 * s;
        x[o + 1usize] = x0 * s + x1 * c;
    }
}

/// DeepSeek V4.1 MQA decode (64 heads x 512, 1 shared K=V head):
/// Attends over `raw_kv[raw_lo .. raw_lo + raw_n]` and `comp_kv[0 .. comp_n]`, plus per-head `sinks[h]`.
/// Launched as `n_head` cubes of 256 units (each unit owns channels `t` and `t + 256` for `hd = 512`).
#[cube(launch)]
fn mqa_decode_kernel(
    q: &[f32],
    raw_kv: &[f32],
    comp_kv: &[f32],
    sinks: &[f32],
    out: &mut [f32],
    raw_lo: u32,
    raw_n: u32,
    comp_n: u32,
    scale: f32,
) {
    let mut sm = Shared::<[f32]>::new_slice(256usize);
    let h = CUBE_POS_X as usize;
    let t = UNIT_POS as usize;
    let q0 = q[h * 512usize + t];
    let q1 = q[h * 512usize + t + 256usize];
    let mut o0 = 0.0f32;
    let mut o1 = 0.0f32;
    let mut mx = f32::new(-3.4e38_f32);
    let mut s_sum = 0.0f32;

    let mut i = 0u32;
    while i < raw_n {
        let base = (raw_lo + i) as usize * 512usize;
        let k0 = raw_kv[base + t];
        let k1 = raw_kv[base + t + 256usize];
        let dot = cube_sum256(&mut sm, q0 * k0 + q1 * k1) * scale;
        let mut ms = 1.0f32;
        let mut vs = 1.0f32;
        if dot > mx {
            ms = Exp::exp(mx - dot);
            mx = dot;
            o0 *= ms;
            o1 *= ms;
        } else {
            vs = Exp::exp(dot - mx);
        }
        o0 += k0 * vs;
        o1 += k1 * vs;
        s_sum = s_sum * ms + vs;
        i += 1u32;
    }

    let mut j = 0u32;
    while j < comp_n {
        let base = j as usize * 512usize;
        let k0 = comp_kv[base + t];
        let k1 = comp_kv[base + t + 256usize];
        let dot = cube_sum256(&mut sm, q0 * k0 + q1 * k1) * scale;
        let mut ms = 1.0f32;
        let mut vs = 1.0f32;
        if dot > mx {
            ms = Exp::exp(mx - dot);
            mx = dot;
            o0 *= ms;
            o1 *= ms;
        } else {
            vs = Exp::exp(dot - mx);
        }
        o0 += k0 * vs;
        o1 += k1 * vs;
        s_sum = s_sum * ms + vs;
        j += 1u32;
    }

    let sk = sinks[h];
    let mut ms = 1.0f32;
    let mut vs = 1.0f32;
    if sk > mx {
        ms = Exp::exp(mx - sk);
        o0 *= ms;
        o1 *= ms;
    } else {
        vs = Exp::exp(sk - mx);
    }
    s_sum = s_sum * ms + vs;
    let inv = if s_sum == 0.0f32 { 0.0f32 } else { 1.0f32 / s_sum };
    out[h * 512usize + t] = o0 * inv;
    out[h * 512usize + t + 256usize] = o1 * inv;
}

/// Ratio-2 KV compressor: per-channel softmax over `(s0, s1)`, weighted sum of `(v0, v1)`, then RMS norm * `norm_w`.
/// Launched as 1 cube of 256 units (each unit owns channels `t` and `t + 256` for `hd = 512`).
#[cube(launch)]
fn kv_compress_ratio2_kernel(
    v0: &[f32],
    v1: &[f32],
    s0: &[f32],
    s1: &[f32],
    norm_w: &[f32],
    out: &mut [f32],
    out_off: u32,
    eps: f32,
) {
    let mut sm = Shared::<[f32]>::new_slice(256usize);
    let t = UNIT_POS as usize;
    let d0 = t;
    let d1 = t + 256usize;
    // channel d0
    let a0 = s0[d0];
    let b0 = s1[d0];
    let m0 = if a0 > b0 { a0 } else { b0 };
    let ea0 = Exp::exp(a0 - m0);
    let eb0 = Exp::exp(b0 - m0);
    let inv0 = 1.0f32 / (ea0 + eb0);
    let c0 = v0[d0] * (ea0 * inv0) + v1[d0] * (eb0 * inv0);
    // channel d1
    let a1 = s0[d1];
    let b1 = s1[d1];
    let m1 = if a1 > b1 { a1 } else { b1 };
    let ea1 = Exp::exp(a1 - m1);
    let eb1 = Exp::exp(b1 - m1);
    let inv1 = 1.0f32 / (ea1 + eb1);
    let c1 = v0[d1] * (ea1 * inv1) + v1[d1] * (eb1 * inv1);

    let ss = cube_sum256(&mut sm, c0 * c0 + c1 * c1);
    let r = 1.0f32 / Sqrt::sqrt(ss / 512.0f32 + eps);
    let oo = out_off as usize;
    out[oo + d0] = (c0 * r) * norm_w[d0];
    out[oo + d1] = (c1 * r) * norm_w[d1];
}

/// DeepSeek V4.1 router: `prob = sqrt(softplus(logit))`, select top-`k` by `prob + bias` (ties broken by lower id),
/// normalise `prob / (sum + 1e-20) * w_scale`. Writes `ids_w[2*j] = expert_id`, `ids_w[2*j + 1] = weight.to_bits()`.
/// Launched as 1 cube of 1 unit (`n_expert <= 512`, tiny).
#[cube(launch)]
fn route_sqrt_softplus_kernel(
    logits: &[f32],
    bias: &[f32],
    ids_w: &mut [u32],
    n_expert: u32,
    k: u32,
    w_scale: f32,
    w_norm: u32,
) {
    let mut probs = Shared::<[f32]>::new_slice(512usize);
    let mut scores = Shared::<[f32]>::new_slice(512usize);
    let mut chosen = Shared::<[u32]>::new_slice(16usize);
    let ne = n_expert as usize;
    let kk = k as usize;
    let mut i = 0usize;
    while i < ne {
        let x = logits[i];
        let sp = if x > 20.0f32 { x } else { Log1p::log1p(Exp::exp(x)) };
        let p = Sqrt::sqrt(sp);
        probs[i] = p;
        scores[i] = p + bias[i];
        i += 1usize;
    }
    let mut sum = 0.0f32;
    let mut j = 0usize;
    while j < kk {
        let mut best_i = 0usize;
        let mut best_s = f32::new(-3.4e38_f32);
        let mut e = 0usize;
        while e < ne {
            let sc = scores[e];
            if sc > best_s {
                best_s = sc;
                best_i = e;
            }
            e += 1usize;
        }
        chosen[j] = best_i as u32;
        scores[best_i] = f32::new(-3.4e38_f32);
        sum += probs[best_i];
        j += 1usize;
    }
    let denom = if w_norm != 0u32 && kk > 1usize { sum + 1.0e-20f32 } else { 1.0f32 };
    let mut m = 0usize;
    while m < kk {
        let id = chosen[m];
        let mut w = probs[id as usize] / denom;
        if w_scale != 0.0f32 && w_scale != 1.0f32 {
            w *= w_scale;
        }
        ids_w[2usize * m] = id;
        ids_w[2usize * m + 1usize] = u32::reinterpret(w);
        m += 1usize;
    }
}

/// `out[i] = silu(min(gate[i], limit)) * clamp(up[i], -limit, limit)`.
#[cube(launch)]
fn swiglu_clamp_kernel(gate: &[f32], up: &[f32], out: &mut [f32], n: u32, limit: f32) {
    let i = ABSOLUTE_POS;
    if i < n as usize {
        let gv = gate[i];
        let g = if gv > limit { limit } else { gv };
        let uv = up[i];
        let u = if uv > limit {
            limit
        } else if uv < -limit {
            -limit
        } else {
            uv
        };
        out[i] = (g / (1.0f32 + Exp::exp(-g))) * u;
    }
}

/// `out[i] = shared_out[i] + sum_{j=0..k} expert_out[j * d + i] * f32::from_bits(ids_w[2*j + 1])`.
#[cube(launch)]
fn moe_combine_add_kernel(
    shared_out: &[f32],
    expert_out: &[f32],
    ids_w: &[u32],
    out: &mut [f32],
    d: u32,
    k: u32,
) {
    let i = ABSOLUTE_POS;
    let dd = d as usize;
    if i < dd {
        let mut acc = shared_out[i];
        let mut j = 0usize;
        while j < k as usize {
            let w = f32::reinterpret(ids_w[2usize * j + 1usize]);
            acc += expert_out[j * dd + i] * w;
            j += 1usize;
        }
        out[i] = acc;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Host launch wrappers

pub fn hc_mix_params(gpu: &Gpu, mixes: &Handle, scale: &Handle, base: &Handle, out: &Handle, eps: f32, iters: u32) {
    unsafe {
        hc_mix_params_kernel::launch(
            &gpu.client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(16),
            BufferArg::from_raw_parts(mixes.clone(), 24),
            BufferArg::from_raw_parts(scale.clone(), 3),
            BufferArg::from_raw_parts(base.clone(), 24),
            BufferArg::from_raw_parts(out.clone(), 24),
            eps,
            iters,
        );
    }
}

pub fn hc_pre(gpu: &Gpu, x: &Handle, pre: &Handle, pre_len: usize, pre_off: usize, out: &Handle, d: usize) {
    let g = d.div_ceil(256) as u32;
    unsafe {
        hc_pre_kernel::launch(
            &gpu.client,
            CubeCount::Static(g, 1, 1),
            CubeDim::new_1d(256),
            BufferArg::from_raw_parts(x.clone(), 4 * d),
            BufferArg::from_raw_parts(pre.clone(), pre_len),
            BufferArg::from_raw_parts(out.clone(), d),
            d as u32,
            pre_off as u32,
        );
    }
}

pub fn hc_post(gpu: &Gpu, sub_out: &Handle, res: &Handle, mix: &Handle, out: &Handle, d: usize) {
    let g = (4 * d).div_ceil(256) as u32;
    unsafe {
        hc_post_kernel::launch(
            &gpu.client,
            CubeCount::Static(g, 1, 1),
            CubeDim::new_1d(256),
            BufferArg::from_raw_parts(sub_out.clone(), d),
            BufferArg::from_raw_parts(res.clone(), 4 * d),
            BufferArg::from_raw_parts(mix.clone(), 24),
            BufferArg::from_raw_parts(out.clone(), 4 * d),
            d as u32,
        );
    }
}

pub fn engram_apply(gpu: &Gpu, x: &Handle, kv: &Handle, gate_w: &Handle, d: usize, eps: f32) {
    unsafe {
        engram_apply_kernel::launch(
            &gpu.client,
            CubeCount::Static(4, 1, 1),
            CubeDim::new_1d(256),
            BufferArg::from_raw_parts(x.clone(), 4 * d),
            BufferArg::from_raw_parts(kv.clone(), 5 * d),
            BufferArg::from_raw_parts(gate_w.clone(), 4 * d),
            d as u32,
            eps,
        );
    }
}

pub fn rope_norm(gpu: &Gpu, x: &Handle, cos_sin: &Handle, n_heads: usize, hd: usize, offset: usize, n_rot: usize) {
    let total = n_heads * (n_rot / 2);
    let g = total.div_ceil(128) as u32;
    unsafe {
        rope_norm_kernel::launch(
            &gpu.client,
            CubeCount::Static(g, 1, 1),
            CubeDim::new_1d(128),
            BufferArg::from_raw_parts(x.clone(), n_heads * hd),
            BufferArg::from_raw_parts(cos_sin.clone(), n_rot),
            n_heads as u32,
            hd as u32,
            offset as u32,
            n_rot as u32,
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub fn mqa_decode(
    gpu: &Gpu,
    q: &Handle,
    n_heads: usize,
    raw_kv: &Handle,
    raw_cap: usize,
    raw_lo: usize,
    raw_n: usize,
    comp_kv: &Handle,
    comp_cap: usize,
    comp_n: usize,
    sinks: &Handle,
    out: &Handle,
    scale: f32,
) {
    unsafe {
        mqa_decode_kernel::launch(
            &gpu.client,
            CubeCount::Static(n_heads as u32, 1, 1),
            CubeDim::new_1d(256),
            BufferArg::from_raw_parts(q.clone(), n_heads * 512),
            BufferArg::from_raw_parts(raw_kv.clone(), raw_cap.max(1) * 512),
            BufferArg::from_raw_parts(comp_kv.clone(), comp_cap.max(1) * 512),
            BufferArg::from_raw_parts(sinks.clone(), n_heads),
            BufferArg::from_raw_parts(out.clone(), n_heads * 512),
            raw_lo as u32,
            raw_n as u32,
            comp_n as u32,
            scale,
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub fn kv_compress_ratio2(
    gpu: &Gpu,
    v0: &Handle,
    v1: &Handle,
    s0: &Handle,
    s1: &Handle,
    norm_w: &Handle,
    out: &Handle,
    out_len: usize,
    out_off: usize,
    eps: f32,
) {
    unsafe {
        kv_compress_ratio2_kernel::launch(
            &gpu.client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(256),
            BufferArg::from_raw_parts(v0.clone(), 512),
            BufferArg::from_raw_parts(v1.clone(), 512),
            BufferArg::from_raw_parts(s0.clone(), 512),
            BufferArg::from_raw_parts(s1.clone(), 512),
            BufferArg::from_raw_parts(norm_w.clone(), 512),
            BufferArg::from_raw_parts(out.clone(), out_len),
            out_off as u32,
            eps,
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub fn route_sqrt_softplus(
    gpu: &Gpu,
    logits: &Handle,
    bias: &Handle,
    ids_w: &Handle,
    n_expert: usize,
    k: usize,
    w_scale: f32,
    w_norm: bool,
) {
    assert!(n_expert <= 512 && k <= 16, "route_sqrt_softplus: n_expert={n_expert} k={k}");
    unsafe {
        route_sqrt_softplus_kernel::launch(
            &gpu.client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(1),
            BufferArg::from_raw_parts(logits.clone(), n_expert),
            BufferArg::from_raw_parts(bias.clone(), n_expert),
            BufferArg::from_raw_parts(ids_w.clone(), 2 * k),
            n_expert as u32,
            k as u32,
            w_scale,
            u32::from(w_norm),
        );
    }
}

pub fn swiglu_clamp(gpu: &Gpu, gate: &Handle, up: &Handle, out: &Handle, n: usize, limit: f32) {
    let g = n.div_ceil(256) as u32;
    unsafe {
        swiglu_clamp_kernel::launch(
            &gpu.client,
            CubeCount::Static(g, 1, 1),
            CubeDim::new_1d(256),
            BufferArg::from_raw_parts(gate.clone(), n),
            BufferArg::from_raw_parts(up.clone(), n),
            BufferArg::from_raw_parts(out.clone(), n),
            n as u32,
            limit,
        );
    }
}

pub fn moe_combine_add(gpu: &Gpu, shared_out: &Handle, expert_out: &Handle, ids_w: &Handle, out: &Handle, d: usize, k: usize) {
    let g = d.div_ceil(256) as u32;
    unsafe {
        moe_combine_add_kernel::launch(
            &gpu.client,
            CubeCount::Static(g, 1, 1),
            CubeDim::new_1d(256),
            BufferArg::from_raw_parts(shared_out.clone(), d),
            BufferArg::from_raw_parts(expert_out.clone(), k * d),
            BufferArg::from_raw_parts(ids_w.clone(), 2 * k),
            BufferArg::from_raw_parts(out.clone(), d),
            d as u32,
            k as u32,
        );
    }
}

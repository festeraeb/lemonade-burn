//! Device kernels of `kimi-linear` that the qwen families do not have: the KDA gate scalars and delta rule with a PER-CHANNEL decay, the
//! per-head gated RMS norm with a sigmoid gate, the NoPE absorbed-MLA decode (cache append, scores, softmax, latent context), and the
//! sigmoid router with a selection bias. The causal conv (`qw_dn_conv_kernel` shape), L2 norm, expert launches and combine reuse
//! the qwen kernels. Each mirrors `lb-kimi-linear` (the CPU path) op for op. All buffers are f32 except `routes` / `pp` (u32).

use crate::qwen_ops::sigmoid_f;
use crate::store::Gpu;
use crate::lane_sum;
use cubecl::prelude::*;
use cubecl::server::Handle;

fn blocks(n: usize) -> CubeCount {
    CubeCount::Static(n.div_ceil(256).max(1) as u32, 1, 1)
}

/// `g[i] = softplus(fb[i] + dt[i]) * a[i / hd]` for every channel, `beta[h] = sigmoid(braw[h])`.
#[cube(launch)]
fn km_gates_kernel(fb: &[f32], dt: &[f32], a: &[f32], braw: &[f32], g: &mut [f32], beta: &mut [f32], #[comptime] nh: usize, #[comptime] hd: usize) {
    let i = ABSOLUTE_POS as usize;
    if i < nh * hd {
        let x = fb[i] + dt[i];
        let mut sp = x;
        if x <= 20.0f32 {
            sp = Log1p::log1p(Exp::exp(x));
        }
        g[i] = sp * a[i / hd];
    }
    if i < nh {
        beta[i] = sigmoid_f(braw[i]);
    }
}

/// Causal depthwise conv + SiLU of one token over `ch` channels: `state` = `[kd-1][ch]` (oldest first), taps `cw[c*kd + t]`, the state shifts.
#[cube(launch)]
fn km_conv_kernel(x: &[f32], cw: &[f32], state: &mut [f32], out: &mut [f32], #[comptime] ch: usize, #[comptime] kd: usize) {
    let c = ABSOLUTE_POS as usize;
    if c < ch {
        let mut sum = 0.0f32;
        let mut t = 0usize;
        while t < kd - 1usize {
            sum += state[t * ch + c] * cw[c * kd + t];
            t += 1usize;
        }
        sum += x[c] * cw[c * kd + kd - 1usize];
        out[c] = sum / (1.0f32 + Exp::exp(-sum));
        let mut t = 0usize;
        while t + 2usize < kd {
            state[t * ch + c] = state[(t + 1usize) * ch + c];
            t += 1usize;
        }
        state[(kd - 2usize) * ch + c] = x[c];
    }
}

/// `x / sqrt(sum(x^2) + eps)` per head of `hk`, in place; one cube (128 units) per head.
#[cube(launch)]
fn km_l2_kernel(x: &mut [f32], eps: &[f32], #[comptime] hk: usize) {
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

/// KDA delta rule for one token, a cube (128 units) per head, a thread per state row `j` (`s[h][j][i]`, i along the key axis):
/// `S[j][i] *= exp(g[i]); d_j = (v_j - S[j] . k) beta; S[j][i] += k_i d_j; out_j = S[j] . q / sqrt(hd)`.
/// `conv` is the post-conv, L2-normed `[q (nh*hd) | k (nh*hd) | v (nh*hd)]`.
#[cube(launch)]
fn km_kda_recur_kernel(s: &mut [f32], conv: &[f32], beta: &[f32], g: &[f32], out: &mut [f32], #[comptime] nh: usize, #[comptime] hd: usize) {
    let hh = CUBE_POS as usize;
    let j = UNIT_POS as usize;
    let mut dk = Shared::<[f32]>::new_slice(128usize);
    let mut sk = Shared::<[f32]>::new_slice(128usize);
    let mut sq = Shared::<[f32]>::new_slice(128usize);
    dk[j] = Exp::exp(g[hh * hd + j]);
    sk[j] = conv[nh * hd + hh * hd + j];
    sq[j] = conv[hh * hd + j];
    sync_cube();
    let base = hh * hd * hd + j * hd;
    let mut sum = 0.0f32;
    let mut i = 0usize;
    while i < hd {
        let v = s[base + i] * dk[i];
        s[base + i] = v;
        sum += v * sk[i];
        i += 1usize;
    }
    let d = (conv[2usize * nh * hd + hh * hd + j] - sum) * beta[hh];
    let mut o = 0.0f32;
    let mut i = 0usize;
    while i < hd {
        let v = s[base + i] + sk[i] * d;
        s[base + i] = v;
        o += v * sq[i];
        i += 1usize;
    }
    out[hh * hd + j] = o / Sqrt::sqrt(hd as f32);
}

/// `out[h*hd + i] = rms(o_h) * w[i] * sigmoid(z[h*hd + i])`, a cube (128 units) per head.
#[cube(launch)]
fn km_gnorm_kernel(o: &[f32], z: &[f32], w: &[f32], out: &mut [f32], eps: &[f32], #[comptime] hd: usize) {
    let mut sm = Shared::<[f32]>::new_slice(256usize);
    let hh = CUBE_POS as usize;
    let mut ss = 0.0f32;
    let mut i = UNIT_POS as usize;
    while i < hd {
        let v = o[hh * hd + i];
        ss += v * v;
        i += CUBE_DIM_X as usize;
    }
    let tot = lane_sum(&mut sm, ss, false);
    let r = 1.0f32 / Sqrt::sqrt(tot / (hd as f32) + eps[0]);
    let mut i = UNIT_POS as usize;
    while i < hd {
        out[hh * hd + i] = o[hh * hd + i] * r * w[i] * sigmoid_f(z[hh * hd + i]);
        i += CUBE_DIM_X as usize;
    }
}

/// Cache append of one MLA token: `cache[pos][..lora] = rms(kvp[..lora]) * w`, `cache[pos][lora..] = kvp[lora..]` (k_pe as stored).
/// One cube of 256 units.
#[cube(launch)]
fn km_mla_prep_kernel(kvp: &[f32], w: &[f32], cache: &mut [f32], pp: &[u32], eps: &[f32], #[comptime] lora: usize, #[comptime] cell: usize) {
    let mut sm = Shared::<[f32]>::new_slice(256usize);
    let pos = pp[0] as usize;
    let mut ss = 0.0f32;
    let mut i = UNIT_POS as usize;
    while i < lora {
        let v = kvp[i];
        ss += v * v;
        i += 256usize;
    }
    let tot = lane_sum(&mut sm, ss, false);
    let r = 1.0f32 / Sqrt::sqrt(tot / (lora as f32) + eps[0]);
    let mut i = UNIT_POS as usize;
    while i < lora {
        cache[pos * cell + i] = kvp[i] * r * w[i];
        i += 256usize;
    }
    let mut j = lora + UNIT_POS as usize;
    while j < cell {
        cache[pos * cell + j] = kvp[j];
        j += 256usize;
    }
}

/// `scores[h][t] = (qa[h] . cache[t][..lora] + q_pe[h] . cache[t][lora..]) * scale` for `t <= pos`; a cube (256 units) per head, a thread per position.
/// `q` = `[h][nope | pe]` (`kdim` a head), `qa` = the absorbed nope part `[h][lora]`.
#[cube(launch)]
fn km_mla_scores_kernel(qa: &[f32], q: &[f32], cache: &[f32], scores: &mut [f32], pp: &[u32], sc: &[f32], #[comptime] lora: usize, #[comptime] rope: usize, #[comptime] kdim: usize, #[comptime] cap: usize) {
    let hh = CUBE_POS as usize;
    let n = pp[0] as usize + 1usize;
    let cell = lora + rope;
    let nope = kdim - rope;
    let mut t = UNIT_POS as usize;
    while t < n {
        let mut a = 0.0f32;
        let mut d = 0usize;
        while d < lora {
            a += qa[hh * lora + d] * cache[t * cell + d];
            d += 1usize;
        }
        let mut b = 0.0f32;
        let mut d = 0usize;
        while d < rope {
            b += q[hh * kdim + nope + d] * cache[t * cell + lora + d];
            d += 1usize;
        }
        scores[hh * cap + t] = (a + b) * sc[0];
        t += 256usize;
    }
}

/// In-place softmax of `scores[h][..=pos]`, a cube (256 units) per head.
#[cube(launch)]
fn km_mla_softmax_kernel(scores: &mut [f32], pp: &[u32], #[comptime] cap: usize) {
    let mut sm = Shared::<[f32]>::new_slice(256usize);
    let hh = CUBE_POS as usize;
    let t = UNIT_POS as usize;
    let n = pp[0] as usize + 1usize;
    let mut mx = scores[hh * cap] * 0.0f32 - 3.0e38f32;
    let mut i = t;
    while i < n {
        if scores[hh * cap + i] > mx {
            mx = scores[hh * cap + i];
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
    while i < n {
        let e = Exp::exp(scores[hh * cap + i] - m);
        scores[hh * cap + i] = e;
        ss += e;
        i += 256usize;
    }
    let total = lane_sum(&mut sm, ss, false);
    let mut i = t;
    while i < n {
        scores[hh * cap + i] = scores[hh * cap + i] / total;
        i += 256usize;
    }
}

/// `ctx[h][d] = sum_t p[h][t] cache[t][d]` over the latent part (`d < lora`), a cube (256 units) per head.
#[cube(launch)]
fn km_mla_out_kernel(p: &[f32], cache: &[f32], ctx: &mut [f32], pp: &[u32], #[comptime] lora: usize, #[comptime] cell: usize, #[comptime] cap: usize) {
    let hh = CUBE_POS as usize;
    let n = pp[0] as usize + 1usize;
    let mut d = UNIT_POS as usize;
    while d < lora {
        let mut acc = 0.0f32;
        let mut t = 0usize;
        while t < n {
            acc += p[hh * cap + t] * cache[t * cell + d];
            t += 1usize;
        }
        ctx[hh * lora + d] = acc;
        d += 256usize;
    }
}


/// q8_0 byte `idx` of a row of int8 words, times its block scale (32 values a block).
#[cube]
fn q8v(words: &[u32], scales: &[f32], idx: usize) -> f32 {
    let w = words[idx / 4usize];
    let sh = ((idx % 4usize) * 8usize) as u32;
    let b = ((w >> sh) & 255u32) as f32;
    let mut v = b;
    if b >= 128.0f32 {
        v = b - 256.0f32;
    }
    v * scales[idx / 32usize]
}

/// `km_mla_prep_kernel` with a q8_0 cache: the 576 values of the new cell (rms-normed latent, k_pe as stored) are quantised in blocks of 32
/// (scale `amax / 127`, value `floor(x * 127 / amax + 0.5)`) into `kq` (int8 packed in words, `cell / 4` words a cell) and `ks` (`cell / 32` scales a cell).
#[cube(launch)]
fn km_mla_prep_q8_kernel(kvp: &[f32], w: &[f32], kq: &mut [u32], ks: &mut [f32], pp: &[u32], eps: &[f32], #[comptime] lora: usize, #[comptime] cell: usize) {
    let mut sm = Shared::<[f32]>::new_slice(256usize);
    let mut sv = Shared::<[f32]>::new_slice(576usize);
    let mut sinv = Shared::<[f32]>::new_slice(32usize);
    let pos = pp[0] as usize;
    let u = UNIT_POS as usize;
    let mut ss = 0.0f32;
    let mut i = u;
    while i < lora {
        let v = kvp[i];
        ss += v * v;
        i += 256usize;
    }
    let tot = lane_sum(&mut sm, ss, false);
    let r = 1.0f32 / Sqrt::sqrt(tot / (lora as f32) + eps[0]);
    let mut i = u;
    while i < lora {
        sv[i] = kvp[i] * r * w[i];
        i += 256usize;
    }
    let mut j = lora + u;
    while j < cell {
        sv[j] = kvp[j];
        j += 256usize;
    }
    sync_cube();
    if u < cell / 32usize {
        let mut amax = 0.0f32;
        let mut i = 0usize;
        while i < 32usize {
            let a = Abs::abs(sv[u * 32usize + i]);
            if a > amax {
                amax = a;
            }
            i += 1usize;
        }
        let mut inv = 0.0f32;
        if amax > 0.0f32 {
            inv = 127.0f32 / amax;
        }
        sinv[u] = inv;
        ks[pos * (cell / 32usize) + u] = amax / 127.0f32;
    }
    sync_cube();
    if u < cell / 4usize {
        let inv = sinv[u / 8usize];
        let mut word = 0u32;
        let mut i = 0usize;
        while i < 4usize {
            let rr = Floor::floor(sv[u * 4usize + i] * inv + 0.5f32);
            let mut b = rr;
            if rr < 0.0f32 {
                b = rr + 256.0f32;
            }
            word = word | ((b as u32) << ((i * 8usize) as u32));
            i += 1usize;
        }
        kq[pos * (cell / 4usize) + u] = word;
    }
}

#[cube(launch)]
fn km_mla_scores_q8_kernel(qa: &[f32], q: &[f32], kq: &[u32], ks: &[f32], scores: &mut [f32], pp: &[u32], sc: &[f32], #[comptime] lora: usize, #[comptime] rope: usize, #[comptime] kdim: usize, #[comptime] cap: usize) {
    let hh = CUBE_POS as usize;
    let n = pp[0] as usize + 1usize;
    let cell = lora + rope;
    let nope = kdim - rope;
    let mut t = UNIT_POS as usize;
    while t < n {
        let mut a = 0.0f32;
        let mut d = 0usize;
        while d < lora {
            a += qa[hh * lora + d] * q8v(kq, ks, t * cell + d);
            d += 1usize;
        }
        let mut b = 0.0f32;
        let mut d = 0usize;
        while d < rope {
            b += q[hh * kdim + nope + d] * q8v(kq, ks, t * cell + lora + d);
            d += 1usize;
        }
        scores[hh * cap + t] = (a + b) * sc[0];
        t += 256usize;
    }
}

#[cube(launch)]
fn km_mla_out_q8_kernel(p: &[f32], kq: &[u32], ks: &[f32], ctx: &mut [f32], pp: &[u32], #[comptime] lora: usize, #[comptime] cell: usize, #[comptime] cap: usize) {
    let hh = CUBE_POS as usize;
    let n = pp[0] as usize + 1usize;
    let mut d = UNIT_POS as usize;
    while d < lora {
        let mut acc = 0.0f32;
        let mut t = 0usize;
        while t < n {
            acc += p[hh * cap + t] * q8v(kq, ks, t * cell + d);
            t += 1usize;
        }
        ctx[hh * lora + d] = acc;
        d += 256usize;
    }
}

/// Sigmoid router: probabilities `sigmoid(logits)`, pick the `k` largest of `p + bias` (ties: lower index), weights = the unbiased `p` of
/// the picked, divided by their sum (at least 6.1035e-5) and times `sc[0]`. One cube of 256 units, `ne` = 256.
#[cube(launch)]
fn km_route_kernel(logits: &[f32], bias: &[f32], routes: &mut [u32], weights: &mut [f32], sc: &[f32], #[comptime] ne: usize, #[comptime] k: usize) {
    let t = UNIT_POS as usize;
    let mut sels = Shared::<[f32]>::new_slice(256usize);
    let mut ps = Shared::<[f32]>::new_slice(256usize);
    let p = sigmoid_f(logits[t]);
    ps[t] = p;
    sels[t] = p + bias[t];
    sync_cube();
    let st = sels[t];
    let mut rank = 0usize;
    let mut j = 0usize;
    while j < ne {
        let sj = sels[j];
        if sj > st || (sj == st && j < t) {
            rank += 1usize;
        }
        j += 1usize;
    }
    if rank < k {
        routes[2usize * rank] = t as u32;
        routes[2usize * rank + 1usize] = 0u32;
        weights[rank] = ps[t];
    }
    sync_cube();
    if t == 0usize {
        let mut sum = 0.0f32;
        let mut r = 0usize;
        while r < k {
            sum += weights[r];
            r += 1usize;
        }
        if sum < 6.103515625e-5f32 {
            sum = 6.103515625e-5f32;
        }
        let mut r = 0usize;
        while r < k {
            weights[r] = weights[r] / sum * sc[0];
            r += 1usize;
        }
    }
}

impl Gpu {
    pub fn km_conv(&self, x: &Handle, cw: &Handle, state: &Handle, out: &Handle, ch: usize, kd: usize) {
        unsafe {
            km_conv_kernel::launch(&self.client, blocks(ch), CubeDim::new_1d(256), BufferArg::from_raw_parts(x.clone(), ch), BufferArg::from_raw_parts(cw.clone(), ch * kd), BufferArg::from_raw_parts(state.clone(), ch * (kd - 1)), BufferArg::from_raw_parts(out.clone(), ch), ch, kd);
        }
    }

    pub fn km_gates(&self, fb: &Handle, dt: &Handle, a: &Handle, braw: &Handle, g: &Handle, beta: &Handle, nh: usize, hd: usize) {
        unsafe {
            km_gates_kernel::launch(&self.client, blocks(nh * hd), CubeDim::new_1d(256), BufferArg::from_raw_parts(fb.clone(), nh * hd), BufferArg::from_raw_parts(dt.clone(), nh * hd), BufferArg::from_raw_parts(a.clone(), nh), BufferArg::from_raw_parts(braw.clone(), nh), BufferArg::from_raw_parts(g.clone(), nh * hd), BufferArg::from_raw_parts(beta.clone(), nh), nh, hd);
        }
    }

    /// L2 norm of `heads` heads of `hk` values at the start of `x`, in place.
    pub fn km_l2(&self, x: &Handle, x_len: usize, heads: usize, hk: usize, eps: f32) {
        let e = self.const_f32(&[eps]);
        unsafe {
            km_l2_kernel::launch(&self.client, CubeCount::Static(heads as u32, 1, 1), CubeDim::new_1d(128), BufferArg::from_raw_parts(x.clone(), x_len), BufferArg::from_raw_parts(e, 1), hk);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn km_kda_recur(&self, s: &Handle, conv: &Handle, beta: &Handle, g: &Handle, out: &Handle, nh: usize, hd: usize) {
        assert_eq!(hd, 128, "km_kda_recur: one thread a state row, hd = 128");
        unsafe {
            km_kda_recur_kernel::launch(&self.client, CubeCount::Static(nh as u32, 1, 1), CubeDim::new_1d(128), BufferArg::from_raw_parts(s.clone(), nh * hd * hd), BufferArg::from_raw_parts(conv.clone(), 3 * nh * hd), BufferArg::from_raw_parts(beta.clone(), nh), BufferArg::from_raw_parts(g.clone(), nh * hd), BufferArg::from_raw_parts(out.clone(), nh * hd), nh, hd);
        }
    }

    pub fn km_gnorm(&self, o: &Handle, z: &Handle, w: &Handle, out: &Handle, nh: usize, hd: usize, eps: f32) {
        let e = self.const_f32(&[eps]);
        unsafe {
            km_gnorm_kernel::launch(&self.client, CubeCount::Static(nh as u32, 1, 1), CubeDim::new_1d(128), BufferArg::from_raw_parts(o.clone(), nh * hd), BufferArg::from_raw_parts(z.clone(), nh * hd), BufferArg::from_raw_parts(w.clone(), hd), BufferArg::from_raw_parts(out.clone(), nh * hd), BufferArg::from_raw_parts(e, 1), hd);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn km_mla_prep(&self, kvp: &Handle, w: &Handle, cache: &Handle, cache_len: usize, pp: &Handle, lora: usize, rope: usize, eps: f32) {
        let e = self.const_f32(&[eps]);
        let cell = lora + rope;
        unsafe {
            km_mla_prep_kernel::launch(&self.client, CubeCount::Static(1, 1, 1), CubeDim::new_1d(256), BufferArg::from_raw_parts(kvp.clone(), cell), BufferArg::from_raw_parts(w.clone(), lora), BufferArg::from_raw_parts(cache.clone(), cache_len), BufferArg::from_raw_parts(pp.clone(), 1), BufferArg::from_raw_parts(e, 1), lora, cell);
        }
    }

    /// Scores, softmax and latent context of one token for `nh` heads. `scores` is `nh * cap` floats of scratch, `ctx` `nh * lora`.
    #[allow(clippy::too_many_arguments)]
    pub fn km_mla_attend(&self, qa: &Handle, q: &Handle, cache: &Handle, cache_len: usize, scores: &Handle, ctx: &Handle, pp: &Handle, nh: usize, lora: usize, rope: usize, kdim: usize, cap: usize, scale: f32) {
        let sc = self.const_f32(&[scale]);
        let cell = lora + rope;
        unsafe {
            km_mla_scores_kernel::launch(&self.client, CubeCount::Static(nh as u32, 1, 1), CubeDim::new_1d(256), BufferArg::from_raw_parts(qa.clone(), nh * lora), BufferArg::from_raw_parts(q.clone(), nh * kdim), BufferArg::from_raw_parts(cache.clone(), cache_len), BufferArg::from_raw_parts(scores.clone(), nh * cap), BufferArg::from_raw_parts(pp.clone(), 1), BufferArg::from_raw_parts(sc, 1), lora, rope, kdim, cap);
            km_mla_softmax_kernel::launch(&self.client, CubeCount::Static(nh as u32, 1, 1), CubeDim::new_1d(256), BufferArg::from_raw_parts(scores.clone(), nh * cap), BufferArg::from_raw_parts(pp.clone(), 1), cap);
            km_mla_out_kernel::launch(&self.client, CubeCount::Static(nh as u32, 1, 1), CubeDim::new_1d(256), BufferArg::from_raw_parts(scores.clone(), nh * cap), BufferArg::from_raw_parts(cache.clone(), cache_len), BufferArg::from_raw_parts(ctx.clone(), nh * lora), BufferArg::from_raw_parts(pp.clone(), 1), lora, cell, cap);
        }
    }


    #[allow(clippy::too_many_arguments)]
    pub fn km_mla_prep_q8(&self, kvp: &Handle, w: &Handle, kq: &Handle, ks: &Handle, cap: usize, pp: &Handle, lora: usize, rope: usize, eps: f32) {
        let e = self.const_f32(&[eps]);
        let cell = lora + rope;
        unsafe {
            km_mla_prep_q8_kernel::launch(&self.client, CubeCount::Static(1, 1, 1), CubeDim::new_1d(256), BufferArg::from_raw_parts(kvp.clone(), cell), BufferArg::from_raw_parts(w.clone(), lora), BufferArg::from_raw_parts(kq.clone(), cap * cell / 4), BufferArg::from_raw_parts(ks.clone(), cap * cell / 32), BufferArg::from_raw_parts(pp.clone(), 1), BufferArg::from_raw_parts(e, 1), lora, cell);
        }
    }

    /// [`km_mla_attend`](Self::km_mla_attend) over the q8_0 cache.
    #[allow(clippy::too_many_arguments)]
    pub fn km_mla_attend_q8(&self, qa: &Handle, q: &Handle, kq: &Handle, ks: &Handle, scores: &Handle, ctx: &Handle, pp: &Handle, nh: usize, lora: usize, rope: usize, kdim: usize, cap: usize, scale: f32) {
        let sc = self.const_f32(&[scale]);
        let cell = lora + rope;
        unsafe {
            km_mla_scores_q8_kernel::launch(&self.client, CubeCount::Static(nh as u32, 1, 1), CubeDim::new_1d(256), BufferArg::from_raw_parts(qa.clone(), nh * lora), BufferArg::from_raw_parts(q.clone(), nh * kdim), BufferArg::from_raw_parts(kq.clone(), cap * cell / 4), BufferArg::from_raw_parts(ks.clone(), cap * cell / 32), BufferArg::from_raw_parts(scores.clone(), nh * cap), BufferArg::from_raw_parts(pp.clone(), 1), BufferArg::from_raw_parts(sc, 1), lora, rope, kdim, cap);
            km_mla_softmax_kernel::launch(&self.client, CubeCount::Static(nh as u32, 1, 1), CubeDim::new_1d(256), BufferArg::from_raw_parts(scores.clone(), nh * cap), BufferArg::from_raw_parts(pp.clone(), 1), cap);
            km_mla_out_q8_kernel::launch(&self.client, CubeCount::Static(nh as u32, 1, 1), CubeDim::new_1d(256), BufferArg::from_raw_parts(scores.clone(), nh * cap), BufferArg::from_raw_parts(kq.clone(), cap * cell / 4), BufferArg::from_raw_parts(ks.clone(), cap * cell / 32), BufferArg::from_raw_parts(ctx.clone(), nh * lora), BufferArg::from_raw_parts(pp.clone(), 1), lora, cell, cap);
        }
    }

    /// Bytes of the q8_0 cache of one layer at `cap` positions.
    pub fn km_q8_cache_bytes(cap: usize, cell: usize) -> usize {
        cap * cell + cap * cell / 32 * 4
    }

    /// Writes `routes` (`[id, 0]` pairs, `k` of them) and `weights` (`k`).
    #[allow(clippy::too_many_arguments)]
    pub fn km_route(&self, logits: &Handle, bias: &Handle, routes: &Handle, weights: &Handle, ne: usize, k: usize, w_scale: f32) {
        assert_eq!(ne, 256, "km_route: one unit an expert, 256 experts");
        let sc = self.const_f32(&[w_scale]);
        unsafe {
            km_route_kernel::launch(&self.client, CubeCount::Static(1, 1, 1), CubeDim::new_1d(256), BufferArg::from_raw_parts(logits.clone(), ne), BufferArg::from_raw_parts(bias.clone(), ne), BufferArg::from_raw_parts(routes.clone(), 2 * k), BufferArg::from_raw_parts(weights.clone(), k), BufferArg::from_raw_parts(sc, 1), ne, k);
        }
    }
}

//! Steps of a `nemochonk` layer between its matrix products, so that a layer runs on a card in one trip (`lb-nanochonk`, `dev.rs`):
//! * [`affine_norm`]: the read of the residual streams after a write that is still on the card. A read is a weighted sum of the streams
//!   and a write adds a multiple of an update to each stream, so the read is `base + c1*a + c2*b + c3*c` with `base` worked out by the
//!   host from the streams it has and `a`, `b`, `c` the updates the card has just made; then the RMS norm and its weight;
//! * [`relu_sqr`]: the feed-forward activation `relu(limit * tanh(x / limit))^2` in place;
//! * [`wsum_norm`]: the weighted sum of the routed experts' outputs (plus what the host already summed of the experts no card
//!   holds), the RMS norm and its weight.
//! One cube of 256 units a call for the two norms (their vectors are a few thousand long). Checked against plain f32 by
//! `tests/nanochonk_ops.rs`.

use crate::lane_sum;
use crate::store::Gpu;
use cubecl::prelude::*;
use cubecl::server::Handle;

/// `out[o_off + i] = (h[base_off + i] + c1*src[a_off + i] + c2*src[b_off + i] + c3*src[c_off + i]) * r * h[w_off + i]`,
/// `r = 1 / sqrt(mean of the squared sums + eps)`, `i < n`. A term with coefficient 0 is not read.
#[cube(launch)]
fn affine_norm_kernel(h: &[f32], src: &[f32], out: &mut [f32], n: u32, base_off: u32, w_off: u32, a_off: u32, b_off: u32, c_off: u32, o_off: u32, c1: f32, c2: f32, c3: f32, eps: f32, #[comptime] xlen: usize) {
    let mut vals = Shared::<[f32]>::new_slice(xlen);
    let mut sm = Shared::<[f32]>::new_slice(256usize);
    let n = n as usize;
    let mut ss = 0.0f32;
    let mut i = UNIT_POS as usize;
    while i < n {
        let mut v = h[base_off as usize + i];
        if c1 != 0.0f32 {
            v = fma(c1, src[a_off as usize + i], v);
        }
        if c2 != 0.0f32 {
            v = fma(c2, src[b_off as usize + i], v);
        }
        if c3 != 0.0f32 {
            v = fma(c3, src[c_off as usize + i], v);
        }
        vals[i] = v;
        ss += v * v;
        i += CUBE_DIM_X as usize;
    }
    let tot = lane_sum(&mut sm, ss, false);
    let r = 1.0f32 / Sqrt::sqrt(tot / (n as f32) + eps);
    let mut i = UNIT_POS as usize;
    while i < n {
        out[o_off as usize + i] = vals[i] * r * h[w_off as usize + i];
        i += CUBE_DIM_X as usize;
    }
}

/// `x[off + i] = relu(limit * tanh(x[off + i] / limit))^2` (`limit` 0: no clamp), `i < n`.
#[cube(launch)]
fn relu_sqr_kernel(x: &mut [f32], n: u32, off: u32, limit: f32) {
    let i = ABSOLUTE_POS as usize;
    if i < n as usize {
        let mut v = x[off as usize + i];
        if v < 0.0f32 {
            v = 0.0f32;
        }
        if limit > 0.0f32 {
            v = Tanh::tanh(v / limit) * limit;
        }
        x[off as usize + i] = v * v;
    }
}

/// `v[i] = h[base_off + i] + sum over p < k of h[wt_off + p] * ys[p * n + i]`; `out[i] = v[i] * r * h[w_off + i]` as in
/// [`affine_norm_kernel`].
#[cube(launch)]
fn wsum_norm_kernel(h: &[f32], ys: &[f32], out: &mut [f32], n: u32, k: u32, base_off: u32, w_off: u32, wt_off: u32, eps: f32, #[comptime] xlen: usize) {
    let mut vals = Shared::<[f32]>::new_slice(xlen);
    let mut sm = Shared::<[f32]>::new_slice(256usize);
    let n = n as usize;
    let mut ss = 0.0f32;
    let mut i = UNIT_POS as usize;
    while i < n {
        let mut v = h[base_off as usize + i];
        let mut p = 0usize;
        while p < k as usize {
            v = fma(h[wt_off as usize + p], ys[p * n + i], v);
            p += 1usize;
        }
        vals[i] = v;
        ss += v * v;
        i += CUBE_DIM_X as usize;
    }
    let tot = lane_sum(&mut sm, ss, false);
    let r = 1.0f32 / Sqrt::sqrt(tot / (n as f32) + eps);
    let mut i = UNIT_POS as usize;
    while i < n {
        out[i] = vals[i] * r * h[w_off as usize + i];
        i += CUBE_DIM_X as usize;
    }
}

/// The three updates a read may depend on: offsets into `src` and their coefficients (0 = no such term).
#[derive(Clone, Copy, Debug, Default)]
pub struct Terms {
    pub off: [usize; 3],
    pub coef: [f32; 3],
}

/// See [`affine_norm_kernel`]. `h_len`, `src_len`, `out_len` are the buffers' lengths in floats.
#[allow(clippy::too_many_arguments)]
pub fn affine_norm(g: &Gpu, h: &Handle, h_len: usize, (base_off, w_off): (usize, usize), src: &Handle, src_len: usize, t: &Terms, out: &Handle, out_len: usize, o_off: usize, n: usize, eps: f32) {
    assert!(base_off + n <= h_len && w_off + n <= h_len && o_off + n <= out_len);
    assert!((0..3).all(|j| t.coef[j] == 0.0 || t.off[j] + n <= src_len));
    unsafe {
        affine_norm_kernel::launch(
            &g.client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(256),
            BufferArg::from_raw_parts(h.clone(), h_len),
            BufferArg::from_raw_parts(src.clone(), src_len),
            BufferArg::from_raw_parts(out.clone(), out_len),
            n as u32,
            base_off as u32,
            w_off as u32,
            t.off[0] as u32,
            t.off[1] as u32,
            t.off[2] as u32,
            o_off as u32,
            t.coef[0],
            t.coef[1],
            t.coef[2],
            eps,
            n,
        );
    }
    g.tr("nc_affine_norm", n);
}

/// See [`relu_sqr_kernel`].
pub fn relu_sqr(g: &Gpu, x: &Handle, x_len: usize, off: usize, n: usize, limit: f32) {
    assert!(off + n <= x_len);
    let cubes = n.div_ceil(256).max(1);
    let gx = cubes.clamp(1, 32768);
    unsafe {
        relu_sqr_kernel::launch(&g.client, CubeCount::Static(gx as u32, cubes.div_ceil(gx) as u32, 1), CubeDim::new_1d(256), BufferArg::from_raw_parts(x.clone(), x_len), n as u32, off as u32, limit);
    }
    g.tr("nc_relu_sqr", n);
}

/// See [`wsum_norm_kernel`]: `k` outputs of `n` floats at the start of `ys`, their weights at `h[wt_off ..]`.
#[allow(clippy::too_many_arguments)]
pub fn wsum_norm(g: &Gpu, h: &Handle, h_len: usize, (base_off, w_off, wt_off): (usize, usize, usize), ys: &Handle, ys_len: usize, k: usize, out: &Handle, n: usize, eps: f32) {
    assert!(base_off + n <= h_len && w_off + n <= h_len && wt_off + k <= h_len && k * n <= ys_len);
    unsafe {
        wsum_norm_kernel::launch(
            &g.client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(256),
            BufferArg::from_raw_parts(h.clone(), h_len),
            BufferArg::from_raw_parts(ys.clone(), ys_len),
            BufferArg::from_raw_parts(out.clone(), n),
            n as u32,
            k as u32,
            base_off as u32,
            w_off as u32,
            wt_off as u32,
            eps,
            n,
        );
    }
    g.tr("nc_wsum_norm", n);
}

//! Steps of a `nemochonk` layer between its matrix products, so that a layer runs on a card in one trip (`lb-nanochonk`, `dev.rs`):
//! * [`affine_norm`]: the read of the residual streams after a write that is still on the card. A read is a weighted sum of the streams
//!   and a write adds a multiple of an update to each stream, so the read is `base + c1*a + c2*b + c3*c` with `base` worked out by the
//!   host from the streams it has and `a`, `b`, `c` the updates the card has just made; then the RMS norm and its weight;
//! * [`relu_sqr`]: the feed-forward activation `relu(limit * tanh(x / limit))^2` in place;
//! * [`wsum_norm`]: the weighted sum of the routed experts' outputs (plus what the host already summed of the experts no card
//!   holds), the RMS norm and its weight.
//! * [`tell`] and [`seal`]: what the host needs of a trip goes into RAM it looks at ([`crate::bar::Mail`]), and then the word that says so.
//! One cube of 256 units a call for the two norms (their vectors are a few thousand long).
//!
//! And the gated delta-net between its six products and its output product, with its state on the card ([`DeltaNet`]): the causal
//! convolution over q, k and v with its SiLU ([`conv_silu`]), the unit length of every q and k ([`l2_chunks`]), the state's updates
//! and its read through the output gate ([`delta_update`]), the RMS norm of each head ([`chunk_norm`]).
//! Checked against plain f32 by `tests/nanochonk_ops.rs`.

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

/// The runs `s1 .. s1 + n1`, `s2 .. s2 + n2` and `s3 .. s3 + n3` of every part of `src` (a part every `stride` elements, a row of cubes
/// each) to the same places behind `d_off` in `mail`.
#[cube(launch)]
fn tell_kernel(src: &[f32], mail: &mut [f32], stride: u32, d_off: u32, s1: u32, n1: u32, s2: u32, n2: u32, s3: u32, n3: u32) {
    let e = CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X;
    let mut at = s1 + e;
    if e >= n1 {
        at = s2 + (e - n1);
        if e >= n1 + n2 {
            at = s3 + (e - n1 - n2);
        }
    }
    if e < n1 + n2 + n3 {
        let p = CUBE_POS_Y * stride + at;
        mail[(d_off + p) as usize] = src[p as usize];
    }
}

/// Copy up to three `runs` (start, length) of each of `parts` parts of `src` (`src_len` floats, a part every `stride`) into `mail`: element
/// `i` of `src` to word `d_off + i`. [`seal`] comes last.
#[allow(clippy::too_many_arguments)]
pub fn tell(g: &Gpu, src: &Handle, src_len: usize, stride: usize, parts: usize, runs: [(usize, usize); 3], mail: &crate::bar::Mail, d_off: usize) {
    let n: usize = runs.iter().map(|r| r.1).sum();
    let last = runs.iter().filter(|r| r.1 > 0).map(|r| r.0 + r.1).max().unwrap_or(0);
    assert!(parts > 0 && n > 0 && (parts - 1) * stride + last <= src_len && d_off + (parts - 1) * stride + last <= mail.seal(), "tell: outside a buffer");
    let r = |i: usize| (runs[i].0 as u32, runs[i].1 as u32);
    unsafe {
        tell_kernel::launch(
            &g.client,
            CubeCount::Static(n.div_ceil(128) as u32, parts as u32, 1),
            CubeDim::new_1d(128),
            BufferArg::from_raw_parts(src.clone(), src_len),
            BufferArg::from_raw_parts(mail.h.clone(), mail.words()),
            stride as u32,
            d_off as u32,
            r(0).0,
            r(0).1,
            r(1).0,
            r(1).1,
            r(2).0,
            r(2).1,
        );
    }
    g.tr("nc_tell", n * parts);
}

/// The word that says that the rest is there.
#[cube(launch)]
fn seal_kernel(mail: &mut [u32], at: u32) {
    if ABSOLUTE_POS == 0usize {
        mail[at as usize] = 1u32;
    }
}

/// The last launch of a trip.
pub fn seal(g: &Gpu, mail: &crate::bar::Mail) {
    unsafe { seal_kernel::launch(&g.client, CubeCount::Static(1, 1, 1), CubeDim::new_1d(1), BufferArg::from_raw_parts(mail.h.clone(), mail.words()), mail.seal() as u32) };
    g.tr("nc_seal", 1);
}

// ---- the gated delta-net ----

/// `ggml_ssm_conv` for one new column, then SiLU, a unit a channel: `out[c] = silu(sum_t state[t][c] * taps[t][c] + x[c] * taps[kd-1][c])`;
/// the window (`state`, the `kd - 1` columns before `x`, oldest first) moves on by one.
#[cube(launch)]
fn conv_silu_kernel(x: &[f32], taps: &[f32], state: &mut [f32], out: &mut [f32], ch: u32, x_off: u32, #[comptime] kd: usize) {
    let c = ABSOLUTE_POS as usize;
    let n = ch as usize;
    if c < n {
        let xv = x[x_off as usize + c];
        let mut sum = xv * taps[comptime!(kd - 1usize) * n + c];
        #[unroll]
        for t in 0..comptime!(kd - 1usize) {
            sum = fma(state[t * n + c], taps[t * n + c], sum);
        }
        #[unroll]
        for t in 0..comptime!(kd - 2usize) {
            state[t * n + c] = state[(t + 1usize) * n + c];
        }
        state[comptime!(kd - 2usize) * n + c] = xv;
        out[c] = sum / (1.0f32 + Exp::exp(0.0f32 - sum));
    }
}

/// `x[k*d ..][..d] /= sqrt(sum of its squares + eps)` for the chunks `k < chunks`, a cube a chunk.
#[cube(launch)]
fn l2_chunks_kernel(x: &mut [f32], chunks: u32, d: u32, eps: f32) {
    let mut sm = Shared::<[f32]>::new_slice(256usize);
    let k = CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize;
    let d = d as usize;
    let ok = k < chunks as usize;
    let mut ss = 0.0f32;
    if ok {
        let mut i = UNIT_POS as usize;
        while i < d {
            let v = x[k * d + i];
            ss += v * v;
            i += CUBE_DIM_X as usize;
        }
    }
    let tot = lane_sum(&mut sm, ss, false);
    if ok {
        let r = 1.0f32 / Sqrt::sqrt(tot + eps);
        let mut i = UNIT_POS as usize;
        while i < d {
            x[k * d + i] = x[k * d + i] * r;
            i += CUBE_DIM_X as usize;
        }
    }
}

/// `ggml_gated_delta_net` for one token and its read through the output gate. A row of a head's state (`d` values) is shared
/// among `lanes` units, `128 / lanes` rows a cube: a product of the row with a key is each unit's part summed through shared
/// memory, the row's change is each unit's own values.
/// `mx`: q `[head][d]`, then k `[update][head][d]` (both of unit length), then the values `[update][head][v]`. `g`: the layer's
/// products on its input; beta `[update][head]` at `beta_off`, alpha `[head]` at `alpha_off`, the gate `[head][v]` at `gate_off`.
/// `cst`: `dt_b [head]`, then `a [head]`. `state`: `[head][v][d]`. The decay (`exp(clamp(softplus(alpha + dt_b) * a, decay_min, 0))`)
/// applies on the first update only; the read with q comes after the last. `out[head][v] = read / sqrt(d) * silu(gate)`.
#[cube(launch)]
fn delta_update_kernel(mx: &[f32], g: &[f32], cst: &[f32], state: &mut [f32], out: &mut [f32], heads: u32, d: u32, v: u32, beta_off: u32, alpha_off: u32, gate_off: u32, decay_min: f32, #[comptime] r: usize, #[comptime] lanes: usize) {
    let mut sm = Shared::<[f32]>::new_slice(128usize);
    let u = UNIT_POS as usize;
    let lane = u % lanes;
    let per = comptime!(128usize / lanes);
    let cube = CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize;
    let p = cube * per + u / lanes;
    let (h, d, v) = (heads as usize, d as usize, v as usize);
    let ok = p < h * v;
    let mut hh = 0usize;
    let mut decay = 1.0f32;
    if ok {
        hh = p / v;
        let al = g[alpha_off as usize + hh] + cst[hh];
        let mut sp = al;
        if al <= 20.0f32 {
            sp = Log::ln(1.0f32 + Exp::exp(al));
        }
        let mut gg = sp * cst[h + hh];
        if decay_min < 0.0f32 {
            if gg < decay_min {
                gg = decay_min;
            }
            if gg > 0.0f32 {
                gg = 0.0f32;
            }
        }
        decay = Exp::exp(gg);
    }
    let j = p - hh * v;
    let row = p * d;
    // the values lie behind q and the keys
    let vals = h * d * comptime!(1usize + r);
    #[unroll]
    for uu in 0..r {
        let kb = (h + (uu * h + hh)) * d;
        let mut part = 0.0f32;
        if ok {
            let mut i = lane;
            while i < d {
                part = fma(state[row + i], mx[kb + i], part);
                i += lanes;
            }
        }
        sm[u] = part;
        sync_cube();
        let mut s = comptime!(lanes / 2usize).runtime();
        while s > 0usize {
            if lane < s {
                sm[u] += sm[u + s];
            }
            sync_cube();
            s = s / 2usize;
        }
        let dot = sm[u - lane];
        sync_cube();
        if ok {
            let b = 1.0f32 / (1.0f32 + Exp::exp(0.0f32 - g[beta_off as usize + uu * h + hh]));
            let mut dec = 1.0f32;
            if uu == 0usize {
                dec = decay;
            }
            // (decay * row) . k = decay * (row . k)
            let delta = (mx[vals + (uu * h + hh) * v + j] - dec * dot) * b;
            let mut i = lane;
            while i < d {
                state[row + i] = fma(delta, mx[kb + i], dec * state[row + i]);
                i += lanes;
            }
        }
    }
    let mut part = 0.0f32;
    if ok {
        let mut i = lane;
        while i < d {
            part = fma(state[row + i], mx[hh * d + i], part);
            i += lanes;
        }
    }
    sm[u] = part;
    sync_cube();
    let mut s = comptime!(lanes / 2usize).runtime();
    while s > 0usize {
        if lane < s {
            sm[u] += sm[u + s];
        }
        sync_cube();
        s = s / 2usize;
    }
    if ok && lane == 0usize {
        let z = g[gate_off as usize + p];
        out[p] = sm[u] / Sqrt::sqrt(d as f32) * (z / (1.0f32 + Exp::exp(0.0f32 - z)));
    }
}

/// `x[k*n ..][..n] *= w[w_off + k*n ..] / sqrt(mean of its squares + eps)` for the chunks `k < chunks`, a cube a chunk.
#[cube(launch)]
fn chunk_norm_kernel(x: &mut [f32], w: &[f32], chunks: u32, n: u32, w_off: u32, eps: f32) {
    let mut sm = Shared::<[f32]>::new_slice(256usize);
    let k = CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize;
    let n = n as usize;
    let ok = k < chunks as usize;
    let mut ss = 0.0f32;
    if ok {
        let mut i = UNIT_POS as usize;
        while i < n {
            let v = x[k * n + i];
            ss += v * v;
            i += CUBE_DIM_X as usize;
        }
    }
    let tot = lane_sum(&mut sm, ss, false);
    if ok {
        let r = 1.0f32 / Sqrt::sqrt(tot / (n as f32) + eps);
        let mut i = UNIT_POS as usize;
        while i < n {
            x[k * n + i] = x[k * n + i] * r * w[w_off as usize + k * n + i];
            i += CUBE_DIM_X as usize;
        }
    }
}

fn grid(cubes: usize) -> CubeCount {
    let gx = cubes.clamp(1, 32768);
    CubeCount::Static(gx as u32, cubes.div_ceil(gx).max(1) as u32, 1)
}

/// The sizes of a gated delta-net layer.
#[derive(Clone, Copy, Debug)]
pub struct DeltaShape {
    pub heads: usize,
    /// key width
    pub d: usize,
    /// value width
    pub v: usize,
    /// updates a token
    pub r: usize,
    /// taps of the convolution
    pub kd: usize,
    pub decay_min: f32,
    pub eps: f32,
}

impl DeltaShape {
    /// Channels of the convolution: q, the keys, the values.
    pub fn channels(&self) -> usize {
        self.heads * (self.d + self.r * (self.d + self.v))
    }
    pub fn conv_len(&self) -> usize {
        (self.kd - 1) * self.channels()
    }
    pub fn state_len(&self) -> usize {
        self.heads * self.v * self.d
    }
    /// Floats of the layer's products on its input that the delta-net reads: q, k, v, beta, alpha, gate, in this order.
    pub fn group_len(&self) -> usize {
        self.channels() + self.r * self.heads + self.heads + self.heads * self.v
    }
}

/// A gated delta-net layer on a card: its constants and the state of the sequence being read.
pub struct DeltaNet {
    pub shape: DeltaShape,
    /// the convolution's weights, a run of channels a tap
    taps: Handle,
    /// `dt_b`, `a`, then the norm's weight of every head
    cst: Handle,
    /// the convolution's window and the heads' states: what a sequence has built up in this layer
    pub conv: Handle,
    pub state: Handle,
    /// units a row of a head's state is shared among in the state's update (a power of two up to 128; [`DELTA_LANES`] unless set)
    pub lanes: usize,
}

/// Units a row of a head's state is shared among when the caller has no measurement for the card.
pub const DELTA_LANES: usize = 32;

impl DeltaNet {
    /// `taps`: `[tap][channel]`; `dt_b`, `a`: a value a head; `norm`: `[head][v]`. The state starts at zero.
    pub fn new(g: &Gpu, shape: DeltaShape, taps: &[f32], dt_b: &[f32], a: &[f32], norm: &[f32]) -> Result<Self, String> {
        let s = &shape;
        if taps.len() != s.kd * s.channels() || dt_b.len() != s.heads || a.len() != s.heads || norm.len() != s.heads * s.v || s.kd < 2 || s.d > 256 * 64 {
            return Err(format!("DeltaNet: {} taps, {} dt_b, {} a, {} norm weights for {s:?}", taps.len(), dt_b.len(), a.len(), norm.len()));
        }
        let mut cst = dt_b.to_vec();
        cst.extend_from_slice(a);
        cst.extend_from_slice(norm);
        Ok(DeltaNet { shape, taps: g.upload_f32(taps), cst: g.upload_f32(&cst), conv: g.upload_f32(&vec![0f32; s.conv_len()]), state: g.upload_f32(&vec![0f32; s.state_len()]), lanes: DELTA_LANES })
    }

    /// One token: from the layer's products on its input (`grp`, [`DeltaShape::group_len`] floats from `g_off`) to the input of
    /// the output product, `y[head][v]` (the heads' reads through the gate, normed). `mx` is room for [`DeltaShape::channels`]
    /// floats. Moves the layer's state on by the token.
    #[allow(clippy::too_many_arguments)]
    pub fn step(&self, g: &Gpu, grp: &Handle, grp_len: usize, g_off: usize, mx: &Handle, mx_len: usize, y: &Handle, y_len: usize) {
        let s = &self.shape;
        let ch = s.channels();
        assert!(g_off + s.group_len() <= grp_len && ch <= mx_len && s.heads * s.v <= y_len);
        unsafe {
            conv_silu_kernel::launch(&g.client, grid(ch.div_ceil(256)), CubeDim::new_1d(256), BufferArg::from_raw_parts(grp.clone(), grp_len), BufferArg::from_raw_parts(self.taps.clone(), s.kd * ch), BufferArg::from_raw_parts(self.conv.clone(), s.conv_len()), BufferArg::from_raw_parts(mx.clone(), mx_len), ch as u32, g_off as u32, s.kd);
        }
        g.tr("nc_conv_silu", ch);
        // q and the keys: the first heads * (1 + r) chunks of d
        let chunks = s.heads * (1 + s.r);
        unsafe {
            l2_chunks_kernel::launch(&g.client, grid(chunks), CubeDim::new_1d(256), BufferArg::from_raw_parts(mx.clone(), mx_len), chunks as u32, s.d as u32, 1e-6);
        }
        g.tr("nc_l2_chunks", chunks);
        let rows = s.heads * s.v;
        assert!(self.lanes.is_power_of_two() && self.lanes <= 128, "DeltaNet: {} lanes", self.lanes);
        let (beta_off, alpha_off) = (g_off + ch, g_off + ch + s.r * s.heads);
        unsafe {
            delta_update_kernel::launch(
                &g.client,
                grid(rows.div_ceil(128 / self.lanes)),
                CubeDim::new_1d(128),
                BufferArg::from_raw_parts(mx.clone(), mx_len),
                BufferArg::from_raw_parts(grp.clone(), grp_len),
                BufferArg::from_raw_parts(self.cst.clone(), 2 * s.heads + rows),
                BufferArg::from_raw_parts(self.state.clone(), s.state_len()),
                BufferArg::from_raw_parts(y.clone(), y_len),
                s.heads as u32,
                s.d as u32,
                s.v as u32,
                beta_off as u32,
                alpha_off as u32,
                (alpha_off + s.heads) as u32,
                s.decay_min,
                s.r,
                self.lanes,
            );
        }
        g.tr("nc_delta_update", rows);
        unsafe {
            chunk_norm_kernel::launch(&g.client, grid(s.heads), CubeDim::new_1d(256), BufferArg::from_raw_parts(y.clone(), y_len), BufferArg::from_raw_parts(self.cst.clone(), 2 * s.heads + rows), s.heads as u32, s.v as u32, (2 * s.heads) as u32, s.eps);
        }
        g.tr("nc_chunk_norm", s.heads);
    }
}

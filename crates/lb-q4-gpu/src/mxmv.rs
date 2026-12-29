//! MXFP4 matvec for one token, exponent bytes and value nibbles in separate buffers (a 17-byte block straddles words; split, every load is
//! aligned and the device copy is the size of the file). `lanes` units share a row and `128 / lanes` rows share a cube and its copy of x,
//! as in [`crate::q8mv`] and `fp4::nv_multi`. One form serves a plain matrix and a stack of expert matrices picked by id.
//! Checked against `lb_gguf` by `tests/mxmv.rs`; the generic kernel of the same type is `fp4::qmv_multi`.
//!
//! A block is 32 values: E8M0 byte `e` (scale `2^(e-128)`), then 16 bytes, byte j low nibble = value j, high nibble = value j+16, a value
//! is `LEVELS[code] * scale` (`lb_gguf::types`). `sub` reads a code as the bits of a small float (`fp4::raw_level`, no conversion): x is
//! lifted by 2^60 on the way into shared memory and the scale carries the other 2^67, so the device must keep f32 subnormals (CUDA does)
//! and no exponent byte may exceed [`SUB_MAX_E`].

use crate::fp4::{e8m0_half, lv};
use crate::store::Gpu;
use cubecl::prelude::*;
use cubecl::server::Handle;
use lb_gguf::{GgmlType, QuantMat};

/// Units per row when the caller has no measurement for the card.
pub const LANES: usize = 4;
/// Most tokens one [`MxMat::mv`] takes.
pub const MAX_M: usize = 256;
/// Largest exponent byte the `sub` form can scale (`2^(e-128) * 2^67` must stay a finite f32).
pub const SUB_MAX_E: u8 = 188;

/// `2^(e-128)`, times 2^67 with `sub` (then `e <= SUB_MAX_E`).
#[cube]
fn scale(e: u32, #[comptime] sub: bool) -> f32 {
    if sub {
        f32::reinterpret((e + 66u32) << 23u32)
    } else {
        e8m0_half(e)
    }
}

#[cube(launch)]
fn mx_kernel(qs: &[u32], ex: &[u32], x: &[f32], ids: &[u32], out: &mut [f32], rows: u32, cols: u32, x_off: u32, x_stride: u32, x_div: u32, o_off: u32, o_stride: u32, nk: u32, id_off: u32, #[comptime] xlen: usize, #[comptime] lanes: usize, #[comptime] sub: bool) {
    let mut xl = Shared::<[f32]>::new_slice(xlen);
    let mut sm = Shared::<[f32]>::new_slice(128usize);
    let u = UNIT_POS as usize;
    let lane = u % lanes;
    let per = comptime!(128usize / lanes);
    let cube = CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize;
    let gr = cube * per + u / lanes;
    let r_n = rows as usize;
    let kc = cube * per / r_n;
    let mut lift = 1.0f32;
    if sub {
        lift = 1.152_921_5e18f32; // 2^60
    }
    if kc < nk as usize {
        let xo = x_off as usize + (kc / x_div as usize + ids[id_off as usize + 2usize * kc + 1usize] as usize) * x_stride as usize;
        let mut i = u;
        while i < cols as usize {
            xl[i] = x[xo + i] * lift;
            i += 128usize;
        }
    }
    sync_cube();
    let nb = cols as usize / 32usize;
    // a single matrix may end inside a cube; stacked ones are whole cubes (asserted by the caller)
    let ok = gr < r_n * nk as usize;
    let mut acc = 0.0f32;
    if ok {
        let b0 = (ids[id_off as usize + 2usize * kc] as usize * r_n + (gr - kc * r_n)) * nb;
        let mut b = lane;
        while b < nb {
            let blk = b0 + b;
            let d = scale((ex[blk >> 2usize] >> (((blk & 3usize) * 8usize) as u32)) & 255u32, sub);
            let wb = blk * 4usize;
            let xv = b * 32usize;
            let mut p = 0.0f32;
            #[unroll]
            for k in 0..4usize {
                let q = qs[wb + k];
                #[unroll]
                for i in 0..4usize {
                    p = fma(lv(q >> (8u32 * i as u32), sub), xl[xv + 4usize * k + i], p);
                    p = fma(lv(q >> (8u32 * i as u32 + 4u32), sub), xl[xv + 4usize * k + i + 16usize], p);
                }
            }
            acc = fma(p, d, acc);
            b += lanes;
        }
    }
    sm[u] = acc;
    sync_cube();
    let mut s = comptime!(lanes / 2usize).runtime();
    while s > 0usize {
        if lane < s {
            sm[u] += sm[u + s];
        }
        sync_cube();
        s = s / 2usize;
    }
    if lane == 0usize && ok {
        out[o_off as usize + kc * o_stride as usize + gr - kc * r_n] = sm[u];
    }
}

/// An MXFP4 matrix, or a stack of equal ones, on the card.
#[derive(Clone)]
pub struct MxMat {
    qs: Handle,
    ex: Handle,
    ex_words: usize,
    /// Rows of one matrix, and how many are stacked.
    pub rows: usize,
    pub cols: usize,
    pub n: usize,
    /// Largest exponent byte in the stack: `sub` is refused above [`SUB_MAX_E`].
    pub max_e: u8,
    zero: Handle,
}

impl MxMat {
    /// `n` stacked matrices: `w.rows` must be a multiple of `n`.
    pub fn upload(gpu: &Gpu, w: &QuantMat<'_>, n: usize) -> Result<Self, String> {
        if w.ty != GgmlType::MXFP4 || w.cols % 32 != 0 || n == 0 || w.rows % n != 0 {
            return Err(format!("MxMat: {} {} x {} in {n}", w.ty.name(), w.rows, w.cols));
        }
        Self::upload_parts(gpu, w.rows / n, w.cols, &[w.bytes])
    }

    /// A stack from pieces of file bytes laid end to end (each a whole number of `rows x cols` matrices): the experts a card holds need
    /// not lie together in the file.
    pub fn upload_parts(gpu: &Gpu, rows: usize, cols: usize, parts: &[&[u8]]) -> Result<Self, String> {
        let mb = rows * cols / 32 * 17;
        if cols % 32 != 0 || mb == 0 || parts.iter().any(|p| p.len() % mb != 0) {
            return Err(format!("MxMat: pieces are not whole {rows} x {cols} matrices"));
        }
        let nb: usize = parts.iter().map(|p| p.len() / 17).sum();
        let mut qs = Vec::with_capacity(nb * 4);
        let mut ex = vec![0u32; nb.div_ceil(4) + 1];
        let (mut i, mut max_e) = (0usize, 0u8);
        for b in parts.iter().flat_map(|p| p.chunks_exact(17)) {
            ex[i >> 2] |= (b[0] as u32) << ((i & 3) * 8);
            max_e = max_e.max(b[0]);
            qs.extend(b[1..].chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])));
            i += 1;
        }
        let ex_words = ex.len();
        Ok(MxMat { qs: gpu.upload_u32(qs), ex: gpu.upload_u32(ex), ex_words, rows, cols, n: nb * 17 / mb, max_e, zero: gpu.upload_u32(vec![0; 2 * MAX_M]) })
    }

    pub fn bytes_on_device(&self) -> usize {
        self.n * self.rows * self.cols / 32 * 16 + self.ex_words * 4
    }

    /// Whether [`Self::go`] may run with `sub` on this card for this stack.
    pub fn sub_ok(&self, g: &Gpu) -> bool {
        g.is_cuda() && self.max_e <= SUB_MAX_E
    }

    /// Lane counts [`Self::go`] accepts for `nk` products: powers of two up to 128 whose cubes the rows fill.
    pub fn lanes_ok(&self, lanes: usize, nk: usize) -> bool {
        lanes.is_power_of_two() && lanes <= 128 && (nk == 1 || self.rows % (128 / lanes) == 0)
    }

    /// `m` tokens: `out[o_off + t*o_stride ..] = W . x[x_off + t*x_stride ..]`.
    #[allow(clippy::too_many_arguments)]
    pub fn mv(&self, g: &Gpu, x: &Handle, x_len: usize, (x_off, x_stride): (usize, usize), out: &Handle, out_len: usize, (o_off, o_stride): (usize, usize), m: usize, lanes: usize, sub: bool) {
        assert!(m <= MAX_M && self.n == 1);
        self.go(g, x, x_len, (x_off, x_stride, 1), out, out_len, (o_off, o_stride), m, (&self.zero, 2 * MAX_M, 0), lanes, sub);
    }

    /// Routed pairs: `out[p*rows ..] = W[ids[2p]] . x[(p / x_div) * x_stride ..]`, `p < np`.
    #[allow(clippy::too_many_arguments)]
    pub fn multi(&self, g: &Gpu, x: &Handle, x_len: usize, x_stride: usize, x_div: usize, out: &Handle, np: usize, ids: &Handle, lanes: usize, sub: bool) {
        self.go(g, x, x_len, (0, x_stride, x_div), out, np * self.rows, (0, self.rows), np, (ids, 2 * np, 0), lanes, sub);
    }

    /// The general form: product `k < nk` is matrix `ids[ids_off + 2k]` of the stack times `x[x_off + (k / x_div + ids[ids_off + 2k + 1]) *
    /// x_stride ..]`, written to `out[o_off + k * o_stride ..]`; `ids_len` is the length of the ids buffer. With `x_div` = `nk` or more the
    /// second word alone names the input: tokens that pick different numbers of experts share a launch.
    #[allow(clippy::too_many_arguments)]
    pub fn go(&self, g: &Gpu, x: &Handle, x_len: usize, (x_off, x_stride, x_div): (usize, usize, usize), out: &Handle, out_len: usize, (o_off, o_stride): (usize, usize), nk: usize, (ids, ids_len, ids_off): (&Handle, usize, usize), lanes: usize, sub: bool) {
        let per = 128 / lanes;
        assert!(self.lanes_ok(lanes, nk), "mxmv: {} rows do not fill cubes of {per} (lanes {lanes})", self.rows);
        assert!(!sub || self.max_e <= SUB_MAX_E, "mxmv: exponent byte {} is too large for the sub form", self.max_e);
        let groups = (self.rows * nk).div_ceil(per);
        let gx = groups.clamp(1, 32768);
        let gy = groups.div_ceil(gx);
        let nb = self.n * self.rows * self.cols / 32;
        unsafe {
            mx_kernel::launch(
                &g.client,
                CubeCount::Static(gx as u32, gy as u32, 1),
                CubeDim::new_1d(128),
                BufferArg::from_raw_parts(self.qs.clone(), nb * 4),
                BufferArg::from_raw_parts(self.ex.clone(), self.ex_words),
                BufferArg::from_raw_parts(x.clone(), x_len),
                BufferArg::from_raw_parts(ids.clone(), ids_len),
                BufferArg::from_raw_parts(out.clone(), out_len),
                self.rows as u32,
                self.cols as u32,
                x_off as u32,
                x_stride as u32,
                x_div as u32,
                o_off as u32,
                o_stride as u32,
                nk as u32,
                ids_off as u32,
                self.cols,
                lanes,
                sub,
            );
        }
        g.tr("mxmv", self.rows * nk);
    }
}

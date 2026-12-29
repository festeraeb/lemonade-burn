//! Q8_0 matvec for one token, scales and bytes in separate buffers (a 34-byte block straddles words; split, every load is aligned).
//! `lanes` units share a row and `128 / lanes` rows share a cube and its copy of x, as in `fp4::nv_multi`. One form serves a plain matrix
//! and a stack of expert matrices picked by id. Checked against `lb_gguf` by `tests/q8mv.rs`.

use crate::store::Gpu;
use cubecl::prelude::*;
use cubecl::server::Handle;
use lb_gguf::{GgmlType, QuantMat};

/// Units per row: the fastest of 4, 8, 16 on a P100 for every shape but the smallest (`tests/q8mv.rs`).
pub const LANES: usize = 4;
/// Most tokens one [`Q8Mat::mv`] takes.
pub const MAX_M: usize = 256;

#[cube(launch)]
fn q8_kernel(qs: &[u32], sc: &[f32], x: &[f32], ids: &[u32], out: &mut [f32], rows: u32, cols: u32, x_off: u32, x_stride: u32, x_div: u32, o_off: u32, o_stride: u32, nk: u32, #[comptime] xlen: usize, #[comptime] lanes: usize) {
    let mut xl = Shared::<[f32]>::new_slice(xlen);
    let mut sm = Shared::<[f32]>::new_slice(128usize);
    let u = UNIT_POS as usize;
    let lane = u % lanes;
    let per = comptime!(128usize / lanes);
    let cube = CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize;
    let gr = cube * per + u / lanes;
    let r_n = rows as usize;
    let kc = cube * per / r_n;
    if kc < nk as usize {
        let xo = x_off as usize + kc / x_div as usize * x_stride as usize;
        let mut i = u;
        while i < cols as usize {
            xl[i] = x[xo + i];
            i += 128usize;
        }
    }
    sync_cube();
    let nb = cols as usize / 32usize;
    // a single matrix may end inside a cube; stacked ones are whole cubes (asserted by the caller)
    let ok = gr < r_n * nk as usize;
    let mut acc = 0.0f32;
    if ok {
        let b0 = (ids[2usize * kc] as usize * r_n + (gr - kc * r_n)) * nb;
        let mut b = lane;
        while b < nb {
            let mut p = 0.0f32;
            let wb = (b0 + b) * 8usize;
            let xv = b * 32usize;
            #[unroll]
            for j in 0..8usize {
                let q = qs[wb + j];
                #[unroll]
                for i in 0..4usize {
                    let v = i32::reinterpret(q << (24u32 - 8u32 * i as u32)) >> 24i32;
                    p = fma(v as f32, xl[xv + 4usize * j + i], p);
                }
            }
            acc = fma(p, sc[b0 + b], acc);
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

/// A Q8_0 matrix, or a stack of equal ones, on the card.
#[derive(Clone)]
pub struct Q8Mat {
    qs: Handle,
    sc: Handle,
    /// Rows of one matrix, and how many are stacked.
    pub rows: usize,
    pub cols: usize,
    pub n: usize,
    zero: Handle,
}

impl Q8Mat {
    /// `n` stacked matrices: `w.rows` must be a multiple of `n`.
    pub fn upload(gpu: &Gpu, w: &QuantMat<'_>, n: usize) -> Result<Self, String> {
        if w.ty != GgmlType::Q8_0 || w.cols % 32 != 0 || w.rows % n != 0 {
            return Err(format!("Q8Mat: {} {} x {} in {n}", w.ty.name(), w.rows, w.cols));
        }
        let nb = w.rows * w.cols / 32;
        let mut qs = Vec::with_capacity(nb * 8);
        let mut sc = Vec::with_capacity(nb);
        for b in w.bytes.chunks_exact(34) {
            sc.push(half::f16::from_le_bytes([b[0], b[1]]).to_f32());
            qs.extend(b[2..].chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])));
        }
        Ok(Q8Mat { qs: gpu.upload_u32(qs), sc: gpu.upload_f32(&sc), rows: w.rows / n, cols: w.cols, n, zero: gpu.upload_u32(vec![0; 2 * MAX_M]) })
    }

    /// Rows `r0 .. r0 + rows` of a plain matrix as a matrix of their own, same memory.
    pub fn view(&self, r0: usize, rows: usize) -> Self {
        assert!(self.n == 1 && r0 + rows <= self.rows);
        let nb = r0 * self.cols / 32;
        Q8Mat { qs: self.qs.clone().offset_start(nb as u64 * 32), sc: self.sc.clone().offset_start(nb as u64 * 4), rows, ..self.clone() }
    }

    pub fn bytes_on_device(&self) -> usize {
        self.n * self.rows * self.cols / 32 * 36
    }

    /// The same memory for [`crate::iqgemm`], where tokens share a weight's unpacking: the matrix (one of the stack, `rows * cols` bytes apart) and
    /// the scales, which go in as its table.
    pub fn shared(&self) -> (crate::iq::IqMat, &Handle) {
        let mat = crate::iq::IqMat { w: self.qs.clone(), w_words: self.n * self.rows * self.cols / 4, kind: crate::iq::K_Q8S, rows: self.rows, cols: self.cols, row_bytes: self.cols, w_off: 0 };
        (mat, &self.sc)
    }

    /// `m` tokens: `out[o_off + t*o_stride ..] = W . x[x_off + t*x_stride ..]`.
    #[allow(clippy::too_many_arguments)]
    pub fn mv(&self, g: &Gpu, x: &Handle, x_len: usize, (x_off, x_stride): (usize, usize), out: &Handle, out_len: usize, (o_off, o_stride): (usize, usize), m: usize) {
        assert!(m <= MAX_M && self.n == 1);
        self.go(g, x, x_len, (x_off, x_stride, 1), out, out_len, (o_off, o_stride), m, &self.zero, 2 * MAX_M, LANES);
    }

    /// Routed pairs: `out[p*rows ..] = W[ids[2p]] . x[(p / x_div) * x_stride ..]`, `p < np`.
    #[allow(clippy::too_many_arguments)]
    pub fn multi(&self, g: &Gpu, x: &Handle, x_len: usize, x_stride: usize, x_div: usize, out: &Handle, np: usize, ids: &Handle) {
        self.go(g, x, x_len, (0, x_stride, x_div), out, np * self.rows, (0, self.rows), np, ids, 2 * np, LANES);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn go(&self, g: &Gpu, x: &Handle, x_len: usize, (x_off, x_stride, x_div): (usize, usize, usize), out: &Handle, out_len: usize, (o_off, o_stride): (usize, usize), nk: usize, ids: &Handle, ids_len: usize, lanes: usize) {
        let per = 128 / lanes;
        assert!(nk == 1 || self.rows % per == 0, "q8mv: {} rows do not fill cubes of {per}", self.rows);
        let groups = (self.rows * nk).div_ceil(per);
        let gx = groups.clamp(1, 32768);
        let gy = groups.div_ceil(gx);
        let nb = self.n * self.rows * self.cols / 32;
        unsafe {
            q8_kernel::launch(
                &g.client,
                CubeCount::Static(gx as u32, gy as u32, 1),
                CubeDim::new_1d(128),
                BufferArg::from_raw_parts(self.qs.clone(), nb * 8),
                BufferArg::from_raw_parts(self.sc.clone(), nb),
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
                self.cols,
                lanes,
            );
        }
        g.tr("q8mv", self.rows * nk);
    }
}

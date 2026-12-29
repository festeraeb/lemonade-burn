//! Generic matvec at file density for the GGUF 4-bit float types MXFP4 and NVFP4.
//!
//! Same scheme as [`crate::iq`]: the weight bytes go to the device untouched (little-endian u32 words; a row need not start
//! on a word), one 32-lane group per output row, lane `l` takes the 32-value sub-blocks `l, l+32, ...`, shared-memory tree
//! reduce, f32 activation and output. The decoders transcribe `lb_gguf::types`:
//!   * MXFP4: 17-byte block of 32 values: E8M0 byte `e` (scale `2^(e-128)`), then 16 bytes; byte j low nibble = value j,
//!     high nibble = value j+16; value = `LEVELS[code] * scale`.
//!   * NVFP4: 36-byte block of 64 values: four UE4M3 scale bytes (one per 16 values, `ue4m3_half`: sign ignored, 0 and 0x7F
//!     decode to 0), then `qs[32]`; sub-block s (16 values), byte j (0..8) = `qs[8s+j]`: low nibble value `16s+j`, high nibble
//!     `16s+j+8`.
//!
//! `LEVELS` is the E2M1 code doubled as an integer: 0,1,2,3,4,6,8,12 and the negatives (code >= 8). Scales are exact powers of
//! two times small integers, so only the summation order differs from `lb_gguf`. A 32-value sub-block is one MXFP4 block or
//! half an NVFP4 block (two 16-value scale groups). Checked by `tests/fp4_matvec.rs`.

use crate::store::Gpu;
use cubecl::prelude::*;
use cubecl::server::Handle;
use lb_gguf::GgmlType;

pub const K_MXFP4: u32 = 0;
pub const K_NVFP4: u32 = 1;

pub fn kind_of(t: GgmlType) -> Option<u32> {
    match t {
        GgmlType::MXFP4 => Some(K_MXFP4),
        GgmlType::NVFP4 => Some(K_NVFP4),
        _ => None,
    }
}

#[cube]
fn b8(w: &[u32], i: usize) -> u32 {
    (w[i >> 2usize] >> (((i & 3usize) * 8usize) as u32)) & 255u32
}

/// The little-endian u32 at an arbitrary byte offset `i` (two word loads, funnel shift; `s = 0` is handled without a shift by 32).
#[cube]
fn fw(w: &[u32], i: usize) -> u32 {
    let a = i >> 2usize;
    let s = ((i & 3usize) * 8usize) as u32;
    (w[a] >> s) | ((w[a + 1usize] << (31u32 - s)) << 1u32)
}

/// `lb_gguf::MXFP4_LEVELS[code]` (code < 16): E2M1 doubled, sign in bit 3.
#[cube]
fn level(c: u32) -> f32 {
    let m = c & 7u32;
    let mut v = m as f32;
    if m == 5u32 {
        v = 6.0f32;
    } else if m == 6u32 {
        v = 8.0f32;
    } else if m == 7u32 {
        v = 12.0f32;
    }
    v * (1.0f32 - 2.0f32 * ((c >> 3u32) as f32))
}

/// `lb_gguf::e8m0_half`: `2^(e-128)`, e = 0 and 1 are f32 subnormals.
#[cube]
pub(crate) fn e8m0_half(e: u32) -> f32 {
    let mut bits = (e - 1u32) << 23u32;
    if e < 2u32 {
        bits = 0x0020_0000u32 << e;
    }
    f32::reinterpret(bits)
}

/// `lb_gguf::ue4m3_half`.
#[cube]
pub(crate) fn ue4m3_half(x: u32) -> f32 {
    let a = x & 127u32;
    let e = a >> 3u32;
    let m = a & 7u32;
    // e > 0: (1 + m/8) * 2^(e-7) * 0.5 = exponent field e + 119; e = 0: m * 2^-9 * 0.5
    let mut v = f32::reinterpret(((e + 119u32) << 23u32) | (m << 20u32));
    if e == 0u32 {
        v = m as f32 * 9.765625e-4f32;
    }
    if a == 0u32 || a == 127u32 {
        v = 0.0f32;
    }
    v
}

/// Partial dot of the 32 values of sub-block `sb` of the row whose bytes start at `base` with `x[xo + sb*32 ..]`.
#[cube]
fn sub_dot(w: &[u32], x: &[f32], base: usize, sb: usize, xo: usize, #[comptime] kind: u32) -> f32 {
    let mut acc = 0.0f32;
    let xs = xo + sb * 32usize;
    if kind == 0u32 {
        let blk = base + sb * 17usize;
        let d = e8m0_half(b8(w, blk));
        for k in 0..4usize {
            let q = fw(w, blk + 1usize + 4usize * k);
            for i in 0..4usize {
                let by = (q >> (8u32 * i as u32)) & 255u32;
                acc += level(by & 15u32) * x[xs + 4usize * k + i];
                acc += level(by >> 4u32) * x[xs + 4usize * k + i + 16usize];
            }
        }
        acc = acc * d;
    } else {
        let blk = base + (sb / 2usize) * 36usize;
        let half = sb % 2usize;
        let sc = fw(w, blk);
        for k in 0..2usize {
            let s = 2usize * half + k;
            let d = ue4m3_half((sc >> (8u32 * s as u32)) & 255u32);
            let xv = xs + 16usize * k;
            let mut p = 0.0f32;
            for h in 0..2usize {
                let q = fw(w, blk + 4usize + 8usize * s + 4usize * h);
                for i in 0..4usize {
                    let by = (q >> (8u32 * i as u32)) & 255u32;
                    p += level(by & 15u32) * x[xv + 4usize * h + i];
                    p += level(by >> 4u32) * x[xv + 4usize * h + i + 8usize];
                }
            }
            acc += p * d;
        }
    }
    acc
}

/// `out[o_off + r] = W[r, :] . x[x_off ..]` for `r < rows`. `w_off` = byte offset of row 0 inside `w`.
#[cube(launch)]
fn qmv_kernel(w: &[u32], x: &[f32], out: &mut [f32], rows: u32, cols: u32, row_bytes: u32, w_off: u32, x_off: u32, o_off: u32, #[comptime] kind: u32) {
    let mut sm = Shared::<[f32]>::new_slice(128usize);
    let lane = (UNIT_POS % 32u32) as usize;
    let rl = (UNIT_POS / 32u32) as usize;
    let cube = CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize;
    let row = cube * 4usize + rl;
    let nsb = cols as usize / 32usize;
    let mut acc = 0.0f32;
    if row < rows as usize {
        let base = w_off as usize + row * row_bytes as usize;
        let mut sb = lane;
        while sb < nsb {
            acc += sub_dot(w, x, base, sb, x_off as usize, kind);
            sb += 32usize;
        }
    }
    sm[UNIT_POS as usize] = acc;
    sync_cube();
    let mut s = 16usize;
    while s > 0usize {
        if lane < s {
            sm[UNIT_POS as usize] += sm[UNIT_POS as usize + s];
        }
        sync_cube();
        s = s / 2usize;
    }
    if lane == 0usize && row < rows as usize {
        out[o_off as usize + row] = sm[UNIT_POS as usize];
    }
}

/// A matrix (or a view of rows of one) on the device: raw file bytes.
#[derive(Clone)]
pub struct Fp4Mat {
    pub w: Handle,
    pub w_words: usize,
    pub kind: u32,
    pub rows: usize,
    pub cols: usize,
    pub row_bytes: usize,
    pub w_off: usize,
}

impl Fp4Mat {
    /// Upload `bytes` (rows x row_bytes, as in the file) as words. `cols` must be a multiple of 32 (MXFP4) / 64 (NVFP4).
    pub fn upload(gpu: &Gpu, ty: GgmlType, rows: usize, cols: usize, bytes: &[u8]) -> Result<Self, String> {
        let kind = kind_of(ty).ok_or_else(|| format!("no fp4 kernel for {}", ty.name()))?;
        let row_bytes = ty.row_bytes(cols).ok_or("row bytes (cols not a multiple of the block)")?;
        if bytes.len() != rows * row_bytes {
            return Err(format!("{} bytes for {rows} x {row_bytes}", bytes.len()));
        }
        let mut words = vec![0u32; bytes.len().div_ceil(4) + 1];
        for (i, c) in bytes.chunks(4).enumerate() {
            let mut b = [0u8; 4];
            b[..c.len()].copy_from_slice(c);
            words[i] = u32::from_le_bytes(b);
        }
        let w_words = words.len();
        Ok(Self { w: gpu.upload_u32(words), w_words, kind, rows, cols, row_bytes, w_off: 0 })
    }
    pub fn bytes_on_device(&self) -> usize {
        self.w_words * 4
    }

    /// The same memory for [`crate::iqgemm`], where tokens share a weight's unpacking.
    pub fn shared(&self) -> crate::iq::IqMat {
        let kind = if self.kind == K_NVFP4 { crate::iq::K_NVFP4 } else { crate::iq::K_MXFP4 };
        crate::iq::IqMat { w: self.w.clone(), w_words: self.w_words, kind, rows: self.rows, cols: self.cols, row_bytes: self.row_bytes, w_off: self.w_off }
    }
}

/// Launch `out[o_off ..][r] = m.row(r) . x[x_off ..]`. `x_len` / `out_len` are the buffer lengths in floats.
#[allow(clippy::too_many_arguments)]
pub fn qmv(gpu: &Gpu, m: &Fp4Mat, x: &Handle, x_len: usize, x_off: usize, out: &Handle, out_len: usize, o_off: usize) {
    // 4 rows per cube; a 2-D grid because wgpu limits one dispatch dimension to 65535
    let groups = m.rows.div_ceil(4);
    let gx = groups.clamp(1, 32768);
    let gy = groups.div_ceil(gx).max(1);
    unsafe {
        qmv_kernel::launch(
            &gpu.client,
            CubeCount::Static(gx as u32, gy as u32, 1),
            CubeDim::new_1d(128),
            BufferArg::from_raw_parts(m.w.clone(), m.w_words),
            BufferArg::from_raw_parts(x.clone(), x_len),
            BufferArg::from_raw_parts(out.clone(), out_len),
            m.rows as u32,
            m.cols as u32,
            m.row_bytes as u32,
            m.w_off as u32,
            x_off as u32,
            o_off as u32,
            m.kind,
        );
    }
}

/// Routed form of `qmv_kernel`: output block `k` of `rows` = expert `ids[2k]` (its matrix starts `id * e_stride` bytes after `m`) times
/// `x[x_off + k * x_stride ..]`. Four rows of one block share a cube, with the block's x in shared memory.
#[cube(launch)]
fn qmv_multi_kernel(w: &[u32], x: &[f32], ids: &[u32], out: &mut [f32], rows: u32, cols: u32, row_bytes: u32, w_off: u32, x_stride: u32, e_stride: u32, nk: u32, #[comptime] kind: u32, #[comptime] xlen: usize) {
    let mut xl = Shared::<[f32]>::new_slice(xlen);
    let mut sm = Shared::<[f32]>::new_slice(128usize);
    let u = UNIT_POS as usize;
    let lane = u % 32usize;
    let cube = CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize;
    let gr = cube * 4usize + u / 32usize;
    let k = gr / rows as usize;
    let row = gr % rows as usize;
    let nsb = cols as usize / 32usize;
    let ok = k < nk as usize;
    let kb = (cube * 4usize) / rows as usize;
    if kb < nk as usize {
        let xo = kb * x_stride as usize;
        let mut i = u;
        while i < cols as usize {
            xl[i] = x[xo + i];
            i += 128usize;
        }
    }
    sync_cube();
    let mut acc = 0.0f32;
    if ok {
        let base = w_off as usize + ids[2usize * k] as usize * e_stride as usize + row * row_bytes as usize;
        let mut sb = lane;
        while sb < nsb {
            acc += sub_dot_sh(w, &xl, base, sb, kind);
            sb += 32usize;
        }
    }
    sm[u] = acc;
    sync_cube();
    let mut s = 16usize;
    while s > 0usize {
        if lane < s {
            sm[u] += sm[u + s];
        }
        sync_cube();
        s = s / 2usize;
    }
    if lane == 0usize && ok {
        out[gr] = sm[u];
    }
}

/// [`sub_dot`] with x in shared memory.
#[cube]
fn sub_dot_sh(w: &[u32], x: &Shared<[f32]>, base: usize, sb: usize, #[comptime] kind: u32) -> f32 {
    let mut acc = 0.0f32;
    let xs = sb * 32usize;
    if kind == 0u32 {
        let blk = base + sb * 17usize;
        let d = e8m0_half(b8(w, blk));
        #[unroll]
        for k in 0..4usize {
            let q = fw(w, blk + 1usize + 4usize * k);
            #[unroll]
            for i in 0..4usize {
                let by = (q >> (8u32 * i as u32)) & 255u32;
                acc += level(by & 15u32) * x[xs + 4usize * k + i];
                acc += level(by >> 4u32) * x[xs + 4usize * k + i + 16usize];
            }
        }
        acc = acc * d;
    } else {
        let blk = base + (sb / 2usize) * 36usize;
        let half = sb % 2usize;
        let sc = fw(w, blk);
        #[unroll]
        for k in 0..2usize {
            let s = 2usize * half + k;
            let d = ue4m3_half((sc >> (8u32 * s as u32)) & 255u32);
            let xv = xs + 16usize * k;
            let mut p = 0.0f32;
            #[unroll]
            for h in 0..2usize {
                let q = fw(w, blk + 4usize + 8usize * s + 4usize * h);
                #[unroll]
                for i in 0..4usize {
                    let by = (q >> (8u32 * i as u32)) & 255u32;
                    p += level(by & 15u32) * x[xv + 4usize * h + i];
                    p += level(by >> 4u32) * x[xv + 4usize * h + i + 8usize];
                }
            }
            acc += p * d;
        }
    }
    acc
}

/// `nk` routed products: `out[k*rows ..] = M[ids[2k]] . x[k*x_stride ..]`, the matrices stacked `e_stride` bytes apart in `m.w`
/// (`m.rows` = rows of ONE matrix). Same id layout as [`crate::iq::qmv_multi`].
#[allow(clippy::too_many_arguments)]
pub fn qmv_multi(gpu: &Gpu, m: &Fp4Mat, x: &Handle, x_len: usize, out: &Handle, nk: usize, e_stride: usize, x_stride: usize, ids: &Handle) {
    assert!(m.rows % 4 == 0, "fp4::qmv_multi: {} rows", m.rows);
    let groups = m.rows * nk / 4;
    let gx = groups.clamp(1, 32768);
    let gy = groups.div_ceil(gx);
    unsafe {
        qmv_multi_kernel::launch(
            &gpu.client,
            CubeCount::Static(gx as u32, gy as u32, 1),
            CubeDim::new_1d(128),
            BufferArg::from_raw_parts(m.w.clone(), m.w_words),
            BufferArg::from_raw_parts(x.clone(), x_len),
            BufferArg::from_raw_parts(ids.clone(), 2 * nk),
            BufferArg::from_raw_parts(out.clone(), nk * m.rows),
            m.rows as u32,
            m.cols as u32,
            m.row_bytes as u32,
            m.w_off as u32,
            x_stride as u32,
            e_stride as u32,
            nk as u32,
            m.kind,
            m.cols,
        );
    }
    gpu.tr("fp4_multi", nk);
}

/// NVFP4 code (`m` = magnitude bits) times 2^-127 as a float without a conversion: the code IS a small float, exponent field `m >> 1`,
/// top mantissa bit `m & 1`; codes 0 and 1 land on 0 and a subnormal, so this needs a device that keeps f32 subnormals (CUDA does).
#[cube]
pub(crate) fn raw_level(c: u32) -> f32 {
    f32::reinterpret(((c & 7u32) << 22u32) | ((c & 8u32) << 28u32))
}

/// As [`level`] from a constant of eight nibbles; no subnormals needed.
#[cube]
pub(crate) fn nib_level(c: u32) -> f32 {
    let v = ((0xC864_3210u32 >> ((c & 7u32) << 2u32)) & 15u32) as f32;
    f32::reinterpret(u32::reinterpret(v) | ((c & 8u32) << 28u32))
}

#[cube]
pub(crate) fn lv(c: u32, #[comptime] sub: bool) -> f32 {
    if sub {
        raw_level(c)
    } else {
        nib_level(c)
    }
}

/// Routed NVFP4 for word-aligned rows (always so in a GGUF: 36-byte blocks): the work unit is a quarter block (16 values, one scale),
/// `lanes` units share a row, `128 / lanes` rows share a cube and its copy of x. `sub` picks [`raw_level`] (x is lifted by 2^60 on the
/// way into shared memory so no product is a subnormal, and the scale carries the remaining 2^67).
#[cube(launch)]
fn nv_multi_kernel(w: &[u32], x: &[f32], ids: &[u32], out: &mut [f32], rows: u32, cols: u32, row_words: u32, w_off: u32, x_stride: u32, x_div: u32, e_words: u32, nk: u32, #[comptime] xlen: usize, #[comptime] lanes: usize, #[comptime] sub: bool) {
    let mut xl = Shared::<[f32]>::new_slice(xlen);
    let mut sm = Shared::<[f32]>::new_slice(128usize);
    let u = UNIT_POS as usize;
    let lane = u % lanes;
    let per = comptime!(128usize / lanes);
    let cube = CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize;
    let gr = cube * per + u / lanes;
    let k = cube * per / rows as usize;
    let ok = k < nk as usize;
    let nq = cols as usize / 16usize;
    let mut lift = 1.0f32;
    let mut back = 1.0f32;
    if sub {
        lift = 1.152_921_5e18f32; // 2^60
        back = 1.475_739_5e20f32; // 2^67
    }
    if ok {
        let xo = k / x_div as usize * x_stride as usize;
        let mut i = u;
        while i < cols as usize {
            xl[i] = x[xo + i] * lift;
            i += 128usize;
        }
    }
    sync_cube();
    let mut acc = 0.0f32;
    if ok {
        let base = w_off as usize + ids[2usize * k] as usize * e_words as usize + (gr - k * rows as usize) * row_words as usize;
        let mut qb = lane;
        while qb < nq {
            let blk = base + (qb / 4usize) * 9usize;
            let s = qb % 4usize;
            let d = ue4m3_half((w[blk] >> (8u32 * s as u32)) & 255u32);
            let xv = qb * 16usize;
            let mut p = 0.0f32;
            #[unroll]
            for h in 0..2usize {
                let q = w[blk + 1usize + 2usize * s + h];
                #[unroll]
                for i in 0..4usize {
                    p = fma(lv(q >> (8u32 * i as u32), sub), xl[xv + 4usize * h + i], p);
                    p = fma(lv(q >> (8u32 * i as u32 + 4u32), sub), xl[xv + 4usize * h + i + 8usize], p);
                }
            }
            acc = fma(p, d * back, acc);
            qb += lanes;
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
        out[gr] = sm[u];
    }
}

/// [`qmv_multi`] through `nv_multi_kernel`, product `k` reading `x[k / x_div * x_stride ..]`; the caller has checked NVFP4, `w_off % 4 == 0` and `rows % (128 / lanes) == 0`.
#[allow(clippy::too_many_arguments)]
pub fn nv_multi(gpu: &Gpu, m: &Fp4Mat, x: &Handle, x_len: usize, out: &Handle, nk: usize, e_stride: usize, (x_stride, x_div): (usize, usize), ids: &Handle, lanes: usize, sub: bool) {
    let per = 128 / lanes;
    assert!(m.kind == K_NVFP4 && m.w_off % 4 == 0 && e_stride % 4 == 0 && m.rows % per == 0 && lanes.is_power_of_two() && lanes >= 2);
    let groups = m.rows * nk / per;
    let gx = groups.clamp(1, 32768);
    let gy = groups.div_ceil(gx);
    unsafe {
        nv_multi_kernel::launch(
            &gpu.client,
            CubeCount::Static(gx as u32, gy as u32, 1),
            CubeDim::new_1d(128),
            BufferArg::from_raw_parts(m.w.clone(), m.w_words),
            BufferArg::from_raw_parts(x.clone(), x_len),
            BufferArg::from_raw_parts(ids.clone(), 2 * nk),
            BufferArg::from_raw_parts(out.clone(), nk * m.rows),
            m.rows as u32,
            m.cols as u32,
            (m.row_bytes / 4) as u32,
            (m.w_off / 4) as u32,
            x_stride as u32,
            x_div as u32,
            (e_stride / 4) as u32,
            nk as u32,
            m.cols,
            lanes,
            sub,
        );
    }
    gpu.tr("nv_multi", nk);
}

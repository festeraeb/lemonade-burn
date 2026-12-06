//! Generic quantised matvec at file density for Q3_K, Q2_K and IQ4_NL (same scheme as [`crate::iq`]).
//!
//! Raw GGUF bytes go to the device untouched as little-endian u32 words (a row need not start on a word). One output row is one
//! group of 32 lanes; lane `l` takes the 32-value sub-blocks `l, l+32, ...` (a 256-value K-quant super-block is 8 sub-blocks, an
//! IQ4_NL block is one), the 32 partial sums are added by a shared-memory tree. The code in `sub_dot` transcribes
//! `lb_gguf::dequant_{q3_k,q2_k,iq4_nl}_block`. Activation and output are f32. Checked by `tests/lowq_matvec.rs`.

use crate::f16_to_f32;
use crate::store::Gpu;
use cubecl::prelude::*;
use cubecl::server::Handle;
use lb_gguf::GgmlType;

pub const K_Q3K: u32 = 0;
pub const K_Q2K: u32 = 1;
pub const K_IQ4NL: u32 = 2;

pub fn kind_of(t: GgmlType) -> Option<u32> {
    Some(match t {
        GgmlType::Q3K => K_Q3K,
        GgmlType::Q2K => K_Q2K,
        GgmlType::IQ4NL => K_IQ4NL,
        _ => return None,
    })
}

/// The 16 IQ4 levels as f32 (one tiny buffer, uploaded once per device).
pub fn tables(gpu: &Gpu) -> Handle {
    let t: Vec<u32> = lb_gguf::types::IQ4_LEVELS.iter().map(|&v| (v as f32).to_bits()).collect();
    gpu.upload_u32(t)
}

#[cube]
fn b8(w: &[u32], i: usize) -> u32 {
    (w[i >> 2usize] >> (((i & 3usize) * 8usize) as u32)) & 255u32
}

#[cube]
fn b16(w: &[u32], i: usize) -> u32 {
    b8(w, i) | (b8(w, i + 1usize) << 8u32)
}

/// Partial dot of the 32 values of sub-block `sb` of the row whose bytes start at `base` with `x[xo + sb*32 ..]`.
#[cube]
fn sub_dot(w: &[u32], tab: &[u32], x: &[f32], base: usize, sb: usize, xo: usize, #[comptime] kind: u32) -> f32 {
    let mut acc = 0.0f32;
    let xs = xo + sb * 32usize;
    if kind == 0u32 {
        // Q3_K: hmask[32] qs[64] scales[12] d (110 bytes)
        let blk = base + (sb / 8usize) * 110usize;
        let s = sb % 8usize;
        let n = s / 4usize;
        let shift = (2usize * (s % 4usize)) as u32;
        let d = f16_to_f32(b16(w, blk + 108usize));
        for half in 0..2usize {
            // scale index i = 2 s + half: aux word k = i / 4, byte bj = i % 4
            let i = 2usize * s + half;
            let k = i / 4usize;
            let bj = i % 4usize;
            let lo = (b8(w, blk + 96usize + (k % 2usize) * 4usize + bj) >> ((4usize * (k / 2usize)) as u32)) & 15u32;
            let hi = (b8(w, blk + 104usize + bj) >> ((2usize * k) as u32)) & 3u32;
            let sc = (lo | (hi << 4u32)) as f32 - 32.0f32;
            let dl = d * sc;
            let mut p = 0.0f32;
            for l in 0..16usize {
                let li = 16usize * half + l;
                let q = ((b8(w, blk + 32usize + 32usize * n + li) >> shift) & 3u32) as f32;
                let hb = (b8(w, blk + li) >> (s as u32)) & 1u32;
                let v = q - 4.0f32 * (1.0f32 - hb as f32);
                p += v * x[xs + li];
            }
            acc += dl * p;
        }
    } else if kind == 1u32 {
        // Q2_K: scales[16] qs[64] d dmin (84 bytes)
        let blk = base + (sb / 8usize) * 84usize;
        let s = sb % 8usize;
        let n = s / 4usize;
        let shift = (2usize * (s % 4usize)) as u32;
        let d = f16_to_f32(b16(w, blk + 80usize));
        let dmin = f16_to_f32(b16(w, blk + 82usize));
        for half in 0..2usize {
            let sc = b8(w, blk + 2usize * s + half);
            let dl = d * (sc & 15u32) as f32;
            let ml = dmin * (sc >> 4u32) as f32;
            let mut p = 0.0f32;
            let mut sx = 0.0f32;
            for l in 0..16usize {
                let li = 16usize * half + l;
                let q = ((b8(w, blk + 16usize + 32usize * n + li) >> shift) & 3u32) as f32;
                p += q * x[xs + li];
                sx += x[xs + li];
            }
            acc += dl * p - ml * sx;
        }
    } else {
        // IQ4_NL: d, 16 bytes (low nibble = value j, high = j + 16)
        let blk = base + sb * 18usize;
        let d = f16_to_f32(b16(w, blk));
        let mut p = 0.0f32;
        for j in 0..16usize {
            let by = b8(w, blk + 2usize + j);
            p += f32::reinterpret(tab[(by & 15u32) as usize]) * x[xs + j];
            p += f32::reinterpret(tab[(by >> 4u32) as usize]) * x[xs + 16usize + j];
        }
        acc = d * p;
    }
    acc
}

/// `out[o_off + r] = W[r, :] . x[x_off ..]` for `r < rows`. `w_off` = byte offset of row 0 inside `w`.
#[cube(launch)]
fn qmv_kernel(w: &[u32], tab: &[u32], x: &[f32], out: &mut [f32], rows: u32, cols: u32, row_bytes: u32, w_off: u32, x_off: u32, o_off: u32, #[comptime] kind: u32) {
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
            acc += sub_dot(w, tab, x, base, sb, x_off as usize, kind);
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
pub struct LowqMat {
    pub w: Handle,
    pub w_words: usize,
    pub kind: u32,
    pub rows: usize,
    pub cols: usize,
    pub row_bytes: usize,
    pub w_off: usize,
}

impl LowqMat {
    /// Upload `bytes` (rows x row_bytes, as in the file) as words.
    pub fn upload(gpu: &Gpu, ty: GgmlType, rows: usize, cols: usize, bytes: &[u8]) -> Result<Self, String> {
        let kind = kind_of(ty).ok_or_else(|| format!("no lowq kernel for {}", ty.name()))?;
        if cols % 32 != 0 {
            return Err(format!("cols {cols} not a multiple of 32"));
        }
        let row_bytes = ty.row_bytes(cols).ok_or("row bytes")?;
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
}

/// Launch `out[o_off ..][r] = m.row(r) . x[x_off ..]`. `x_len` / `out_len` are the buffer lengths in floats.
#[allow(clippy::too_many_arguments)]
pub fn qmv(gpu: &Gpu, tab: &Handle, m: &LowqMat, x: &Handle, x_len: usize, x_off: usize, out: &Handle, out_len: usize, o_off: usize) {
    // 4 rows per cube; a 2-D grid because wgpu limits one dispatch dimension to 65535 groups
    let groups = m.rows.div_ceil(4);
    let gx = groups.clamp(1, 32768);
    let gy = groups.div_ceil(gx).max(1);
    unsafe {
        qmv_kernel::launch(
            &gpu.client,
            CubeCount::Static(gx as u32, gy as u32, 1),
            CubeDim::new_1d(128),
            BufferArg::from_raw_parts(m.w.clone(), m.w_words),
            BufferArg::from_raw_parts(tab.clone(), 16),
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

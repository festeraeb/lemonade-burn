//! 19-quant GGUF unpackers, `Q8_1` activation quantizer, and fused MMVQ + MoE kernels in CubeCL.
//!
//! Ported from vLLM's `llama.cpp`-derived CUDA GGUF plugin (`dequantize.cuh`, `gguf_kernel.cu`,
//! `vecdotq.cuh`, `mmvq.cuh`, `moe_vec.cuh`) using `qwen4-c1` with frontier polish and `cargo check`
//! verification. Reuses `crate::iq::dec_sub` for the 13 formats already verified in `iq.rs` and adds
//! `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, and `IQ4_XS` for complete 19-quant coverage.

use crate::f16_to_f32;
use crate::iq::{
    dec_sub, K_IQ1M, K_IQ1S, K_IQ2S, K_IQ2XS, K_IQ2XXS, K_IQ3S, K_IQ3XXS, K_IQ4NL, K_Q3K, K_Q4K,
    K_Q5K, K_Q6K, K_Q8_0, TAB_WORDS,
};
use crate::store::Gpu;
use cubecl::prelude::*;
use cubecl::server::Handle;
use lb_gguf::GgmlType;

/// Words per 32-element `Q8_1` activation block: 8 x `u32` (32 signed `i8`s), `d` (`f32` bits), `s` (`f32` bits).
pub const Q8_1_WORDS_PER_BLK: usize = 10;

const T_IQ4NL: usize = 8576;

pub const M_Q4_0: u32 = 0;
pub const M_Q4_1: u32 = 1;
pub const M_Q5_0: u32 = 2;
pub const M_Q5_1: u32 = 3;
pub const M_Q8_0: u32 = 4;
pub const M_Q2K: u32 = 5;
pub const M_Q3K: u32 = 6;
pub const M_Q4K: u32 = 7;
pub const M_Q5K: u32 = 8;
pub const M_Q6K: u32 = 9;
pub const M_IQ4NL: u32 = 10;
pub const M_IQ4XS: u32 = 11;
pub const M_IQ3XXS: u32 = 12;
pub const M_IQ3S: u32 = 13;
pub const M_IQ2XXS: u32 = 14;
pub const M_IQ2XS: u32 = 15;
pub const M_IQ2S: u32 = 16;
pub const M_IQ1S: u32 = 17;
pub const M_IQ1M: u32 = 18;

pub fn kind_of(ty: GgmlType) -> Option<u32> {
    Some(match ty {
        GgmlType::Q4_0 => M_Q4_0,
        GgmlType::Q4_1 => M_Q4_1,
        GgmlType::Q5_0 => M_Q5_0,
        GgmlType::Q5_1 => M_Q5_1,
        GgmlType::Q8_0 => M_Q8_0,
        GgmlType::Q2K => M_Q2K,
        GgmlType::Q3K => M_Q3K,
        GgmlType::Q4K => M_Q4K,
        GgmlType::Q5K => M_Q5K,
        GgmlType::Q6K => M_Q6K,
        GgmlType::IQ4NL => M_IQ4NL,
        GgmlType::IQ4XS => M_IQ4XS,
        GgmlType::IQ3XXS => M_IQ3XXS,
        GgmlType::IQ3S => M_IQ3S,
        GgmlType::IQ2XXS => M_IQ2XXS,
        GgmlType::IQ2XS => M_IQ2XS,
        GgmlType::IQ2S => M_IQ2S,
        GgmlType::IQ1S => M_IQ1S,
        GgmlType::IQ1M => M_IQ1M,
        _ => return None,
    })
}

pub struct GgufMat {
    pub w: Handle,
    pub w_words: usize,
    pub kind: u32,
    pub rows: usize,
    pub cols: usize,
    pub row_bytes: usize,
}

impl GgufMat {
    pub fn upload(gpu: &Gpu, ty: GgmlType, rows: usize, cols: usize, bytes: &[u8]) -> Result<Self, String> {
        let kind = kind_of(ty).ok_or_else(|| format!("no mmvq kernel for {}", ty.name()))?;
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
        Ok(Self {
            w: gpu.upload_u32(words),
            w_words,
            kind,
            rows,
            cols,
            row_bytes,
        })
    }
}

#[cube]
fn b8(w: &[u32], i: usize) -> u32 {
    (w[i >> 2usize] >> (((i & 3usize) * 8usize) as u32)) & 255u32
}

#[cube]
fn b16(w: &[u32], i: usize) -> u32 {
    b8(w, i) | (b8(w, i + 1usize) << 8u32)
}

#[cube]
fn b32(w: &[u32], i: usize) -> u32 {
    b16(w, i) | (b16(w, i + 2usize) << 16u32)
}

#[cube]
fn s8(v: u32) -> f32 {
    f32::cast_from(v) - 256.0f32 * f32::cast_from(v >> 7u32)
}

#[cube]
fn unpack_q4_0(w: &[u32], base: usize, sb: usize, wv: &mut Array<f32>) {
    let off = base + sb * 18usize;
    let d = f16_to_f32(b16(w, off));
    let mut j = 0usize;
    while j < 16usize {
        let byte = b8(w, off + 2usize + j);
        wv[j] = d * (f32::cast_from(byte & 15u32) - 8.0f32);
        wv[j + 16usize] = d * (f32::cast_from(byte >> 4u32) - 8.0f32);
        j += 1usize;
    }
}

#[cube]
fn unpack_q4_1(w: &[u32], base: usize, sb: usize, wv: &mut Array<f32>) {
    let off = base + sb * 20usize;
    let d = f16_to_f32(b16(w, off));
    let m = f16_to_f32(b16(w, off + 2usize));
    let mut j = 0usize;
    while j < 16usize {
        let byte = b8(w, off + 4usize + j);
        wv[j] = d * f32::cast_from(byte & 15u32) + m;
        wv[j + 16usize] = d * f32::cast_from(byte >> 4u32) + m;
        j += 1usize;
    }
}

#[cube]
fn unpack_q5_0(w: &[u32], base: usize, sb: usize, wv: &mut Array<f32>) {
    let off = base + sb * 22usize;
    let d = f16_to_f32(b16(w, off));
    let qh = b32(w, off + 2usize);
    let mut j = 0usize;
    while j < 16usize {
        let byte = b8(w, off + 6usize + j);
        let xh0 = ((qh >> (j as u32)) & 1u32) << 4u32;
        let xh1 = ((qh >> ((j + 16usize) as u32)) & 1u32) << 4u32;
        wv[j] = d * (f32::cast_from((byte & 15u32) | xh0) - 16.0f32);
        wv[j + 16usize] = d * (f32::cast_from((byte >> 4u32) | xh1) - 16.0f32);
        j += 1usize;
    }
}

#[cube]
fn unpack_q5_1(w: &[u32], base: usize, sb: usize, wv: &mut Array<f32>) {
    let off = base + sb * 24usize;
    let d = f16_to_f32(b16(w, off));
    let m = f16_to_f32(b16(w, off + 2usize));
    let qh = b32(w, off + 4usize);
    let mut j = 0usize;
    while j < 16usize {
        let byte = b8(w, off + 8usize + j);
        let xh0 = ((qh >> (j as u32)) & 1u32) << 4u32;
        let xh1 = ((qh >> ((j + 16usize) as u32)) & 1u32) << 4u32;
        wv[j] = d * f32::cast_from((byte & 15u32) | xh0) + m;
        wv[j + 16usize] = d * f32::cast_from((byte >> 4u32) | xh1) + m;
        j += 1usize;
    }
}

#[cube]
fn unpack_q2_k(w: &[u32], base: usize, sb: usize, wv: &mut Array<f32>) {
    // Q2_K super-block = 84 bytes for 256 values (8 sub-blocks of 32):
    // scales[16], qs[64], d: f16, dmin: f16.
    // Sub-block sb (0..7) = half n = sb / 4, group j = sb % 4 (shift = 2 * j).
    // Within each 32-value sub-block, bytes 0..16 use scales[2*sb] and 16..32 use scales[2*sb + 1].
    let blk = base + (sb >> 3usize) * 84usize;
    let s = sb & 7usize;
    let n = s >> 2usize;
    let j = s & 3usize;
    let shift = (j * 2usize) as u32;
    let d = f16_to_f32(b16(w, blk + 80usize));
    let dmin = f16_to_f32(b16(w, blk + 82usize));
    let q_base = blk + 16usize + 32usize * n;
    let sc0 = b8(w, blk + 2usize * s);
    let sc1 = b8(w, blk + 2usize * s + 1usize);
    let dl0 = d * f32::cast_from(sc0 & 15u32);
    let ml0 = dmin * f32::cast_from(sc0 >> 4u32);
    let dl1 = d * f32::cast_from(sc1 & 15u32);
    let ml1 = dmin * f32::cast_from(sc1 >> 4u32);
    let mut l = 0usize;
    while l < 16usize {
        let q0 = (b8(w, q_base + l) >> shift) & 3u32;
        let q1 = (b8(w, q_base + 16usize + l) >> shift) & 3u32;
        wv[l] = dl0 * f32::cast_from(q0) - ml0;
        wv[l + 16usize] = dl1 * f32::cast_from(q1) - ml1;
        l += 1usize;
    }
}

#[cube]
fn unpack_iq4_xs(w: &[u32], tab: &[u32], base: usize, sb: usize, wv: &mut Array<f32>) {
    // IQ4_XS super-block = 136 bytes for 256 values (8 sub-blocks of 32):
    // d: f16 (0..2), scales_h: u16 (2..4), scales_l[4] (4..8), qs[128] (8..136).
    let blk = base + (sb >> 3usize) * 136usize;
    let ib = sb & 7usize;
    let d = f16_to_f32(b16(w, blk));
    let sh = b16(w, blk + 2usize);
    let lo = (b8(w, blk + 4usize + (ib >> 1usize)) >> ((4usize * (ib & 1usize)) as u32)) & 15u32;
    let ls = lo | (((sh >> ((2usize * ib) as u32)) & 3u32) << 4u32);
    let dl = d * (f32::cast_from(ls) - 32.0f32);
    let q_off = blk + 8usize + 16usize * ib;
    let mut j = 0usize;
    while j < 16usize {
        let q = b8(w, q_off + j);
        wv[j] = dl * s8(tab[T_IQ4NL + (q & 15u32) as usize]);
        wv[j + 16usize] = dl * s8(tab[T_IQ4NL + (q >> 4u32) as usize]);
        j += 1usize;
    }
}

#[cube]
fn unpack_sub_block(
    w: &[u32],
    tab: &[u32],
    base: usize,
    sb: usize,
    wv: &mut Array<f32>,
    #[comptime] kind: u32,
) {
    if kind == 0u32 {
        unpack_q4_0(w, base, sb, wv);
    } else if kind == 1u32 {
        unpack_q4_1(w, base, sb, wv);
    } else if kind == 2u32 {
        unpack_q5_0(w, base, sb, wv);
    } else if kind == 3u32 {
        unpack_q5_1(w, base, sb, wv);
    } else if kind == 4u32 {
        dec_sub(w, tab, base, sb, wv, K_Q8_0);
    } else if kind == 5u32 {
        unpack_q2_k(w, base, sb, wv);
    } else if kind == 6u32 {
        dec_sub(w, tab, base, sb, wv, K_Q3K);
    } else if kind == 7u32 {
        dec_sub(w, tab, base, sb, wv, K_Q4K);
    } else if kind == 8u32 {
        dec_sub(w, tab, base, sb, wv, K_Q5K);
    } else if kind == 9u32 {
        dec_sub(w, tab, base, sb, wv, K_Q6K);
    } else if kind == 10u32 {
        dec_sub(w, tab, base, sb, wv, K_IQ4NL);
    } else if kind == 11u32 {
        unpack_iq4_xs(w, tab, base, sb, wv);
    } else if kind == 12u32 {
        dec_sub(w, tab, base, sb, wv, K_IQ3XXS);
    } else if kind == 13u32 {
        dec_sub(w, tab, base, sb, wv, K_IQ3S);
    } else if kind == 14u32 {
        dec_sub(w, tab, base, sb, wv, K_IQ2XXS);
    } else if kind == 15u32 {
        dec_sub(w, tab, base, sb, wv, K_IQ2XS);
    } else if kind == 16u32 {
        dec_sub(w, tab, base, sb, wv, K_IQ2S);
    } else if kind == 17u32 {
        dec_sub(w, tab, base, sb, wv, K_IQ1S);
    } else {
        dec_sub(w, tab, base, sb, wv, K_IQ1M);
    }
}

#[cube]
fn dot_sub_q8_1(
    w: &[u32],
    tab: &[u32],
    q8: &[u32],
    base: usize,
    sb: usize,
    #[comptime] kind: u32,
) -> f32 {
    let mut wv = Array::<f32>::new(32usize);
    unpack_sub_block(w, tab, base, sb, &mut wv, kind);

    let d_x = f32::reinterpret(q8[sb * Q8_1_WORDS_PER_BLK + 8usize]);
    let mut acc = 0.0f32;
    let mut k = 0usize;
    while k < 8usize {
        let qw = q8[sb * Q8_1_WORDS_PER_BLK + k];
        let mut i = 0u32;
        while i < 4u32 {
            let qv = s8((qw >> (8u32 * i)) & 255u32);
            acc += wv[4usize * k + i as usize] * qv;
            i += 1u32;
        }
        k += 1usize;
    }
    acc * d_x
}

#[cube(launch)]
fn mmvq_q8_1_kernel(
    w: &[u32],
    tab: &[u32],
    q8: &[u32],
    out: &mut [f32],
    ids: &[u32],
    rows: u32,
    cols: u32,
    row_bytes: u32,
    e_stride: u32,
    #[comptime] kind: u32,
) {
    let r = CUBE_POS_X as usize;
    let k_idx = CUBE_POS_Y as usize;
    let lane = UNIT_POS_X as usize;

    let base = if e_stride > 0u32 {
        let eid = ids[2usize * k_idx] as usize;
        eid * e_stride as usize + r * row_bytes as usize
    } else {
        r * row_bytes as usize
    };

    let nsb = cols as usize / 32usize;
    let mut partial = 0.0f32;
    let mut sb = lane;
    while sb < nsb {
        partial += dot_sub_q8_1(w, tab, q8, base, sb, kind);
        sb += 32usize;
    }

    let mut sm = Shared::<[f32]>::new_slice(32usize);
    sm[lane] = partial;
    sync_cube();

    if lane == 0usize {
        let mut total = 0.0f32;
        let mut i = 0usize;
        while i < 32usize {
            total += sm[i];
            i += 1usize;
        }
        out[k_idx * rows as usize + r] = total;
    }
}

#[cube(launch)]
fn quantize_q8_1_kernel(x: &[f32], q8: &mut [u32], cols: u32) {
    let row = CUBE_POS_X as usize;
    let lane = UNIT_POS_X as usize;
    let nsb = cols as usize / 32usize;

    let mut sb = lane;
    while sb < nsb {
        let base = row * cols as usize + sb * 32usize;

        let mut max_abs = 0.0f32;
        let mut i = 0usize;
        while i < 32usize {
            let v = Abs::abs(x[base + i]);
            if v > max_abs {
                max_abs = v;
            }
            i += 1usize;
        }

        let d = if max_abs > 0.0f32 { max_abs / 127.0f32 } else { 0.0f32 };
        let inv_d = if d > 0.0f32 { 1.0f32 / d } else { 0.0f32 };

        let mut sum_f = 0.0f32;
        let mut k = 0usize;
        while k < 8usize {
            let mut packed = 0u32;
            let mut j = 0u32;
            while j < 4u32 {
                let idx = k * 4usize + j as usize;
                let mut qf = if inv_d != 0.0f32 {
                    Round::round(x[base + idx] * inv_d)
                } else {
                    0.0f32
                };
                if qf > 127.0f32 {
                    qf = 127.0f32;
                }
                if qf < -127.0f32 {
                    qf = -127.0f32;
                }
                sum_f += qf * d;
                let qi = i32::cast_from(qf);
                let byte = u32::cast_from(qi) & 255u32;
                packed |= byte << (8u32 * j);
                j += 1u32;
            }
            q8[row * nsb * Q8_1_WORDS_PER_BLK + sb * Q8_1_WORDS_PER_BLK + k] = packed;
            k += 1usize;
        }

        q8[row * nsb * Q8_1_WORDS_PER_BLK + sb * Q8_1_WORDS_PER_BLK + 8usize] = u32::reinterpret(d);
        q8[row * nsb * Q8_1_WORDS_PER_BLK + sb * Q8_1_WORDS_PER_BLK + 9usize] = u32::reinterpret(sum_f);

        sb += 32usize;
    }
}

pub fn quantize_q8_1(gpu: &Gpu, x: &Handle, cols: usize) -> Handle {
    assert_eq!(cols % 32, 0, "quantize_q8_1: cols must be divisible by 32");
    let nsb = cols / 32;
    let q8_len = nsb * Q8_1_WORDS_PER_BLK;
    let q8 = gpu.scratch(q8_len * 4);
    unsafe {
        quantize_q8_1_kernel::launch(
            &gpu.client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(32),
            BufferArg::from_raw_parts(x.clone(), cols),
            BufferArg::from_raw_parts(q8.clone(), q8_len),
            cols as u32,
        );
    }
    q8
}

fn launch_mmvq(
    gpu: &Gpu,
    tab: &Handle,
    m: &GgufMat,
    q8: &Handle,
    out: &Handle,
    ids: &Handle,
    ids_len: usize,
    nk: usize,
    e_stride: usize,
) {
    let q8_len = (m.cols / 32) * Q8_1_WORDS_PER_BLK;
    let out_len = nk * m.rows;
    let count = CubeCount::Static(m.rows as u32, nk as u32, 1);
    let dim = CubeDim::new_1d(32);

    macro_rules! go {
        ($k:expr) => {
            unsafe {
                mmvq_q8_1_kernel::launch(
                    &gpu.client,
                    count,
                    dim,
                    BufferArg::from_raw_parts(m.w.clone(), m.w_words),
                    BufferArg::from_raw_parts(tab.clone(), TAB_WORDS),
                    BufferArg::from_raw_parts(q8.clone(), q8_len),
                    BufferArg::from_raw_parts(out.clone(), out_len),
                    BufferArg::from_raw_parts(ids.clone(), ids_len),
                    m.rows as u32,
                    m.cols as u32,
                    m.row_bytes as u32,
                    e_stride as u32,
                    $k,
                );
            }
        };
    }

    match m.kind {
        0 => go!(0u32),
        1 => go!(1u32),
        2 => go!(2u32),
        3 => go!(3u32),
        4 => go!(4u32),
        5 => go!(5u32),
        6 => go!(6u32),
        7 => go!(7u32),
        8 => go!(8u32),
        9 => go!(9u32),
        10 => go!(10u32),
        11 => go!(11u32),
        12 => go!(12u32),
        13 => go!(13u32),
        14 => go!(14u32),
        15 => go!(15u32),
        16 => go!(16u32),
        17 => go!(17u32),
        18 => go!(18u32),
        k => panic!("mmvq_q8_1: unsupported kind {k}"),
    }
}

pub fn mmvq_q8_1(gpu: &Gpu, tab: &Handle, m: &GgufMat, q8: &Handle, out: &Handle) {
    let ids = gpu.upload_u32(vec![0u32; 2]);
    launch_mmvq(gpu, tab, m, q8, out, &ids, 2, 1, 0);
}

pub fn moe_mmvq_q8_1(
    gpu: &Gpu,
    tab: &Handle,
    m: &GgufMat,
    q8: &Handle,
    out: &Handle,
    ids: &Handle,
    nk: usize,
    e_stride: usize,
) {
    launch_mmvq(gpu, tab, m, q8, out, ids, nk * 2, nk, e_stride);
}

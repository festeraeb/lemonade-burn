//! Generic quantised matvec at file density for the Qwen4 and DeepSeek V4.1 files: F32, Q8_0, Q4_K, Q5_K, Q6_K, IQ2_S, IQ3_XXS, IQ3_S, IQ2_XXS, IQ2_XS, IQ1_S, IQ1_M, BF16, F16.
//!
//! The weight bytes go to the device untouched (as little-endian u32 words; a row need not start on a word). Each output row is
//! one group of 32 lanes; lane `l` takes the 32-value sub-blocks `l, l+32, ...` of the row, dequantises them exactly as
//! `lb_gguf` does (the code below is a transcription of `dequant_*_block`, the lattice tables are uploaded once, see [`tables`]) and
//! the 32 partial sums are added by a shared-memory tree. The activation is plain f32. Same numbers as `lb_gguf` up to f32
//! summation order. Checked by `tests/iq_matvec.rs`.

use crate::store::Gpu;
use crate::fp4::{e8m0_half, nib_level, ue4m3_half};
use crate::f16_to_f32;
use cubecl::prelude::*;
use cubecl::server::Handle;
use lb_gguf::GgmlType;

/// Kind codes passed to the kernel (comptime).
pub const K_F32: u32 = 0;
pub const K_Q8_0: u32 = 1;
pub const K_Q4K: u32 = 2;
pub const K_Q5K: u32 = 3;
pub const K_Q6K: u32 = 4;
pub const K_IQ2S: u32 = 5;
pub const K_IQ3XXS: u32 = 6;
pub const K_IQ3S: u32 = 7;
pub const K_BF16: u32 = 8;
pub const K_F16: u32 = 9;
pub const K_IQ2XXS: u32 = 10;
pub const K_IQ2XS: u32 = 11;
pub const K_IQ1S: u32 = 12;
pub const K_IQ1M: u32 = 13;
pub const K_Q3K: u32 = 14;
pub const K_IQ4NL: u32 = 15;
pub const K_IQ4XS: u32 = 16;
pub const K_Q4_0: u32 = 17;
pub const K_Q4_1: u32 = 18;
pub const K_Q5_0: u32 = 19;
pub const K_Q5_1: u32 = 20;
pub const K_Q2K: u32 = 21;
/// Formats only the shared-read products ([`crate::iqgemm`]) take; [`kind_of`] does not hand them out. Q8_0 as [`crate::q8mv::Q8Mat`] keeps it: the
/// bytes in `w`, 32 a block, and one f32 scale a block in the table buffer.
pub const K_Q8S: u32 = 22;
/// NVFP4 and MXFP4 as in the file ([`crate::fp4`]).
pub const K_NVFP4: u32 = 23;
pub const K_MXFP4: u32 = 24;

pub fn kind_of(t: GgmlType) -> Option<u32> {
    Some(match t {
        GgmlType::F32 => K_F32,
        GgmlType::Q8_0 => K_Q8_0,
        GgmlType::Q4K => K_Q4K,
        GgmlType::Q5K => K_Q5K,
        GgmlType::Q6K => K_Q6K,
        GgmlType::IQ2S => K_IQ2S,
        GgmlType::IQ3XXS => K_IQ3XXS,
        GgmlType::IQ3S => K_IQ3S,
        GgmlType::BF16 => K_BF16,
        GgmlType::F16 => K_F16,
        GgmlType::IQ2XXS => K_IQ2XXS,
        GgmlType::IQ2XS => K_IQ2XS,
        GgmlType::IQ1S => K_IQ1S,
        GgmlType::IQ1M => K_IQ1M,
        GgmlType::Q3K => K_Q3K,
        GgmlType::IQ4NL => K_IQ4NL,
        GgmlType::IQ4XS => K_IQ4XS,
        GgmlType::Q4_0 => K_Q4_0,
        GgmlType::Q4_1 => K_Q4_1,
        GgmlType::Q5_0 => K_Q5_0,
        GgmlType::Q5_1 => K_Q5_1,
        GgmlType::Q2K => K_Q2K,
        _ => return None,
    })
}

// offsets of the tables inside the one table buffer
const T_KSIGNS: u32 = 0; // 128
const T_G3XXS: u32 = 128; // 256 u32 (4 bytes each)
const T_G3S: u32 = 384; // 512 u32
const T_G2S: u32 = 896; // 1024 entries x 2 words (lo, hi)
const T_G2XXS: u32 = 2944; // 256 entries x 2 words (lo, hi)
const T_G2XS: u32 = 3456; // 512 entries x 2 words (lo, hi)
const T_G1S: u32 = 4480; // 2048 entries x 2 words (lo, hi)
const T_IQ4NL: u32 = 8576; // 16 signed i8 levels
pub const TAB_WORDS: usize = 8592;

/// The lattice tables of the i-quants, uploaded once per device.
pub fn tables(gpu: &Gpu) -> Handle {
    use lb_gguf::iq_grids::*;
    let mut t: Vec<u32> = Vec::with_capacity(TAB_WORDS);
    t.extend(KSIGNS_IQ2XS.iter().map(|&b| b as u32));
    t.extend(IQ3XXS_GRID.iter().copied());
    t.extend(IQ3S_GRID.iter().copied());
    for g in IQ2S_GRID.iter() {
        t.push(*g as u32);
        t.push((*g >> 32) as u32);
    }
    for g in IQ2XXS_GRID.iter() {
        t.push(*g as u32);
        t.push((*g >> 32) as u32);
    }
    for g in IQ2XS_GRID.iter() {
        t.push(*g as u32);
        t.push((*g >> 32) as u32);
    }
    for g in IQ1S_GRID.iter() {
        t.push(*g as u32);
        t.push((*g >> 32) as u32);
    }
    for &v in &[-127i8, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113] {
        t.push(v as u8 as u32);
    }
    debug_assert_eq!(t.len(), TAB_WORDS);
    gpu.upload_u32(t)
}

#[cube]
pub(crate) fn b8(w: &[u32], i: usize) -> u32 {
    (w[i >> 2usize] >> (((i & 3usize) * 8usize) as u32)) & 255u32
}

#[cube]
pub(crate) fn b16(w: &[u32], i: usize) -> u32 {
    b8(w, i) | (b8(w, i + 1usize) << 8u32)
}

#[cube]
fn b32(w: &[u32], i: usize) -> u32 {
    b16(w, i) | (b16(w, i + 2usize) << 16u32)
}

/// the activation applied while x is copied to shared memory: `act` 1 = silu(x * scale)
#[cube]
pub(crate) fn x_act(v: f32, scale: f32, #[comptime] act: u32) -> f32 {
    let mut r = v;
    if act == 1u32 {
        r = v * scale;
        r = r / (1.0f32 + Exp::exp(-r));
    }
    r
}

/// 4 bytes at byte offset `o` (any alignment) as one little-endian word
#[cube]
pub(crate) fn ld32u(w: &[u32], o: usize) -> u32 {
    let i = o >> 2usize;
    let sh = ((o & 3usize) * 8usize) as u32;
    let lo = w[i] >> sh;
    let nz = (sh + 31u32) >> 5u32;
    let m = 0u32 - nz;
    let hi = (w[i + 1usize] << (32u32 - sh)) & m;
    lo | hi
}

#[cube]
fn s8(v: u32) -> f32 {
    v as f32 - 256.0f32 * ((v >> 7u32) as f32)
}

#[cube]
fn byte_of(g: u32, j: u32) -> f32 {
    ((g >> (8u32 * j)) & 255u32) as f32
}

#[cube]
fn sign_of(sg: u32, j: u32) -> f32 {
    1.0f32 - 2.0f32 * (((sg >> j) & 1u32) as f32)
}

/// Partial dot of the 32 values of sub-block `sb` of the row whose bytes start at `base` with `x[xo + sb*32 ..]`.
#[cube]
fn sub_dot(w: &[u32], tab: &[u32], xl: &Shared<[f32]>, base: usize, sb: usize, #[comptime] kind: u32) -> f32 {
    let mut acc = 0.0f32;
    let xs = sb * 33usize; // x sits in shared memory, padded to 33 floats per 32 so the lanes (one sub-block each) hit different banks
    if kind == 0u32 {
        let o = (base >> 2usize) + sb * 32usize;
        for j in 0..32usize {
            acc += f32::reinterpret(w[o + j]) * xl[xs + j];
        }
    } else if kind == 1u32 {
        let blk = base + sb * 34usize;
        let d = f16_to_f32(b16(w, blk));
        for k in 0..8usize {
            let v = ld32u(w, blk + 2usize + 4usize * k);
            let mut p = 0.0f32;
            for i in 0..4usize {
                p += s8((v >> (8u32 * i as u32)) & 255u32) * xl[xs + 4usize * k + i];
            }
            acc += p;
        }
        acc = acc * d;
    } else if kind == 2u32 || kind == 3u32 {
        // Q4_K (144 bytes) / Q5_K (176 bytes): sub-block s of a 256 block: group j = s/2 of 64, half = s%2
        let bsz = if kind == 2u32 { 144usize } else { 176usize };
        let blk = base + (sb / 8usize) * bsz;
        let s = sb % 8usize;
        let j = s / 2usize;
        let hi = (s % 2usize) as u32;
        let d = f16_to_f32(b16(w, blk));
        let dmin = f16_to_f32(b16(w, blk + 2usize));
        let sc = blk + 4usize;
        let mut scale = 0u32;
        let mut mn = 0u32;
        if s < 4usize {
            scale = b8(w, sc + s) & 63u32;
            mn = b8(w, sc + s + 4usize) & 63u32;
        } else {
            scale = (b8(w, sc + s + 4usize) & 15u32) | ((b8(w, sc + s - 4usize) >> 6u32) << 4u32);
            mn = (b8(w, sc + s + 4usize) >> 4u32) | ((b8(w, sc + s) >> 6u32) << 4u32);
        }
        let mut qs = blk + 16usize + 32usize * j;
        let mut qh = 0usize;
        if kind == 3u32 {
            qh = blk + 16usize;
            qs = blk + 48usize + 32usize * j;
        }
        let mut sq = 0.0f32;
        let mut sx = 0.0f32;
        // the 32 quant bytes of this group are 8 aligned words (blocks are 4-byte aligned for Q4_K / Q5_K)
        for k in 0..8usize {
            let wd = w[(qs >> 2usize) + k];
            let mut hw = 0u32;
            if kind == 3u32 {
                hw = w[(qh >> 2usize) + k];
            }
            for i in 0..4usize {
                let sh = 8u32 * i as u32;
                let mut q = (wd >> (sh + 4u32 * hi)) & 15u32;
                if kind == 3u32 {
                    q += ((hw >> (sh + s as u32)) & 1u32) * 16u32;
                }
                let xv = xl[xs + 4usize * k + i];
                sq += q as f32 * xv;
                sx += xv;
            }
        }
        acc = d * scale as f32 * sq - dmin * mn as f32 * sx;
    } else if kind == 4u32 {
        let blk = base + (sb / 8usize) * 210usize;
        let s = sb % 8usize;
        let h = s / 4usize;
        let g = (s % 4usize) as u32;
        let d = f16_to_f32(b16(w, blk + 208usize));
        let qlo = blk + 64usize * h + ((g % 2u32) as usize) * 32usize;
        let hbo = blk + 128usize + 32usize * h;
        let sco = blk + 192usize + 8usize * h + 2usize * (g as usize);
        let sc0 = s8(b8(w, sco));
        let sc1 = s8(b8(w, sco + 1usize));
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        for k in 0..8usize {
            let ql = ld32u(w, qlo + 4usize * k);
            let hb = ld32u(w, hbo + 4usize * k);
            let mut p = 0.0f32;
            for i in 0..4usize {
                let sh = 8u32 * i as u32;
                let nib = (ql >> (sh + 4u32 * (g / 2u32))) & 15u32;
                let hh = (hb >> (sh + 2u32 * g)) & 3u32;
                p += ((nib | (hh << 4u32)) as f32 - 32.0f32) * xl[xs + 4usize * k + i];
            }
            if k < 4usize {
                s0 += p;
            } else {
                s1 += p;
            }
        }
        acc = d * (sc0 * s0 + sc1 * s1);
    } else if kind == 5u32 {
        // IQ2_S: the 4 index bytes and the 4 sign bytes of this sub-block are one (unaligned) word each
        let blk = base + (sb / 8usize) * 82usize;
        let ib = sb % 8usize;
        let d = f16_to_f32(b16(w, blk));
        let sc = b8(w, blk + 74usize + ib);
        let qhb = b8(w, blk + 66usize + ib);
        let qsw = ld32u(w, blk + 2usize + 4usize * ib);
        let sgw = ld32u(w, blk + 34usize + 4usize * ib);
        for l in 0..4usize {
            let sv = if l < 2usize { sc & 15u32 } else { sc >> 4u32 };
            let db = d * (0.5f32 + sv as f32) * 0.25f32;
            let hi = (qhb << (8u32 - 2u32 * (l as u32))) & 768u32;
            let gi = (((qsw >> (8u32 * l as u32)) & 255u32) | hi) as usize;
            let sg = (sgw >> (8u32 * l as u32)) & 255u32;
            let lo = tab[896usize + 2usize * gi];
            let hw = tab[896usize + 2usize * gi + 1usize];
            let mut p = 0.0f32;
            for j in 0..4u32 {
                p += byte_of(lo, j) * sign_of(sg, j) * xl[xs + 8usize * l + j as usize];
                p += byte_of(hw, j) * sign_of(sg, j + 4u32) * xl[xs + 8usize * l + 4usize + j as usize];
            }
            acc += db * p;
        }
    } else if kind == 6u32 {
        // IQ3_XXS
        let blk = base + (sb / 8usize) * 98usize;
        let ib = sb % 8usize;
        let d = f16_to_f32(b16(w, blk));
        let ss = b32(w, blk + 66usize + 4usize * ib);
        let db = d * (0.5f32 + (ss >> 28u32) as f32) * 0.5f32;
        let q0 = ld32u(w, blk + 2usize + 8usize * ib);
        let q1 = ld32u(w, blk + 6usize + 8usize * ib);
        for l in 0..4usize {
            let sg = tab[((ss >> (7u32 * (l as u32))) & 127u32) as usize];
            let qa = if l < 2usize { q0 } else { q1 };
            let sh = 16u32 * ((l % 2usize) as u32);
            let g1 = tab[128usize + ((qa >> sh) & 255u32) as usize];
            let g2 = tab[128usize + ((qa >> (sh + 8u32)) & 255u32) as usize];
            let mut p = 0.0f32;
            for j in 0..4u32 {
                p += byte_of(g1, j) * sign_of(sg, j) * xl[xs + 8usize * l + j as usize];
                p += byte_of(g2, j) * sign_of(sg, j + 4u32) * xl[xs + 8usize * l + 4usize + j as usize];
            }
            acc += db * p;
        }
    } else if kind == 7u32 {
        // IQ3_S
        let blk = base + (sb / 8usize) * 110usize;
        let ib = sb % 8usize;
        let d = f16_to_f32(b16(w, blk));
        let sb4 = b8(w, blk + 106usize + ib / 2usize);
        let s4 = if ib % 2usize == 0usize { sb4 & 15u32 } else { sb4 >> 4u32 };
        let db = d * (1.0f32 + 2.0f32 * s4 as f32);
        let h = b8(w, blk + 66usize + ib);
        let q0 = ld32u(w, blk + 2usize + 8usize * ib);
        let q1 = ld32u(w, blk + 6usize + 8usize * ib);
        let sgw = ld32u(w, blk + 74usize + 4usize * ib);
        for l in 0..4usize {
            let lu = l as u32;
            let qa = if l < 2usize { q0 } else { q1 };
            let sh = 16u32 * ((l % 2usize) as u32);
            let i1 = (((qa >> sh) & 255u32) | ((h << (8u32 - 2u32 * lu)) & 256u32)) as usize;
            let i2 = (((qa >> (sh + 8u32)) & 255u32) | ((h << (7u32 - 2u32 * lu)) & 256u32)) as usize;
            let g1 = tab[384usize + i1];
            let g2 = tab[384usize + i2];
            let sg = (sgw >> (8u32 * lu)) & 255u32;
            let mut p = 0.0f32;
            for j in 0..4u32 {
                p += byte_of(g1, j) * sign_of(sg, j) * xl[xs + 8usize * l + j as usize];
                p += byte_of(g2, j) * sign_of(sg, j + 4u32) * xl[xs + 8usize * l + 4usize + j as usize];
            }
            acc += db * p;
        }
    } else if kind == 8u32 {
        let o = base + sb * 64usize;
        for j in 0..32usize {
            acc += f32::reinterpret(b16(w, o + 2usize * j) << 16u32) * xl[xs + j];
        }
    } else if kind == 9u32 {
        let o = base + sb * 64usize;
        for j in 0..32usize {
            acc += f16_to_f32(b16(w, o + 2usize * j)) * xl[xs + j];
        }
    } else if kind == 10u32 {
        // IQ2_XXS: 66 bytes / 256 values
        let blk = base + (sb / 8usize) * 66usize;
        let ib = sb % 8usize;
        let d = f16_to_f32(b16(w, blk));
        let idx = ld32u(w, blk + 2usize + 8usize * ib);
        let ss = ld32u(w, blk + 6usize + 8usize * ib);
        let db = d * (0.5f32 + (ss >> 28u32) as f32) * 0.25f32;
        for l in 0..4usize {
            let lu = l as u32;
            let gi = ((idx >> (8u32 * lu)) & 255u32) as usize;
            let sg = tab[((ss >> (7u32 * lu)) & 127u32) as usize];
            let lo = tab[2944usize + 2usize * gi];
            let hw = tab[2944usize + 2usize * gi + 1usize];
            let mut p = 0.0f32;
            for j in 0..4u32 {
                p += byte_of(lo, j) * sign_of(sg, j) * xl[xs + 8usize * l + j as usize];
                p += byte_of(hw, j) * sign_of(sg, j + 4u32) * xl[xs + 8usize * l + 4usize + j as usize];
            }
            acc += db * p;
        }
    } else if kind == 11u32 {
        // IQ2_XS: 74 bytes / 256 values
        let blk = base + (sb / 8usize) * 74usize;
        let ib = sb % 8usize;
        let d = f16_to_f32(b16(w, blk));
        let sc = b8(w, blk + 66usize + ib);
        let q0 = ld32u(w, blk + 2usize + 8usize * ib);
        let q1 = ld32u(w, blk + 6usize + 8usize * ib);
        for l in 0..4usize {
            let sv = if l < 2usize { sc & 15u32 } else { sc >> 4u32 };
            let db = d * (0.5f32 + sv as f32) * 0.25f32;
            let qa = if l < 2usize { q0 } else { q1 };
            let q = (qa >> (16u32 * ((l % 2usize) as u32))) & 65535u32;
            let gi = (q & 511u32) as usize;
            let sg = tab[(q >> 9u32) as usize];
            let lo = tab[3456usize + 2usize * gi];
            let hw = tab[3456usize + 2usize * gi + 1usize];
            let mut p = 0.0f32;
            for j in 0..4u32 {
                p += byte_of(lo, j) * sign_of(sg, j) * xl[xs + 8usize * l + j as usize];
                p += byte_of(hw, j) * sign_of(sg, j + 4u32) * xl[xs + 8usize * l + 4usize + j as usize];
            }
            acc += db * p;
        }
    } else if kind == 12u32 {
        // IQ1_S: 50 bytes / 256 values
        let blk = base + (sb / 8usize) * 50usize;
        let ib = sb % 8usize;
        let d = f16_to_f32(b16(w, blk));
        let h = b16(w, blk + 34usize + 2usize * ib);
        let dl = d * (2u32 * ((h >> 12u32) & 7u32) + 1u32) as f32;
        let delta = if (h & 32768u32) != 0u32 { -0.125f32 } else { 0.125f32 };
        let qsw = ld32u(w, blk + 2usize + 4usize * ib);
        let mut p = 0.0f32;
        for l in 0..4usize {
            let lu = l as u32;
            let gi = (((qsw >> (8u32 * lu)) & 255u32) | (((h >> (3u32 * lu)) & 7u32) << 8u32)) as usize;
            let lo = tab[4480usize + 2usize * gi];
            let hw = tab[4480usize + 2usize * gi + 1usize];
            for j in 0..4u32 {
                p += (s8((lo >> (8u32 * j)) & 255u32) + delta) * xl[xs + 8usize * l + j as usize];
                p += (s8((hw >> (8u32 * j)) & 255u32) + delta) * xl[xs + 8usize * l + 4usize + j as usize];
            }
        }
        acc = dl * p;
    } else if kind == 13u32 {
        // IQ1_M: 56 bytes / 256 values
        let blk = base + (sb / 8usize) * 56usize;
        let ib = sb % 8usize;
        let sc0 = b16(w, blk + 48usize);
        let sc1 = b16(w, blk + 50usize);
        let sc2 = b16(w, blk + 52usize);
        let sc3 = b16(w, blk + 54usize);
        let dbits = (sc0 >> 12u32) | ((sc1 >> 8u32) & 0x00f0u32) | ((sc2 >> 4u32) & 0x0f00u32) | (sc3 & 0xf000u32);
        let d = f16_to_f32(dbits);
        let s = b16(w, blk + 48usize + 2usize * (ib / 2usize));
        let shs = 6u32 * ((ib % 2usize) as u32);
        let dl1 = d * (2u32 * ((s >> shs) & 7u32) + 1u32) as f32;
        let dl2 = d * (2u32 * ((s >> (shs + 3u32)) & 7u32) + 1u32) as f32;
        let h0 = b8(w, blk + 32usize + 2usize * ib);
        let h1 = b8(w, blk + 33usize + 2usize * ib);
        let qsw = ld32u(w, blk + 4usize * ib);
        for l in 0..4usize {
            let lu = l as u32;
            let dl = if l < 2usize { dl1 } else { dl2 };
            let hb = if l < 2usize { h0 } else { h1 };
            let hi = if l % 2usize == 0usize { (hb << 8u32) & 0x700u32 } else { (hb << 4u32) & 0x700u32 };
            let dsbit = if l % 2usize == 0usize { hb & 8u32 } else { hb & 128u32 };
            let delta = if dsbit != 0u32 { -0.125f32 } else { 0.125f32 };
            let gi = (((qsw >> (8u32 * lu)) & 255u32) | hi) as usize;
            let lo = tab[4480usize + 2usize * gi];
            let hw = tab[4480usize + 2usize * gi + 1usize];
            let mut p = 0.0f32;
            for j in 0..4u32 {
                p += (s8((lo >> (8u32 * j)) & 255u32) + delta) * xl[xs + 8usize * l + j as usize];
                p += (s8((hw >> (8u32 * j)) & 255u32) + delta) * xl[xs + 8usize * l + 4usize + j as usize];
            }
            acc += dl * p;
        }
    } else if kind == 14u32 {
        // Q3_K: 110 bytes / 256 values
        let blk = base + (sb / 8usize) * 110usize;
        let s = sb % 8usize;
        let n = s / 4usize;
        let j = s % 4usize;
        let shift = (2usize * j) as u32;
        let m = 1u32 << ((4usize * n + j) as u32);
        let d = f16_to_f32(b16(w, blk + 108usize));
        let a0 = ld32u(w, blk + 96usize);
        let a1 = ld32u(w, blk + 100usize);
        let tmp = ld32u(w, blk + 104usize);
        let aux_idx = s / 2usize;
        let a_base = if (aux_idx & 1usize) == 0usize { a0 } else { a1 };
        let a_hi = if aux_idx >= 2usize { a_base >> 4u32 } else { a_base };
        let tmp_sh = (2usize * aux_idx) as u32;
        let aux = (a_hi & 0x0f0f_0f0fu32) | (((tmp >> tmp_sh) & 0x0303_0303u32) << 4u32);
        let sc_sh = ((s % 2usize) * 16usize) as u32;
        let sc0 = ((aux >> sc_sh) & 255u32) as f32 - 32.0f32;
        let sc1 = ((aux >> (sc_sh + 8u32)) & 255u32) as f32 - 32.0f32;
        let dl0 = d * sc0;
        let dl1 = d * sc1;
        let mut p0 = 0.0f32;
        let mut p1 = 0.0f32;
        for l in 0..16usize {
            let q0 = b8(w, blk + 32usize + 32usize * n + l);
            let hm0 = b8(w, blk + l);
            let hi0 = if (hm0 & m) != 0u32 { 0.0f32 } else { 4.0f32 };
            p0 += (((q0 >> shift) & 3u32) as f32 - hi0) * xl[xs + l];
            let q1 = b8(w, blk + 32usize + 32usize * n + 16usize + l);
            let hm1 = b8(w, blk + 16usize + l);
            let hi1 = if (hm1 & m) != 0u32 { 0.0f32 } else { 4.0f32 };
            p1 += (((q1 >> shift) & 3u32) as f32 - hi1) * xl[xs + 16usize + l];
        }
        acc = dl0 * p0 + dl1 * p1;
    } else if kind == 15u32 {
        // IQ4_NL: 18 bytes / 32 values
        let blk = base + sb * 18usize;
        let d = f16_to_f32(b16(w, blk));
        let mut p = 0.0f32;
        for j in 0..16usize {
            let byte = b8(w, blk + 2usize + j);
            let lo = s8(tab[8576usize + (byte & 15u32) as usize]);
            let hi = s8(tab[8576usize + (byte >> 4u32) as usize]);
            p += lo * xl[xs + j] + hi * xl[xs + j + 16usize];
        }
        acc = d * p;
    } else if kind == 16u32 {
        // IQ4_XS: 136 bytes / 256 values: d f16 @0, scales_h u16 @2, scales_l[4] @4, qs[128] @8; sub-block ib has a 6-bit scale
        // (low 4 bits from scales_l, high 2 from scales_h) minus 32, and the IQ4_NL levels for its 16 bytes
        let blk = base + (sb / 8usize) * 136usize;
        let ib = sb % 8usize;
        let d = f16_to_f32(b16(w, blk));
        let lo = (b8(w, blk + 4usize + ib / 2usize) >> ((4usize * (ib % 2usize)) as u32)) & 15u32;
        let ls = lo | (((b16(w, blk + 2usize) >> ((2usize * ib) as u32)) & 3u32) << 4u32);
        let q_off = blk + 8usize + 16usize * ib;
        let mut p = 0.0f32;
        for j in 0..16usize {
            let byte = b8(w, q_off + j);
            let lo4 = s8(tab[8576usize + (byte & 15u32) as usize]);
            let hi4 = s8(tab[8576usize + (byte >> 4u32) as usize]);
            p += lo4 * xl[xs + j] + hi4 * xl[xs + j + 16usize];
        }
        acc = d * (ls as f32 - 32.0f32) * p;
    } else if kind == 17u32 || kind == 18u32 {
        // Q4_0: 18 bytes / 32 values: d f16 @0, 16 nibble bytes @2, value = d * (nibble - 8)
        // Q4_1: 20 bytes / 32 values: d f16 @0, m f16 @2, 16 nibble bytes @4, value = d * nibble + m
        let blk = base + sb * (if kind == 17u32 { 18usize } else { 20usize });
        let qs = blk + (if kind == 17u32 { 2usize } else { 4usize });
        let d = f16_to_f32(b16(w, blk));
        let mut p = 0.0f32;
        let mut sx = 0.0f32;
        for j in 0..16usize {
            let byte = b8(w, qs + j);
            let x0 = xl[xs + j];
            let x1 = xl[xs + j + 16usize];
            p += (byte & 15u32) as f32 * x0 + (byte >> 4u32) as f32 * x1;
            sx += x0 + x1;
        }
        if kind == 17u32 {
            acc = d * (p - 8.0f32 * sx);
        } else {
            acc = d * p + f16_to_f32(b16(w, blk + 2usize)) * sx;
        }
    } else if kind == 19u32 || kind == 20u32 {
        // Q5_0: 22 bytes / 32 values: d f16 @0, qh u32 @2 (the fifth bits), 16 nibble bytes @6, value = d * (q - 16)
        // Q5_1: 24 bytes / 32 values: d f16 @0, m f16 @2, qh u32 @4, 16 nibble bytes @8, value = d * q + m
        let blk = base + sb * (if kind == 19u32 { 22usize } else { 24usize });
        let hq = blk + (if kind == 19u32 { 2usize } else { 4usize });
        let d = f16_to_f32(b16(w, blk));
        let qh = ld32u(w, hq);
        let mut p = 0.0f32;
        let mut sx = 0.0f32;
        for j in 0..16usize {
            let byte = b8(w, hq + 4usize + j);
            let q0 = (byte & 15u32) | (((qh >> (j as u32)) & 1u32) << 4u32);
            let q1 = (byte >> 4u32) | (((qh >> ((j + 16usize) as u32)) & 1u32) << 4u32);
            let x0 = xl[xs + j];
            let x1 = xl[xs + j + 16usize];
            p += q0 as f32 * x0 + q1 as f32 * x1;
            sx += x0 + x1;
        }
        if kind == 19u32 {
            acc = d * (p - 16.0f32 * sx);
        } else {
            acc = d * p + f16_to_f32(b16(w, blk + 2usize)) * sx;
        }
    } else {
        // Q2_K: 84 bytes / 256 values: scales[16] @0 (low nibble scale, high nibble min, one a 16 values), 2-bit values @16
        // (64 bytes: byte l of a 32-byte half holds the values l of its four 32-value groups), d f16 @80, dmin f16 @82;
        // value = d * scale * q - dmin * min
        let blk = base + (sb / 8usize) * 84usize;
        let s = sb % 8usize;
        let qs = blk + 16usize + 32usize * (s / 4usize);
        let shift = (2usize * (s % 4usize)) as u32;
        let d = f16_to_f32(b16(w, blk + 80usize));
        let dmin = f16_to_f32(b16(w, blk + 82usize));
        for h in 0..2usize {
            let sc = b8(w, blk + 2usize * s + h);
            let mut p = 0.0f32;
            let mut sx = 0.0f32;
            for l in 0..16usize {
                let x = xl[xs + 16usize * h + l];
                p += ((b8(w, qs + 16usize * h + l) >> shift) & 3u32) as f32 * x;
                sx += x;
            }
            acc += d * (sc & 15u32) as f32 * p - dmin * (sc >> 4u32) as f32 * sx;
        }
    }
    acc
}

/// `out[o_off + r] = W[r, :] . x[x_off ..]` for `r < rows`. `w_off` = byte offset of row 0 inside `w`.
#[cube(launch)]
fn qmv_kernel(w: &[u32], tab: &[u32], x: &[f32], out: &mut [f32], ids: &[u32], rows: u32, cols: u32, row_bytes: u32, w_off: u32, x_off: u32, o_off: u32, nk: u32, e_stride: u32, x_stride: u32, xscale: f32, x_div: u32, id_div: u32, id_stride: u32, #[comptime] kind: u32, #[comptime] xlen: u32, #[comptime] act: u32, #[comptime] lanes: u32) {
    let mut sm = Shared::<[f32]>::new_slice(128usize);
    let mut xl = Shared::<[f32]>::new_slice(xlen as usize);
    // `lanes` units share a row, each takes every `lanes`-th block of 32 weights: 32 (4 rows a cube) for rows of 1024 weights and more,
    // fewer for shorter rows (`lanes_for`), where 32 would leave units without a block
    let rperc = (128u32 / lanes) as usize;
    let lane = (UNIT_POS % lanes) as usize;
    let rl = (UNIT_POS / lanes) as usize;
    // `gr` runs over nk batches of `rows` rows; batch k uses expert ids[2k] (e_stride bytes apart) and x at x_off + k * x_stride
    let cube = CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize;
    let gr = cube * rperc + rl;
    let total = nk as usize * rows as usize;
    let row = gr % rows as usize;
    let kb = gr / rows as usize;
    // the cube's x vector into shared memory (all rows of a cube use the same batch: rows % rows-a-cube == 0 whenever nk > 1)
    let kb0 = (cube * rperc) / rows as usize;
    let xb = x_off as usize + (kb0 / x_div as usize) * x_stride as usize;
    // which expert, the same for the whole cube; `NO_EXPERT`: somebody else computes this batch, its cubes have nothing to do and leave its
    // rows as they are. (Never decide this by the unit's own row: units of a row past the end still bring in x for the other rows of the cube.)
    let mut id = 0u32;
    if e_stride > 0u32 && kb0 < nk as usize {
        id = ids[(kb0 / id_div as usize) * id_stride as usize + 2usize * (kb0 % id_div as usize)];
    }
    let here = id != NO_EXPERT;
    let mut todo = cols as usize;
    if !here {
        todo = 0usize;
    }
    let nsb = todo / 32usize;
    // four independent loads in flight per unit, then the stores (a load-store loop would pay the memory latency once per 128 floats)
    let nfull = (todo / 512usize) * 512usize;
    let mut c = UNIT_POS as usize - UNIT_POS as usize;
    while c < nfull {
        let i0 = c + UNIT_POS as usize;
        let v0 = x[xb + i0];
        let v1 = x[xb + i0 + 128usize];
        let v2 = x[xb + i0 + 256usize];
        let v3 = x[xb + i0 + 384usize];
        xl[(i0 / 32usize) * 33usize + i0 % 32usize] = x_act(v0, xscale, act);
        xl[((i0 + 128usize) / 32usize) * 33usize + (i0 + 128usize) % 32usize] = x_act(v1, xscale, act);
        xl[((i0 + 256usize) / 32usize) * 33usize + (i0 + 256usize) % 32usize] = x_act(v2, xscale, act);
        xl[((i0 + 384usize) / 32usize) * 33usize + (i0 + 384usize) % 32usize] = x_act(v3, xscale, act);
        c += 512usize;
    }
    let mut i = nfull + UNIT_POS as usize;
    while i < todo {
        xl[(i / 32usize) * 33usize + i % 32usize] = x_act(x[xb + i], xscale, act);
        i += 128usize;
    }
    sync_cube();
    let mut acc = 0.0f32;
    if here && gr < total {
        let base = w_off as usize + id as usize * e_stride as usize + row * row_bytes as usize;
        let mut sb = lane;
        let step = lanes as usize;
        while sb < nsb {
            acc += sub_dot(w, tab, &xl, base, sb, kind);
            sb += step;
        }
    }
    sm[UNIT_POS as usize] = acc;
    sync_cube();
    // the row's sum: fold the lanes in halves (the first one or two folds exist only where the row has 32 or 16 lanes)
    if lanes >= 32u32 {
        if lane < 16usize {
            sm[UNIT_POS as usize] += sm[UNIT_POS as usize + 16usize];
        }
        sync_cube();
    }
    if lanes >= 16u32 {
        if lane < 8usize {
            sm[UNIT_POS as usize] += sm[UNIT_POS as usize + 8usize];
        }
        sync_cube();
    }
    let mut s = 4usize;
    while s > 0usize {
        if lane < s {
            sm[UNIT_POS as usize] += sm[UNIT_POS as usize + s];
        }
        sync_cube();
        s = s / 2usize;
    }
    if lane == 0usize && here && gr < total {
        out[o_off as usize + gr] = sm[UNIT_POS as usize];
    }
}

/// Units that share a row in `qmv_kernel`. A row of `cols` weights has `cols / 32` blocks and a unit takes whole blocks, so with 32
/// units a row of 256 weights keeps 8 of them busy and 24 idle. Short rows get as many units as they have blocks (16 or 8), and the
/// cube carries more rows (8 or 16 instead of 4). `LB_Q4_LANES=32` is the fixed shape of before 2026-12-23; 8 or 16 forces that number
/// where the row count allows it.
pub fn lanes_for(rows: usize, cols: usize, nk: usize) -> usize {
    static FORCE: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let force = *FORCE.get_or_init(|| std::env::var("LB_Q4_LANES").ok().and_then(|v| v.parse().ok()).filter(|n| matches!(n, 8 | 16 | 32)));
    let nsb = cols / 32;
    let want = force.unwrap_or(if nsb >= 32 { 32 } else if nsb >= 16 { 16 } else { 8 });
    // several batches in one launch (the routed experts): a cube's rows must all belong to one batch
    let fits = |lanes: usize| nk == 1 || rows % (128 / lanes) == 0;
    [want, 16, 32].into_iter().filter(|&l| l >= want).find(|&l| fits(l)).unwrap_or(32)
}

/// Same product as `qmv_kernel` for few rows with long columns (HC down / inject, ...): one row per cube, all 128 units split the row
/// (the 4-rows-per-cube kernel leaves most of the card idle when there are only 4-256 rows).
#[cube(launch)]
fn qmv_wide_kernel(w: &[u32], tab: &[u32], x: &[f32], out: &mut [f32], ids: &[u32], rows: u32, cols: u32, row_bytes: u32, w_off: u32, x_off: u32, o_off: u32, nk: u32, e_stride: u32, x_stride: u32, xscale: f32, x_div: u32, id_div: u32, id_stride: u32, #[comptime] kind: u32, #[comptime] xlen: u32, #[comptime] act: u32) {
    let mut sm = Shared::<[f32]>::new_slice(128usize);
    let mut xl = Shared::<[f32]>::new_slice(xlen as usize);
    let t = UNIT_POS as usize;
    let gr = CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize;
    let total = nk as usize * rows as usize;
    let row = gr % rows as usize;
    let kb = gr / rows as usize;
    let nsb = cols as usize / 32usize;
    // the cube's x vector into shared memory (all rows of a cube use the same batch: rows % 4 == 0 whenever nk > 1)
    let kb0 = (gr) / rows as usize;
    let xb = x_off as usize + kb0 * x_stride as usize;
    // four independent loads in flight per unit, then the stores (a load-store loop would pay the memory latency once per 128 floats)
    let nfull = (cols as usize / 512usize) * 512usize;
    let mut c = UNIT_POS as usize - UNIT_POS as usize;
    while c < nfull {
        let i0 = c + UNIT_POS as usize;
        let v0 = x[xb + i0];
        let v1 = x[xb + i0 + 128usize];
        let v2 = x[xb + i0 + 256usize];
        let v3 = x[xb + i0 + 384usize];
        xl[(i0 / 32usize) * 33usize + i0 % 32usize] = x_act(v0, xscale, act);
        xl[((i0 + 128usize) / 32usize) * 33usize + (i0 + 128usize) % 32usize] = x_act(v1, xscale, act);
        xl[((i0 + 256usize) / 32usize) * 33usize + (i0 + 256usize) % 32usize] = x_act(v2, xscale, act);
        xl[((i0 + 384usize) / 32usize) * 33usize + (i0 + 384usize) % 32usize] = x_act(v3, xscale, act);
        c += 512usize;
    }
    let mut i = nfull + UNIT_POS as usize;
    while i < cols as usize {
        xl[(i / 32usize) * 33usize + i % 32usize] = x_act(x[xb + i], xscale, act);
        i += 128usize;
    }
    sync_cube();
    let mut acc = 0.0f32;
    if gr < total {
        let base = w_off as usize + ids[2usize * kb] as usize * e_stride as usize + row * row_bytes as usize;
        let mut sb = t;
        while sb < nsb {
            acc += sub_dot(w, tab, &xl, base, sb, kind);
            sb += 128usize;
        }
    }
    sm[t] = acc;
    sync_cube();
    let mut s = 64usize;
    while s > 0usize {
        if t < s {
            sm[t] += sm[t + s];
        }
        sync_cube();
        s = s / 2usize;
    }
    if t == 0usize && gr < total {
        out[o_off as usize + gr] = sm[0usize];
    }
}

/// Dequantise the 32 values of sub-block `sb` of the row whose bytes start at `base` into `wv` (same arithmetic as `sub_dot`, scales folded in).
#[cube]
pub(crate) fn dec_sub(w: &[u32], tab: &[u32], base: usize, sb: usize, wv: &mut Array<f32>, #[comptime] kind: u32) {
    if kind == 0u32 {
        let o = (base >> 2usize) + sb * 32usize;
        #[unroll]
        for j in 0..32usize {
            wv[j] = f32::reinterpret(w[o + j]);
        }
    } else if kind == 1u32 {
        let blk = base + sb * 34usize;
        let d = f16_to_f32(b16(w, blk));
        #[unroll]
        for k in 0..8usize {
            let v = ld32u(w, blk + 2usize + 4usize * k);
            #[unroll]
            for i in 0..4usize {
                wv[4usize * k + i] = s8((v >> (8u32 * i as u32)) & 255u32) * d;
            }
        }
    } else if kind == 2u32 || kind == 3u32 {
        let bsz = if kind == 2u32 { 144usize } else { 176usize };
        let blk = base + (sb / 8usize) * bsz;
        let s = sb % 8usize;
        let j = s / 2usize;
        let hi = (s % 2usize) as u32;
        let d = f16_to_f32(b16(w, blk));
        let dmin = f16_to_f32(b16(w, blk + 2usize));
        let sc = blk + 4usize;
        let mut scale = 0u32;
        let mut mn = 0u32;
        if s < 4usize {
            scale = b8(w, sc + s) & 63u32;
            mn = b8(w, sc + s + 4usize) & 63u32;
        } else {
            scale = (b8(w, sc + s + 4usize) & 15u32) | ((b8(w, sc + s - 4usize) >> 6u32) << 4u32);
            mn = (b8(w, sc + s + 4usize) >> 4u32) | ((b8(w, sc + s) >> 6u32) << 4u32);
        }
        let mut qs = blk + 16usize + 32usize * j;
        let mut qh = 0usize;
        if kind == 3u32 {
            qh = blk + 16usize;
            qs = blk + 48usize + 32usize * j;
        }
        let dsc = d * scale as f32;
        let dmn = dmin * mn as f32;
        #[unroll]
        for k in 0..8usize {
            let wd = w[(qs >> 2usize) + k];
            let mut hw = 0u32;
            if kind == 3u32 {
                hw = w[(qh >> 2usize) + k];
            }
            #[unroll]
            for i in 0..4usize {
                let sh = 8u32 * i as u32;
                let mut q = (wd >> (sh + 4u32 * hi)) & 15u32;
                if kind == 3u32 {
                    q += ((hw >> (sh + s as u32)) & 1u32) * 16u32;
                }
                wv[4usize * k + i] = dsc * q as f32 - dmn;
            }
        }
    } else if kind == 4u32 {
        let blk = base + (sb / 8usize) * 210usize;
        let s = sb % 8usize;
        let h = s / 4usize;
        let g = (s % 4usize) as u32;
        let d = f16_to_f32(b16(w, blk + 208usize));
        let qlo = blk + 64usize * h + ((g % 2u32) as usize) * 32usize;
        let hbo = blk + 128usize + 32usize * h;
        let sco = blk + 192usize + 8usize * h + 2usize * (g as usize);
        let sc0 = d * s8(b8(w, sco));
        let sc1 = d * s8(b8(w, sco + 1usize));
        #[unroll]
        for k in 0..8usize {
            let ql = ld32u(w, qlo + 4usize * k);
            let hb = ld32u(w, hbo + 4usize * k);
            let mut scv = sc0;
            if k >= 4usize {
                scv = sc1;
            }
            #[unroll]
            for i in 0..4usize {
                let sh = 8u32 * i as u32;
                let nib = (ql >> (sh + 4u32 * (g / 2u32))) & 15u32;
                let hh = (hb >> (sh + 2u32 * g)) & 3u32;
                wv[4usize * k + i] = scv * ((nib | (hh << 4u32)) as f32 - 32.0f32);
            }
        }
    } else if kind == 5u32 {
        let blk = base + (sb / 8usize) * 82usize;
        let ib = sb % 8usize;
        let d = f16_to_f32(b16(w, blk));
        let sc = b8(w, blk + 74usize + ib);
        let qhb = b8(w, blk + 66usize + ib);
        let qsw = ld32u(w, blk + 2usize + 4usize * ib);
        let sgw = ld32u(w, blk + 34usize + 4usize * ib);
        #[unroll]
        for l in 0..4usize {
            let sv = if l < 2usize { sc & 15u32 } else { sc >> 4u32 };
            let db = d * (0.5f32 + sv as f32) * 0.25f32;
            let hi = (qhb << (8u32 - 2u32 * (l as u32))) & 768u32;
            let gi = (((qsw >> (8u32 * l as u32)) & 255u32) | hi) as usize;
            let sg = (sgw >> (8u32 * l as u32)) & 255u32;
            let lo = tab[896usize + 2usize * gi];
            let hw = tab[896usize + 2usize * gi + 1usize];
            #[unroll]
            for j in 0..4u32 {
                wv[8usize * l + j as usize] = db * byte_of(lo, j) * sign_of(sg, j);
                wv[8usize * l + 4usize + j as usize] = db * byte_of(hw, j) * sign_of(sg, j + 4u32);
            }
        }
    } else if kind == 6u32 {
        let blk = base + (sb / 8usize) * 98usize;
        let ib = sb % 8usize;
        let d = f16_to_f32(b16(w, blk));
        let ss = b32(w, blk + 66usize + 4usize * ib);
        let db = d * (0.5f32 + (ss >> 28u32) as f32) * 0.5f32;
        let q0 = ld32u(w, blk + 2usize + 8usize * ib);
        let q1 = ld32u(w, blk + 6usize + 8usize * ib);
        #[unroll]
        for l in 0..4usize {
            let sg = tab[((ss >> (7u32 * (l as u32))) & 127u32) as usize];
            let qa = if l < 2usize { q0 } else { q1 };
            let sh = 16u32 * ((l % 2usize) as u32);
            let g1 = tab[128usize + ((qa >> sh) & 255u32) as usize];
            let g2 = tab[128usize + ((qa >> (sh + 8u32)) & 255u32) as usize];
            #[unroll]
            for j in 0..4u32 {
                wv[8usize * l + j as usize] = db * byte_of(g1, j) * sign_of(sg, j);
                wv[8usize * l + 4usize + j as usize] = db * byte_of(g2, j) * sign_of(sg, j + 4u32);
            }
        }
    } else if kind == 7u32 {
        let blk = base + (sb / 8usize) * 110usize;
        let ib = sb % 8usize;
        let d = f16_to_f32(b16(w, blk));
        let sb4 = b8(w, blk + 106usize + ib / 2usize);
        let s4 = if ib % 2usize == 0usize { sb4 & 15u32 } else { sb4 >> 4u32 };
        let db = d * (1.0f32 + 2.0f32 * s4 as f32);
        let h = b8(w, blk + 66usize + ib);
        let q0 = ld32u(w, blk + 2usize + 8usize * ib);
        let q1 = ld32u(w, blk + 6usize + 8usize * ib);
        let sgw = ld32u(w, blk + 74usize + 4usize * ib);
        #[unroll]
        for l in 0..4usize {
            let lu = l as u32;
            let qa = if l < 2usize { q0 } else { q1 };
            let sh = 16u32 * ((l % 2usize) as u32);
            let i1 = (((qa >> sh) & 255u32) | ((h << (8u32 - 2u32 * lu)) & 256u32)) as usize;
            let i2 = (((qa >> (sh + 8u32)) & 255u32) | ((h << (7u32 - 2u32 * lu)) & 256u32)) as usize;
            let g1 = tab[384usize + i1];
            let g2 = tab[384usize + i2];
            let sg = (sgw >> (8u32 * lu)) & 255u32;
            #[unroll]
            for j in 0..4u32 {
                wv[8usize * l + j as usize] = db * byte_of(g1, j) * sign_of(sg, j);
                wv[8usize * l + 4usize + j as usize] = db * byte_of(g2, j) * sign_of(sg, j + 4u32);
            }
        }
    } else if kind == 8u32 {
        let o = base + sb * 64usize;
        #[unroll]
        for j in 0..32usize {
            wv[j] = f32::reinterpret(b16(w, o + 2usize * j) << 16u32);
        }
    } else if kind == 9u32 {
        let o = base + sb * 64usize;
        #[unroll]
        for j in 0..32usize {
            wv[j] = f16_to_f32(b16(w, o + 2usize * j));
        }
    } else if kind == 10u32 {
        let blk = base + (sb / 8usize) * 66usize;
        let ib = sb % 8usize;
        let d = f16_to_f32(b16(w, blk));
        let idx = ld32u(w, blk + 2usize + 8usize * ib);
        let ss = ld32u(w, blk + 6usize + 8usize * ib);
        let db = d * (0.5f32 + (ss >> 28u32) as f32) * 0.25f32;
        #[unroll]
        for l in 0..4usize {
            let lu = l as u32;
            let gi = ((idx >> (8u32 * lu)) & 255u32) as usize;
            let sg = tab[((ss >> (7u32 * lu)) & 127u32) as usize];
            let lo = tab[2944usize + 2usize * gi];
            let hw = tab[2944usize + 2usize * gi + 1usize];
            #[unroll]
            for j in 0..4u32 {
                wv[8usize * l + j as usize] = db * byte_of(lo, j) * sign_of(sg, j);
                wv[8usize * l + 4usize + j as usize] = db * byte_of(hw, j) * sign_of(sg, j + 4u32);
            }
        }
    } else if kind == 11u32 {
        let blk = base + (sb / 8usize) * 74usize;
        let ib = sb % 8usize;
        let d = f16_to_f32(b16(w, blk));
        let sc = b8(w, blk + 66usize + ib);
        let q0 = ld32u(w, blk + 2usize + 8usize * ib);
        let q1 = ld32u(w, blk + 6usize + 8usize * ib);
        #[unroll]
        for l in 0..4usize {
            let sv = if l < 2usize { sc & 15u32 } else { sc >> 4u32 };
            let db = d * (0.5f32 + sv as f32) * 0.25f32;
            let qa = if l < 2usize { q0 } else { q1 };
            let q = (qa >> (16u32 * ((l % 2usize) as u32))) & 65535u32;
            let gi = (q & 511u32) as usize;
            let sg = tab[(q >> 9u32) as usize];
            let lo = tab[3456usize + 2usize * gi];
            let hw = tab[3456usize + 2usize * gi + 1usize];
            #[unroll]
            for j in 0..4u32 {
                wv[8usize * l + j as usize] = db * byte_of(lo, j) * sign_of(sg, j);
                wv[8usize * l + 4usize + j as usize] = db * byte_of(hw, j) * sign_of(sg, j + 4u32);
            }
        }
    } else if kind == 12u32 {
        let blk = base + (sb / 8usize) * 50usize;
        let ib = sb % 8usize;
        let d = f16_to_f32(b16(w, blk));
        let h = b16(w, blk + 34usize + 2usize * ib);
        let dl = d * (2u32 * ((h >> 12u32) & 7u32) + 1u32) as f32;
        let delta = if (h & 32768u32) != 0u32 { -0.125f32 } else { 0.125f32 };
        let qsw = ld32u(w, blk + 2usize + 4usize * ib);
        #[unroll]
        for l in 0..4usize {
            let lu = l as u32;
            let gi = (((qsw >> (8u32 * lu)) & 255u32) | (((h >> (3u32 * lu)) & 7u32) << 8u32)) as usize;
            let lo = tab[4480usize + 2usize * gi];
            let hw = tab[4480usize + 2usize * gi + 1usize];
            #[unroll]
            for j in 0..4u32 {
                wv[8usize * l + j as usize] = dl * (s8((lo >> (8u32 * j)) & 255u32) + delta);
                wv[8usize * l + 4usize + j as usize] = dl * (s8((hw >> (8u32 * j)) & 255u32) + delta);
            }
        }
    } else if kind == 13u32 {
        let blk = base + (sb / 8usize) * 56usize;
        let ib = sb % 8usize;
        let sc0 = b16(w, blk + 48usize);
        let sc1 = b16(w, blk + 50usize);
        let sc2 = b16(w, blk + 52usize);
        let sc3 = b16(w, blk + 54usize);
        let dbits = (sc0 >> 12u32) | ((sc1 >> 8u32) & 0x00f0u32) | ((sc2 >> 4u32) & 0x0f00u32) | (sc3 & 0xf000u32);
        let d = f16_to_f32(dbits);
        let s = b16(w, blk + 48usize + 2usize * (ib / 2usize));
        let shs = 6u32 * ((ib % 2usize) as u32);
        let dl1 = d * (2u32 * ((s >> shs) & 7u32) + 1u32) as f32;
        let dl2 = d * (2u32 * ((s >> (shs + 3u32)) & 7u32) + 1u32) as f32;
        let h0 = b8(w, blk + 32usize + 2usize * ib);
        let h1 = b8(w, blk + 33usize + 2usize * ib);
        let qsw = ld32u(w, blk + 4usize * ib);
        #[unroll]
        for l in 0..4usize {
            let lu = l as u32;
            let dl = if l < 2usize { dl1 } else { dl2 };
            let hb = if l < 2usize { h0 } else { h1 };
            let hi = if l % 2usize == 0usize { (hb << 8u32) & 0x700u32 } else { (hb << 4u32) & 0x700u32 };
            let dsbit = if l % 2usize == 0usize { hb & 8u32 } else { hb & 128u32 };
            let delta = if dsbit != 0u32 { -0.125f32 } else { 0.125f32 };
            let gi = (((qsw >> (8u32 * lu)) & 255u32) | hi) as usize;
            let lo = tab[4480usize + 2usize * gi];
            let hw = tab[4480usize + 2usize * gi + 1usize];
            #[unroll]
            for j in 0..4u32 {
                wv[8usize * l + j as usize] = dl * (s8((lo >> (8u32 * j)) & 255u32) + delta);
                wv[8usize * l + 4usize + j as usize] = dl * (s8((hw >> (8u32 * j)) & 255u32) + delta);
            }
        }
    } else if kind == 14u32 {
        let blk = base + (sb / 8usize) * 110usize;
        let s = sb % 8usize;
        let n = s / 4usize;
        let j = s % 4usize;
        let shift = (2usize * j) as u32;
        let m = 1u32 << ((4usize * n + j) as u32);
        let d = f16_to_f32(b16(w, blk + 108usize));
        let a0 = ld32u(w, blk + 96usize);
        let a1 = ld32u(w, blk + 100usize);
        let tmp = ld32u(w, blk + 104usize);
        let aux_idx = s / 2usize;
        let a_base = if (aux_idx & 1usize) == 0usize { a0 } else { a1 };
        let a_hi = if aux_idx >= 2usize { a_base >> 4u32 } else { a_base };
        let tmp_sh = (2usize * aux_idx) as u32;
        let aux = (a_hi & 0x0f0f_0f0fu32) | (((tmp >> tmp_sh) & 0x0303_0303u32) << 4u32);
        let sc_sh = ((s % 2usize) * 16usize) as u32;
        let dl0 = d * (((aux >> sc_sh) & 255u32) as f32 - 32.0f32);
        let dl1 = d * (((aux >> (sc_sh + 8u32)) & 255u32) as f32 - 32.0f32);
        #[unroll]
        for l in 0..16usize {
            let q0 = b8(w, blk + 32usize + 32usize * n + l);
            let hm0 = b8(w, blk + l);
            let hi0 = if (hm0 & m) != 0u32 { 0.0f32 } else { 4.0f32 };
            wv[l] = dl0 * (((q0 >> shift) & 3u32) as f32 - hi0);
            let q1 = b8(w, blk + 32usize + 32usize * n + 16usize + l);
            let hm1 = b8(w, blk + 16usize + l);
            let hi1 = if (hm1 & m) != 0u32 { 0.0f32 } else { 4.0f32 };
            wv[16usize + l] = dl1 * (((q1 >> shift) & 3u32) as f32 - hi1);
        }
    } else if kind == 15u32 {
        let blk = base + sb * 18usize;
        let d = f16_to_f32(b16(w, blk));
        #[unroll]
        for j in 0..16usize {
            let byte = b8(w, blk + 2usize + j);
            wv[j] = d * s8(tab[8576usize + (byte & 15u32) as usize]);
            wv[16usize + j] = d * s8(tab[8576usize + (byte >> 4u32) as usize]);
        }
    } else if kind == 16u32 {
        // IQ4_XS (layout in `sub_dot`)
        let blk = base + (sb / 8usize) * 136usize;
        let ib = sb % 8usize;
        let d = f16_to_f32(b16(w, blk));
        let lo = (b8(w, blk + 4usize + ib / 2usize) >> ((4usize * (ib % 2usize)) as u32)) & 15u32;
        let ls = lo | (((b16(w, blk + 2usize) >> ((2usize * ib) as u32)) & 3u32) << 4u32);
        let dl = d * (ls as f32 - 32.0f32);
        let q_off = blk + 8usize + 16usize * ib;
        #[unroll]
        for j in 0..16usize {
            let byte = b8(w, q_off + j);
            wv[j] = dl * s8(tab[8576usize + (byte & 15u32) as usize]);
            wv[16usize + j] = dl * s8(tab[8576usize + (byte >> 4u32) as usize]);
        }
    } else if kind == 17u32 || kind == 18u32 {
        // Q4_0 / Q4_1 (layouts in `sub_dot`)
        let blk = base + sb * (if kind == 17u32 { 18usize } else { 20usize });
        let qs = blk + (if kind == 17u32 { 2usize } else { 4usize });
        let d = f16_to_f32(b16(w, blk));
        let m = if kind == 17u32 { -8.0f32 * d } else { f16_to_f32(b16(w, blk + 2usize)) };
        #[unroll]
        for j in 0..16usize {
            let byte = b8(w, qs + j);
            wv[j] = d * (byte & 15u32) as f32 + m;
            wv[16usize + j] = d * (byte >> 4u32) as f32 + m;
        }
    } else if kind == 19u32 || kind == 20u32 {
        // Q5_0 / Q5_1
        let blk = base + sb * (if kind == 19u32 { 22usize } else { 24usize });
        let hq = blk + (if kind == 19u32 { 2usize } else { 4usize });
        let d = f16_to_f32(b16(w, blk));
        let m = if kind == 19u32 { -16.0f32 * d } else { f16_to_f32(b16(w, blk + 2usize)) };
        let qh = ld32u(w, hq);
        #[unroll]
        for j in 0..16usize {
            let byte = b8(w, hq + 4usize + j);
            let q0 = (byte & 15u32) | (((qh >> (j as u32)) & 1u32) << 4u32);
            let q1 = (byte >> 4u32) | (((qh >> ((j + 16usize) as u32)) & 1u32) << 4u32);
            wv[j] = d * q0 as f32 + m;
            wv[16usize + j] = d * q1 as f32 + m;
        }
    } else if kind == 22u32 {
        // Q8_0 with its scales apart: block b = 8 words at 8 b, scale b in `tab`
        let b = (base >> 5usize) + sb;
        let d = f32::reinterpret(tab[b]);
        #[unroll]
        for k in 0..8usize {
            let v = w[b * 8usize + k];
            #[unroll]
            for i in 0..4usize {
                wv[4usize * k + i] = s8((v >> (8u32 * i as u32)) & 255u32) * d;
            }
        }
    } else if kind == 23u32 {
        // half an NVFP4 block (nine words, always on a word): two scales of 16 values
        let blk = (base >> 2usize) + (sb / 2usize) * 9usize;
        let h = sb % 2usize;
        let sc = w[blk] >> (16u32 * h as u32);
        #[unroll]
        for k in 0..2usize {
            let d = ue4m3_half((sc >> (8u32 * k as u32)) & 255u32);
            #[unroll]
            for t in 0..2usize {
                let q = w[blk + 1usize + 4usize * h + 2usize * k + t];
                #[unroll]
                for i in 0..4usize {
                    let by = q >> (8u32 * i as u32);
                    wv[16usize * k + 4usize * t + i] = nib_level(by) * d;
                    wv[16usize * k + 4usize * t + i + 8usize] = nib_level(by >> 4u32) * d;
                }
            }
        }
    } else if kind == 24u32 {
        // MXFP4: 17 bytes for 32 values
        let blk = base + sb * 17usize;
        let d = e8m0_half(b8(w, blk));
        #[unroll]
        for k in 0..4usize {
            let q = ld32u(w, blk + 1usize + 4usize * k);
            #[unroll]
            for i in 0..4usize {
                let by = q >> (8u32 * i as u32);
                wv[4usize * k + i] = nib_level(by) * d;
                wv[4usize * k + i + 16usize] = nib_level(by >> 4u32) * d;
            }
        }
    } else {
        // Q2_K
        let blk = base + (sb / 8usize) * 84usize;
        let s = sb % 8usize;
        let qs = blk + 16usize + 32usize * (s / 4usize);
        let shift = (2usize * (s % 4usize)) as u32;
        let d = f16_to_f32(b16(w, blk + 80usize));
        let dmin = f16_to_f32(b16(w, blk + 82usize));
        for h in 0..2usize {
            let sc = b8(w, blk + 2usize * s + h);
            let dl = d * (sc & 15u32) as f32;
            let ml = dmin * (sc >> 4u32) as f32;
            #[unroll]
            for l in 0..16usize {
                wv[16usize * h + l] = dl * ((b8(w, qs + 16usize * h + l) >> shift) & 3u32) as f32 - ml;
            }
        }
    }
}

/// Tokens per launch of the batched matvec.
pub const NTB: usize = 4;

/// `out[o_off + t*o_stride + r] = W[r, :] . act(x[x_off + t*x_stride ..])` for `t < nt <= 8`, `r < rows`: the weights of a row are decoded once and
/// used for all `nt` tokens. The columns are walked in tiles of 1024 (32 sub-blocks, one per lane) so that 8 x-tiles fit shared memory. `ntb` = tokens the launch is built for (2 to [`NTB`]): a build per count, since every one of them is computed, used or not.
#[cube(launch)]
fn qmvn_kernel(w: &[u32], tab: &[u32], x: &[f32], out: &mut [f32], rows: u32, cols: u32, row_bytes: u32, w_off: u32, x_off: u32, o_off: u32, x_stride: u32, o_stride: u32, nt: u32, xscale: f32, #[comptime] kind: u32, #[comptime] act: u32, #[comptime] ntb: usize) {
    let mut sm = Shared::<[f32]>::new_slice(comptime!(ntb * 128usize));
    let mut xl = Shared::<[f32]>::new_slice(comptime!(ntb * 1056usize));
    let u = UNIT_POS as usize;
    let lane = u % 32usize;
    let rl = u / 32usize;
    let cube = CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize;
    let gr = cube * 4usize + rl;
    let nsb = cols as usize / 32usize;
    let ntiles = (nsb + 31usize) / 32usize;
    let mut acc = Array::<f32>::new(comptime!(ntb));
    #[unroll]
    for t in 0..ntb {
        acc[t] = 0.0f32;
    }
    let mut wv = Array::<f32>::new(32usize);
    let base = w_off as usize + gr * row_bytes as usize;
    let ok = gr < rows as usize;
    let mut tl = 0usize;
    while tl < ntiles {
        let c0 = tl * 1024usize;
        for t in 0..ntb {
            if (t as u32) < nt {
                let xb = x_off as usize + t * x_stride as usize + c0;
                #[unroll]
                for q in 0..8usize {
                    let i = u + 128usize * q;
                    if c0 + i < cols as usize {
                        xl[t * 1056usize + (i / 32usize) * 33usize + i % 32usize] = x_act(x[xb + i], xscale, act);
                    }
                }
            }
        }
        sync_cube();
        let sb = tl * 32usize + lane;
        if ok && sb < nsb {
            dec_sub(w, tab, base, sb, &mut wv, kind);
            #[unroll]
            for t in 0..ntb {
                let xo = t * 1056usize + lane * 33usize;
                let mut a = 0.0f32;
                #[unroll]
                for j in 0..32usize {
                    a += wv[j] * xl[xo + j];
                }
                acc[t] += a;
            }
        }
        sync_cube();
        tl += 1usize;
    }
    #[unroll]
    for t in 0..ntb {
        sm[t * 128usize + u] = acc[t];
    }
    sync_cube();
    let mut s = 16usize;
    while s > 0usize {
        if lane < s {
            #[unroll]
            for t in 0..ntb {
                sm[t * 128usize + u] += sm[t * 128usize + u + s];
            }
        }
        sync_cube();
        s = s / 2usize;
    }
    if lane == 0usize && ok {
        for t in 0..ntb {
            if (t as u32) < nt {
                out[o_off as usize + t * o_stride as usize + gr] = sm[t * 128usize + u];
            }
        }
    }
}

/// `n` tokens (x `[t][..]` at `x_off + t * x_stride`) through matrix `m` into `out[o_off + t * o_stride + r]`, in groups of 8 tokens per launch.
#[allow(clippy::too_many_arguments)]
pub fn qmvn(gpu: &Gpu, tab: &Handle, m: &IqMat, n: usize, x: &Handle, x_len: usize, x_off: usize, x_stride: usize, out: &Handle, out_len: usize, o_off: usize, o_stride: usize) {
    qmvn_act(gpu, tab, m, n, x, x_len, x_off, x_stride, out, out_len, o_off, o_stride, 0, 1.0);
}

/// As [`qmvn`] with `silu(x * scale)` applied to the activations.
#[allow(clippy::too_many_arguments)]
pub fn qmvn_silu(gpu: &Gpu, tab: &Handle, m: &IqMat, n: usize, x: &Handle, x_len: usize, x_off: usize, x_stride: usize, out: &Handle, out_len: usize, o_off: usize, o_stride: usize, scale: f32) {
    qmvn_act(gpu, tab, m, n, x, x_len, x_off, x_stride, out, out_len, o_off, o_stride, 1, scale);
}

/// As [`qmvn`] (`act` 1: as [`qmvn_silu`]) with one launch of [`crate::spans`] for all tokens. `false`: not a job for it, nothing is done.
#[allow(clippy::too_many_arguments)]
pub fn qmvn_spans(gpu: &Gpu, m: &IqMat, n: usize, x: &Handle, x_len: usize, x_off: usize, x_stride: usize, out: &Handle, out_len: usize, o_off: usize, o_stride: usize, act: u32, xscale: f32) -> bool {
    if n > 1 && !crate::spans::for_several(gpu.compute_capability) {
        return false;
    }
    let job = crate::spans::Job { x, x_len, x_off, x_stride, x_div: 1, out, out_len, o_off, o_stride, nk: n, act, xscale, experts: None };
    crate::spans::pick(gpu, m, &job).map(|s| crate::spans::launch(gpu, m, &job, s)).is_some()
}

#[allow(clippy::too_many_arguments)]
fn qmvn_act(gpu: &Gpu, tab: &Handle, m: &IqMat, n: usize, x: &Handle, x_len: usize, x_off: usize, x_stride: usize, out: &Handle, out_len: usize, o_off: usize, o_stride: usize, act: u32, xscale: f32) {
    assert!(m.cols % 32 == 0);
    let groups = m.rows.div_ceil(4);
    let gx = groups.clamp(1, 32768);
    let gy = groups.div_ceil(gx).max(1);
    let mut t0 = 0usize;
    while t0 < n {
        let nt = (n - t0).min(NTB);
        if nt == 1 && act == 0 {
            qmv(gpu, tab, m, x, x_len, x_off + t0 * x_stride, out, out_len, o_off + t0 * o_stride);
        } else if nt == 1 {
            qmv_multi_act(gpu, tab, m, x, x_len, x_off + t0 * x_stride, out, out_len, o_off + t0 * o_stride, 1, 0, 0, tab, TAB_WORDS, act, xscale);
        } else if let Some((job, s)) = {
            let job = crate::spans::Job { x, x_len, x_off: x_off + t0 * x_stride, x_stride, x_div: 1, out, out_len, o_off: o_off + t0 * o_stride, o_stride, nk: nt, act, xscale, experts: None };
            crate::several::pick(gpu, m, &job).map(|s| (job, s))
        } {
            crate::several::launch(gpu, m, &job, s);
        } else {
            unsafe {
                qmvn_kernel::launch(
                    &gpu.client,
                    CubeCount::Static(gx as u32, gy as u32, 1),
                    CubeDim::new_1d(128),
                    BufferArg::from_raw_parts(m.w.clone(), m.w_words),
                    BufferArg::from_raw_parts(tab.clone(), TAB_WORDS),
                    BufferArg::from_raw_parts(x.clone(), x_len),
                    BufferArg::from_raw_parts(out.clone(), out_len),
                    m.rows as u32,
                    m.cols as u32,
                    m.row_bytes as u32,
                    m.w_off as u32,
                    (x_off + t0 * x_stride) as u32,
                    (o_off + t0 * o_stride) as u32,
                    x_stride as u32,
                    o_stride as u32,
                    nt as u32,
                    xscale,
                    m.kind,
                    act,
                    nt,
                );
                gpu.tr("qmvn", 0);
            }
        }
        t0 += nt;
    }
}

/// A matrix (or a view of rows of one) on the device: raw file bytes.
#[derive(Clone)]
pub struct IqMat {
    pub w: Handle,
    pub w_words: usize,
    pub kind: u32,
    pub rows: usize,
    pub cols: usize,
    pub row_bytes: usize,
    pub w_off: usize,
}

impl IqMat {
    /// Upload `bytes` (rows x row_bytes, as in the file) as words.
    pub fn upload(gpu: &Gpu, ty: GgmlType, rows: usize, cols: usize, bytes: &[u8]) -> Result<Self, String> {
        let kind = kind_of(ty).ok_or_else(|| format!("no device kernel for {}", ty.name()))?;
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
pub fn qmv(gpu: &Gpu, tab: &Handle, m: &IqMat, x: &Handle, x_len: usize, x_off: usize, out: &Handle, out_len: usize, o_off: usize) {
    qmv_multi(gpu, tab, m, x, x_len, x_off, out, out_len, o_off, 1, 0, 0, tab, TAB_WORDS);
}

/// In the list of experts of [`qmv_multi`] and [`qmv_pairs`]: none. That block of the output is not computed and keeps what it holds.
pub const NO_EXPERT: u32 = u32::MAX;

/// `nk` matrices at once: output block `k` (`out[o_off + k*rows ..]`) is the product of matrix `k` with `x[x_off + k*x_stride ..]`.
/// With `e_stride > 0` matrix `k` is the one `ids[2k] * e_stride` bytes after `m` (the 8 routed experts of a layer, ids straight from
/// the router kernel); with 0 all blocks use `m`.
#[allow(clippy::too_many_arguments)]
pub fn qmv_multi(gpu: &Gpu, tab: &Handle, m: &IqMat, x: &Handle, x_len: usize, x_off: usize, out: &Handle, out_len: usize, o_off: usize, nk: usize, e_stride: usize, x_stride: usize, ids: &Handle, ids_len: usize) {
    qmv_multi_act(gpu, tab, m, x, x_len, x_off, out, out_len, o_off, nk, e_stride, x_stride, ids, ids_len, 0, 1.0);
}

/// `out = m . silu(x * scale)`: the activation is applied while x is copied into shared memory (saves a dispatch).
#[allow(clippy::too_many_arguments)]
pub fn qmv_silu(gpu: &Gpu, tab: &Handle, m: &IqMat, x: &Handle, x_len: usize, x_off: usize, out: &Handle, out_len: usize, o_off: usize, scale: f32) {
    qmv_multi_act(gpu, tab, m, x, x_len, x_off, out, out_len, o_off, 1, 0, 0, tab, TAB_WORDS, 1, scale);
}

#[allow(clippy::too_many_arguments)]
fn qmv_multi_act(gpu: &Gpu, tab: &Handle, m: &IqMat, x: &Handle, x_len: usize, x_off: usize, out: &Handle, out_len: usize, o_off: usize, nk: usize, e_stride: usize, x_stride: usize, ids: &Handle, ids_len: usize, act: u32, xscale: f32) {
    qmv_multi_gen(gpu, tab, m, x, x_len, x_off, out, out_len, o_off, nk, e_stride, x_stride, ids, ids_len, act, xscale, 1, 1 << 30, 0)
}

/// `nk` = `n_tok * per_tok` (token, expert) pairs: pair `p` uses x at `x_off + (p / x_div) * x_stride`, expert `ids[(p / per_tok) * id_stride + 2 * (p % per_tok)]`, output block `p`.
#[allow(clippy::too_many_arguments)]
pub fn qmv_pairs(gpu: &Gpu, tab: &Handle, m: &IqMat, x: &Handle, x_len: usize, x_off: usize, out: &Handle, out_len: usize, o_off: usize, nk: usize, e_stride: usize, x_stride: usize, x_div: usize, ids: &Handle, ids_len: usize, per_tok: usize, id_stride: usize) {
    qmv_multi_gen(gpu, tab, m, x, x_len, x_off, out, out_len, o_off, nk, e_stride, x_stride, ids, ids_len, 0, 1.0, x_div, per_tok, id_stride)
}

#[allow(clippy::too_many_arguments)]
fn qmv_multi_gen(gpu: &Gpu, tab: &Handle, m: &IqMat, x: &Handle, x_len: usize, x_off: usize, out: &Handle, out_len: usize, o_off: usize, nk: usize, e_stride: usize, x_stride: usize, ids: &Handle, ids_len: usize, act: u32, xscale: f32, x_div: usize, id_div: usize, id_stride: usize) {
    let experts = (e_stride > 0).then_some(crate::spans::Experts { bytes: e_stride, ids, ids_len, per: id_div, stride: id_stride });
    let job = crate::spans::Job { x, x_len, x_off, x_stride, x_div, out, out_len, o_off, o_stride: m.rows, nk, act, xscale, experts };
    if let Some(s) = crate::spans::pick(gpu, m, &job) {
        return crate::spans::launch(gpu, m, &job, s);
    }
    // a 2-D grid because wgpu limits one dispatch dimension to 65535 groups
    // (the wide kernel does not know `NO_EXPERT`)
    let wide = e_stride == 0 && m.rows * nk <= 512 && m.cols >= 2048 && std::env::var_os("LB_Q4_WIDE").is_some();
    let lanes = lanes_for(m.rows, m.cols, nk);
    let rperc = 128 / lanes;
    let groups = if wide { m.rows * nk } else { (m.rows * nk).div_ceil(rperc) };
    let gx = groups.clamp(1, 32768);
    let gy = groups.div_ceil(gx).max(1);
    let nsb = m.cols / 32;
    assert!(nk == 1 || m.rows % rperc == 0 || wide, "qmv_multi: batches share a cube only when rows divide by the rows of a cube");
    assert!(nsb <= 256, "qmv: x does not fit shared memory");
    let xlen = nsb.next_power_of_two().max(64) * 33;
    macro_rules! go {
        ($k:ident $(, $extra:expr)?) => {
            unsafe {
                $k::launch(
                    &gpu.client,
                    CubeCount::Static(gx as u32, gy as u32, 1),
                    CubeDim::new_1d(128),
                    BufferArg::from_raw_parts(m.w.clone(), m.w_words),
                    BufferArg::from_raw_parts(tab.clone(), TAB_WORDS),
                    BufferArg::from_raw_parts(x.clone(), x_len),
                    BufferArg::from_raw_parts(out.clone(), out_len),
                    BufferArg::from_raw_parts(ids.clone(), ids_len),
                    m.rows as u32,
                    m.cols as u32,
                    m.row_bytes as u32,
                    m.w_off as u32,
                    x_off as u32,
                    o_off as u32,
                    nk as u32,
                    e_stride as u32,
                    x_stride as u32,
                    xscale,
                    x_div as u32,
                    id_div as u32,
                    id_stride as u32,
                    m.kind,
                    xlen as u32,
                    act,
                    $($extra,)?
                );
            }
        };
    }
    if wide {
        go!(qmv_wide_kernel);
    } else {
        go!(qmv_kernel, lanes as u32);
    }
    // launch trace: the format of the rows and how many rows this launch computes
    gpu.tr(kind_name(m.kind), m.rows * nk);
}

/// Name of a row format for the launch trace (`Gpu::tr`).
pub fn kind_name(kind: u32) -> &'static str {
    match kind {
        K_F32 => "qmv f32",
        K_Q8_0 => "qmv q8_0",
        K_Q4K => "qmv q4_k",
        K_Q5K => "qmv q5_k",
        K_Q6K => "qmv q6_k",
        K_IQ2S => "qmv iq2_s",
        K_IQ3XXS => "qmv iq3_xxs",
        K_IQ3S => "qmv iq3_s",
        K_BF16 => "qmv bf16",
        K_F16 => "qmv f16",
        _ => "qmv other",
    }
}

/// Fused `out[o_off + gr] = silu(min(gate[gr] . x, limit)) * clamp(up[gr] . x, -limit, limit)` for `nk` experts
/// (or `nk = 1`, `g_e_stride = u_e_stride = 0` for the shared expert). Loads `x` into shared memory ONCE.
/// `lanes` = 32 (4 rows/cube on Wave32: RX 6700 XT, P100) or 64 (2 rows/cube on Wave64: MI25, WX 5100).
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
fn qmv_gate_up_swiglu_clamp_kernel(
    wg: &[u32],
    wu: &[u32],
    tab: &[u32],
    x: &[f32],
    out: &mut [f32],
    ids: &[u32],
    rows: u32,
    cols: u32,
    g_row_bytes: u32,
    u_row_bytes: u32,
    g_w_off: u32,
    u_w_off: u32,
    x_off: u32,
    o_off: u32,
    nk: u32,
    g_e_stride: u32,
    u_e_stride: u32,
    limit: f32,
    #[comptime] g_kind: u32,
    #[comptime] u_kind: u32,
    #[comptime] xlen: u32,
    #[comptime] lanes: u32,
    #[comptime] cube_dim: u32,
) {
    let mut sm_g = Shared::<[f32]>::new_slice(cube_dim as usize);
    let mut sm_u = Shared::<[f32]>::new_slice(cube_dim as usize);
    let mut xl = Shared::<[f32]>::new_slice(xlen as usize);
    let rperc = (cube_dim / lanes) as usize;
    let lane = (UNIT_POS % lanes) as usize;
    let rl = (UNIT_POS / lanes) as usize;
    let cube = CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize;
    let gr = cube * rperc + rl;
    let total = nk as usize * rows as usize;
    let row = gr % rows as usize;
    let kb = gr / rows as usize;
    let nsb = cols as usize / 32usize;
    // Load x once into bank-padded shared memory
    let xb = x_off as usize;
    let mut i = UNIT_POS as usize;
    while i < cols as usize {
        xl[(i / 32usize) * 33usize + i % 32usize] = x[xb + i];
        i += cube_dim as usize;
    }
    sync_cube();
    let mut acc_g = 0.0f32;
    let mut acc_u = 0.0f32;
    if gr < total {
        let eid = ids[2usize * kb] as usize;
        let gbase = g_w_off as usize + eid * g_e_stride as usize + row * g_row_bytes as usize;
        let ubase = u_w_off as usize + eid * u_e_stride as usize + row * u_row_bytes as usize;
        let mut sb = lane;
        let step = lanes as usize;
        while sb < nsb {
            acc_g += sub_dot(wg, tab, &xl, gbase, sb, g_kind);
            acc_u += sub_dot(wu, tab, &xl, ubase, sb, u_kind);
            sb += step;
        }
    }
    sm_g[UNIT_POS as usize] = acc_g;
    sm_u[UNIT_POS as usize] = acc_u;
    sync_cube();
    if lanes == 64u32 {
        if lane < 32usize {
            sm_g[UNIT_POS as usize] += sm_g[UNIT_POS as usize + 32usize];
            sm_u[UNIT_POS as usize] += sm_u[UNIT_POS as usize + 32usize];
        }
        sync_cube();
    }
    let mut s = 16usize;
    while s > 0usize {
        if lane < s {
            sm_g[UNIT_POS as usize] += sm_g[UNIT_POS as usize + s];
            sm_u[UNIT_POS as usize] += sm_u[UNIT_POS as usize + s];
        }
        sync_cube();
        s = s / 2usize;
    }
    if lane == 0usize && gr < total {
        let gv = sm_g[UNIT_POS as usize];
        let uv = sm_u[UNIT_POS as usize];
        let g = if gv > limit { limit } else { gv };
        let u = if uv > limit {
            limit
        } else if uv < -limit {
            -limit
        } else {
            uv
        };
        out[o_off as usize + gr] = (g / (1.0f32 + Exp::exp(-g))) * u;
    }
}

/// Fused gate + up + SwiGLU-clamp for DeepSeek V4.1 MoE (`nk` routed experts) or shared expert (`nk = 1`, strides = 0).
/// Automatically selects Wave64 (64 lanes/row) on Vega/Polaris (`plane_size.0 >= 64`) and Wave32 (32 lanes/row) on RDNA2/CUDA.
#[allow(clippy::too_many_arguments)]
pub fn qmv_gate_up_swiglu_clamp(
    gpu: &Gpu,
    tab: &Handle,
    gate: &IqMat,
    up: &IqMat,
    x: &Handle,
    x_len: usize,
    x_off: usize,
    out: &Handle,
    out_len: usize,
    o_off: usize,
    nk: usize,
    g_e_stride: usize,
    u_e_stride: usize,
    ids: &Handle,
    ids_len: usize,
    limit: f32,
) {
    assert_eq!(gate.rows, up.rows);
    assert_eq!(gate.cols, up.cols);
    let lanes: u32 = if gpu.plane_size.0 >= 64 { 64 } else { 32 };
    let req_cube: u32 = std::env::var("LB_IQ_CUBE")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(256);
    let cube_dim: u32 = match req_cube {
        64 | 128 | 256 if req_cube >= lanes => req_cube,
        _ => 256,
    };
    let rperc = (cube_dim / lanes) as usize;
    assert!(nk == 1 || gate.rows % rperc == 0, "qmv_gate_up_swiglu_clamp: rows must divide {rperc}");
    let groups = (gate.rows * nk).div_ceil(rperc);
    let gx = groups.clamp(1, 32768);
    let gy = groups.div_ceil(gx).max(1);
    let nsb = gate.cols / 32;
    assert!(nsb <= 256, "qmv_gate_up_swiglu_clamp: x does not fit shared memory");
    let xlen = nsb.next_power_of_two().max(64) * 33;
    unsafe {
        qmv_gate_up_swiglu_clamp_kernel::launch(
            &gpu.client,
            CubeCount::Static(gx as u32, gy as u32, 1),
            CubeDim::new_1d(cube_dim),
            BufferArg::from_raw_parts(gate.w.clone(), gate.w_words),
            BufferArg::from_raw_parts(up.w.clone(), up.w_words),
            BufferArg::from_raw_parts(tab.clone(), TAB_WORDS),
            BufferArg::from_raw_parts(x.clone(), x_len),
            BufferArg::from_raw_parts(out.clone(), out_len),
            BufferArg::from_raw_parts(ids.clone(), ids_len),
            gate.rows as u32,
            gate.cols as u32,
            gate.row_bytes as u32,
            up.row_bytes as u32,
            gate.w_off as u32,
            up.w_off as u32,
            x_off as u32,
            o_off as u32,
            nk as u32,
            g_e_stride as u32,
            u_e_stride as u32,
            limit,
            gate.kind,
            up.kind,
            xlen as u32,
            lanes,
            cube_dim,
        );
        gpu.tr("qmv_gate_up_swiglu_clamp", 0);
    }
}

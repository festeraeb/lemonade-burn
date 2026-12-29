//! The tiled GEMM of [`crate::iqgemm`] with half-precision products, for cards whose f16 pipe runs at twice the f32 rate (P100: sm_60; Volta and
//! Turing: sm_70 up). Same tiles, groups and outputs. Rounding: a weight and an activation are rounded to f16, a product is summed in f16 for at
//! most 32 terms, everything after that is f32. So the result is close to the f32 kernel's, not equal to it: a switch ([`Gpu::set_half_read`]).
//!
//! The layout follows the prompt path of Scream-P100 (github.com/Megla123/Scream-P100, `engine-q4e/src/q4e_pf.cuh`, MIT, Copyright (c) the
//! Strata contributors and Megla123): steps of 64 columns, weights decoded to f16 pairs through the `0x6400` exponent, both operands in shared
//! memory as 16-byte words whose place turns with the row so that a quarter of a warp meets different banks, sums folded to f32 once a step.

use crate::iq::{b16, b8, dec_sub, ld32u, x_act, IqMat};
use crate::fp4::ue4m3_half;
use crate::iqgemm::Groups;
use crate::store::Gpu;
use crate::f16_to_f32;
use cubecl::prelude::*;
use cubecl::server::Handle;

type V4U = Vector<u32, Const<4>>;
type V2H = Vector<half::f16, Const<2>>;
type V2F = Vector<f32, Const<2>>;

/// Activations to f16, rows padded with zeros to a multiple of 64 columns: eight of them a 16-byte word.
#[cube(launch)]
fn half_rows_kernel(x: &[f32], out: &mut [V4U], x_off: u32, x_stride: u32, cols: u32, wpr: u32, n: u32, scale: f32, #[comptime] act: u32) {
    let g = ABSOLUTE_POS;
    let per = wpr as usize;
    if g < n as usize * per {
        let c0 = (g % per) * 8usize;
        let mut v = V4U::new(0u32);
        if c0 < cols as usize {
            let s = x_off as usize + (g / per) * x_stride as usize + c0;
            #[unroll]
            for q in 0..4usize {
                let mut h = V2H::new(half::f16::cast_from(x_act(x[s + 2usize * q], scale, act)));
                h.insert(1usize, half::f16::cast_from(x_act(x[s + 2usize * q + 1usize], scale, act)));
                v.insert(q, u32::reinterpret(h));
            }
        }
        out[g] = v;
    }
}

#[cube]
fn splat_h(f: f32) -> V2H {
    V2H::new(half::f16::cast_from(f))
}

/// Four bytes of `v` as two pairs `(byte - off) * a + b` in f16. `off` is 1024 + the bias: a byte under the exponent `0x64` is `1024 + byte`.
#[cube]
fn bytes4(v: u32, off: V2H, a: V2H, b: V2H, wv: &mut Array<u32>, at: usize, #[comptime] biased: bool) {
    let lo = V2H::reinterpret((v & 255u32) | ((v & 65280u32) << 8u32) | 0x6400_6400u32) - off;
    let w = v >> 16u32;
    let hi = V2H::reinterpret((w & 255u32) | ((w & 65280u32) << 8u32) | 0x6400_6400u32) - off;
    if biased {
        wv[at] = u32::reinterpret(fma(lo, a, b));
        wv[at + 1usize] = u32::reinterpret(fma(hi, a, b));
    } else {
        wv[at] = u32::reinterpret(lo * a);
        wv[at + 1usize] = u32::reinterpret(hi * a);
    }
}

/// What an NVFP4 weight is divided by in half precision: the file's numbers go up to 12 * 240 (a scale a matrix follows, in f32), too large to add
/// 32 products of them in f16.
const NV_DOWN: f32 = 2048.0;

/// Word `t` of the four that hold 32 NVFP4 values, scale byte `sc & 255`: a code is the top bits of a half already (two of exponent, one of mantissa,
/// and the sign), `LEVELS[code] * 2^-15`, so it takes a mask and a shift, no table. Scaled to `value / NV_DOWN`, exact.
#[cube]
fn nv_codes(q: u32, sc: u32, wv: &mut Array<u32>, #[comptime] t: usize) {
    let d = splat_h(ue4m3_half(sc & 255u32) * 16.0f32);
    let at = comptime!((t / 2usize) * 8usize + (t % 2usize) * 2usize);
    #[unroll]
    for i in 0..2usize {
        let v = q >> (16u32 * i as u32);
        let two = (v & 255u32) | ((v & 65280u32) << 8u32);
        let hi = two >> 4u32;
        wv[comptime!(at + i)] = u32::reinterpret(V2H::reinterpret(((two & 0x0007_0007u32) << 9u32) | ((two & 0x0008_0008u32) << 12u32)) * d);
        wv[comptime!(at + i + 4usize)] = u32::reinterpret(V2H::reinterpret(((hi & 0x0007_0007u32) << 9u32) | ((hi & 0x0008_0008u32) << 12u32)) * d);
    }
}

/// The 32 values of sub-block `sb` as 16 f16 pairs. Q8_0, NVFP4 and the K-quants straight from their bytes, every other format through [`dec_sub`].
#[cube]
fn dec_half(w: &[u32], tab: &[u32], base: usize, sb: usize, wv: &mut Array<u32>, #[comptime] kind: u32) {
    let zero = V2H::new(half::f16::new(0.0f32));
    if kind == 1u32 {
        let blk = base + sb * 34usize;
        let d = splat_h(f16_to_f32(b16(w, blk)));
        let off = V2H::new(half::f16::new(1152.0f32));
        #[unroll]
        for k in 0..8usize {
            bytes4(ld32u(w, blk + 2usize + 4usize * k) ^ 0x8080_8080u32, off, d, zero, wv, 2usize * k, false);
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
        let a = splat_h(d * scale as f32);
        let b = splat_h(0.0f32 - dmin * mn as f32);
        let off = V2H::new(half::f16::new(1024.0f32));
        #[unroll]
        for k in 0..8usize {
            let mut q = (w[(qs >> 2usize) + k] >> (4u32 * hi)) & 0x0f0f_0f0fu32;
            if kind == 3u32 {
                q = q | (((w[(qh >> 2usize) + k] >> s as u32) & 0x0101_0101u32) << 4u32);
            }
            bytes4(q, off, a, b, wv, 2usize * k, true);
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
        let s0 = b8(w, sco);
        let s1 = b8(w, sco + 1usize);
        let a0 = splat_h(d * (s0 as f32 - 256.0f32 * ((s0 >> 7u32) as f32)));
        let a1 = splat_h(d * (s1 as f32 - 256.0f32 * ((s1 >> 7u32) as f32)));
        let off = V2H::new(half::f16::new(1056.0f32));
        #[unroll]
        for k in 0..8usize {
            let q = ((ld32u(w, qlo + 4usize * k) >> (4u32 * (g / 2u32))) & 0x0f0f_0f0fu32) | (((ld32u(w, hbo + 4usize * k) >> (2u32 * g)) & 0x0303_0303u32) << 4u32);
            if k < 4usize {
                bytes4(q, off, a0, zero, wv, 2usize * k, false);
            } else {
                bytes4(q, off, a1, zero, wv, 2usize * k, false);
            }
        }
    } else if kind == 22u32 {
        let b = (base >> 5usize) + sb;
        let d = splat_h(f32::reinterpret(tab[b]));
        let off = V2H::new(half::f16::new(1152.0f32));
        #[unroll]
        for k in 0..8usize {
            bytes4(w[b * 8usize + k] ^ 0x8080_8080u32, off, d, zero, wv, 2usize * k, false);
        }
    } else if kind == 23u32 {
        let blk = (base >> 2usize) + (sb / 2usize) * 9usize;
        let h = sb % 2usize;
        let sc = w[blk] >> (16u32 * h as u32);
        #[unroll]
        for t in 0..4usize {
            nv_codes(w[blk + 1usize + 4usize * h + t], sc >> (8u32 * (t / 2usize) as u32), wv, t);
        }
    } else {
        let mut f = Array::<f32>::new(32usize);
        dec_sub(w, tab, base, sb, &mut f, kind);
        #[unroll]
        for j in 0..16usize {
            let mut h = V2H::new(half::f16::cast_from(f[2usize * j]));
            h.insert(1usize, half::f16::cast_from(f[2usize * j + 1usize]));
            wv[j] = u32::reinterpret(h);
        }
    }
}

/// Words a sub-block of the straight formats needs, read ahead of its decoding: see [`load_raw`].
const RAW: usize = 20;

/// Nine words that cover 32 bytes from the even byte address `o` (the last one only when `o` is not on a word).
#[cube]
fn load9(w: &[u32], o: usize, raw: &mut Array<u32>, at: usize) {
    let i = o >> 2usize;
    #[unroll]
    for k in 0..8usize {
        raw[at + k] = w[i + k];
    }
    raw[at + 8usize] = w[i + 7usize + ((o & 2usize) >> 1usize)];
}

/// The bytes of [`load9`] as word `k`.
#[cube]
fn take9(raw: &Array<u32>, at: usize, k: usize, odd: bool) -> u32 {
    select(odd, (raw[at + k] >> 16u32) | (raw[at + k + 1usize] << 16u32), raw[at + k])
}

/// The half word at the even byte address `o`.
#[cube]
fn half_at(w: &[u32], o: usize) -> u32 {
    (w[o >> 2usize] >> (((o & 2usize) * 8usize) as u32)) & 65535u32
}

#[cube]
fn four(v: V4U, raw: &mut Array<u32>, at: usize) {
    #[unroll]
    for i in 0..4usize {
        raw[at + i] = v.extract(i);
    }
}

/// The bytes of sub-block `sb` (32 weights) into registers, nothing else: the loads of the next step are under way while this one multiplies.
/// Q8_0 (9 words, the first half word is the scale; or 8 and the scale from `tab`), Q4_K and Q5_K (blocks on 16 bytes: header, low bits, high bits),
/// Q6_K (low bits, high bits, scales), NVFP4 (4 words of codes, then the scales).
#[cube]
fn load_raw(w: &[u32], wa: &[V4U], tab: &[u32], base: usize, sb: usize, raw: &mut Array<u32>, #[comptime] at: usize, #[comptime] kind: u32) {
    if kind == 1u32 {
        let blk = base + sb * 34usize;
        load9(w, blk + 2usize, raw, comptime!(at + 0usize));
        raw[comptime!(at + 9usize)] = half_at(w, blk);
        raw[comptime!(at + 10usize)] = (((blk + 2usize) & 2usize) >> 1usize) as u32;
    } else if kind == 4u32 {
        let blk = base + (sb / 8usize) * 210usize;
        let s = sb % 8usize;
        let h = s / 4usize;
        let g = s % 4usize;
        load9(w, blk + 64usize * h + (g % 2usize) * 32usize, raw, comptime!(at + 0usize));
        load9(w, blk + 128usize + 32usize * h, raw, comptime!(at + 9usize));
        raw[comptime!(at + 18usize)] = half_at(w, blk + 192usize + 8usize * h + 2usize * g) | (((blk & 2usize) as u32) << 30u32);
        raw[comptime!(at + 19usize)] = half_at(w, blk + 208usize);
    } else if kind == 22u32 {
        let b = (base >> 5usize) + sb;
        four(wa[b * 2usize], raw, comptime!(at + 0usize));
        four(wa[b * 2usize + 1usize], raw, comptime!(at + 4usize));
        raw[comptime!(at + 8usize)] = tab[b];
    } else if kind == 23u32 {
        let blk = (base >> 2usize) + (sb / 2usize) * 9usize;
        let h = sb % 2usize;
        raw[comptime!(at + 4usize)] = w[blk] >> (16u32 * h as u32);
        #[unroll]
        for t in 0..4usize {
            raw[comptime!(at + t)] = w[blk + 1usize + 4usize * h + t];
        }
    } else {
        let n = if kind == 2u32 { 9usize } else { 11usize };
        let blk = (base >> 4usize) + (sb / 8usize) * n;
        let j = (sb % 8usize) / 2usize;
        four(wa[blk], raw, comptime!(at + 0usize));
        let q = blk + (n - 8usize) + 2usize * j;
        four(wa[q], raw, comptime!(at + 4usize));
        four(wa[q + 1usize], raw, comptime!(at + 8usize));
        if kind == 3u32 {
            four(wa[blk + 1usize], raw, comptime!(at + 12usize));
            four(wa[blk + 2usize], raw, comptime!(at + 16usize));
        }
    }
}

/// [`dec_half`] from the words of [`load_raw`]: the same values.
#[cube]
fn dec_raw(raw: &Array<u32>, #[comptime] at: usize, sb: usize, wv: &mut Array<u32>, #[comptime] kind: u32) {
    let zero = V2H::new(half::f16::new(0.0f32));
    if kind == 1u32 {
        let d = splat_h(f16_to_f32(raw[comptime!(at + 9usize)]));
        let off = V2H::new(half::f16::new(1152.0f32));
        let odd = raw[comptime!(at + 10usize)] != 0u32;
        #[unroll]
        for k in 0..8usize {
            bytes4(take9(raw, comptime!(at + 0usize), k, odd) ^ 0x8080_8080u32, off, d, zero, wv, 2usize * k, false);
        }
    } else if kind == 4u32 {
        let g = (sb % 4usize) as u32;
        let d = f16_to_f32(raw[comptime!(at + 19usize)]);
        let s0 = raw[comptime!(at + 18usize)] & 255u32;
        let s1 = (raw[comptime!(at + 18usize)] >> 8u32) & 255u32;
        let odd = (raw[comptime!(at + 18usize)] >> 31u32) != 0u32;
        let a0 = splat_h(d * (s0 as f32 - 256.0f32 * ((s0 >> 7u32) as f32)));
        let a1 = splat_h(d * (s1 as f32 - 256.0f32 * ((s1 >> 7u32) as f32)));
        let off = V2H::new(half::f16::new(1056.0f32));
        let lo = 4u32 * (g / 2u32);
        #[unroll]
        for k in 0..8usize {
            let q = ((take9(raw, comptime!(at + 0usize), k, odd) >> lo) & 0x0f0f_0f0fu32) | (((take9(raw, comptime!(at + 9usize), k, odd) >> (2u32 * g)) & 0x0303_0303u32) << 4u32);
            let a = if comptime!(k < 4usize) { a0 } else { a1 };
            bytes4(q, off, a, zero, wv, 2usize * k, false);
        }
    } else if kind == 22u32 {
        let d = splat_h(f32::reinterpret(raw[comptime!(at + 8usize)]));
        let off = V2H::new(half::f16::new(1152.0f32));
        #[unroll]
        for k in 0..8usize {
            bytes4(raw[comptime!(at + k)] ^ 0x8080_8080u32, off, d, zero, wv, 2usize * k, false);
        }
    } else if kind == 23u32 {
        #[unroll]
        for t in 0..4usize {
            nv_codes(raw[comptime!(at + t)], raw[comptime!(at + 4usize)] >> (8u32 * (t / 2usize) as u32), wv, t);
        }
    } else {
        let s = (sb % 8usize) as u32;
        let hi = s % 2u32;
        let d = f16_to_f32(raw[comptime!(at + 0usize)] & 65535u32);
        let dmin = f16_to_f32(raw[comptime!(at + 0usize)] >> 16u32);
        // header bytes 4..8 scales, 8..12 minima (6 bits each, the top two for the later four), 12..16 the later four's low halves
        let sh = 8u32 * (s % 4u32);
        let (a, b, c) = (raw[comptime!(at + 1usize)] >> sh, raw[comptime!(at + 2usize)] >> sh, raw[comptime!(at + 3usize)] >> sh);
        let early = s < 4u32;
        let scale = select(early, a & 63u32, (c & 15u32) | (((a >> 6u32) & 3u32) << 4u32));
        let mn = select(early, b & 63u32, ((c >> 4u32) & 15u32) | (((b >> 6u32) & 3u32) << 4u32));
        let a = splat_h(d * scale as f32);
        let b = splat_h(0.0f32 - dmin * mn as f32);
        let off = V2H::new(half::f16::new(1024.0f32));
        #[unroll]
        for k in 0..8usize {
            let mut q = (raw[comptime!(at + 4usize + k)] >> (4u32 * hi)) & 0x0f0f_0f0fu32;
            if kind == 3u32 {
                q = q | (((raw[comptime!(at + 12usize + k)] >> s) & 0x0101_0101u32) << 4u32);
            }
            bytes4(q, off, a, b, wv, 2usize * k, true);
        }
    }
}

/// A cube: `tt` token rows x `8 rg` weight rows, `rg * tt / tl` units, a unit `tl` tokens x 8 rows. A step: 64 columns. `ahead` (Q8_0 and the K-quants
/// whose blocks lie well): the next step's bytes are read before this step's products. No index is clamped: `launch` checks the sizes.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn half_gemm_kernel(
    w: &[u32], wa: &[V4U], tab: &[u32], x: &[V4U], perm: &[u32], tiles: &[u32], out: &mut [f32],
    rows: u32, cols: u32, row_bytes: u32, w_off: u32, wpr: u32, o_off: u32, o_stride: u32, m: u32, e_stride: u32, x_div: u32, tile0: u32,
    #[comptime] kind: u32, #[comptime] tt: usize, #[comptime] rg: usize, #[comptime] tl: usize, #[comptime] grouped: bool, #[comptime] ahead: bool,
) {
    let u = UNIT_POS as usize;
    let units = comptime!(rg * tt / tl);
    let bm = comptime!(rg * 8usize);
    // weight units and activation words a unit stages in a step
    let wu = comptime!(16usize * tl / tt);
    let ni = u % rg;
    let ti = u / rg;
    let r0 = CUBE_POS_X as usize * bm;
    let nrow = rows as usize;
    let mut t0 = CUBE_POS_Y as usize * tt;
    let mut count = 0usize;
    count += tt;
    let mut base = w_off as usize;
    if comptime!(grouped) {
        let tile = 3usize * (CUBE_POS_Y as usize + tile0 as usize);
        base += tiles[tile] as usize * e_stride as usize;
        t0 = tiles[tile + 1usize] as usize;
        count = tiles[tile + 2usize] as usize;
    } else if t0 + tt > m as usize {
        count = m as usize - t0;
    }
    let mut ws = Shared::<[V4U]>::new_slice(comptime!(rg * 64usize));
    let mut xs = Shared::<[V4U]>::new_slice(comptime!(tt * 8usize));
    let xw = comptime!(8usize * tl / rg);
    let mut xb = Array::<usize>::new(xw);
    #[unroll]
    for j in 0..xw {
        let tr = (u + j * units) / 8usize;
        xb[j] = 0usize;
        if tr < count {
            let mut src = t0 + tr;
            if comptime!(grouped) {
                src = perm[t0 + tr] as usize / x_div as usize;
            }
            xb[j] = src * wpr as usize + u % 8usize;
        }
    }
    let mut sum = Array::<f32>::new(comptime!(8usize * tl));
    let mut acc = Array::<V2H>::new(comptime!(8usize * tl));
    let zero = V2H::new(half::f16::new(0.0f32));
    #[unroll]
    for j in 0..comptime!(8usize * tl) {
        sum[j] = 0.0f32;
        acc[j] = zero;
    }
    // a unit goes through the 8 column groups by xor from its own: eight addresses, then constant distances a row
    let mut wi = Array::<usize>::new(8usize);
    let mut xi = Array::<usize>::new(8usize);
    #[unroll]
    for g in 0..8usize {
        wi[g] = ni * 64usize + ((u & 7usize) ^ g);
        xi[g] = ti * comptime!(tl * 8usize) + ((u & 7usize) ^ g);
    }
    let mut wv = Array::<u32>::new(16usize);
    let live = ti * tl < count && r0 + ni * 8usize < nrow;
    let nsb = cols as usize / 32usize;
    let mut raw = Array::<u32>::new(comptime!(RAW * wu));
    let mut xv = Array::<V4U>::new(xw);
    // the weight row and half (32 columns) of each staged unit
    let us = u % 2usize;
    let mut there = Array::<bool>::new(wu);
    let mut wb = Array::<usize>::new(wu);
    #[unroll]
    for j in 0..wu {
        let row = r0 + (u + j * units) / 2usize;
        there[j] = row < nrow;
        wb[j] = base + row * row_bytes as usize;
    }
    let mut kb = 0usize;
    if comptime!(ahead) {
        #[unroll]
        for j in 0..wu {
            if there[j] {
                load_raw(w, wa, tab, wb[j], us, &mut raw, comptime!(j * RAW), kind);
            }
        }
    }
    #[unroll]
    for j in 0..xw {
        xv[j] = V4U::new(0u32);
        if (u + j * units) / 8usize < count {
            xv[j] = x[xb[j]];
        }
    }
    while kb < nsb {
        #[unroll]
        for j in 0..wu {
            let lr = (u + j * units) / 2usize;
            if there[j] && kb + us < nsb {
                if comptime!(ahead) {
                    dec_raw(&raw, comptime!(j * RAW), kb + us, &mut wv, kind);
                } else {
                    dec_half(w, tab, wb[j], kb + us, &mut wv, kind);
                }
            } else {
                #[unroll]
                for i in 0..16usize {
                    wv[i] = 0u32;
                }
            }
            #[unroll]
            for q in 0..4usize {
                // a quarter turn on: a loaded word lies in four registers of banks 0-3, and a P100 takes a cycle more for a product whose weight
                // and activation come from one bank
                let mut p = V4U::new(wv[4usize * q + 3usize]);
                p.insert(1usize, wv[4usize * q]);
                p.insert(2usize, wv[4usize * q + 1usize]);
                p.insert(3usize, wv[4usize * q + 2usize]);
                ws[lr * 8usize + ((4usize * us + q) ^ (lr & 7usize))] = p;
            }
        }
        #[unroll]
        for j in 0..xw {
            let v = u + j * units;
            let tr = v / 8usize;
            xs[tr * 8usize + ((v & 7usize) ^ (tr % tl))] = xv[j];
        }
        let next = kb + 2usize;
        if next < nsb {
            if comptime!(ahead) {
                #[unroll]
                for j in 0..wu {
                    if there[j] {
                        load_raw(w, wa, tab, wb[j], next + us, &mut raw, comptime!(j * RAW), kind);
                    }
                }
            }
            #[unroll]
            for j in 0..xw {
                if (u + j * units) / 8usize < count {
                    xv[j] = x[xb[j] + next * 4usize];
                }
            }
        }
        sync_cube();
        if live {
            #[unroll]
            for st in 0..8usize {
                let mut wr = Array::<V4U>::new(8usize);
                let mut xr = Array::<V4U>::new(tl);
                #[unroll]
                for r in 0..8usize {
                    wr[r] = ws[wi[comptime!(st ^ r)] + comptime!(r * 8usize)];
                }
                #[unroll]
                for i in 0..tl {
                    xr[i] = xs[xi[comptime!(st ^ i)] + comptime!(i * 8usize)];
                }
                #[unroll]
                for q in 0..4usize {
                    #[unroll]
                    for i in 0..tl {
                        let a = V2H::reinterpret(xr[i].extract(q));
                        #[unroll]
                        for r in 0..8usize {
                            acc[i * 8usize + r] = fma(V2H::reinterpret(wr[r].extract(comptime!((q + 1usize) % 4usize))), a, acc[i * 8usize + r]);
                        }
                    }
                }
            }
            #[unroll]
            for j in 0..comptime!(8usize * tl) {
                let f = V2F::cast_from(acc[j]);
                sum[j] += f.extract(0usize) + f.extract(1usize);
                acc[j] = zero;
            }
        }
        sync_cube();
        kb = next;
    }
    if comptime!(kind == 23u32) {
        #[unroll]
        for j in 0..comptime!(8usize * tl) {
            sum[j] = sum[j] * NV_DOWN;
        }
    }
    #[unroll]
    for i in 0..tl {
        let tr = ti * tl + i;
        if tr < count {
            let mut dst = t0 + tr;
            if comptime!(grouped) {
                dst = perm[t0 + tr] as usize;
            }
            #[unroll]
            for r in 0..8usize {
                let row = r0 + ni * 8usize + r;
                if row < nrow {
                    out[o_off as usize + dst * o_stride as usize + row] = sum[i * 8usize + r];
                }
            }
        }
    }
}

/// Which matrices are read in half precision. `skip` (`LB_Q4_HALF_SKIP`, bits added up) leaves some in f32: 1 = the ones the file keeps as floats
/// (Qwen 4: the router and the indexer), 2 = short rows, up to 256 columns (the way up of the hyper-connections), 4 = rows of 8192 columns and
/// more (the way down), 8 = Q8_0 (16 = the attention over the cache: `qsa_rows.rs`; 32 = the
/// hyper-connection steps).
pub(crate) fn takes(m: &IqMat, skip: u32) -> bool {
    let float = matches!(m.kind, crate::iq::K_F32 | crate::iq::K_F16 | crate::iq::K_BF16);
    !(skip & 1 != 0 && float || skip & 2 != 0 && m.cols <= 256 || skip & 4 != 0 && m.cols >= 8192 || skip & 8 != 0 && m.kind == crate::iq::K_Q8_0)
}

fn big_tiles() -> bool {
    static W: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *W.get_or_init(|| std::env::var("LB_Q4_HALF_TILE").map_or(true, |v| v != "64"))
}

/// The activations of a launch.
pub(crate) enum Rows<'a> {
    /// f32, to be converted
    Floats { x: &'a Handle, x_len: usize, x_off: usize, x_stride: usize, act: u32, scale: f32 },
    /// what the launch just before converted
    Before,
    /// f16 already, eight a word, rows of whole 64s
    Ready(&'a Handle),
}

/// The launch of `iqgemm`, in half precision. `n` = token rows (dense) or slots (grouped, with their tiles).
#[allow(clippy::too_many_arguments)]
pub(crate) fn launch(gpu: &Gpu, tab: &Handle, mat: &IqMat, n: usize, x: Rows<'_>, out: &Handle, out_len: usize, o_off: usize, o_stride: usize, tt: usize, (tile0, n_tiles, g): (usize, usize, Option<&Groups>), e_stride: usize, x_div: usize) {
    let nx = n.div_ceil(x_div);
    let wpr = mat.cols.div_ceil(64) * 8;
    let words = nx * wpr;
    // one buffer, reused by every launch: they run in order on one queue
    let xh = match &x {
        Rows::Ready(h) => (*h).clone(),
        _ => gpu.half_buf(words * 16),
    };
    let (p, pl, t, tl) = match g {
        Some(g) => (g.perm.clone(), g.slots, g.tiles.clone(), 3 * g.n_tiles),
        None => (tab.clone(), 1, tab.clone(), 1),
    };
    // a big dense product goes in tiles of 128 rows by 128 tokens (8 x 8 a unit: half the shared-memory reads a product), where there are three or
    // more of them for each of some 56 compute units; `LB_Q4_HALF_TILE` = 64 keeps the small ones
    let big = g.is_none() && mat.cols >= 1024 && mat.cols % 64 == 0 && (mat.rows / 128) * (n / 128) >= 168 && big_tiles();
    let (rg, tl, tt) = if big { (16usize, 8usize, 128usize) } else { (8, 4, tt) };
    let n_tiles = if big { n.div_ceil(128) } else { n_tiles };
    let on16 = [mat.w_off, mat.row_bytes, e_stride, mat.w.offset_start.unwrap_or(0) as usize].iter().all(|v| v % 16 == 0);
    let ahead = match mat.kind {
        crate::iq::K_Q8_0 | crate::iq::K_Q6K => mat.w_off % 2 == 0 && e_stride % 2 == 0,
        crate::iq::K_Q4K | crate::iq::K_Q5K | crate::iq::K_Q8S => on16,
        crate::iq::K_NVFP4 => mat.w_off % 4 == 0 && e_stride % 4 == 0,
        _ => false,
    };
    // the kernel clamps no index: everything it can reach must be there
    let n_exp = if g.is_some() && e_stride > 0 { (mat.w_words * 4 - mat.w_off).div_ceil(e_stride) } else { 1 };
    assert!(mat.w_off + mat.rows * mat.row_bytes <= mat.w_words * 4 && n_exp > 0, "half GEMM: the matrix ends past its buffer");
    assert!(o_off + (n - 1) * o_stride + mat.rows <= out_len, "half GEMM: the output ends past its buffer");
    unsafe {
        if let Rows::Floats { x, x_len, x_off, x_stride, act, scale } = x {
            half_rows_kernel::launch(
                &gpu.client,
                crate::cube_count(words, 256),
                CubeDim::new_1d(256),
                BufferArg::from_raw_parts(x.clone(), x_len),
                BufferArg::from_raw_parts(xh.clone(), words),
                x_off as u32,
                x_stride as u32,
                mat.cols as u32,
                wpr as u32,
                nx as u32,
                scale,
                act,
            );
        }
        half_gemm_kernel::launch_unchecked(
            &gpu.client,
            CubeCount::Static(mat.rows.div_ceil(8 * rg) as u32, n_tiles as u32, 1),
            CubeDim::new_1d((rg * tt / tl) as u32),
            BufferArg::from_raw_parts(mat.w.clone(), mat.w_words),
            BufferArg::from_raw_parts(mat.w.clone(), mat.w_words / 4),
            BufferArg::from_raw_parts(tab.clone(), crate::iqgemm::tab_words(mat)),
            BufferArg::from_raw_parts(xh, words),
            BufferArg::from_raw_parts(p, pl),
            BufferArg::from_raw_parts(t, tl),
            BufferArg::from_raw_parts(out.clone(), out_len),
            mat.rows as u32,
            mat.cols as u32,
            mat.row_bytes as u32,
            mat.w_off as u32,
            wpr as u32,
            o_off as u32,
            o_stride as u32,
            n as u32,
            e_stride as u32,
            x_div as u32,
            tile0 as u32,
            mat.kind,
            tt,
            rg,
            tl,
            g.is_some(),
            ahead,
        );
    }
}

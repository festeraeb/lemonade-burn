//! The tiled GEMM of [`crate::iqgemm`] with half-precision products, for cards whose f16 pipe runs at twice the f32 rate (P100: sm_60; Volta and
//! Turing: sm_70 up). Same tiles, groups and outputs. Rounding: a weight and an activation are rounded to f16, a product is summed in f16 for at
//! most 32 terms, everything after that is f32. So the result is close to the f32 kernel's, not equal to it: a switch ([`Gpu::set_half_read`]).
//!
//! The layout follows the prompt path of Scream-P100 (github.com/Megla123/Scream-P100, `engine-q4e/src/q4e_pf.cuh`, MIT, Copyright (c) the
//! Strata contributors and Megla123): steps of 64 columns, weights decoded to f16 pairs through the `0x6400` exponent, both operands in shared
//! memory as 16-byte words whose place turns with the row so that a quarter of a warp meets different banks, sums folded to f32 once a step.

use crate::iq::{b16, b8, dec_sub, ld32u, x_act, IqMat};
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

/// The 32 values of sub-block `sb` as 16 f16 pairs. Q8_0 and the K-quants straight from their bytes, every other format through [`dec_sub`].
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

/// A cube: `tt` token rows x `8 rg` weight rows, `rg * tt / 4` units, a unit 4 tokens x 8 rows. A step: 64 columns.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
fn half_gemm_kernel(
    w: &[u32], tab: &[u32], x: &[V4U], perm: &[u32], tiles: &[u32], out: &mut [f32],
    rows: u32, cols: u32, row_bytes: u32, w_off: u32, wpr: u32, o_off: u32, o_stride: u32, m: u32, e_stride: u32, x_div: u32, tile0: u32,
    #[comptime] kind: u32, #[comptime] tt: usize, #[comptime] rg: usize, #[comptime] grouped: bool,
) {
    let u = UNIT_POS as usize;
    let units = comptime!(rg * tt / 4usize);
    let bm = comptime!(rg * 8usize);
    // weight units and activation words a unit stages in a step
    let wu = comptime!(64usize / tt);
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
    let xw = comptime!(32usize / rg);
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
            xb[j] = src * wpr as usize;
        }
    }
    let mut sum = Array::<f32>::new(32usize);
    let mut acc = Array::<V2H>::new(32usize);
    let zero = V2H::new(half::f16::new(0.0f32));
    #[unroll]
    for j in 0..32usize {
        sum[j] = 0.0f32;
        acc[j] = zero;
    }
    let mut wv = Array::<u32>::new(16usize);
    let live = ti * 4usize < count && r0 + ni * 8usize < nrow;
    let nsb = cols as usize / 32usize;
    let mut kb = 0usize;
    while kb < nsb {
        #[unroll]
        for j in 0..wu {
            let v = u + j * units;
            let lr = v / 2usize;
            let us = v % 2usize;
            if r0 + lr < nrow && kb + us < nsb {
                dec_half(w, tab, base + (r0 + lr) * row_bytes as usize, kb + us, &mut wv, kind);
            } else {
                #[unroll]
                for i in 0..16usize {
                    wv[i] = 0u32;
                }
            }
            #[unroll]
            for q in 0..4usize {
                let mut p = V4U::new(wv[4usize * q]);
                p.insert(1usize, wv[4usize * q + 1usize]);
                p.insert(2usize, wv[4usize * q + 2usize]);
                p.insert(3usize, wv[4usize * q + 3usize]);
                ws[lr * 8usize + ((4usize * us + q + lr) & 7usize)] = p;
            }
        }
        #[unroll]
        for j in 0..xw {
            let v = u + j * units;
            let tr = v / 8usize;
            let cu = v % 8usize;
            let mut p = V4U::new(0u32);
            if tr < count {
                p = x[xb[j] + kb * 4usize + cu];
            }
            xs[tr * 8usize + ((cu + tr) & 7usize)] = p;
        }
        sync_cube();
        if live {
            #[unroll]
            for st in 0..8usize {
                let cc = u + st;
                let mut wr = Array::<V4U>::new(8usize);
                let mut xr = Array::<V4U>::new(4usize);
                #[unroll]
                for r in 0..8usize {
                    let row = ni * 8usize + r;
                    wr[r] = ws[row * 8usize + ((cc + row) & 7usize)];
                }
                #[unroll]
                for i in 0..4usize {
                    let row = ti * 4usize + i;
                    xr[i] = xs[row * 8usize + ((cc + row) & 7usize)];
                }
                #[unroll]
                for q in 0..4usize {
                    #[unroll]
                    for i in 0..4usize {
                        let a = V2H::reinterpret(xr[i].extract(q));
                        #[unroll]
                        for r in 0..8usize {
                            acc[i * 8usize + r] = fma(V2H::reinterpret(wr[r].extract(q)), a, acc[i * 8usize + r]);
                        }
                    }
                }
            }
            #[unroll]
            for j in 0..32usize {
                let f = V2F::cast_from(acc[j]);
                sum[j] += f.extract(0usize) + f.extract(1usize);
                acc[j] = zero;
            }
        }
        sync_cube();
        kb += 2usize;
    }
    #[unroll]
    for i in 0..4usize {
        let tr = ti * 4usize + i;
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
/// more (the way down), 8 = Q8_0.
pub(crate) fn takes(m: &IqMat, skip: u32) -> bool {
    let float = matches!(m.kind, crate::iq::K_F32 | crate::iq::K_F16 | crate::iq::K_BF16);
    !(skip & 1 != 0 && float || skip & 2 != 0 && m.cols <= 256 || skip & 4 != 0 && m.cols >= 8192 || skip & 8 != 0 && m.kind == crate::iq::K_Q8_0)
}

/// The launch of `iqgemm`, in half precision. `n` = token rows (dense) or slots (grouped, with their tiles).
#[allow(clippy::too_many_arguments)]
pub(crate) fn launch(gpu: &Gpu, tab: &Handle, mat: &IqMat, n: usize, x: &Handle, x_len: usize, x_off: usize, x_stride: usize, out: &Handle, out_len: usize, o_off: usize, o_stride: usize, act: u32, scale: f32, tt: usize, (tile0, n_tiles, g): (usize, usize, Option<&Groups>), e_stride: usize, x_div: usize) {
    let nx = n.div_ceil(x_div);
    let wpr = mat.cols.div_ceil(64) * 8;
    let words = nx * wpr;
    // one buffer, reused by every launch: they run in order on one queue
    let xh = gpu.half_buf(words * 16);
    let (p, pl, t, tl) = match g {
        Some(g) => (g.perm.clone(), g.slots, g.tiles.clone(), 3 * g.n_tiles),
        None => (tab.clone(), 1, tab.clone(), 1),
    };
    let rg = 8usize;
    unsafe {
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
        half_gemm_kernel::launch(
            &gpu.client,
            CubeCount::Static(mat.rows.div_ceil(8 * rg) as u32, n_tiles as u32, 1),
            CubeDim::new_1d((rg * tt / 4) as u32),
            BufferArg::from_raw_parts(mat.w.clone(), mat.w_words),
            BufferArg::from_raw_parts(tab.clone(), crate::iq::TAB_WORDS),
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
            g.is_some(),
        );
    }
}

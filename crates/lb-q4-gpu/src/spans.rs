//! Matvec on the bytes of the file, 64 weights at a time (Q8_0, Q4_K, Q5_K, F32) or 128 (Q6_K).
//!
//! 64 weights are a piece that begins at a whole word in three formats: two neighbouring Q8_0 blocks (34 bytes each, 17 words together), or a
//! quarter of a Q4_K / Q5_K block (8 words of low bits, both halves of every byte; the 4 words at the head of the block hold the scales). So
//! where a weight sits in its word is known when the kernel is built: nothing is shifted into place, a byte becomes a float in one operation,
//! and the words are neighbours that the driver's compiler can load together ([`below`]). `iq::qmv_kernel`, one form for every format, goes by
//! 32 weights with byte addresses: 16 loads of a single word and about 300 operations for them on a Vega. Of Q6_K (210 bytes a block) a unit
//! takes half a block; every second block begins in the middle of a word, and only there two words are put together.
//!
//! The activations of long rows are read straight from their buffer ([`Shape::direct`]). In shared memory they take 4 bytes a column in every
//! cube, and a card runs only as many cubes at once as its shared memory holds: with 8,192 columns a Vega runs one thread of ten.
//!
//! Which shape is fastest depends on the card and the matrix: `qwen4-gemm-check --shapes` measures them. Results against `iq::qmv`: the same up
//! to the order of the additions.

use crate::iq::{x_act, IqMat, K_F32, K_Q4K, K_Q5K, K_Q6K, K_Q8_0, NO_EXPERT};
use crate::store::Gpu;
use cubecl::prelude::*;
use cubecl::server::Handle;

/// How a product is spread over a card.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    /// Units that share a row: 4, 8, .. 128.
    pub lanes: usize,
    /// Rows a unit works on with one look at the activations: 1, 2 or 4.
    pub rows: usize,
    /// The activations straight from their buffer, not through shared memory.
    pub direct: bool,
}

/// The products of one launch: `k < nk`, `out[o_off + k * o_stride + r] = W_k[r, :] . act(x[x_off + k / x_div * x_stride ..])`.
#[derive(Clone, Copy)]
pub struct Job<'a> {
    pub x: &'a Handle,
    pub x_len: usize,
    pub x_off: usize,
    pub x_stride: usize,
    pub x_div: usize,
    pub out: &'a Handle,
    pub out_len: usize,
    pub o_off: usize,
    pub o_stride: usize,
    pub nk: usize,
    /// `iq::x_act`
    pub act: u32,
    pub xscale: f32,
    pub experts: Option<Experts<'a>>,
}

/// `W_k` is the matrix `ids[k / per * stride + 2 * (k % per)] * bytes` behind the first; `iq::NO_EXPERT`: product `k` is left out.
#[derive(Clone, Copy)]
pub struct Experts<'a> {
    pub bytes: usize,
    pub ids: &'a Handle,
    pub ids_len: usize,
    pub per: usize,
    pub stride: usize,
}

/// The same index, for a compiler that now knows it to be small: `i + 1`, `i + 2`, .. in bytes do not pass 32 bits. Without that Mesa's cannot
/// tell that the words lie side by side, and loads each one alone. (A Vega loads one word a unit, or four neighbours a unit, in the same time.)
#[cube]
fn below(i: usize) -> usize {
    clamp_max(i, 1073741696usize)
}

/// Byte `j` of a word as a signed number. (Two shifts of a signed word: the compilers of AMD and NVIDIA make one conversion of a byte of it.)
#[cube]
fn signed(v: u32, j: u32) -> f32 {
    (i32::reinterpret(v << (24u32 - 8u32 * j)) >> 24i32) as f32
}

/// Byte `j` of a word as a number without sign.
#[cube]
fn byte(v: u32, j: u32) -> f32 {
    ((v >> (8u32 * j)) & 255u32) as f32
}

/// The scale of a block. Both kinds of half floats are worked out and one is taken: that is cheaper than a branch.
#[cube]
fn half(h: u32) -> f32 {
    let small = (h & 1023u32) as f32 * 5.9604645e-8f32;
    let usual = f32::reinterpret(((h & 32767u32) << 13u32) + (112u32 << 23u32));
    let v = select((h & 31744u32) == 0u32, small, usual);
    f32::reinterpret(u32::reinterpret(v) | ((h & 32768u32) << 16u32))
}

/// F32: the 64 words at `b` times `xv`.
#[cube]
fn floats(w: &[u32], b: usize, xv: &Array<f32>) -> f32 {
    let mut p0 = 0.0f32;
    let mut p1 = 0.0f32;
    let mut p2 = 0.0f32;
    let mut p3 = 0.0f32;
    #[unroll]
    for k in 0..16usize {
        p0 += f32::reinterpret(w[b + 4usize * k]) * xv[4usize * k];
        p1 += f32::reinterpret(w[b + 4usize * k + 1usize]) * xv[4usize * k + 1usize];
        p2 += f32::reinterpret(w[b + 4usize * k + 2usize]) * xv[4usize * k + 2usize];
        p3 += f32::reinterpret(w[b + 4usize * k + 3usize]) * xv[4usize * k + 3usize];
    }
    (p0 + p1) + (p2 + p3)
}

/// Q8_0: the pair of blocks at word `b` times `xv`.
#[cube]
fn pair(w: &[u32], b: usize, xv: &Array<f32>) -> f32 {
    let first = w[b];
    let mid = w[b + 8usize];
    // four sums side by side: no addition waits for the one before
    let mut p0 = signed(mid, 0u32) * xv[30usize];
    let mut p1 = signed(mid, 1u32) * xv[31usize];
    let mut p2 = signed(first, 2u32) * xv[0usize];
    let mut p3 = signed(first, 3u32) * xv[1usize];
    #[unroll]
    for k in 0..7usize {
        let v = w[b + 1usize + k];
        p0 += signed(v, 0u32) * xv[4usize * k + 2usize];
        p1 += signed(v, 1u32) * xv[4usize * k + 3usize];
        p2 += signed(v, 2u32) * xv[4usize * k + 4usize];
        p3 += signed(v, 3u32) * xv[4usize * k + 5usize];
    }
    let a = half(first & 65535u32) * ((p0 + p1) + (p2 + p3));
    let v = w[b + 9usize];
    let mut q0 = signed(v, 0u32) * xv[32usize];
    let mut q1 = signed(v, 1u32) * xv[33usize];
    let mut q2 = signed(v, 2u32) * xv[34usize];
    let mut q3 = signed(v, 3u32) * xv[35usize];
    #[unroll]
    for k in 1..8usize {
        let v = w[b + 9usize + k];
        q0 += signed(v, 0u32) * xv[4usize * k + 32usize];
        q1 += signed(v, 1u32) * xv[4usize * k + 33usize];
        q2 += signed(v, 2u32) * xv[4usize * k + 34usize];
        q3 += signed(v, 3u32) * xv[4usize * k + 35usize];
    }
    a + half(mid >> 16u32) * ((q0 + q1) + (q2 + q3))
}

/// Q4_K, Q5_K: quarter `j` of the block at word `b` times `xv`; `xv[64]`, `xv[65]` = the sums of its two halves.
#[cube]
fn quarter(w: &[u32], b: usize, j: usize, xv: &Array<f32>, #[comptime] kind: u32) -> f32 {
    let head = below(b);
    let h0 = w[head];
    let u0 = w[head + 1usize];
    let u1 = w[head + 2usize];
    let u2 = w[head + 3usize];
    // 6 bits a scale and a minimum, of 8 groups of 32 weights: the first four whole in a byte, the others 4 bits here and 2 above the first four
    let late = j >= 2usize;
    let sc = select(late, (u2 & 0x0f0f_0f0fu32) | ((u0 >> 2u32) & 0x3030_3030u32), u0 & 0x3f3f_3f3fu32);
    let mn = select(late, ((u2 >> 4u32) & 0x0f0f_0f0fu32) | ((u1 >> 2u32) & 0x3030_3030u32), u1 & 0x3f3f_3f3fu32);
    let sh = ((j % 2usize) * 16usize) as u32;
    let (sc, mn) = (sc >> sh, mn >> sh);
    let q = below(b + 8usize * j + comptime!(if kind == K_Q5K { 12usize } else { 4usize }));
    // two sums for the low halves of the bytes (the first 32 weights), two for the high ones
    let mut l0 = 0.0f32;
    let mut l1 = 0.0f32;
    let mut h0s = 0.0f32;
    let mut h1s = 0.0f32;
    #[unroll]
    for k in 0..8usize {
        let v = w[q + k];
        let mut lo = v & 0x0f0f_0f0fu32;
        let mut hi = (v >> 4u32) & 0x0f0f_0f0fu32;
        if kind == K_Q5K {
            // the fifth bits: one word for four weights of each of the 8 groups
            let f = w[head + 4usize + k] >> ((2usize * j) as u32);
            lo |= (f << 4u32) & 0x1010_1010u32;
            hi |= (f << 3u32) & 0x1010_1010u32;
        }
        l0 += byte(lo, 0u32) * xv[4usize * k];
        l1 += byte(lo, 1u32) * xv[4usize * k + 1usize];
        l0 += byte(lo, 2u32) * xv[4usize * k + 2usize];
        l1 += byte(lo, 3u32) * xv[4usize * k + 3usize];
        h0s += byte(hi, 0u32) * xv[4usize * k + 32usize];
        h1s += byte(hi, 1u32) * xv[4usize * k + 33usize];
        h0s += byte(hi, 2u32) * xv[4usize * k + 34usize];
        h1s += byte(hi, 3u32) * xv[4usize * k + 35usize];
    }
    half(h0 & 65535u32) * (byte(sc, 0u32) * (l0 + l1) + byte(sc, 1u32) * (h0s + h1s)) - half(h0 >> 16u32) * (byte(mn, 0u32) * xv[64usize] + byte(mn, 1u32) * xv[65usize])
}

/// The word that begins in the middle of `a` and ends in the middle of `b`, or `a`.
#[cube]
fn across(a: u32, b: u32, middle: bool) -> u32 {
    select(middle, (a >> 16u32) | (b << 16u32), a)
}

/// Q6_K: half `j % 2` of block `j / 2` of the two blocks at word `b` times `xv`.
#[cube]
fn half_block(w: &[u32], b: usize, j: usize, xv: &Array<f32>) -> f32 {
    // 210 bytes: the second block begins in the middle of its first word
    let second = j >= 2usize;
    let b = b + select(second, 52usize, 0usize);
    let h = j % 2usize;
    let low = below(b + 16usize * h);
    let high = below(b + 8usize * h + 32usize);
    let sc = below(b + 2usize * h + 48usize);
    let mut l = Array::<u32>::new(16usize);
    #[unroll]
    for k in 0..16usize {
        l[k] = across(w[low + k], w[low + k + 1usize], second);
    }
    let mut t = Array::<u32>::new(8usize);
    #[unroll]
    for k in 0..8usize {
        t[k] = across(w[high + k], w[high + k + 1usize], second);
    }
    let mut s = Array::<u32>::new(2usize);
    s[0usize] = across(w[sc], w[sc + 1usize], second);
    s[1usize] = across(w[sc + 1usize], w[sc + 2usize], second);
    let last = w[below(b + 52usize)];
    let mut acc = 0.0f32;
    // 4 times 32 weights: 4 low bits from one of two rows of bytes and one half of them, 2 high bits from the same 8 words; a scale for 16
    #[unroll]
    for g in 0..4usize {
        let mut a0 = 0.0f32;
        let mut a1 = 0.0f32;
        let mut b0 = 0.0f32;
        let mut b1 = 0.0f32;
        #[unroll]
        for k in 0..4usize {
            let e = 32usize * g + 4usize * k;
            let v = six(l[8usize * (g % 2usize) + k] >> (4usize * (g / 2usize)) as u32, t[k] >> (2usize * g) as u32);
            a0 += signed(v, 0u32) * xv[e];
            a1 += signed(v, 1u32) * xv[e + 1usize];
            a0 += signed(v, 2u32) * xv[e + 2usize];
            a1 += signed(v, 3u32) * xv[e + 3usize];
            let v = six(l[8usize * (g % 2usize) + k + 4usize] >> (4usize * (g / 2usize)) as u32, t[k + 4usize] >> (2usize * g) as u32);
            b0 += signed(v, 0u32) * xv[e + 16usize];
            b1 += signed(v, 1u32) * xv[e + 17usize];
            b0 += signed(v, 2u32) * xv[e + 18usize];
            b1 += signed(v, 3u32) * xv[e + 19usize];
        }
        let q = s[g / 2usize] >> (16usize * (g % 2usize)) as u32;
        acc += signed(q, 0u32) * (a0 + a1) + signed(q, 1u32) * (b0 + b1);
    }
    half(select(second, last >> 16u32, last & 65535u32)) * acc
}

/// Four weights of 6 bits, less 32, as four signed bytes: the low bits in the lower halves of `l`'s bytes, the high ones in the lowest two bits of `t`'s.
#[cube]
fn six(l: u32, t: u32) -> u32 {
    let q = (l & 0x0f0f_0f0fu32) | ((t & 0x0303_0303u32) << 4u32);
    // (96 more in every byte carries nothing over, and the top bit turned makes it 32 less)
    (q + 0x6060_6060u32) ^ 0x8080_8080u32
}

/// Halve the units that hold a part of a row: the first `s` take over from the next `s`.
#[cube]
fn fold2(sm: &mut Shared<[f32]>, u: usize, lane: usize, #[comptime] s: usize, #[comptime] rr: usize) {
    if lane < s {
        #[unroll]
        for i in 0..rr {
            sm[i * 128usize + u] += sm[i * 128usize + u + s];
        }
    }
    sync_cube();
}

/// As [`fold2`], from `4 * s` units to `s`.
#[cube]
fn fold4(sm: &mut Shared<[f32]>, u: usize, lane: usize, #[comptime] s: usize, #[comptime] rr: usize) {
    if lane < s {
        #[unroll]
        for i in 0..rr {
            let o = i * 128usize + u;
            sm[o] = (sm[o] + sm[o + s]) + (sm[o + 2usize * s] + sm[o + 3usize * s]);
        }
    }
    sync_cube();
}

/// See [`Job`]. `w_off`, `e_stride` in words. `xlen`: floats of shared memory for the activations, 0 = read them where they are. `plane`: units of
/// a plane, 0 = add up through shared memory.
///
/// No index is clamped (`launch` checks that all of them are inside; the experts of a list are as good as the list).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn spans_kernel(w: &[u32], x: &[f32], out: &mut [f32], ids: &[u32], rows: u32, cols: u32, w_off: u32, x_off: u32, o_off: u32, o_stride: u32, nk: u32, e_stride: u32, x_stride: u32, x_div: u32, id_div: u32, id_stride: u32, xscale: f32, #[comptime] kind: u32, #[comptime] act: u32, #[comptime] routed: bool, #[comptime] lanes: usize, #[comptime] rr: usize, #[comptime] xlen: usize, #[comptime] plane: usize) {
    let mut sm = Shared::<[f32]>::new_slice(comptime!(128usize * rr));
    let mut xl = Shared::<[f32]>::new_slice(comptime!(if xlen == 0 { 1 } else { xlen }));
    let u = UNIT_POS as usize;
    let lane = u % lanes;
    let cube = CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize;
    // the first row of the cube, and of this unit
    let c0 = cube * comptime!(128usize / lanes * rr);
    let r0 = c0 + u / lanes * rr;
    let total = nk as usize * rows as usize;
    // which product, and which expert it takes: one for the whole cube where there are experts or shared activations
    let k = if comptime!(routed || xlen > 0) { c0 / rows as usize } else { r0 / rows as usize };
    // (units past the last row still bring in activations for the others of their cube)
    let mut there = c0 < total;
    let mut first = w_off as usize;
    if routed {
        let mut id = comptime!(NO_EXPERT).runtime();
        if there {
            id = ids[k / id_div as usize * id_stride as usize + 2usize * (k % id_div as usize)];
        }
        there = id != NO_EXPERT;
        first += id as usize * e_stride as usize;
    }
    let here = there && r0 < total;
    // weights a piece; in shared memory a piece takes two places more: units with neighbouring pieces then hit different banks
    let span = comptime!(if kind == K_Q6K { 128usize } else { 64usize });
    let spans = cols as usize / span;
    let xb = x_off as usize + k / x_div as usize * x_stride as usize;
    if xlen > 0usize {
        if there {
            let n = cols as usize;
            if kind != K_Q4K && kind != K_Q5K {
                // four loads under way in a unit, then the stores
                let full = n / 512usize * 512usize;
                let mut c = u;
                while c < full {
                    let v0 = x[xb + c];
                    let v1 = x[xb + c + 128usize];
                    let v2 = x[xb + c + 256usize];
                    let v3 = x[xb + c + 384usize];
                    xl[c + c / span * 2usize] = x_act(v0, xscale, act);
                    xl[c + 128usize + (c + 128usize) / span * 2usize] = x_act(v1, xscale, act);
                    xl[c + 256usize + (c + 256usize) / span * 2usize] = x_act(v2, xscale, act);
                    xl[c + 384usize + (c + 384usize) / span * 2usize] = x_act(v3, xscale, act);
                    c += 512usize;
                }
                while c < n {
                    xl[c + c / span * 2usize] = x_act(x[xb + c], xscale, act);
                    c += 128usize;
                }
            } else {
                // a unit brings half a piece, and its sum in one of the two places behind the piece
                let mut g = u;
                while g < n / 32usize {
                    let from = below(xb + g * 32usize);
                    let to = g / 2usize * 66usize + g % 2usize * 32usize;
                    let mut xs = Array::<f32>::new(32usize);
                    #[unroll]
                    for c in 0..32usize {
                        xs[c] = x_act(x[from + c], xscale, act);
                    }
                    let mut s = 0.0f32;
                    #[unroll]
                    for c in 0..32usize {
                        xl[to + c] = xs[c];
                        s += xs[c];
                    }
                    xl[g / 2usize * 66usize + 64usize + g % 2usize] = s;
                    g += 128usize;
                }
            }
        }
        sync_cube();
    }
    let mut acc = Array::<f32>::new(rr);
    #[unroll]
    for i in 0..rr {
        acc[i] = 0.0f32;
    }
    if here {
        // words a row, and words from one block (Q8_0, Q6_K: pair of blocks) to the next
        let block = comptime!(match kind {
            K_F32 => 64usize,
            K_Q8_0 => 17usize,
            K_Q4K => 36usize,
            K_Q5K => 44usize,
            _ => 105usize,
        });
        let step = spans / comptime!(if kind == K_Q8_0 || kind == K_F32 { 1usize } else { 4usize }) * block;
        let base = first + (r0 - k * rows as usize) * step;
        let mut p = lane;
        while p < spans {
            let mut xv = Array::<f32>::new(comptime!(if kind == K_Q6K { 128usize } else { 66usize }));
            if xlen > 0usize {
                let o = p * (span + 2usize);
                #[unroll]
                for c in 0..span {
                    xv[c] = xl[o + c];
                }
                if kind == K_Q4K || kind == K_Q5K {
                    xv[64usize] = xl[o + 64usize];
                    xv[65usize] = xl[o + 65usize];
                }
            } else {
                let o = below(xb + p * span);
                #[unroll]
                for c in 0..span {
                    xv[c] = x_act(x[o + c], xscale, act);
                }
                if kind == K_Q4K || kind == K_Q5K {
                    let mut s0 = 0.0f32;
                    let mut s1 = 0.0f32;
                    #[unroll]
                    for c in 0..32usize {
                        s0 += xv[c];
                        s1 += xv[c + 32usize];
                    }
                    xv[64usize] = s0;
                    xv[65usize] = s1;
                }
            }
            #[unroll]
            for i in 0..rr {
                let row = base + i * step;
                if kind == K_Q8_0 {
                    acc[i] += pair(w, below(row + p * block), &xv);
                } else if kind == K_F32 {
                    acc[i] += floats(w, below(row + p * block), &xv);
                } else if kind == K_Q6K {
                    acc[i] += half_block(w, row + p / 4usize * block, p % 4usize, &xv);
                } else {
                    acc[i] += quarter(w, row + p / 4usize * block, p % 4usize, &xv, kind);
                }
            }
            p += lanes;
        }
    }
    let o0 = o_off as usize + k * o_stride as usize + (r0 - k * rows as usize);
    if plane > 0usize {
        #[unroll]
        for i in 0..rr {
            acc[i] = plane_sum(acc[i]);
        }
        if lanes == plane {
            if lane == 0usize && here {
                #[unroll]
                for i in 0..rr {
                    out[o0 + i] = acc[i];
                }
            }
        } else {
            // several planes share the row
            if lane % plane == 0usize {
                #[unroll]
                for i in 0..rr {
                    sm[i * 128usize + u] = acc[i];
                }
            }
            sync_cube();
            if lane == 0usize && here {
                #[unroll]
                for i in 0..rr {
                    let mut s = sm[i * 128usize + u];
                    #[unroll]
                    for q in 1..comptime!(lanes / plane) {
                        s += sm[i * 128usize + u + q * plane];
                    }
                    out[o0 + i] = s;
                }
            }
        }
    } else {
        #[unroll]
        for i in 0..rr {
            sm[i * 128usize + u] = acc[i];
        }
        sync_cube();
        if lanes == 128usize {
            fold2(&mut sm, u, lane, 64usize, rr);
        }
        if lanes == 32usize {
            fold2(&mut sm, u, lane, 16usize, rr);
        }
        if lanes == 8usize {
            fold2(&mut sm, u, lane, 4usize, rr);
        }
        if lanes >= 64usize {
            fold4(&mut sm, u, lane, 16usize, rr);
        }
        if lanes >= 16usize {
            fold4(&mut sm, u, lane, 4usize, rr);
        }
        if lane == 0usize && here {
            #[unroll]
            for i in 0..rr {
                let o = i * 128usize + u;
                out[o0 + i] = (sm[o] + sm[o + 1usize]) + (sm[o + 2usize] + sm[o + 3usize]);
            }
        }
    }
}

/// Can this path take the matrix? (Whole pieces of 64 weights, rows that begin at a word.)
pub fn fits(m: &IqMat) -> bool {
    let (whole, bytes) = match m.kind {
        K_F32 => (64, m.cols * 4),
        K_Q8_0 => (64, m.cols / 32 * 34),
        K_Q4K => (256, m.cols / 256 * 144),
        K_Q5K => (256, m.cols / 256 * 176),
        K_Q6K => (512, m.cols / 256 * 210),
        _ => return false,
    };
    m.cols % whole == 0 && m.w_off % 4 == 0 && m.row_bytes == bytes
}

/// Pieces a row that go to a unit whole.
pub fn spans(m: &IqMat) -> usize {
    m.cols / if m.kind == K_Q6K { 128 } else { 64 }
}

/// Can `s` do this job?
pub fn can(m: &IqMat, j: &Job<'_>, s: Shape) -> bool {
    let per = 128 / s.lanes * s.rows;
    fits(m)
        && s.lanes.is_power_of_two()
        && (4..=128).contains(&s.lanes)
        && matches!(s.rows, 1 | 2 | 4)
        && m.rows % s.rows == 0
        && (j.nk == 1 || (s.direct && j.experts.is_none()) || m.rows % per == 0)
        && (s.direct || m.cols <= 8192)
        && j.experts.is_none_or(|e| e.bytes % 4 == 0)
}

/// The shape for this job, `None`: `iq::qmv_kernel` does it. One rule that is within a few percent of the best shape on an MI25 (planes of 64)
/// and on an RX 6700 XT (32) for the matrices of Qwen 4 (2026-12-25, `qwen4-gemm-check --shapes`), except where that shape takes much longer to
/// build: a kernel is built once a process and shape, 0.1 s with one row a unit, 0.17 with two, 0.35 with four, and three times that for Q6_K.
/// A CUDA card is not measured yet and keeps the old kernel. `LB_Q4_SPANS=0`: the old one everywhere; `1`: this one on CUDA too.
pub fn pick(gpu: &Gpu, m: &IqMat, j: &Job<'_>) -> Option<Shape> {
    static SAID: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    let said = *SAID.get_or_init(|| std::env::var("LB_Q4_SPANS").ok().map(|v| v.trim() != "0"));
    if !said.unwrap_or(gpu.compute_capability.is_none()) || !fits(m) {
        return None;
    }
    let half_a_plane = if gpu.use_plane { (gpu.plane_size.1 as usize / 2).clamp(8, 32) } else { 16 };
    let (lanes, rows, direct) = match (m.kind, spans(m)) {
        (_, 0..4) => return None,
        (K_Q6K, _) => (4, 1, false),
        (K_F32, 32..) => (32, 1, true),
        (_, n @ 4..32) => (1 << n.ilog2(), 2, false),
        (K_Q8_0, 32..64) => (half_a_plane, 2, false),
        (_, 32..64) => (16, 2, false),
        (_, 64..128) => (8, 2, false),
        _ => (32, 2, true),
    };
    [rows, 1].into_iter().map(|rows| Shape { lanes, rows, direct }).find(|&s| can(m, j, s))
}

/// One launch of `s` for `j` with the matrix `m` (the first of the experts).
pub fn launch(gpu: &Gpu, m: &IqMat, j: &Job<'_>, s: Shape) {
    assert!(can(m, j, s), "spans: {s:?} for {} x {} times {}", m.rows, m.cols, j.nk);
    // the kernel clamps no index: everything it touches is inside
    assert!((m.w_off + m.rows * m.row_bytes) / 4 <= m.w_words && j.x_off + (j.nk - 1) / j.x_div * j.x_stride + m.cols <= j.x_len && j.o_off + (j.nk - 1) * j.o_stride + m.rows <= j.out_len && (j.nk == 1 || j.o_stride >= m.rows), "spans: outside a buffer");
    let e = j.experts.unwrap_or(Experts { bytes: 0, ids: &m.w, ids_len: 1, per: 1, stride: 0 });
    assert!(j.experts.is_none() || (j.nk - 1) / e.per * e.stride + 2 * (e.per.min(j.nk) - 1) < e.ids_len, "spans: outside the list of experts");
    let cubes = (m.rows * j.nk).div_ceil(128 / s.lanes * s.rows);
    let gx = cubes.clamp(1, 32768);
    let gy = cubes.div_ceil(gx);
    let (pmin, pmax) = gpu.plane_size;
    let plane = if gpu.use_plane && pmin == pmax && s.lanes >= pmax as usize { pmax as usize } else { 0 };
    let xlen = if s.direct { 0 } else { m.cols + 2 * spans(m) };
    unsafe {
        spans_kernel::launch_unchecked(
            &gpu.client,
            CubeCount::Static(gx as u32, gy as u32, 1),
            CubeDim::new_1d(128),
            BufferArg::from_raw_parts(m.w.clone(), m.w_words),
            BufferArg::from_raw_parts(j.x.clone(), j.x_len),
            BufferArg::from_raw_parts(j.out.clone(), j.out_len),
            BufferArg::from_raw_parts(e.ids.clone(), e.ids_len),
            m.rows as u32,
            m.cols as u32,
            (m.w_off / 4) as u32,
            j.x_off as u32,
            j.o_off as u32,
            j.o_stride as u32,
            j.nk as u32,
            (e.bytes / 4) as u32,
            j.x_stride as u32,
            j.x_div as u32,
            e.per as u32,
            e.stride as u32,
            j.xscale,
            m.kind,
            j.act,
            j.experts.is_some(),
            s.lanes,
            s.rows,
            xlen,
            plane,
        );
    }
    gpu.tr(crate::iq::kind_name(m.kind), m.rows * j.nk);
}

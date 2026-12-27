//! Two to four tokens through a dense Q8_0, Q6_K, F32 or BF16 matrix, every weight read and made a float once: a token and its drafts.
//!
//! [`crate::spans`] does one token fastest, and several by reading the matrix again for each. `iq::qmvn` reads a weight once, but goes by single
//! blocks with byte addresses. This is the way of `spans` (pieces that begin at a whole word) with the sums of all tokens kept beside each other.
//! The activations are taken 32 columns at a time for all tokens, so that they stay in registers for every row a unit has.
//!
//! Results against one token at a time: the same up to the order of the additions. `qwen4-gemm-check --shapes --several N` measures the shapes.

use crate::iq::{x_act, IqMat, K_BF16, K_F32, K_Q6K, K_Q8_0};
use crate::spans::{across, below, fits, fold2, fold4, half, off, signed, six, spans, Job, Shape};
use crate::store::Gpu;
use cubecl::prelude::*;

/// The most tokens of one launch.
pub const MOST: usize = 4;

/// Shared memory a cube may ask for on every card this runs on (Pascal and later, and what Vulkan's drivers of the AMD cards give is less: 32 KB
/// there, where this path is not used).
const SHARED: usize = 48 * 1024;

/// Q8_0: block `h` of the pair at word `b` times the 32 columns of every token in `xv`, added to `acc[at ..]`.
#[cube]
fn q8_block(w: &[u32], b: usize, xv: &Array<f32>, acc: &mut Array<f32>, at: usize, #[comptime] h: usize, #[comptime] nt: usize) {
    // two sums a token: an addition does not wait for the one before
    let mut s = Array::<f32>::new(comptime!(2 * nt));
    let mut scale = 0.0f32;
    if h == 0usize {
        // the scale, two weights, seven whole words, two weights
        let first = w[b];
        let mid = w[b + 8usize];
        let (a0, a1, z0, z1) = (signed(first, 2u32), signed(first, 3u32), signed(mid, 0u32), signed(mid, 1u32));
        #[unroll]
        for t in 0..nt {
            s[2usize * t] = a0 * xv[32usize * t] + z0 * xv[32usize * t + 30usize];
            s[2usize * t + 1usize] = a1 * xv[32usize * t + 1usize] + z1 * xv[32usize * t + 31usize];
        }
        #[unroll]
        for k in 0..7usize {
            let v = w[b + 1usize + k];
            #[unroll]
            for j in 0..4usize {
                let g = signed(v, j as u32);
                #[unroll]
                for t in 0..nt {
                    s[2usize * t + j % 2usize] += g * xv[32usize * t + 4usize * k + 2usize + j];
                }
            }
        }
        scale = half(first & 65535u32);
    } else {
        #[unroll]
        for t in 0..nt {
            s[2usize * t] = 0.0f32;
            s[2usize * t + 1usize] = 0.0f32;
        }
        #[unroll]
        for k in 0..8usize {
            let v = w[b + 9usize + k];
            #[unroll]
            for j in 0..4usize {
                let g = signed(v, j as u32);
                #[unroll]
                for t in 0..nt {
                    s[2usize * t + j % 2usize] += g * xv[32usize * t + 4usize * k + j];
                }
            }
        }
        scale = half(w[b + 8usize] >> 16u32);
    }
    #[unroll]
    for t in 0..nt {
        acc[at + t] += scale * (s[2usize * t] + s[2usize * t + 1usize]);
    }
}

/// F32, BF16: 32 weights from word `b` on times the 32 columns of every token in `xv`, added to `acc[at ..]`.
#[cube]
fn plain(w: &[u32], b: usize, xv: &Array<f32>, acc: &mut Array<f32>, at: usize, #[comptime] kind: u32, #[comptime] nt: usize) {
    let mut s = Array::<f32>::new(comptime!(2 * nt));
    #[unroll]
    for t in 0..comptime!(2 * nt) {
        s[t] = 0.0f32;
    }
    #[unroll]
    for j in 0..32usize {
        let g = if kind == K_F32 {
            f32::reinterpret(w[b + j])
        } else if j % 2usize == 0usize {
            f32::reinterpret(w[b + j / 2usize] << 16u32)
        } else {
            f32::reinterpret(w[b + j / 2usize] & 0xffff_0000u32)
        };
        #[unroll]
        for t in 0..nt {
            s[2usize * t + j % 2usize] += g * xv[32usize * t + j];
        }
    }
    #[unroll]
    for t in 0..nt {
        acc[at + t] += s[2usize * t] + s[2usize * t + 1usize];
    }
}

/// Q6_K: 32 weights (part `g` of a half block whose words are `l`, `h`, `sc` from place `i` on) times `xv`, added to `acc[at ..]`.
#[cube]
#[allow(clippy::too_many_arguments)]
fn q6_part(l: &Array<u32>, h: &Array<u32>, sc: &Array<u32>, d: f32, xv: &Array<f32>, acc: &mut Array<f32>, at: usize, #[comptime] i: usize, #[comptime] g: usize, #[comptime] nt: usize) {
    let q = sc[2usize * i + g / 2usize] >> (16usize * (g % 2usize)) as u32;
    #[unroll]
    for e in 0..2usize {
        // 16 weights with one scale
        let mut s = Array::<f32>::new(comptime!(2 * nt));
        #[unroll]
        for t in 0..comptime!(2 * nt) {
            s[t] = 0.0f32;
        }
        #[unroll]
        for k in 0..4usize {
            let o = k + 4usize * e;
            let v = six(l[16usize * i + 8usize * (g % 2usize) + o] >> (4usize * (g / 2usize)) as u32, h[8usize * i + o] >> (2usize * g) as u32);
            #[unroll]
            for j in 0..4usize {
                let c = signed(v, j as u32);
                #[unroll]
                for t in 0..nt {
                    s[2usize * t + j % 2usize] += c * xv[32usize * t + 4usize * o + j];
                }
            }
        }
        let f = d * signed(q, e as u32);
        #[unroll]
        for t in 0..nt {
            acc[at + t] += f * (s[2usize * t] + s[2usize * t + 1usize]);
        }
    }
}

/// `out[o_off + t * o_stride + r] = W[r, :] . act(x[x_off + t * x_stride ..])` for `t < nt`. `w_off` in words. `xlen`: floats of shared memory a
/// token's activations take, 0 = read them where they are. `plane`: units of a plane, 0 = add up through shared memory. No index is clamped.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn several_kernel(w: &[u32], x: &[f32], out: &mut [f32], rows: u32, cols: u32, w_off: u32, x_off: u32, o_off: u32, o_stride: u32, x_stride: u32, xscale: f32, #[comptime] kind: u32, #[comptime] act: u32, #[comptime] nt: usize, #[comptime] lanes: usize, #[comptime] rr: usize, #[comptime] xlen: usize, #[comptime] plane: usize) {
    let mut sm = Shared::<[f32]>::new_slice(comptime!(128usize * rr * nt));
    let mut xl = Shared::<[f32]>::new_slice(comptime!(if xlen == 0 { 1 } else { xlen * nt }));
    let u = UNIT_POS as usize;
    let lane = u % lanes;
    let cube = CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize;
    let r0 = cube * comptime!(128usize / lanes * rr) + u / lanes * rr;
    let here = r0 < rows as usize;
    let span = comptime!(if kind == K_Q6K { 128usize } else { 64usize });
    let pieces = cols as usize / span;
    if xlen > 0usize {
        let n = cols as usize;
        #[unroll]
        for t in 0..nt {
            let from = x_off as usize + t * x_stride as usize;
            let to = t * xlen;
            let mut c = u;
            // two loads under way in a unit, then the stores (a piece takes two places more: see `spans`)
            while c + 128usize < n {
                let v0 = x[from + c];
                let v1 = x[from + c + 128usize];
                xl[to + c + c / span * 2usize] = x_act(v0, xscale, act);
                xl[to + c + 128usize + (c + 128usize) / span * 2usize] = x_act(v1, xscale, act);
                c += 256usize;
            }
            if c < n {
                xl[to + c + c / span * 2usize] = x_act(x[from + c], xscale, act);
            }
        }
        sync_cube();
    }
    let mut acc = Array::<f32>::new(comptime!(rr * nt));
    #[unroll]
    for i in 0..comptime!(rr * nt) {
        acc[i] = 0.0f32;
    }
    if here {
        // words a row, and words from one block (Q6_K: pair of blocks) to the next
        let block = comptime!(match kind {
            K_Q6K => 105usize,
            K_F32 => 64usize,
            K_BF16 => 32usize,
            _ => 17usize,
        });
        let step = pieces / comptime!(if kind == K_Q6K { 4usize } else { 1usize }) * block;
        let base = w_off as usize + r0 * step;
        let mut p = lane;
        while p < pieces {
            // Q6_K: the words of the piece, of every row
            let mut l = Array::<u32>::new(comptime!(if kind == K_Q6K { 16 * rr } else { 1 }));
            let mut h = Array::<u32>::new(comptime!(if kind == K_Q6K { 8 * rr } else { 1 }));
            let mut sc = Array::<u32>::new(comptime!(if kind == K_Q6K { 2 * rr } else { 1 }));
            let mut d = Array::<f32>::new(rr);
            if kind == K_Q6K {
                let j = p % 4usize;
                let second = j >= 2usize;
                #[unroll]
                for i in 0..rr {
                    let b = base + i * step + p / 4usize * 105usize + select(second, 52usize, 0usize);
                    let low = below(b + 16usize * (j % 2usize));
                    let high = below(b + 8usize * (j % 2usize) + 32usize);
                    let s = below(b + 2usize * (j % 2usize) + 48usize);
                    #[unroll]
                    for k in 0..16usize {
                        l[16usize * i + k] = across(w[low + k], w[low + k + 1usize], second);
                    }
                    #[unroll]
                    for k in 0..8usize {
                        h[8usize * i + k] = across(w[high + k], w[high + k + 1usize], second);
                    }
                    sc[2usize * i] = across(w[s], w[s + 1usize], second);
                    sc[2usize * i + 1usize] = across(w[s + 1usize], w[s + 2usize], second);
                    let last = w[below(b + 52usize)];
                    d[i] = half(select(second, last >> 16u32, last & 65535u32));
                }
            }
            #[unroll]
            for g in 0..comptime!(if kind == K_Q6K { 4usize } else { 2usize }) {
                let mut xv = Array::<f32>::new(comptime!(32 * nt));
                #[unroll]
                for t in 0..nt {
                    if xlen > 0usize {
                        let o = t * xlen + p * (span + 2usize) + 32usize * g;
                        #[unroll]
                        for c in 0..32usize {
                            xv[32usize * t + c] = xl[o + c];
                        }
                    } else {
                        let o = below(x_off as usize + t * x_stride as usize + p * span + 32usize * g);
                        #[unroll]
                        for c in 0..32usize {
                            xv[32usize * t + c] = x_act(x[o + c], xscale, act);
                        }
                    }
                }
                #[unroll]
                for i in 0..rr {
                    if kind == K_Q6K {
                        q6_part(&l, &h, &sc, d[i], &xv, &mut acc, i * nt, i, g, nt);
                    } else if kind == K_F32 || kind == K_BF16 {
                        plain(w, below(base + i * step + p * block + comptime!(block / 2) * g), &xv, &mut acc, i * nt, kind, nt);
                    } else {
                        q8_block(w, below(base + i * step + p * block), &xv, &mut acc, i * nt, g, nt);
                    }
                }
            }
            p += lanes;
        }
    }
    let o0 = o_off as usize + r0;
    if plane > 0usize {
        #[unroll]
        for i in 0..comptime!(rr * nt) {
            acc[i] = plane_sum(acc[i]);
        }
        if lanes != plane {
            // several planes share the row
            if lane % plane == 0usize {
                #[unroll]
                for i in 0..comptime!(rr * nt) {
                    sm[i * 128usize + u] = acc[i];
                }
            }
            sync_cube();
            if lane == 0usize {
                #[unroll]
                for i in 0..comptime!(rr * nt) {
                    #[unroll]
                    for q in 1..comptime!(lanes / plane) {
                        acc[i] += sm[i * 128usize + u + q * plane];
                    }
                }
            }
        }
        if lane == 0usize && here {
            #[unroll]
            for i in 0..rr {
                #[unroll]
                for t in 0..nt {
                    out[o0 + t * o_stride as usize + i] = acc[i * nt + t];
                }
            }
        }
    } else {
        #[unroll]
        for i in 0..comptime!(rr * nt) {
            sm[i * 128usize + u] = acc[i];
        }
        sync_cube();
        if lanes == 128usize {
            fold2(&mut sm, u, lane, 64usize, comptime!(rr * nt));
        }
        if lanes == 32usize {
            fold2(&mut sm, u, lane, 16usize, comptime!(rr * nt));
        }
        if lanes == 8usize {
            fold2(&mut sm, u, lane, 4usize, comptime!(rr * nt));
        }
        if lanes >= 64usize {
            fold4(&mut sm, u, lane, 16usize, comptime!(rr * nt));
        }
        if lanes >= 16usize {
            fold4(&mut sm, u, lane, 4usize, comptime!(rr * nt));
        }
        if lane == 0usize && here {
            #[unroll]
            for i in 0..rr {
                #[unroll]
                for t in 0..nt {
                    let o = (i * nt + t) * 128usize + u;
                    out[o0 + t * o_stride as usize + i] = (sm[o] + sm[o + 1usize]) + (sm[o + 2usize] + sm[o + 3usize]);
                }
            }
        }
    }
}

/// Can `s` do this job? (`j.nk` tokens, each with activations of its own.)
pub fn can(m: &IqMat, j: &Job<'_>, s: Shape) -> bool {
    matches!(m.kind, K_Q8_0 | K_Q6K | K_F32 | K_BF16)
        && fits(m)
        && (2..=MOST).contains(&j.nk)
        && j.x_div == 1
        && j.experts.is_none()
        && s.lanes.is_power_of_two()
        && (4..=128).contains(&s.lanes)
        && matches!(s.rows, 1 | 2 | 4)
        && m.rows % s.rows == 0
        && 4 * j.nk * (128 * s.rows + if s.direct { 0 } else { m.cols + 2 * spans(m) }) <= SHARED
}

/// Units a row and rows a unit for `nt` tokens through a matrix of `kind` with `n` pieces a row and `rows` rows; `None`: `iq`'s kernel is faster, or
/// nobody measured the card. `qwen4-gemm-check --shapes --several 2 | 3 | 4` on a Tesla P100 and a T10, 2026-12-27.
fn rule(cuda: Option<(u32, u32)>, kind: u32, n: usize, rows: usize, nt: usize) -> Option<(usize, usize)> {
    let turing = match cuda? {
        (7.., _) => true,
        (6, 0) => false,
        _ => return None,
    };
    Some(match (kind, n, nt) {
        (K_Q8_0, 4, 2) => (4, 1),
        (K_Q8_0, 4, _) => (4, 2),
        (K_Q8_0, 8, _) => (8, 1),
        // (longer rows need the activations of all tokens in shared memory at once, and `iq`'s kernel goes through them in tiles)
        (K_Q8_0, 16..=32, 2) => (16, 1),
        (K_Q8_0, 16..=32, 3) => (16, 2),
        (K_Q8_0, 16..=32, 4) if rows >= 2048 => (16, 4),
        (K_BF16, 32, _) if rows < 512 => (32, 1),
        (K_BF16, 32, 4) => (32, 4),
        (K_BF16, 32, _) if !turing => (16, 1),
        (K_BF16, 32, _) if rows >= 2048 => (16, 2),
        (K_BF16, 32, _) => (32, 1),
        (K_Q6K, 16, 2) => (16, 2),
        (K_Q6K, 16, 3) if !turing => (16, 4),
        (K_Q6K, 16, 4) if !turing => (4, 2),
        (K_Q6K, 16, _) => (8, 2),
        // F32 (the router, 256 x 2048): within 6 % of `iq`'s kernel with two tokens on the P100, slower everywhere else
        _ => return None,
    })
}

/// The shape for this job; `None`: `iq::qmvn_kernel` does it. `LB_Q4_SPANS=0`: that one everywhere.
pub fn pick(gpu: &Gpu, m: &IqMat, j: &Job<'_>) -> Option<Shape> {
    if off() || !fits(m) {
        return None;
    }
    let (lanes, rows) = rule(gpu.compute_capability, m.kind, spans(m), m.rows, j.nk)?;
    [rows, 1].into_iter().map(|rows| Shape { lanes, rows, direct: false }).find(|&s| can(m, j, s))
}

/// One launch of `s` for the tokens of `j`.
pub fn launch(gpu: &Gpu, m: &IqMat, j: &Job<'_>, s: Shape) {
    assert!(can(m, j, s), "several: {s:?} for {} x {} times {}", m.rows, m.cols, j.nk);
    // the kernel clamps no index: everything it touches is inside
    assert!((m.w_off + m.rows * m.row_bytes) / 4 <= m.w_words && j.x_off + (j.nk - 1) * j.x_stride + m.cols <= j.x_len && j.o_off + (j.nk - 1) * j.o_stride + m.rows <= j.out_len && j.o_stride >= m.rows, "several: outside a buffer");
    let cubes = m.rows.div_ceil(128 / s.lanes * s.rows);
    let gx = cubes.clamp(1, 32768);
    let gy = cubes.div_ceil(gx);
    let (pmin, pmax) = gpu.plane_size;
    let plane = if gpu.use_plane && pmin == pmax && s.lanes >= pmax as usize { pmax as usize } else { 0 };
    unsafe {
        several_kernel::launch_unchecked(
            &gpu.client,
            CubeCount::Static(gx as u32, gy as u32, 1),
            CubeDim::new_1d(128),
            BufferArg::from_raw_parts(m.w.clone(), m.w_words),
            BufferArg::from_raw_parts(j.x.clone(), j.x_len),
            BufferArg::from_raw_parts(j.out.clone(), j.out_len),
            m.rows as u32,
            m.cols as u32,
            (m.w_off / 4) as u32,
            j.x_off as u32,
            j.o_off as u32,
            j.o_stride as u32,
            j.x_stride as u32,
            j.xscale,
            m.kind,
            j.act,
            j.nk,
            s.lanes,
            s.rows,
            if s.direct { 0 } else { m.cols + 2 * spans(m) },
            plane,
        );
    }
    gpu.tr("several", m.rows * j.nk);
}

#[cfg(test)]
mod tests {
    use super::*;

    const P100: Option<(u32, u32)> = Some((6, 0));
    const T10: Option<(u32, u32)> = Some((7, 5));

    #[test]
    fn the_measured_cards_get_the_shapes_that_were_fastest() {
        for cc in [P100, T10] {
            // 12288 x 2048, 8192 x 256, 2048 x 512
            assert_eq!([2, 3, 4].map(|nt| rule(cc, K_Q8_0, 32, 12288, nt)), [Some((16, 1)), Some((16, 2)), Some((16, 4))]);
            assert_eq!([2, 3, 4].map(|nt| rule(cc, K_Q8_0, 4, 8192, nt)), [Some((4, 1)), Some((4, 2)), Some((4, 2))]);
            assert_eq!([2, 3, 4].map(|nt| rule(cc, K_Q8_0, 8, 2048, nt)), [Some((8, 1)); 3]);
            assert!([2, 3, 4].iter().all(|&nt| rule(cc, K_Q6K, 16, 248_320, nt).is_some()), "the head");
            // the keys of the layer embeddings (8192 rows), and a gate of 128
            assert_eq!(rule(cc, K_BF16, 32, 8192, 4), Some((32, 4)));
            assert_eq!([2, 3, 4].map(|nt| rule(cc, K_BF16, 32, 128, nt)), [Some((32, 1)); 3]);
        }
        assert_eq!([2, 3].map(|nt| rule(P100, K_BF16, 32, 8192, nt)), [Some((16, 1)); 2]);
        assert_eq!([2, 3].map(|nt| rule(T10, K_BF16, 32, 8192, nt)), [Some((16, 2)); 2]);
        assert_eq!([2, 3].map(|nt| rule(T10, K_BF16, 32, 512, nt)), [Some((32, 1)); 2]);
    }

    #[test]
    fn where_the_other_kernel_was_faster_or_nobody_measured_it_stays() {
        for cc in [P100, T10] {
            // 2048 x 4096 and 260 x 8192; few rows with four tokens
            assert!([2, 3, 4].iter().all(|&nt| rule(cc, K_Q8_0, 64, 2048, nt).is_none() && rule(cc, K_Q8_0, 128, 260, nt).is_none()));
            assert_eq!(rule(cc, K_Q8_0, 32, 512, 4), None);
            // no gain for the router (256 x 2048), and no other length of BF16 was measured
            assert_eq!(rule(cc, K_F32, 32, 256, 2), None);
            assert_eq!(rule(cc, K_BF16, 64, 8192, 2), None);
        }
        assert_eq!(rule(Some((6, 1)), K_Q8_0, 32, 12288, 2), None);
        assert_eq!(rule(None, K_Q8_0, 32, 12288, 2), None);
    }
}

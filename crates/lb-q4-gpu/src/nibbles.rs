//! Q4_K matrices times one to four rows of activations, in half precision, for cards whose f16 is twice as fast as their f32 (NVIDIA sm_60, sm_70 up).
//!
//! What it saves is the conversion of a weight. An NVIDIA multiprocessor turns 16 integers a clock into floats, and multiplies and adds 64 f32 or
//! 128 f16 (CUDA C++ Programming Guide 11.8, table 3, compute capabilities 6.0 and 7.x). [`crate::spans`] converts every weight, so four fifths of
//! its arithmetic are conversions. Here the four bits of a weight become the last bits of an f16 with an `or` (`1024 + n` or `64 + n`, two weights
//! at once), 8 more than the offset is taken off, which is exact, and two weights are multiplied in one instruction.
//!
//! A unit keeps 64 columns of the activations in registers and goes down the rows with them. In shared memory there is only one number a unit and
//! row, the sum of its 64 products, so a card holds many more cubes at once than with the activations there.
//!
//! Rounding: an activation is rounded to f16 (once, by [`pack`], which also adds them up as rounded), a sum has 8 terms in f16, everything after
//! that is f32. Measured against exact products: the worst single number was off by 1.5e-3 of the output's root mean square with made-up matrices
//! (`tests/nibbles.rs`) and by 2.9e-3 with those of Muse Glimmer 1.5 (`qwen4-gemm-check --nibbles`).

use crate::iq::{IqMat, K_Q4K};
use crate::store::Gpu;
use cubecl::prelude::*;
use cubecl::server::Handle;

type V4U = Vector<u32, Const<4>>;
type V4F = Vector<f32, Const<4>>;
type V2H = Vector<half::f16, Const<2>>;
type V2F = Vector<f32, Const<2>>;

/// Activations are divided by this before they become f16, and the products multiplied: sums then stay in range for activations up to 4,000.
pub(crate) const SHRINK: f32 = 8.0;
/// 16-byte words for 64 activations: 32 pairs and the two sums.
pub(crate) const PACKED: usize = 9;

/// How a product is spread over a card.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    /// Rows a unit goes down: 4 to 32.
    pub rows: usize,
    /// Groups of so many rows in a cube.
    pub groups: usize,
    /// The next row's bytes are read before this row's products.
    pub ahead: bool,
}

/// `out[o_off + t * o_stride + r]` = row `r` of the matrix times `x[x_off + t * x_stride ..]`, `t < toks`. A matrix may come in `parts` blocks of
/// columns, each written as a matrix of its own, `part_bytes` from one to the next; the activations are those of the whole row.
#[derive(Clone, Copy)]
pub struct Job<'a> {
    pub x: &'a Handle,
    pub x_len: usize,
    pub x_off: usize,
    pub x_stride: usize,
    pub out: &'a Handle,
    pub out_len: usize,
    pub o_off: usize,
    pub o_stride: usize,
    pub toks: usize,
    pub parts: usize,
    pub part_bytes: usize,
}

#[cube]
fn pair(a: half::f16, b: half::f16) -> u32 {
    let mut h = V2H::new(a);
    h.insert(1usize, b);
    u32::reinterpret(h)
}

/// 64 activations a unit: columns `4 k, 4 k + 2` in one pair and `4 k + 1, 4 k + 3` in the next, as the halves of a word of weights hold them, then
/// the sums of the first and of the second 32 as f32.
#[cube(launch_unchecked)]
fn pack_kernel(x: &[V4F], out: &mut [V4U], x_off: u32, x_stride: u32, toks: u32, scale: f32, #[comptime] pieces: usize) {
    let i = ABSOLUTE_POS;
    if i < toks as usize * pieces {
        let from = x_off as usize + i / pieces * x_stride as usize + i % pieces * 16usize;
        let to = i * PACKED;
        let mut sums = V4U::new(0u32);
        #[unroll]
        for half in 0..2usize {
            let mut s = 0.0f32;
            #[unroll]
            for q in 0..4usize {
                let mut v = V4U::new(0u32);
                #[unroll]
                for j in 0..2usize {
                    let f = x[from + half * 8usize + q * 2usize + j] * V4F::new(scale);
                    let a = half::f16::cast_from(f.extract(0usize));
                    let b = half::f16::cast_from(f.extract(1usize));
                    let c = half::f16::cast_from(f.extract(2usize));
                    let d = half::f16::cast_from(f.extract(3usize));
                    s += (f32::cast_from(a) + f32::cast_from(b)) + (f32::cast_from(c) + f32::cast_from(d));
                    v.insert(2usize * j, pair(a, c));
                    v.insert(2usize * j + 1usize, pair(b, d));
                }
                out[to + half * 4usize + q] = v;
            }
            sums.insert(half, u32::reinterpret(s));
        }
        out[to + 8usize] = sums;
    }
}

/// Bits 0 to 3 and 16 to 19 as two f16, less 8. Under the exponent of 1024 the last bit of an f16 is worth 1.
#[cube]
fn low(v: u32) -> V2H {
    V2H::reinterpret((v & 0x000f_000fu32) | 0x6400_6400u32) - V2H::new(half::f16::new(1032.0f32))
}

/// Bits 4 to 7 and 20 to 23 as two f16, less 8. Under the exponent of 64 bit 4 is worth 1.
#[cube]
fn high(v: u32) -> V2H {
    V2H::reinterpret((v & 0x00f0_00f0u32) | 0x5400_5400u32) - V2H::new(half::f16::new(72.0f32))
}

/// A number below 2^23 as f32, without a conversion.
#[cube]
fn small(v: u32) -> f32 {
    f32::reinterpret(v | 0x4b00_0000u32) - 8388608.0f32
}

#[cube]
fn half_sum(p: V2H) -> f32 {
    let f = V2F::cast_from(p);
    f.extract(0usize) + f.extract(1usize)
}

/// See [`Job`]. `w_off`, `part` in 16-byte words. `pieces`: of 64 columns a part. No index is clamped: `launch` checks the sizes.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn nibbles_kernel(w: &[V4U], x: &[V4U], out: &mut [f32], rows: u32, w_off: u32, part: u32, o_off: u32, o_stride: u32, #[comptime] pieces: usize, #[comptime] parts: usize, #[comptime] toks: usize, #[comptime] rr: usize, #[comptime] groups: usize, #[comptime] units: usize, #[comptime] ahead: bool) {
    let all = comptime!(pieces * parts);
    // the rows whose sums a cube makes, over all tokens, and the numbers a row takes in shared memory: units side by side hit different banks, in
    // the loop below (a row, many columns) and in the sums after it (a column, many rows)
    let here = comptime!(rr * groups);
    let sums = comptime!(toks * rr * groups);
    let wide = comptime!(stride(pieces * parts, toks * rr * groups));
    let split = comptime!(if units > toks * rr * groups { units / (toks * rr * groups) } else { 1 });
    let mut sm = Shared::<[f32]>::new_slice(comptime!(toks * rr * groups * stride(pieces * parts, toks * rr * groups)));
    let u = UNIT_POS as usize;
    let first = (CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize) * here;
    let nrow = rows as usize;
    let g = u / all;
    let p = u % all;
    let r0 = first + g * rr;
    if g < groups && r0 < nrow {
        // 16-byte words a row
        let step = comptime!(pieces / 4 * 9);
        let pp = p % pieces;
        let j = pp % 4usize;
        let head = w_off as usize + p / pieces * part as usize + r0 * step + pp / 4usize * 9usize;
        let body = head + 1usize + 2usize * j;
        let mut xv = Array::<V4U>::new(comptime!(8usize * toks));
        let mut s0 = Array::<f32>::new(toks);
        let mut s1 = Array::<f32>::new(toks);
        #[unroll]
        for t in 0..toks {
            let at = (t * all + p) * PACKED;
            #[unroll]
            for q in 0..8usize {
                xv[t * 8usize + q] = x[at + q];
            }
            let s = x[at + 8usize];
            s0[t] = f32::reinterpret(s.extract(0usize));
            s1[t] = f32::reinterpret(s.extract(1usize));
        }
        // 6 bits a scale and a minimum of the unit's two groups of 32 weights: the first four groups of a block have them whole in a byte, the
        // others 4 bits in the last word of the head and 2 above those of the first four
        let late = j >= 2usize;
        let sh = (j % 2usize) as u32 * 16u32;
        let sh_top = select(late, sh + 2u32, sh);
        let m_top = select(late, 0x3030u32, 0x3f3fu32);
        let m_low = select(late, 0x0f0fu32, 0u32);
        let mut next_h = V4U::new(0u32);
        let mut next_0 = V4U::new(0u32);
        let mut next_1 = V4U::new(0u32);
        if ahead {
            next_h = w[head];
            next_0 = w[body];
            next_1 = w[body + 1usize];
        }
        let live = clamp_max(nrow - r0, rr);
        let mut r = 0usize;
        while r < live {
            let mut hd = next_h;
            let mut l0 = next_0;
            let mut l1 = next_1;
            let after = r + 1usize;
            if ahead {
                if after < live {
                    next_h = w[head + after * step];
                    next_0 = w[body + after * step];
                    next_1 = w[body + after * step + 1usize];
                }
            } else {
                hd = w[head + r * step];
                l0 = w[body + r * step];
                l1 = w[body + r * step + 1usize];
            }
            // four chains of eight a token: columns 0 to 31 and 32 to 63, even and odd
            let zero = V2H::new(half::f16::new(0.0f32));
            let mut a = Array::<V2H>::new(comptime!(4usize * toks));
            #[unroll]
            for i in 0..comptime!(4usize * toks) {
                a[i] = zero;
            }
            #[unroll]
            for k in 0..8usize {
                let v = if comptime!(k < 4usize) { l0.extract(comptime!(k % 4usize)) } else { l1.extract(comptime!(k % 4usize)) };
                let o = v >> 8u32;
                let (w0, w1, w2, w3) = (low(v), low(o), high(v), high(o));
                #[unroll]
                for t in 0..toks {
                    let xa = xv[comptime!(t * 8usize + k / 2usize)];
                    let xb = xv[comptime!(t * 8usize + 4usize + k / 2usize)];
                    let e = comptime!(2usize * (k % 2usize));
                    a[4usize * t] = fma(w0, V2H::reinterpret(xa.extract(e)), a[4usize * t]);
                    a[4usize * t + 1usize] = fma(w1, V2H::reinterpret(xa.extract(comptime!(2usize * (k % 2usize) + 1usize))), a[4usize * t + 1usize]);
                    a[4usize * t + 2usize] = fma(w2, V2H::reinterpret(xb.extract(e)), a[4usize * t + 2usize]);
                    a[4usize * t + 3usize] = fma(w3, V2H::reinterpret(xb.extract(comptime!(2usize * (k % 2usize) + 1usize))), a[4usize * t + 3usize]);
                }
            }
            let ds = V2F::cast_from(V2H::reinterpret(hd.extract(0usize)));
            let (d, dmin) = (ds.extract(0usize), ds.extract(1usize));
            let tail = hd.extract(3usize);
            let sc = ((hd.extract(1usize) >> sh_top) & m_top) | ((tail >> sh) & m_low);
            let mn = ((hd.extract(2usize) >> sh_top) & m_top) | ((tail >> (sh + 4u32)) & m_low);
            let c0 = d * small(sc & 255u32);
            let c1 = d * small(sc >> 8u32);
            // the 8 that the weights are short of, and the minimum: both times the sum of the activations
            let m0 = 8.0f32 * c0 - dmin * small(mn & 255u32);
            let m1 = 8.0f32 * c1 - dmin * small(mn >> 8u32);
            #[unroll]
            for t in 0..toks {
                let lo = half_sum(a[4usize * t] + a[4usize * t + 1usize]);
                let hi = half_sum(a[4usize * t + 2usize] + a[4usize * t + 3usize]);
                sm[(t * here + g * rr + r) * wide + p] = (c0 * lo + c1 * hi) + (m0 * s0[t] + m1 * s1[t]);
            }
            r = after;
        }
    }
    sync_cube();
    // a row's numbers are added up by `split` units, then by one
    let mut i = u;
    while i < sums * split {
        let row = i % sums;
        let mut s = 0.0f32;
        let mut c = i / sums;
        while c < all {
            s += sm[row * wide + c];
            c += split;
        }
        if comptime!(units > toks * rr * groups) {
            // (its own first number: nobody else reads it)
            sm[row * wide + i / sums] = s;
        } else if first + row % here < nrow {
            out[o_off as usize + row / here * o_stride as usize + first + row % here] = s * SHRINK;
        }
        i += units;
    }
    if comptime!(units > toks * rr * groups) {
        sync_cube();
        if u < sums && first + u % here < nrow {
            let mut s = 0.0f32;
            #[unroll]
            for c in 0..split {
                s += sm[u * wide + c];
            }
            out[o_off as usize + u / here * o_stride as usize + first + u % here] = s * SHRINK;
        }
    }
}

/// Numbers a row takes in shared memory: at least `n`, and so that 32 units, which take `rows` rows and what is left of the 32 in columns, meet 32
/// different banks.
pub(crate) fn stride(n: usize, rows: usize) -> usize {
    let off = (32 / rows.min(32)).max(1);
    let s = n / 32 * 32 + off;
    if s < n { s + 32 } else { s }
}

/// Q4_K whose rows and blocks lie on 16 bytes, on a card with a fast f16.
pub fn fits(gpu: &Gpu, m: &IqMat) -> bool {
    crate::store::fast_half(gpu.compute_capability) && m.kind == K_Q4K && m.cols % 256 == 0 && m.cols > 0 && m.row_bytes == m.cols / 256 * 144 && m.w_off % 16 == 0 && m.w.offset_start.unwrap_or(0) % 16 == 0
}

fn units(m: &IqMat, parts: usize, s: Shape) -> usize {
    (m.cols / 64 * parts * s.groups).next_multiple_of(32)
}

/// Can `s` do this job?
pub fn can(gpu: &Gpu, m: &IqMat, j: &Job<'_>, s: Shape) -> bool {
    let n = m.cols / 64 * j.parts;
    let sums = j.toks * s.rows * s.groups;
    fits(gpu, m)
        && (1..=4).contains(&j.toks)
        && j.parts > 0
        && j.part_bytes % 16 == 0
        && j.x_off % 4 == 0
        && j.x_stride % 4 == 0
        && s.rows > 0
        && s.groups > 0
        && units(m, j.parts, s) <= 1024
        // static shared memory ends at 48 KB
        && sums * stride(n, sums) * 4 <= 48 << 10
}

/// The shape for this card and job, `None`: nobody measured it. Measured with the matrices of Muse Glimmer (4096 to 202,048 rows of 4096 to 19,968
/// columns, `qwen4-gemm-check --nibbles`, 2026-12-29); each is the fastest or within 6 % of it. Against [`crate::spans`] at its best, one token:
/// Tesla P100 498 to 573 GB/s of weights where that has 240, RTX 2060 294 to 302 where that has 200 to 218.
pub fn pick(gpu: &Gpu, m: &IqMat, j: &Job<'_>) -> Option<Shape> {
    let rows = match gpu.compute_capability {
        Some((6, 0)) => 16,
        Some((7, _)) => 8,
        _ => return None,
    };
    [rows, 8, 4].into_iter().map(|rows| Shape { rows, groups: 1, ahead: true }).find(|&s| can(gpu, m, j, s))
}

/// Are the parts of a matrix (blocks of columns) faster in one launch than each alone, for `toks` tokens? Three parts of 6656 columns: with one or
/// two tokens on a P100 (166 us for one), up to three on an RTX 2060; with more the sums take too much shared memory.
pub fn parts_at_once(gpu: &Gpu, toks: usize) -> bool {
    toks <= if gpu.compute_capability == Some((6, 0)) { 2 } else { 3 }
}

/// The activations of `j`, `cols` a part, in the form the products read them, in the card's one buffer for that: the product comes right after.
pub(crate) fn pack(gpu: &Gpu, cols: usize, j: &Job<'_>) -> (Handle, usize) {
    let pieces = cols / 64 * j.parts;
    let words = j.toks * pieces * PACKED;
    let to = gpu.half_buf(words * 16);
    unsafe {
        pack_kernel::launch_unchecked(
            &gpu.client,
            CubeCount::Static((j.toks * pieces).div_ceil(32) as u32, 1, 1),
            CubeDim::new_1d(32),
            BufferArg::from_raw_parts(j.x.clone(), j.x_len / 4),
            BufferArg::from_raw_parts(to.clone(), words),
            (j.x_off / 4) as u32,
            (j.x_stride / 4) as u32,
            j.toks as u32,
            1.0 / SHRINK,
            pieces,
        );
    }
    gpu.tr("pack", 0);
    (to, words)
}

/// The products of `j` with the matrix `m` (its first part).
pub fn launch(gpu: &Gpu, m: &IqMat, j: &Job<'_>, s: Shape) {
    assert!(can(gpu, m, j, s), "nibbles: {s:?} for {} x {} in {} parts times {}", m.rows, m.cols, j.parts, j.toks);
    let cols = m.cols * j.parts;
    // the kernels clamp no index: everything they touch is inside
    assert!(
        m.w_off + (j.parts - 1) * j.part_bytes + m.rows * m.row_bytes <= m.w_words * 4
            && j.x_off + (j.toks - 1) * j.x_stride + cols <= j.x_len
            && j.o_off + (j.toks - 1) * j.o_stride + m.rows <= j.out_len
            && (j.toks == 1 || j.o_stride >= m.rows),
        "nibbles: outside a buffer"
    );
    let (x, x_words) = pack(gpu, m.cols, j);
    let cubes = m.rows.div_ceil(s.rows * s.groups);
    let gx = cubes.clamp(1, 32768);
    let un = units(m, j.parts, s);
    unsafe {
        nibbles_kernel::launch_unchecked(
            &gpu.client,
            CubeCount::Static(gx as u32, cubes.div_ceil(gx) as u32, 1),
            CubeDim::new_1d(un as u32),
            BufferArg::from_raw_parts(m.w.clone(), m.w_words / 4),
            BufferArg::from_raw_parts(x, x_words),
            BufferArg::from_raw_parts(j.out.clone(), j.out_len),
            m.rows as u32,
            (m.w_off / 16) as u32,
            (j.part_bytes / 16) as u32,
            j.o_off as u32,
            j.o_stride as u32,
            m.cols / 64,
            j.parts,
            j.toks,
            s.rows,
            s.groups,
            un,
            s.ahead,
        );
    }
    gpu.tr("nibbles", m.rows * j.toks);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn units_of_a_plane_meet_different_banks() {
        for n in [4, 16, 64, 104, 128, 312] {
            for rows in [4usize, 8, 16, 32, 64] {
                let w = stride(n, rows);
                assert!(w >= n && w < n + 64, "{n} {rows}: {w}");
                let mut banks: Vec<usize> = (0..32).map(|u| (u % rows * w + u / rows) % 32).collect();
                banks.sort();
                banks.dedup();
                assert_eq!(banks.len(), 32, "{n} numbers, {rows} rows, {w} apart");
            }
        }
    }
}

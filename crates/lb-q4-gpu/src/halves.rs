//! A matrix of floats times one to four rows of activations, stored and multiplied in half precision, for the cards [`crate::nibbles`] is for. Its
//! layout is taken over: a unit keeps 64 columns of the activations in registers and goes down the rows with them, and shared memory has one number a
//! unit and row. The weights stand in the order in which [`crate::nibbles`] packs the activations, so a weight costs no conversion at all.
//!
//! The weights are scaled by a power of two so that the largest is between a half and 1; an activation up to 4,000 then keeps every sum in range.

use crate::nibbles::{pack, stride, Job, PACKED, SHRINK};
use crate::store::Gpu;
use cubecl::prelude::*;
use cubecl::server::Handle;
use rayon::prelude::*;

type V4U = Vector<u32, Const<4>>;
type V2H = Vector<half::f16, Const<2>>;
type V2F = Vector<f32, Const<2>>;

/// Tokens in one launch.
pub const MOST: usize = 4;

pub struct HalfMat {
    w: Handle,
    pub rows: usize,
    pub cols: usize,
    /// what the products are multiplied by
    scale: f32,
}

/// Is this a card whose half precision is the faster one, and are the rows whole pieces of 64 columns?
pub fn fits(gpu: &Gpu, cols: usize) -> bool {
    crate::store::fast_half(gpu.compute_capability) && cols > 0 && cols % 64 == 0 && cols <= 1024 * 64
}

/// Bytes of a matrix on the card.
pub fn bytes(rows: usize, cols: usize) -> usize {
    rows * cols * 2
}

impl HalfMat {
    /// `w[rows][cols]`.
    pub fn upload(gpu: &Gpu, rows: usize, cols: usize, w: &[f32]) -> Result<Self, String> {
        if !fits(gpu, cols) || w.len() != rows * cols {
            return Err(format!("{} values for {rows} rows of {cols} in half precision", w.len()));
        }
        let top = w.par_iter().map(|v| v.abs()).reduce(|| 0.0, f32::max);
        if !top.is_finite() {
            return Err("a weight that is no number".into());
        }
        let up = if top > 0.0 { 2f32.powi(-(top.log2().floor() as i32) - 1) } else { 1.0 };
        // columns 4 k, 4 k + 2 in one word, 4 k + 1, 4 k + 3 in the next
        let words: Vec<u32> = w
            .par_chunks_exact(4)
            .flat_map_iter(|c| {
                let h = |i: usize| half::f16::from_f32(c[i] * up).to_bits() as u32;
                [h(0) | h(2) << 16, h(1) | h(3) << 16]
            })
            .collect();
        Ok(HalfMat { w: gpu.upload_u32(words), rows, cols, scale: SHRINK / up })
    }
}

#[cube]
fn half_sum(p: V2H) -> f32 {
    let f = V2F::cast_from(p);
    f.extract(0usize) + f.extract(1usize)
}

/// Cube = `rr` rows, unit = 64 columns. The sums as in [`crate::nibbles`].
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn halves_kernel(w: &[V4U], x: &[V4U], out: &mut [f32], rows: u32, o_off: u32, o_stride: u32, scale: f32, #[comptime] pieces: usize, #[comptime] toks: usize, #[comptime] rr: usize, #[comptime] units: usize) {
    let sums = comptime!(toks * rr);
    let wide = comptime!(stride(pieces, toks * rr));
    let split = comptime!(if units > toks * rr { units / (toks * rr) } else { 1 });
    let mut sm = Shared::<[f32]>::new_slice(comptime!(toks * rr * stride(pieces, toks * rr)));
    let u = UNIT_POS as usize;
    let first = (CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize) * rr;
    let nrow = rows as usize;
    if u < pieces && first < nrow {
        let mut xv = Array::<V4U>::new(comptime!(8usize * toks));
        #[unroll]
        for t in 0..toks {
            let at = (t * pieces + u) * PACKED;
            #[unroll]
            for q in 0..8usize {
                xv[t * 8usize + q] = x[at + q];
            }
        }
        let live = min(nrow - first, rr);
        let zero = V2H::new(half::f16::new(0.0f32));
        let mut wv = Array::<V4U>::new(8usize);
        let mut r = 0usize;
        while r < live {
            let at = ((first + r) * pieces + u) * 8usize;
            #[unroll]
            for q in 0..8usize {
                wv[q] = w[at + q];
            }
            #[unroll]
            for t in 0..toks {
                // four chains of eight terms
                let mut a = Array::<V2H>::new(4usize);
                #[unroll]
                for i in 0..4usize {
                    a[i] = zero;
                }
                #[unroll]
                for q in 0..8usize {
                    let g = wv[q];
                    let v = xv[comptime!(t * 8usize + q)];
                    #[unroll]
                    for i in 0..4usize {
                        a[i] = fma(V2H::reinterpret(g.extract(i)), V2H::reinterpret(v.extract(i)), a[i]);
                    }
                }
                sm[(t * rr + r) * wide + u] = half_sum(a[0usize] + a[1usize]) + half_sum(a[2usize] + a[3usize]);
            }
            r += 1usize;
        }
    }
    sync_cube();
    // a row's numbers are added up by `split` units, then by one
    let mut i = u;
    while i < sums * split {
        let row = i % sums;
        let mut s = 0.0f32;
        let mut c = i / sums;
        while c < pieces {
            s += sm[row * wide + c];
            c += split;
        }
        if comptime!(units > toks * rr) {
            sm[row * wide + i / sums] = s;
        } else if first + row % rr < nrow {
            out[o_off as usize + row / rr * o_stride as usize + first + row % rr] = s * scale;
        }
        i += units;
    }
    if comptime!(units > toks * rr) {
        sync_cube();
        if u < sums && first + u % rr < nrow {
            let mut s = 0.0f32;
            #[unroll]
            for c in 0..split {
                s += sm[u * wide + c];
            }
            out[o_off as usize + u / rr * o_stride as usize + first + u % rr] = s * scale;
        }
    }
}

/// `out[o_off + t * o_stride + r]` = row `r` of `m` times `x[x_off + t * x_stride ..]` for the `j.toks` tokens of a job without parts.
pub fn mul(gpu: &Gpu, m: &HalfMat, j: &Job<'_>) {
    assert!(j.toks > 0 && j.parts == 1 && j.x_off % 4 == 0 && j.x_stride % 4 == 0, "halves: rows on 16 bytes, one part");
    let mut t = 0;
    while t < j.toks {
        let n = MOST.min(j.toks - t);
        launch(gpu, m, &Job { x_off: j.x_off + t * j.x_stride, o_off: j.o_off + t * j.o_stride, toks: n, ..*j });
        t += n;
    }
}

fn launch(gpu: &Gpu, m: &HalfMat, j: &Job<'_>) {
    // the kernel clamps no index: everything it touches is inside
    assert!(
        j.x_off + (j.toks - 1) * j.x_stride + m.cols <= j.x_len && j.o_off + (j.toks - 1) * j.o_stride + m.rows <= j.out_len && (j.toks == 1 || j.o_stride >= m.rows),
        "halves: outside a buffer"
    );
    let pieces = m.cols / 64;
    let units = pieces.next_multiple_of(32);
    // as `nibbles::pick`, and what static shared memory (48 KB) has room for
    let most = if gpu.compute_capability == Some((6, 0)) { 16 } else { 8 };
    let rr = [most, 8, 4, 2, 1].into_iter().find(|&r| j.toks * r * stride(pieces, j.toks * r) * 4 <= 48 << 10).unwrap_or(1);
    let (x, x_words) = pack(gpu, m.cols, j);
    let cubes = m.rows.div_ceil(rr);
    unsafe {
        halves_kernel::launch_unchecked(
            &gpu.client,
            CubeCount::Static(cubes.min(32768) as u32, cubes.div_ceil(32768) as u32, 1),
            CubeDim::new_1d(units as u32),
            BufferArg::from_raw_parts(m.w.clone(), m.rows * m.cols / 8),
            BufferArg::from_raw_parts(x, x_words),
            BufferArg::from_raw_parts(j.out.clone(), j.out_len),
            m.rows as u32,
            j.o_off as u32,
            j.o_stride as u32,
            m.scale,
            pieces,
            j.toks,
            rr,
            units,
        );
    }
    gpu.tr("halves", m.rows * j.toks);
}

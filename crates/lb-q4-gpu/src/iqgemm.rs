//! Tiled GEMM over raw GGUF rows of any format of [`crate::iq`] (Q8_0, K-quants, IQ2_XS / IQ2_S / IQ3_XXS, f32 / f16 / bf16):
//! `out[t, r] = sum_c W[r, c] act(x[t, c])` for many token rows, the weights of a tile decoded once for up to 64 tokens. [`crate::iq::qmvn`]
//! shares a decode among 4 tokens at most. The tile is that of [`crate::qgemm`]: a cube owns `tt` token rows x 64 weight rows, a unit 4 x 4
//! of them; a step stages one 32-column slab of both in shared memory.
//!
//! Grouped (MoE) mode: the (token, rank) slots of a batch sorted by expert ([`group_slots`]) and cut into tiles of at most `tt` slots of one
//! expert, so an expert is decoded once for every slot that picked it. Reading each expert once for all the positions that picked it is
//! also what Keyhole does (github.com/iTroy0/Keyhole, Apache-2.0); the idea is shared, no code of it is used here.
//!
//! Sums agree with the matvec kernels to f32 rounding: the order of the additions differs.

use crate::iq::{dec_sub, x_act, IqMat};
use crate::store::Gpu;
use cubecl::prelude::*;
use cubecl::server::Handle;

/// Shared-memory row pitch of a 32-column slab (33, so that a column's elements fall in different banks).
const LD: usize = 33;

#[cube(launch)]
#[allow(clippy::too_many_arguments)]
fn iq_gemm_kernel(
    w: &[u32], tab: &[u32], x: &[f32], perm: &[u32], tiles: &[u32], out: &mut [f32],
    rows: u32, cols: u32, row_bytes: u32, w_off: u32, x_off: u32, o_off: u32, x_stride: u32, o_stride: u32, m: u32, e_stride: u32, x_div: u32, tile0: u32, xscale: f32,
    #[comptime] kind: u32, #[comptime] act: u32, #[comptime] tt: usize, #[comptime] grouped: bool,
) {
    let u = UNIT_POS as usize;
    let tx = u % 16usize;
    let ty = u / 16usize;
    let r0 = CUBE_POS_X as usize * 64usize;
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
    let mut xs = Shared::<[f32]>::new_slice(comptime!(tt * 33usize));
    let mut ws = Shared::<[f32]>::new_slice(64usize * LD);
    let xr = u / 4usize;
    let xp = u % 4usize;
    let xvalid = xr < count;
    let mut xb = 0usize;
    if xvalid {
        let mut src = t0 + xr;
        if comptime!(grouped) {
            src = perm[t0 + xr] as usize / x_div as usize;
        }
        xb = x_off as usize + src * x_stride as usize;
    }
    // units 0..64 decode one weight row each; the rest of the cube only stages x
    let wr = r0 + u;
    let wvalid = u < 64usize && wr < nrow;
    let wb = base + wr * row_bytes as usize;
    let mut wv = Array::<f32>::new(32usize);
    let mut acc = Array::<f32>::new(16usize);
    #[unroll]
    for i in 0..16usize {
        acc[i] = 0.0f32;
    }
    let live = ty * 4usize < count && r0 + tx * 4usize < nrow;
    let nslab = cols as usize / 32usize;
    let mut kb = 0usize;
    while kb < nslab {
        #[unroll]
        for j in 0..8usize {
            let mut v = 0.0f32;
            if xvalid {
                v = x_act(x[xb + kb * 32usize + xp * 8usize + j], xscale, act);
            }
            xs[xr * LD + xp * 8usize + j] = v;
        }
        if wvalid {
            dec_sub(w, tab, wb, kb, &mut wv, kind);
            #[unroll]
            for j in 0..32usize {
                ws[u * LD + j] = wv[j];
            }
        } else if u < 64usize {
            #[unroll]
            for j in 0..32usize {
                ws[u * LD + j] = 0.0f32;
            }
        }
        sync_cube();
        if live {
            // a slab is summed on its own, then added: one running sum over thousands of columns rounds worse than the matvec kernels do
            let mut sl = Array::<f32>::new(16usize);
            #[unroll]
            for i in 0..16usize {
                sl[i] = 0.0f32;
            }
            for kk in 0..32usize {
                let a0 = xs[(ty * 4usize) * LD + kk];
                let a1 = xs[(ty * 4usize + 1usize) * LD + kk];
                let a2 = xs[(ty * 4usize + 2usize) * LD + kk];
                let a3 = xs[(ty * 4usize + 3usize) * LD + kk];
                #[unroll]
                for j in 0..4usize {
                    let b = ws[(tx * 4usize + j) * LD + kk];
                    sl[j] += a0 * b;
                    sl[4usize + j] += a1 * b;
                    sl[8usize + j] += a2 * b;
                    sl[12usize + j] += a3 * b;
                }
            }
            #[unroll]
            for i in 0..16usize {
                acc[i] += sl[i];
            }
        }
        sync_cube();
        kb += 1usize;
    }
    #[unroll]
    for i in 0..4usize {
        let ti = ty * 4usize + i;
        if ti < count {
            let mut dst = t0 + ti;
            if comptime!(grouped) {
                dst = perm[t0 + ti] as usize;
            }
            #[unroll]
            for j in 0..4usize {
                let r = r0 + tx * 4usize + j;
                if r < nrow {
                    out[o_off as usize + dst * o_stride as usize + r] = acc[i * 4usize + j];
                }
            }
        }
    }
}

/// Tokens a tile for a batch of `n`: the smallest of 16 / 32 / 64 that holds it, 64 beyond.
fn tile_tokens(n: usize) -> usize {
    if n <= 16 {
        16
    } else if n <= 32 {
        32
    } else {
        64
    }
}

/// `n` token rows (row `t` at `x_off + t * x_stride`) through `mat` into `out[o_off + t * o_stride + r]`; `act` 1 = `silu(x * scale)` on the input.
#[allow(clippy::too_many_arguments)]
pub fn iq_gemm(gpu: &Gpu, tab: &Handle, mat: &IqMat, n: usize, x: &Handle, x_len: usize, x_off: usize, x_stride: usize, out: &Handle, out_len: usize, o_off: usize, o_stride: usize, act: u32, scale: f32) {
    assert!(mat.cols % 32 == 0 && n > 0);
    let tt = tile_tokens(n);
    launch(gpu, tab, mat, n, x, x_len, x_off, x_stride, out, out_len, o_off, o_stride, act, scale, tt, (0, n.div_ceil(tt), None), 0, 1);
}

/// The slots of a batch grouped by expert, on the card.
pub struct Groups {
    pub perm: Handle,
    pub tiles: Handle,
    pub slots: usize,
    pub n_tiles: usize,
    pub tt: usize,
    /// `(expert, first tile, tiles)` of every expert that has slots, in expert order
    pub experts: Vec<(u32, usize, usize)>,
}

/// `ids[s]` = the expert (or buffer index) of slot `s`. Returns the slots in expert order and the tiles `[expert, start, count]`, `count <= tt`.
pub fn group_slots(ids: &[u32], n_expert: usize, tt: usize) -> (Vec<u32>, Vec<u32>) {
    let mut start = vec![0usize; n_expert + 1];
    for &e in ids {
        start[e as usize + 1] += 1;
    }
    for e in 0..n_expert {
        start[e + 1] += start[e];
    }
    let mut fill = start.clone();
    let mut perm = vec![0u32; ids.len()];
    for (s, &e) in ids.iter().enumerate() {
        perm[fill[e as usize]] = s as u32;
        fill[e as usize] += 1;
    }
    let mut tiles = Vec::new();
    for e in 0..n_expert {
        let mut s = start[e];
        while s < start[e + 1] {
            let c = tt.min(start[e + 1] - s);
            tiles.extend_from_slice(&[e as u32, s as u32, c as u32]);
            s += c;
        }
    }
    (perm, tiles)
}

impl Groups {
    pub fn new(gpu: &Gpu, ids: &[u32], n_expert: usize) -> Self {
        // a batch of n tokens gives an expert n * k / n_expert slots on average: wide tiles would stand mostly empty
        let tt = 16usize;
        let (perm, tiles) = group_slots(ids, n_expert, tt);
        let n_tiles = tiles.len() / 3;
        let mut experts: Vec<(u32, usize, usize)> = Vec::new();
        for (i, t) in tiles.chunks(3).enumerate() {
            match experts.last_mut() {
                Some(e) if e.0 == t[0] => e.2 += 1,
                _ => experts.push((t[0], i, 1)),
            }
        }
        Groups { slots: perm.len(), perm: gpu.upload_u32(perm), tiles: gpu.upload_u32(tiles), n_tiles, tt, experts }
    }

    /// The tile range of every expert.
    pub fn all(&self) -> (usize, usize) {
        (0, self.n_tiles)
    }
}

/// Every slot `s` of `g`: `out[o_off + s * o_stride + r] = W_expert(s)[r, :] . x[x_off + (s / x_div) * x_stride ..]`. `mat` describes one expert's
/// matrix (its `w_off` inside the expert), experts lie `e_stride` bytes apart. `(tile0, tiles)` = the tiles to run: [`Groups::all`], or those of one
/// expert with `e_stride` 0 when each expert has a buffer of its own.
#[allow(clippy::too_many_arguments)]
pub fn iq_gemm_grouped(gpu: &Gpu, tab: &Handle, mat: &IqMat, g: &Groups, (tile0, tiles): (usize, usize), e_stride: usize, x_div: usize, x: &Handle, x_len: usize, x_off: usize, x_stride: usize, out: &Handle, out_len: usize, o_off: usize, o_stride: usize) {
    launch(gpu, tab, mat, g.slots, x, x_len, x_off, x_stride, out, out_len, o_off, o_stride, 0, 1.0, g.tt, (tile0, tiles, Some(g)), e_stride, x_div);
}

#[allow(clippy::too_many_arguments)]
fn launch(gpu: &Gpu, tab: &Handle, mat: &IqMat, n: usize, x: &Handle, x_len: usize, x_off: usize, x_stride: usize, out: &Handle, out_len: usize, o_off: usize, o_stride: usize, act: u32, scale: f32, tt: usize, (tile0, n_tiles, g): (usize, usize, Option<&Groups>), e_stride: usize, x_div: usize) {
    let (p, pl, t, tl) = match g {
        Some(g) => (g.perm.clone(), g.slots, g.tiles.clone(), 3 * g.n_tiles),
        None => (tab.clone(), 1, tab.clone(), 1),
    };
    unsafe {
        iq_gemm_kernel::launch(
            &gpu.client,
            CubeCount::Static(mat.rows.div_ceil(64) as u32, n_tiles as u32, 1),
            CubeDim::new_1d(4 * tt as u32),
            BufferArg::from_raw_parts(mat.w.clone(), mat.w_words),
            BufferArg::from_raw_parts(tab.clone(), 2944),
            BufferArg::from_raw_parts(x.clone(), x_len),
            BufferArg::from_raw_parts(p, pl),
            BufferArg::from_raw_parts(t, tl),
            BufferArg::from_raw_parts(out.clone(), out_len),
            mat.rows as u32,
            mat.cols as u32,
            mat.row_bytes as u32,
            mat.w_off as u32,
            x_off as u32,
            o_off as u32,
            x_stride as u32,
            o_stride as u32,
            n as u32,
            e_stride as u32,
            x_div as u32,
            tile0 as u32,
            scale,
            mat.kind,
            act,
            tt,
            g.is_some(),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::group_slots;

    #[test]
    fn every_slot_once_in_tiles_of_one_expert() {
        let ids: Vec<u32> = (0..150u32).map(|s| if s % 15 < 2 { 0 } else { 3 + s % 2 }).collect();
        let (perm, tiles) = group_slots(&ids, 8, 16);
        let mut seen = perm.clone();
        seen.sort_unstable();
        assert_eq!(seen, (0..150).collect::<Vec<u32>>());
        let mut next = 0u32;
        for t in tiles.chunks(3) {
            assert_eq!(t[1], next, "tiles are contiguous");
            assert!(t[2] >= 1 && t[2] <= 16);
            for i in t[1]..t[1] + t[2] {
                assert_eq!(ids[perm[i as usize] as usize], t[0]);
            }
            next += t[2];
        }
        assert_eq!(next, 150);
    }
}

//! Tiled GEMM over raw GGUF rows of any format of [`crate::iq`] (Q8_0, K-quants, IQ2_XS / IQ2_S / IQ3_XXS, f32 / f16 / bf16), NVFP4, MXFP4, and
//! Q8_0 with its scales apart (then `tab` is the scales: [`crate::q8mv::Q8Mat::shared`]):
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

type V4F = Vector<f32, Const<4>>;

/// `sbn` = sub-blocks (32 columns each) a step: a cube has `4 tt` units and 64 weight rows, so two sub-blocks keep twice the units busy while the
/// weights are unpacked, and halve the steps of a long row. `xs[col * tt/4 + g]` holds column `col` of token rows `4 g ..+4`.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
fn iq_gemm_kernel(
    w: &[u32], tab: &[u32], x: &[f32], perm: &[u32], tiles: &[u32], out: &mut [f32],
    rows: u32, cols: u32, row_bytes: u32, w_off: u32, x_off: u32, o_off: u32, x_stride: u32, o_stride: u32, m: u32, e_stride: u32, x_div: u32, tile0: u32, xscale: f32,
    #[comptime] kind: u32, #[comptime] act: u32, #[comptime] tt: usize, #[comptime] sbn: usize, #[comptime] grouped: bool,
) {
    let u = UNIT_POS as usize;
    let tx = u % 16usize;
    let ty = u / 16usize;
    let r0 = CUBE_POS_X as usize * 64usize;
    let nrow = rows as usize;
    let ld = sbn * 32usize + 1usize;
    let ng = tt / 4usize;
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
    let mut xs = Shared::<[V4F]>::new_slice(comptime!(sbn * 8usize * tt));
    let mut ws = Shared::<[f32]>::new_slice(comptime!(64usize * (sbn * 32usize + 1usize)));
    // the unit stages columns `tx + 16 q` of the four token rows `4 ty ..`
    let mut xb = Array::<usize>::new(4usize);
    #[unroll]
    for i in 0..4usize {
        let tr = ty * 4usize + i;
        xb[i] = 0usize;
        if tr < count {
            let mut src = t0 + tr;
            if comptime!(grouped) {
                src = perm[t0 + tr] as usize / x_div as usize;
            }
            xb[i] = x_off as usize + src * x_stride as usize;
        }
    }
    // units `0 .. 64 sbn` unpack one sub-block of one weight row each
    let ur = u % 64usize;
    let us = u / 64usize;
    let dec = us < sbn;
    let wvalid = dec && r0 + ur < nrow;
    let wb = base + (r0 + ur) * row_bytes as usize;
    let mut wv = Array::<f32>::new(32usize);
    let mut acc = Array::<V4F>::new(4usize);
    #[unroll]
    for j in 0..4usize {
        acc[j] = V4F::new(0.0f32);
    }
    let live = ty * 4usize < count && r0 + tx * 4usize < nrow;
    let nsb = cols as usize / 32usize;
    let mut kb = 0usize;
    while kb < nsb {
        #[unroll]
        for q in 0..2usize * sbn {
            let col = tx + 16usize * q;
            let mut v = V4F::new(0.0f32);
            #[unroll]
            for i in 0..4usize {
                if ty * 4usize + i < count {
                    v.insert(i, x_act(x[xb[i] + kb * 32usize + col], xscale, act));
                }
            }
            xs[col * ng + ty] = v;
        }
        if wvalid {
            dec_sub(w, tab, wb, kb + us, &mut wv, kind);
            #[unroll]
            for j in 0..32usize {
                ws[ur * ld + us * 32usize + j] = wv[j];
            }
        } else if dec {
            #[unroll]
            for j in 0..32usize {
                ws[ur * ld + us * 32usize + j] = 0.0f32;
            }
        }
        sync_cube();
        if live {
            // a step is summed on its own, then added: one running sum over thousands of columns rounds worse than the matvec kernels do
            let mut sl = Array::<V4F>::new(4usize);
            #[unroll]
            for j in 0..4usize {
                sl[j] = V4F::new(0.0f32);
            }
            for kk in 0..32usize * sbn {
                let a = xs[kk * ng + ty];
                #[unroll]
                for j in 0..4usize {
                    sl[j] = fma(a, V4F::new(ws[(tx * 4usize + j) * ld + kk]), sl[j]);
                }
            }
            #[unroll]
            for j in 0..4usize {
                acc[j] += sl[j];
            }
        }
        sync_cube();
        kb += sbn;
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
                    out[o_off as usize + dst * o_stride as usize + r] = acc[j].extract(i);
                }
            }
        }
    }
}

/// Words of the table buffer that goes with `mat`: the i-quants' tables, or a scale a block.
pub(crate) fn tab_words(mat: &IqMat) -> usize {
    if mat.kind == crate::iq::K_Q8S { mat.w_words / 8 } else { crate::iq::TAB_WORDS }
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

/// Tokens a tile for a matrix of few rows: small tiles where large ones would leave most of the card without a cube.
fn tile_for(n: usize, rows: usize) -> usize {
    let tt = tile_tokens(n);
    if n.div_ceil(tt) * rows.div_ceil(64) < 48 { 16 } else { tt }
}

/// [`iq_gemm`], in f32 whatever [`Gpu::half_read`] says: for products that a decision hangs on (a router).
#[allow(clippy::too_many_arguments)]
pub fn iq_gemm_full(gpu: &Gpu, tab: &Handle, mat: &IqMat, n: usize, x: &Handle, x_len: usize, x_off: usize, x_stride: usize, out: &Handle, out_len: usize, o_off: usize, o_stride: usize) {
    assert!(mat.cols % 32 == 0 && n > 0);
    let tt = tile_for(n, mat.rows);
    launch_full(gpu, tab, mat, n, x, x_len, x_off, x_stride, out, out_len, o_off, o_stride, 0, 1.0, tt, (0, n.div_ceil(tt), None), 0, 1);
}

/// Whether [`iq_gemm`] runs `mat` in half precision on this card now, so that [`iq_gemm_ready`] can take rows that are half precision already.
pub fn takes_half(gpu: &Gpu, mat: &IqMat) -> bool {
    gpu.half_read() && crate::iqgemm_half::takes(mat, gpu.half_skip)
}

/// [`iq_gemm`] for activations that lie in `xh` as f16, eight a 16-byte word, a row `cols` rounded up to 64 numbers, row `t` the `t`-th. Only where [`takes_half`].
#[allow(clippy::too_many_arguments)]
pub fn iq_gemm_ready(gpu: &Gpu, tab: &Handle, mat: &IqMat, n: usize, xh: &Handle, out: &Handle, out_len: usize, o_off: usize, o_stride: usize) {
    assert!(mat.cols % 32 == 0 && n > 0 && takes_half(gpu, mat));
    let tt = tile_tokens(n);
    crate::iqgemm_half::launch(gpu, tab, mat, n, crate::iqgemm_half::Rows::Ready(xh), out, out_len, o_off, o_stride, tt, (0, n.div_ceil(tt), None), 0, 1);
}

/// The slots of a batch grouped by expert, on the card.
pub struct Groups {
    pub perm: Handle,
    pub tiles: Handle,
    pub slots: usize,
    pub n_tiles: usize,
    pub tt: usize,
    /// `(tokens a tile, first tile, tiles)`: one entry, or one a tile size ([`Groups::classed`])
    pub classes: Vec<(usize, usize, usize)>,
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

/// Tiles `[expert, start, count]` sorted by the size they need (64, 32, 16), and `(size, first tile, tiles)` of each size there is.
fn tile_classes(tiles: &[u32]) -> (Vec<u32>, Vec<(usize, usize, usize)>) {
    let (mut out, mut classes) = (Vec::with_capacity(tiles.len()), Vec::new());
    for (most, least) in [(64usize, 33usize), (32, 17), (16, 1)] {
        let first = out.len() / 3;
        for t in tiles.chunks(3).filter(|t| (least..=most).contains(&(t[2] as usize))) {
            out.extend_from_slice(t);
        }
        if out.len() / 3 > first {
            classes.push((most, first, out.len() / 3 - first));
        }
    }
    (out, classes)
}

impl Groups {
    pub fn new(gpu: &Gpu, ids: &[u32], n_expert: usize) -> Self {
        // a batch of n tokens gives an expert n * k / n_expert slots on average: wide tiles would stand mostly empty. Half precision unpacks
        // a tile with twice the products a second, so there a fuller tile pays sooner (`LB_Q4_TILE` = 16, 32 or 64 fixes it).
        let mean = ids.len() / {
            let mut used = vec![false; n_expert];
            ids.iter().for_each(|&e| used[e as usize] = true);
            used.iter().filter(|&&u| u).count().max(1)
        };
        let tt = match std::env::var("LB_Q4_TILE").ok().and_then(|v| v.parse::<usize>().ok()) {
            Some(t @ (16 | 32 | 64)) => t,
            _ if gpu.half_read() && mean >= 48 => 64,
            _ if gpu.half_read() && mean >= 12 => 32,
            _ => 16,
        };
        let (perm, tiles) = group_slots(ids, n_expert, tt);
        let n_tiles = tiles.len() / 3;
        let mut experts: Vec<(u32, usize, usize)> = Vec::new();
        for (i, t) in tiles.chunks(3).enumerate() {
            match experts.last_mut() {
                Some(e) if e.0 == t[0] => e.2 += 1,
                _ => experts.push((t[0], i, 1)),
            }
        }
        Groups { slots: perm.len(), perm: gpu.upload_u32(perm), tiles: gpu.upload_u32(tiles), n_tiles, tt, classes: vec![(tt, 0, n_tiles)], experts }
    }

    /// Tiles of `tt` (16, 32 or 64) slots, whatever the batch looks like: for groups that stay the same from batch to batch.
    pub fn tiled(gpu: &Gpu, ids: &[u32], n_expert: usize, tt: usize) -> Self {
        let (perm, tiles) = group_slots(ids, n_expert, tt);
        let n_tiles = tiles.len() / 3;
        Groups { slots: perm.len(), perm: gpu.upload_u32(perm), tiles: gpu.upload_u32(tiles), n_tiles, tt, classes: vec![(tt, 0, n_tiles)], experts: Vec::new() }
    }

    /// For [`iq_gemm_classes`]: in half precision full tiles of 64 slots, and the rest of an expert in the smallest tile (16, 32 or 64) that holds it.
    /// With one tile size half of a 2048-token batch's tiles stand half empty. No `experts`: a tile size is a launch over all of them.
    pub fn classed(gpu: &Gpu, ids: &[u32], n_expert: usize) -> Self {
        if !gpu.half_read() || std::env::var_os("LB_Q4_TILE").is_some() {
            return Self::new(gpu, ids, n_expert);
        }
        let (perm, tiles) = group_slots(ids, n_expert, 64);
        let (tiles, classes) = tile_classes(&tiles);
        let n_tiles = tiles.len() / 3;
        Groups { slots: perm.len(), perm: gpu.upload_u32(perm), tiles: gpu.upload_u32(tiles), n_tiles, tt: 64, classes, experts: Vec::new() }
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

/// [`iq_gemm_grouped`] over all tiles, in f32 whatever [`Gpu::half_read`] says.
#[allow(clippy::too_many_arguments)]
pub fn iq_gemm_grouped_full(gpu: &Gpu, tab: &Handle, mat: &IqMat, g: &Groups, e_stride: usize, x_div: usize, x: &Handle, x_len: usize, x_off: usize, x_stride: usize, out: &Handle, out_len: usize, o_off: usize, o_stride: usize) {
    launch_full(gpu, tab, mat, g.slots, x, x_len, x_off, x_stride, out, out_len, o_off, o_stride, 0, 1.0, g.tt, (0, g.n_tiles, Some(g)), e_stride, x_div);
}

/// [`iq_gemm_grouped`] over all tiles of `g`, a launch a tile size. `xh`: the activations in half precision ([`iq_gemm_ready`]), where the caller has them.
#[allow(clippy::too_many_arguments)]
pub fn iq_gemm_classes(gpu: &Gpu, tab: &Handle, mat: &IqMat, g: &Groups, e_stride: usize, x_div: usize, xh: Option<&Handle>, x: &Handle, x_len: usize, x_off: usize, x_stride: usize, out: &Handle, out_len: usize, o_off: usize, o_stride: usize) {
    if let Some(xh) = xh.filter(|_| takes_half(gpu, mat) && e_stride != 0) {
        for &(tt, t0, n) in &g.classes {
            crate::iqgemm_half::launch(gpu, tab, mat, g.slots, crate::iqgemm_half::Rows::Ready(xh), out, out_len, o_off, o_stride, tt, (t0, n, Some(g)), e_stride, x_div);
        }
        return;
    }
    for (i, &(tt, t0, n)) in g.classes.iter().enumerate() {
        launch_x(gpu, tab, mat, g.slots, x, x_len, x_off, x_stride, out, out_len, o_off, o_stride, 0, 1.0, tt, (t0, n, Some(g)), e_stride, x_div, i == 0);
    }
}

#[allow(clippy::too_many_arguments)]
fn launch(gpu: &Gpu, tab: &Handle, mat: &IqMat, n: usize, x: &Handle, x_len: usize, x_off: usize, x_stride: usize, out: &Handle, out_len: usize, o_off: usize, o_stride: usize, act: u32, scale: f32, tt: usize, tiles: (usize, usize, Option<&Groups>), e_stride: usize, x_div: usize) {
    launch_x(gpu, tab, mat, n, x, x_len, x_off, x_stride, out, out_len, o_off, o_stride, act, scale, tt, tiles, e_stride, x_div, true)
}

/// `convert`: false when the launch just before had the same activations, whose half-precision rows are still there.
#[allow(clippy::too_many_arguments)]
fn launch_x(gpu: &Gpu, tab: &Handle, mat: &IqMat, n: usize, x: &Handle, x_len: usize, x_off: usize, x_stride: usize, out: &Handle, out_len: usize, o_off: usize, o_stride: usize, act: u32, scale: f32, tt: usize, (tile0, n_tiles, g): (usize, usize, Option<&Groups>), e_stride: usize, x_div: usize, convert: bool) {
    // one expert with a buffer of its own a launch would convert the whole batch's activations each time: that path stays f32
    if gpu.half_read() && (g.is_none() || e_stride != 0) && crate::iqgemm_half::takes(mat, gpu.half_skip) {
        return crate::iqgemm_half::launch(gpu, tab, mat, n, if convert { crate::iqgemm_half::Rows::Floats { x, x_len, x_off, x_stride, act, scale } } else { crate::iqgemm_half::Rows::Before }, out, out_len, o_off, o_stride, tt, (tile0, n_tiles, g), e_stride, x_div);
    }
    launch_full(gpu, tab, mat, n, x, x_len, x_off, x_stride, out, out_len, o_off, o_stride, act, scale, tt, (tile0, n_tiles, g), e_stride, x_div)
}

#[allow(clippy::too_many_arguments)]
fn launch_full(gpu: &Gpu, tab: &Handle, mat: &IqMat, n: usize, x: &Handle, x_len: usize, x_off: usize, x_stride: usize, out: &Handle, out_len: usize, o_off: usize, o_stride: usize, act: u32, scale: f32, tt: usize, (tile0, n_tiles, g): (usize, usize, Option<&Groups>), e_stride: usize, x_div: usize) {
    let (p, pl, t, tl) = match g {
        Some(g) => (g.perm.clone(), g.slots, g.tiles.clone(), 3 * g.n_tiles),
        None => (tab.clone(), 1, tab.clone(), 1),
    };
    let sbn = if tt >= 32 && mat.cols % 64 == 0 { 2usize } else { 1 };
    unsafe {
        iq_gemm_kernel::launch(
            &gpu.client,
            CubeCount::Static(mat.rows.div_ceil(64) as u32, n_tiles as u32, 1),
            CubeDim::new_1d(4 * tt as u32),
            BufferArg::from_raw_parts(mat.w.clone(), mat.w_words),
            BufferArg::from_raw_parts(tab.clone(), tab_words(mat)),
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
            sbn,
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

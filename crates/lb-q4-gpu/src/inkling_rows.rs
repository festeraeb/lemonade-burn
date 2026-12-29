//! The attention of an inkling2_loop block for a prompt batch: what `inkling_ops::ik_attend` computes, with every kept key and value read once for up to
//! 64 (token, head) rows of its key head instead of once for each of them. At 10,000 tokens those reads outweigh the model's weights.
//!
//! Keys count along the conversation, not along the ring: key `j` of a launch is token `first + j`, in column `(first + j) % cap`. So a sliding-window
//! slot reads the keys its tokens can see and no others, and a mask is a comparison of positions. All in f32. `tests/inkling_rows.rs` compares it with
//! `ik_attend`, which `lb-inkling2` checks against the CPU crate.

use crate::iq::{IqMat, K_F32};
use crate::iqgemm::{iq_gemm_grouped_full, Groups};
use crate::store::Gpu;
use cubecl::prelude::*;
use cubecl::server::Handle;

type V4F = Vector<f32, Const<4>>;

/// Rows a tile.
const TILE: usize = 64;
/// Most tokens one round of launches takes.
const ROUND: usize = 64;

/// `n` floats a row, rows `stride` apart, moved together.
#[cube(launch)]
fn pack_kernel(x: &[f32], out: &mut [f32], n: u32, stride: u32, m: u32) {
    let p = ABSOLUTE_POS;
    let nn = n as usize;
    if p < nn * m as usize {
        out[p] = x[p / nn * stride as usize + p % nn];
    }
}

/// One cube of 256 a row (x = head, y = token of the round): `lg[row][n]`, the products `q . k`, become the attention weights, in place. The token stands
/// at `pos + y`; a key ahead of it or `window` behind it is masked; one less than `extent` behind has a bias `rb[distance] . r`. The sink is a key of
/// score `sink` whose value is zero.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
fn weights_kernel(lg: &mut [f32], r: &[f32], rb: &[f32], sink: &[f32], n: u32, first: u32, pos: u32, t0: u32, extent: u32, window: u32, stride: u32, #[comptime] rl: usize) {
    let mut sm = Shared::<[f32]>::new_slice(256usize);
    let u = UNIT_POS as usize;
    let nn = n as usize;
    let heads = CUBE_COUNT_X as usize;
    let t = CUBE_POS_Y as usize;
    let h = CUBE_POS_X as usize;
    let b = (t * heads + h) * nn;
    let here = pos + t as u32;
    let s = sink[(t0 as usize + t) * heads + h];
    let mut rr = Array::<f32>::new(rl);
    let ro = t * stride as usize + h * rl;
    #[unroll]
    for j in 0..rl {
        rr[j] = r[ro + j];
    }
    let mut m = 0.0f32;
    let mut i = u;
    while i < nn {
        let key = first + i as u32;
        let mut a = f32::new(-1.0e30);
        if key <= here {
            let d = here - key;
            if d < window {
                a = lg[b + i] * 0.088_388_35f32 - s;
                if d < extent {
                    let ro = d as usize * rl;
                    let mut e = 0.0f32;
                    #[unroll]
                    for j in 0..rl {
                        e += rb[ro + j] * rr[j];
                    }
                    a += e;
                }
            }
        }
        lg[b + i] = a;
        if a > m {
            m = a;
        }
        i += 256usize;
    }
    sm[u] = m;
    sync_cube();
    let mut st = 128usize;
    while st > 0usize {
        if u < st {
            let o = sm[u + st];
            if o > sm[u] {
                sm[u] = o;
            }
        }
        sync_cube();
        st = st / 2usize;
    }
    let mx = sm[0usize];
    sync_cube();
    let mut acc = 0.0f32;
    let mut i = u;
    while i < nn {
        let v = Exp::exp(lg[b + i] - mx);
        lg[b + i] = v;
        acc += v;
        i += 256usize;
    }
    sm[u] = acc;
    sync_cube();
    let mut st = 128usize;
    while st > 0usize {
        if u < st {
            sm[u] += sm[u + st];
        }
        sync_cube();
        st = st / 2usize;
    }
    let inv = 1.0f32 / (sm[0usize] + Exp::exp(-mx));
    let mut i = u;
    while i < nn {
        lg[b + i] = lg[b + i] * inv;
        i += 256usize;
    }
}

/// Weights times values for a tile (y) of up to 64 rows of one key head, `chunk` keys a cube (x): `part[row][x][128]`. A unit sums 4 rows by 8 channels.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
fn values_kernel(wt: &[f32], kv: &[V4F], perm: &[u32], tiles: &[u32], part: &mut [V4F], n: u32, first: u32, cap: u32, nkv: u32, #[comptime] chunk: usize) {
    let mut vs = Shared::<[V4F]>::new_slice(1024usize); // [32 keys][32]
    let mut ws = Shared::<[V4F]>::new_slice(512usize); // [32 keys][16 groups of 4 rows]
    let u = UNIT_POS as usize;
    let tx = u % 16usize;
    let ty = u / 16usize;
    let x = CUBE_POS_X as usize;
    let tile = 3usize * CUBE_POS_Y as usize;
    let head = tiles[tile] as usize;
    let s0 = tiles[tile + 1usize] as usize;
    let count = tiles[tile + 2usize] as usize;
    let nn = n as usize;
    let vb = (nkv as usize + head) * cap as usize;
    // where the four rows this unit stages begin
    let g = u % 16usize;
    let mut row = Array::<usize>::new(4usize);
    #[unroll]
    for i in 0..4usize {
        row[i] = 0usize;
        if g * 4usize + i < count {
            row[i] = perm[s0 + g * 4usize + i] as usize * nn;
        }
    }
    let mut acc = Array::<V4F>::new(8usize);
    #[unroll]
    for i in 0..8usize {
        acc[i] = V4F::new(0.0f32);
    }
    let mut k0 = x * chunk;
    for _ in 0..comptime!(chunk / 32usize) {
        if k0 < nn {
            #[unroll]
            for q in 0..4usize {
                let i = u + 256usize * q;
                let key = k0 + i / 32usize;
                let mut v = V4F::new(0.0f32);
                if key < nn {
                    v = kv[(vb + (first as usize + key) % cap as usize) * 32usize + i % 32usize];
                }
                vs[i] = v;
            }
            #[unroll]
            for q in 0..2usize {
                let i = u + 256usize * q;
                let key = k0 + i / 16usize;
                let mut v = V4F::new(0.0f32);
                if key < nn {
                    #[unroll]
                    for j in 0..4usize {
                        if g * 4usize + j < count {
                            v.insert(j, wt[row[j] + key]);
                        }
                    }
                }
                ws[i] = v;
            }
        }
        sync_cube();
        if k0 < nn && ty * 4usize < count {
            for k in 0..32usize {
                let w = ws[k * 16usize + ty];
                let a = vs[k * 32usize + 2usize * tx];
                let b = vs[k * 32usize + 2usize * tx + 1usize];
                #[unroll]
                for j in 0..4usize {
                    let wj = V4F::new(w.extract(j));
                    acc[2usize * j] = fma(wj, a, acc[2usize * j]);
                    acc[2usize * j + 1usize] = fma(wj, b, acc[2usize * j + 1usize]);
                }
            }
        }
        sync_cube();
        k0 += 32usize;
    }
    #[unroll]
    for j in 0..4usize {
        if ty * 4usize + j < count {
            let o = (perm[s0 + ty * 4usize + j] as usize * CUBE_COUNT_X as usize + x) * 32usize + 2usize * tx;
            part[o] = acc[2usize * j];
            part[o + 1usize] = acc[2usize * j + 1usize];
        }
    }
}

macro_rules! b {
    ($h:expr, $n:expr) => {
        BufferArg::from_raw_parts($h.clone(), $n)
    };
}

/// The rows of a round, `tokens * nh` of them, in tiles of one key head: the same for every layer and batch. Kept by the caller, one for each round size.
pub fn rows_of(gpu: &Gpu, tokens: usize, nh: usize, nkv: usize) -> Groups {
    let ids: Vec<u32> = (0..tokens * nh).map(|s| (s % nh / (nh / nkv)) as u32).collect();
    let a_head = tokens * nh / nkv;
    Groups::tiled(gpu, &ids, nkv, if a_head <= 16 { 16 } else if a_head <= 32 { 32 } else { TILE })
}

/// Keys a cube of `values_kernel` for `n` keys.
fn chunk_of(n: usize) -> usize {
    if n > 2048 { 256 } else { 128 }
}

/// Tokens of the next round: at most [`ROUND`], fewer where their scores or partial sums do not fit; whole tiles then. And its first key and keys.
#[allow(clippy::too_many_arguments)]
fn round(at: usize, left: usize, window: usize, nh: usize, nkv: usize, lg_len: usize, part_len: usize) -> (usize, usize, usize) {
    let first = (at + 1).saturating_sub(window);
    let mut ms = left.min(ROUND);
    loop {
        let n = at + ms - first;
        if ms == 1 || nh * ms * n <= lg_len && nh * ms * n.div_ceil(chunk_of(n)) * 128 <= part_len {
            return (ms, first, n);
        }
        let a_tile = TILE * nkv / nh;
        ms = if ms > a_tile { (ms - 1) / a_tile * a_tile } else { ms / 2 };
    }
}

/// Floats of `part` that a round of one token over `n` keys needs.
pub fn part_floats(nh: usize, n: usize) -> usize {
    nh * n.div_ceil(chunk_of(n)) * 128
}

impl Gpu {
    /// Gated attention of `m` tokens from position `pos` into `out[m][nh * 128]`: [`Gpu::ik_attend`] for a prompt batch. Scratch: `qs` `m * nh * 128` floats,
    /// `lg` at least `nh * keys`, `part` at least [`part_floats`]; the more they hold, the more tokens go in a round. `groups(tokens)` = [`rows_of`].
    #[allow(clippy::too_many_arguments)]
    pub fn ik_attend_rows(
        &self, tab: &Handle, (q, q_len): (&Handle, usize), (r, r_len): (&Handle, usize), (gate, g_len): (&Handle, usize), stride: usize, sink: &Handle, kv: &Handle, rb: &Handle, qs: &Handle,
        (lg, lg_len): (&Handle, usize), (part, part_len): (&Handle, usize), out: &Handle, (nh, nkv, rl): (usize, usize, usize), (pos, m, cap): (usize, usize, usize), (extent, window): (usize, usize),
        groups: &mut dyn FnMut(usize) -> std::sync::Arc<Groups>,
    ) {
        let (qd, kv_len) = (nh * 128, 2 * nkv * 128 * cap);
        unsafe {
            pack_kernel::launch(&self.client, crate::cube_count(m * qd, 256), CubeDim::new_1d(256), b!(q, q_len), b!(qs, m * qd), qd as u32, stride as u32, m as u32);
        }
        self.tr("ik_pack", m);
        let mut t0 = 0;
        while t0 < m {
            let at = pos + t0;
            let (ms, first, n) = round(at, m - t0, window.min(cap), nh, nkv, lg_len, part_len);
            let g = groups(ms);
            // the keys of a head from column `first % cap` on, and what goes on at column 0
            let c0 = first % cap;
            let n1 = n.min(cap - c0);
            let keys = |rows: usize, c: usize| IqMat { w: kv.clone(), w_words: kv_len, kind: K_F32, rows, cols: 128, row_bytes: 512, w_off: 512 * c };
            let lgn = nh * ms * n;
            iq_gemm_grouped_full(self, tab, &keys(n1, c0), &g, 512 * cap, 1, qs, m * qd, t0 * qd, 128, lg, lgn, 0, n);
            if n1 < n {
                iq_gemm_grouped_full(self, tab, &keys(n - n1, 0), &g, 512 * cap, 1, qs, m * qd, t0 * qd, 128, lg, lgn, n1, n);
            }
            self.tr("ik_scores", n);
            let chunk = chunk_of(n);
            let ch = n.div_ceil(chunk);
            let from = |h: &Handle, floats: usize| h.clone().offset_start(4 * floats as u64);
            unsafe {
                weights_kernel::launch(
                    &self.client, CubeCount::Static(nh as u32, ms as u32, 1), CubeDim::new_1d(256), b!(lg, lgn), BufferArg::from_raw_parts(from(r, t0 * stride), r_len - t0 * stride), b!(rb, extent * rl), b!(sink, m * nh),
                    n as u32, first as u32, at as u32, t0 as u32, extent as u32, window as u32, stride as u32, rl,
                );
                self.tr("ik_weights", n);
                values_kernel::launch(
                    &self.client, CubeCount::Static(ch as u32, g.n_tiles as u32, 1), CubeDim::new_1d(256), b!(lg, lgn), b!(kv, kv_len / 4), b!(g.perm, g.slots), b!(g.tiles, 3 * g.n_tiles), b!(part, nh * ms * ch * 32),
                    n as u32, first as u32, cap as u32, nkv as u32, chunk,
                );
                self.tr("ik_values", n);
                crate::inkling_ops::gate_kernel::launch(
                    &self.client, crate::cube_count(ms * qd, 256), CubeDim::new_1d(256), b!(part, nh * ms * ch * 128), BufferArg::from_raw_parts(from(gate, t0 * stride), g_len - t0 * stride), BufferArg::from_raw_parts(from(out, t0 * qd), (m - t0) * qd),
                    ch as u32, qd as u32, ms as u32, stride as u32,
                );
                self.tr("ik_gate", n);
            }
            t0 += ms;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounds_cover_what_their_tokens_see() {
        // a window slot: the first token of the round still sees 1,023 keys behind it
        assert_eq!(round(5000, 256, 1024, 24, 8, 6 << 20, 4 << 20), (64, 3977, 1087));
        assert_eq!(round(10, 5, 1024, 24, 8, 6 << 20, 4 << 20), (5, 0, 15));
        // a global slot at 10,000 tokens: whole tiles of 21 tokens
        let (ms, first, n) = round(10_000, 256, 32_768, 24, 8, 24 * 64 * 4096, 4 << 20);
        assert_eq!((ms, first, n), (21, 0, 10_021));
        // one token always goes
        assert_eq!(round(30_000, 9, 32_768, 24, 8, 24 * 30_001, 24 * 30_001).0, 1);
    }
}

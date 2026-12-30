//! Multi-query attention of a `nemochonk` layer on a card, with its cache ([`Mqa`]): many query heads over one head of keys and values, and an
//! indexer that limits every token to its `top_k` best cells. It goes between the layer's products on its input (q, k, v and the indexer's raw
//! key, one behind the other) and its output product, so the layer needs no way over the processor in the middle of a trip.
//!
//! The steps, each for all tokens of a block at once (`lb-nanochonk`, `math.rs` and `Model::indexer_cells` do the same on the processor):
//! 1. [`keep_kernel`]: keys and values go into the cache, the indexer's key through its norm (into the cache, and back to where it came from: the
//!    processor keeps a copy of all three for its checkpoints);
//! 2. beyond `top_k` cells: [`ask_kernel`], the norm of the layer's input for the indexer's query and the weights of its heads; the caller makes
//!    the query with its own product; [`score_kernel`], `sum_h max(q_h . k, 0) * w_h` for every cell; [`pick_kernel`], the `top_k` best of them in
//!    rising order, equal ones by the lower number: exactly the processor's choice from the same scores;
//! 3. [`dots_kernel`], [`soft_kernel`], [`sum_kernel`], [`join_kernel`]: the scores, their softmax and the weighted sum of the values.
//!
//! Written for 256 values a head, 16 query heads, an indexer of 4 heads with 128 values each and at most 2,048 cells ([`MqaShape::ok`]).
//! Checked against plain f32 by `tests/mqa_ops.rs`.

use crate::lane_sum;
use crate::store::Gpu;
use cubecl::prelude::*;
use cubecl::server::Handle;

type V4F = Vector<f32, Const<4>>;
type V4U = Vector<u32, Const<4>>;

/// Values a head, query heads, values of an indexer key, indexer heads: the kernels are written for them.
pub const HD: usize = 256;
pub const HEADS: usize = 16;
pub const ID: usize = 128;
pub const IH: usize = 4;
/// Most cells a token attends to.
pub const MOST: usize = 2048;
/// Values of q a token.
pub const Q: usize = HEADS * HD;
/// What a token leaves in the cache: key, value, indexer key.
pub const CELL: usize = 2 * HD + ID;
/// Up to this many tokens in a launch the weighted sum is shared among more cubes: one token alone would wait for one.
const FEW: usize = 16;

#[cube]
fn sum4(v: V4F) -> f32 {
    (v.extract(0usize) + v.extract(1usize)) + (v.extract(2usize) + v.extract(3usize))
}

/// Cube = token, 128 units. `g`: q, k, v and the raw indexer key of a token from `g_off`, a token every `g_stride`.
#[cube(launch)]
fn keep_kernel(g: &mut [f32], q: &mut [f32], kc: &mut [f32], vc: &mut [f32], ik: &mut [f32], cst: &[f32], g_off: u32, g_stride: u32, pos: u32, n_off: u32, eps: f32) {
    let mut sm = Shared::<[f32]>::new_slice(128usize);
    let t = CUBE_POS_X as usize;
    let u = UNIT_POS as usize;
    let b = g_off as usize + t * g_stride as usize;
    let cell = pos as usize + t;
    for i in 0..32usize {
        let e = i * 128usize + u;
        q[t * 4096usize + e] = g[b + e];
    }
    #[unroll]
    for i in 0..2usize {
        let e = i * 128usize + u;
        kc[cell * 256usize + e] = g[b + 4096usize + e];
        vc[cell * 256usize + e] = g[b + 4352usize + e];
    }
    let v = g[b + 4608usize + u];
    let mean = lane_sum(&mut sm, v, false) / 128.0f32;
    let d = v - mean;
    let var = lane_sum(&mut sm, d * d, false) / 128.0f32;
    let r = d * (1.0f32 / Sqrt::sqrt(var + eps)) * cst[n_off as usize + u] + cst[n_off as usize + 128usize + u];
    g[b + 4608usize + u] = r;
    ik[cell * 128usize + u] = r;
}

/// Cube = token, 256 units: `ln = layer_norm(x) * w + b` (`cst`: w, b, ..., the 4 rows of the heads' weights from `p_off`) and `iw = proj . x * scale`.
#[cube(launch)]
fn ask_kernel(x: &[f32], cst: &[f32], ln: &mut [f32], iw: &mut [f32], n: u32, x_off: u32, x_stride: u32, p_off: u32, eps: f32, scale: f32) {
    let mut sm = Shared::<[f32]>::new_slice(256usize);
    let t = CUBE_POS_X as usize;
    let u = UNIT_POS as usize;
    let n = n as usize;
    let b = x_off as usize + t * x_stride as usize;
    let mut s = 0.0f32;
    let mut w = V4F::new(0.0f32);
    let mut i = u;
    while i < n {
        let v = x[b + i];
        s += v;
        #[unroll]
        for h in 0..4usize {
            let o = w.extract(h);
            w.insert(h, fma(cst[p_off as usize + h * n + i], v, o));
        }
        i += 256usize;
    }
    let mean = lane_sum(&mut sm, s, false) / (n as f32);
    let mut s2 = 0.0f32;
    let mut i = u;
    while i < n {
        let d = x[b + i] - mean;
        s2 += d * d;
        i += 256usize;
    }
    let r = 1.0f32 / Sqrt::sqrt(lane_sum(&mut sm, s2, false) / (n as f32) + eps);
    let mut i = u;
    while i < n {
        ln[t * n + i] = (x[b + i] - mean) * r * cst[i] + cst[n + i];
        i += 256usize;
    }
    #[unroll]
    for h in 0..4usize {
        let v = lane_sum(&mut sm, w.extract(h), false);
        if u == 0usize {
            iw[t * 4usize + h] = v * scale;
        }
    }
}

/// Cube (x = `256 / tt` cells, y = `tt` tokens), a unit a cell and token: tokens side by side read the same key at the same time.
/// `q`: `[token][4 heads][32]` fours; `sc[token][stride]`: only the cells up to the token's own are written.
#[cube(launch)]
fn score_kernel(q: &[V4F], iw: &[V4F], ik: &[V4F], sc: &mut [f32], m: u32, pos: u32, stride: u32, #[comptime] tt: usize) {
    let u = UNIT_POS as usize;
    let t = CUBE_POS_Y as usize * tt + u % tt;
    let c = CUBE_POS_X as usize * comptime!(256usize / tt) + u / tt;
    if t < m as usize && c <= pos as usize + t {
        let (kb, qb) = (c * 32usize, t * 128usize);
        let mut s = Array::<V4F>::new(4usize);
        #[unroll]
        for h in 0..4usize {
            s[h] = V4F::new(0.0f32);
        }
        for g in 0..8usize {
            #[unroll]
            for i in 0..4usize {
                let e = g * 4usize + i;
                let k = ik[kb + e];
                #[unroll]
                for h in 0..4usize {
                    s[h] = fma(q[qb + h * 32usize + e], k, s[h]);
                }
            }
        }
        let w = iw[t];
        let mut r = 0.0f32;
        #[unroll]
        for h in 0..4usize {
            r += max(sum4(s[h]), 0.0f32) * w.extract(h);
        }
        sc[t * stride as usize + c] = r;
    }
}

/// A float as a number that sorts as `f32::total_cmp` does.
#[cube]
fn rank(v: f32) -> u32 {
    let b = u32::reinterpret(v);
    select(b >= 0x8000_0000u32, b ^ 0xffff_ffffu32, b | 0x8000_0000u32)
}

/// Cube = token, 256 units, each with a run of the token's cells: the `k` best scores' cells in rising order. First the `k`-th best score, a byte a
/// pass from the top (how many of those that fit so far have which next byte); then every unit counts what it will write before it writes.
#[cube(launch)]
fn pick_kernel(sc: &[V4F], ids: &mut [u32], pos: u32, stride: u32, k: u32) {
    let hist = Shared::<[Atomic<u32>]>::new_slice(256usize);
    let mut a = Shared::<[u32]>::new_slice(257usize);
    let mut b = Shared::<[u32]>::new_slice(257usize);
    let mut found = Shared::<[u32]>::new_slice(2usize);
    let u = UNIT_POS as usize;
    let t = CUBE_POS_X as usize;
    let n = pos as usize + t + 1usize;
    let kk = k as usize;
    let out = t * kk;
    let row = t * (stride as usize / 4usize);
    if n <= kk {
        let mut i = u;
        while i < n {
            ids[out + i] = i as u32;
            i += 256usize;
        }
    }
    let words = n.div_ceil(4usize);
    let per = words.div_ceil(256usize);
    let w0 = min(u * per, words);
    let w1 = min(w0 + per, words);
    let mut prefix = 0u32;
    let mut mask = 0u32;
    let mut rest = k;
    let on = n > kk;
    #[unroll]
    for pass in 0..4usize {
        let shift = comptime!(24u32 - 8u32 * pass as u32);
        hist[u].store(0u32);
        sync_cube();
        if on {
            let mut w = w0;
            while w < w1 {
                let s = sc[row + w];
                #[unroll]
                for i in 0..4usize {
                    let r = rank(s.extract(i));
                    if w * 4usize + i < n && (r & mask) == prefix {
                        hist[((r >> shift) & 255u32) as usize].fetch_add(1u32);
                    }
                }
                w += 1usize;
            }
        }
        sync_cube();
        // a[d]: how many have the byte d or a larger one
        a[u] = hist[u].load();
        if u == 0usize {
            a[256usize] = 0u32;
        }
        sync_cube();
        let mut s = 1usize;
        while s < 256usize {
            let mut v = a[u];
            if u + s < 256usize {
                v += a[u + s];
            }
            b[u] = v;
            sync_cube();
            a[u] = b[u];
            sync_cube();
            s = s * 2usize;
        }
        if a[u] >= rest && a[u + 1usize] < rest {
            found[0usize] = u as u32;
            found[1usize] = a[u + 1usize];
        }
        sync_cube();
        prefix = prefix | (found[0usize] << shift);
        mask = mask | (255u32 << shift);
        rest = rest - found[1usize];
        sync_cube();
    }
    // `prefix` is the k-th best score, `rest` of its equals are in
    let mut gt = 0u32;
    let mut eq = 0u32;
    if on {
        let mut w = w0;
        while w < w1 {
            let s = sc[row + w];
            #[unroll]
            for i in 0..4usize {
                let r = rank(s.extract(i));
                if w * 4usize + i < n {
                    if r > prefix {
                        gt += 1u32;
                    } else if r == prefix {
                        eq += 1u32;
                    }
                }
            }
            w += 1usize;
        }
    }
    // how many of both the units before this one have, in one word: fewer than 2^12 are above the k-th best, and of the equals up to `MOST` a unit
    // are counted (more are never needed)
    let own = gt | (min(eq, 2048u32) << 12u32);
    a[u] = own;
    sync_cube();
    let mut s = 1usize;
    while s < 256usize {
        let mut v = a[u];
        if u >= s {
            v += a[u - s];
        }
        b[u] = v;
        sync_cube();
        a[u] = b[u];
        sync_cube();
        s = s * 2usize;
    }
    let before = a[u] - own;
    let before_gt = before & 4095u32;
    let before_eq = before >> 12u32;
    if on {
        let mut at = out + (before_gt + min(before_eq, rest)) as usize;
        let mut seen = before_eq;
        let mut w = w0;
        while w < w1 {
            let s = sc[row + w];
            #[unroll]
            for i in 0..4usize {
                let r = rank(s.extract(i));
                let c = w * 4usize + i;
                if c < n {
                    let mut take = r > prefix;
                    if r == prefix {
                        take = seen < rest;
                        seen += 1u32;
                    }
                    if take {
                        ids[at] = c as u32;
                        at += 1usize;
                    }
                }
            }
            w += 1usize;
        }
    }
}

/// How many cells token `t` attends to.
#[cube]
fn cells_of(pos: u32, t: usize, k: u32) -> usize {
    min(pos as usize + t + 1usize, k as usize)
}

/// Cube (x = 16 cells of a token's list, y = token), a unit a cell and head (heads side by side read the same key): `p[token][cell][head] = q . k / 16`.
#[cube(launch)]
fn dots_kernel(q: &[V4F], kc: &[V4F], ids: &[u32], p: &mut [f32], pos: u32, k: u32, #[comptime] listed: bool) {
    let u = UNIT_POS as usize;
    let h = u % 16usize;
    let t = CUBE_POS_Y as usize;
    let j = CUBE_POS_X as usize * 16usize + u / 16usize;
    if j < cells_of(pos, t, k) {
        let mut c = j;
        if listed {
            c = ids[t * k as usize + j] as usize;
        }
        let (kb, qb) = (c * 64usize, (t * 16usize + h) * 64usize);
        let mut s = V4F::new(0.0f32);
        for g in 0..8usize {
            #[unroll]
            for i in 0..8usize {
                let e = g * 8usize + i;
                s = fma(q[qb + e], kc[kb + e], s);
            }
        }
        p[(t * k as usize + j) * 16usize + h] = sum4(s) * 0.0625f32;
    }
}

/// Cube = token, 256 units: four heads a unit and every 64th cell. The softmax over a token's cells, a head at a time, in place.
#[cube(launch)]
fn soft_kernel(p: &mut [V4F], pos: u32, k: u32) {
    let mut sm = Shared::<[V4F]>::new_slice(256usize);
    let u = UNIT_POS as usize;
    let t = CUBE_POS_X as usize;
    let g = u % 4usize;
    let n = cells_of(pos, t, k);
    let b = t * k as usize * 4usize + g;
    let mut mine = Array::<V4F>::new(32usize);
    let mut top = V4F::new(-3.0e38f32);
    let mut j = u / 4usize;
    let mut i = 0usize;
    while j < n {
        let v = p[b + j * 4usize];
        mine[i] = v;
        top = max(top, v);
        j += 64usize;
        i += 1usize;
    }
    sm[u] = top;
    sync_cube();
    let mut s = 128usize;
    while s >= 4usize {
        if u < s {
            let o = sm[u + s];
            sm[u] = max(sm[u], o);
        }
        sync_cube();
        s = s / 2usize;
    }
    top = sm[g];
    sync_cube();
    let mut sum = V4F::new(0.0f32);
    let mut e = 0usize;
    while e < i {
        let v = Exp::exp(mine[e] - top);
        mine[e] = v;
        sum += v;
        e += 1usize;
    }
    sm[u] = sum;
    sync_cube();
    let mut s = 128usize;
    while s >= 4usize {
        if u < s {
            let o = sm[u + s];
            sm[u] = sm[u] + o;
        }
        sync_cube();
        s = s / 2usize;
    }
    let r = V4F::new(1.0f32) / sm[g];
    let mut j = u / 4usize;
    let mut e = 0usize;
    while e < i {
        p[b + j * 4usize] = mine[e] * r;
        j += 64usize;
        e += 1usize;
    }
}

/// Cube (x = four parts of a token's cells, y = token): a unit has four channels of all 16 heads and a part. `part[token][part][head][256]`.
#[cube(launch)]
fn sum_kernel(p: &[V4F], vc: &[V4F], ids: &[V4U], part: &mut [V4F], pos: u32, k: u32, #[comptime] listed: bool) {
    let u = UNIT_POS as usize;
    let d = u % 64usize;
    let t = CUBE_POS_Y as usize;
    let parts = CUBE_COUNT_X as usize * 4usize;
    let r = CUBE_POS_X as usize * 4usize + u / 64usize;
    let n = cells_of(pos, t, k);
    // a part's cells: a whole number of fours
    let per = n.div_ceil(parts * 4usize) * 4usize;
    let lo = r * per;
    let hi = min(lo + per, n);
    let zero = V4F::new(0.0f32);
    let mut acc = Array::<V4F>::new(16usize);
    #[unroll]
    for h in 0..16usize {
        acc[h] = zero;
    }
    let pb = t * k as usize * 4usize;
    let mut v = Array::<V4F>::new(4usize);
    let mut w = Array::<V4F>::new(16usize);
    let mut j = lo;
    while j < hi {
        if listed {
            let c = ids[(t * k as usize + j) / 4usize];
            #[unroll]
            for i in 0..4usize {
                // behind the last cell of the list anything may lie
                let x = select(j + i < n, c.extract(i), 0u32);
                v[i] = vc[x as usize * 64usize + d];
            }
        } else {
            #[unroll]
            for i in 0..4usize {
                // nothing was ever written behind the last cell
                let x = vc[min(j + i, n - 1usize) * 64usize + d];
                v[i] = x;
            }
        }
        #[unroll]
        for i in 0..4usize {
            #[unroll]
            for g in 0..4usize {
                let x = p[pb + (j + i) * 4usize + g];
                w[i * 4usize + g] = select(j + i < n, x, zero);
            }
        }
        #[unroll]
        for i in 0..4usize {
            #[unroll]
            for h in 0..16usize {
                acc[h] = fma(V4F::new(w[comptime!(i * 4usize + h / 4usize)].extract(comptime!(h % 4usize))), v[i], acc[h]);
            }
        }
        j += 4usize;
    }
    let o = (t * parts + r) * 1024usize + d;
    #[unroll]
    for h in 0..16usize {
        part[o + h * 64usize] = acc[h];
    }
}

/// The parts of a token's sums together: `out[token][head][256]`. Cube (x = 256 fours of the token's 1,024, y = token).
#[cube(launch)]
fn join_kernel(part: &[V4F], out: &mut [V4F], parts: u32) {
    let e = CUBE_POS_X as usize * 256usize + UNIT_POS as usize;
    let t = CUBE_POS_Y as usize;
    let b = t * parts as usize * 1024usize + e;
    let mut s = V4F::new(0.0f32);
    let mut i = 0usize;
    while i < parts as usize {
        #[unroll]
        for j in 0..4usize {
            s += part[b + (i + j) * 1024usize];
        }
        i += 4usize;
    }
    out[t * 1024usize + e] = s;
}

/// The sizes of an attention layer.
#[derive(Clone, Copy, Debug)]
pub struct MqaShape {
    pub heads: usize,
    pub head_dim: usize,
    pub idx_heads: usize,
    pub idx_dim: usize,
    pub top_k: usize,
    /// width of the layer's input
    pub n: usize,
    /// of the indexer's two norms
    pub eps: f32,
}

impl MqaShape {
    /// Whether the kernels are written for it.
    pub fn ok(&self) -> bool {
        (self.heads, self.head_dim, self.idx_heads, self.idx_dim) == (HEADS, HD, IH, ID) && self.top_k > 0 && self.top_k <= MOST && self.top_k % 4 == 0 && self.n % 256 == 0
    }
}

/// An attention layer on a card: the indexer's constants and the cells of the sequence being read.
pub struct Mqa {
    pub shape: MqaShape,
    /// the query norm's weight and bias (`n` each), the heads' weights (`4 x n`), the key norm's weight and bias (128 each)
    cst: Handle,
    pub kc: Handle,
    pub vc: Handle,
    pub ik: Handle,
    /// cells there is room for
    pub cap: usize,
}

/// Room for the steps between, for blocks of `block` tokens; the layers of a card take turns with it.
pub struct MqaRoom {
    block: usize,
    top_k: usize,
    cap: usize,
    q: Handle,
    /// the input of the indexer's query product (`[token][n]`), its output (`[token][512]`)
    pub ln: Handle,
    pub iq: Handle,
    iw: Handle,
    /// the indexer's scores (`[token][cells, whole fours]`) and its choice (`[token][top_k]`) of the last launch
    pub sc: Handle,
    pub ids: Handle,
    p: Handle,
    part: Handle,
}

macro_rules! b {
    ($h:expr, $n:expr) => {
        BufferArg::from_raw_parts($h.clone(), $n)
    };
}

fn at(x: usize, y: usize) -> CubeCount {
    CubeCount::Static(x as u32, y as u32, 1)
}

/// Cells to make room for when `need` are wanted: whole steps of 4,096, and at least half as many again as there were.
pub fn cells_for(need: usize, had: usize) -> usize {
    need.max(if had == 0 { 0 } else { had + had / 2 }).max(1).next_multiple_of(4096)
}

impl MqaRoom {
    pub fn new(g: &Gpu, s: &MqaShape, block: usize, cap: usize) -> Self {
        let z = |n: usize| g.client.empty(n * 4);
        // parts of the sum: 4 a token in a long block, 64 for a few
        let parts = (block * 4).max(block.min(FEW) * 64);
        MqaRoom { block, top_k: s.top_k, cap, q: z(block * Q), ln: z(block * s.n), iq: z(block * IH * ID), iw: z(block * IH), sc: z(block * cap), ids: z(block * s.top_k), p: z(block * s.top_k * HEADS), part: z(parts * Q) }
    }
    /// Bytes on the card.
    pub fn bytes(s: &MqaShape, block: usize, cap: usize) -> usize {
        4 * (block * (Q + s.n + IH * ID + IH + cap + s.top_k * (1 + HEADS)) + (block * 4).max(block.min(FEW) * 64) * Q)
    }
    /// Tokens a launch may have.
    pub fn block(&self) -> usize {
        self.block
    }
}

impl Mqa {
    /// `q_norm`, `q_norm_b`: `[n]`; `proj`: `[4][n]`; `k_norm`, `k_norm_b`: `[128]`.
    pub fn new(g: &Gpu, shape: MqaShape, [q_norm, q_norm_b, proj, k_norm, k_norm_b]: [&[f32]; 5], cap: usize) -> Result<Self, String> {
        let n = shape.n;
        if !shape.ok() || [q_norm.len(), q_norm_b.len(), proj.len(), k_norm.len(), k_norm_b.len()] != [n, n, IH * n, ID, ID] || cap == 0 || cap % 4 != 0 {
            return Err(format!("no attention kernels for {shape:?} with {cap} cells"));
        }
        let cst = g.upload_f32(&[q_norm, q_norm_b, proj, k_norm, k_norm_b].concat());
        let (kc, vc, ik) = Self::cells(g, cap);
        Ok(Mqa { shape, cst, kc, vc, ik, cap })
    }

    fn cells(g: &Gpu, cap: usize) -> (Handle, Handle, Handle) {
        let z = |n: usize| g.client.empty(cap * n * 4);
        (z(HD), z(HD), z(ID))
    }

    /// Bytes of a layer's cells.
    pub fn bytes(cap: usize) -> usize {
        4 * cap * CELL
    }

    /// Room for `cap` cells; what was there is gone.
    pub fn resize(&mut self, g: &Gpu, cap: usize) {
        (self.kc, self.vc, self.ik) = Self::cells(g, cap);
        self.cap = cap;
    }

    /// The cells of a sequence from its first on: keys, values, indexer keys.
    pub fn put(&self, g: &Gpu, k: &[f32], v: &[f32], ik: &[f32]) -> Result<(), String> {
        let n = k.len() / HD;
        if n > self.cap || k.len() != n * HD || v.len() != n * HD || ik.len() != n * ID {
            return Err(format!("{} keys, {} values, {} indexer keys for {} cells", k.len(), v.len(), ik.len(), self.cap));
        }
        if n > 0 {
            for (h, x) in [(&self.kc, k), (&self.vc, v), (&self.ik, ik)] {
                g.write_f32(&crate::store::first_bytes(h.clone(), x.len() * 4), x);
            }
        }
        Ok(())
    }

    /// `m` tokens of the sequence from position `pos` on: token `t` has its products (q, k, v, raw indexer key: `Q + CELL` floats) at
    /// `g_off + t * g_stride` of `grp` (the indexer key is replaced by the finished one) and the layer's input at `x_off + t * x_stride` of `x`.
    /// `ask` makes `room.iq = attn_q . room.ln` for `m` rows; it is called only when a token has more than `top_k` cells. `y[t][Q]`: the input of the
    /// output product.
    #[allow(clippy::too_many_arguments)]
    pub fn steps(&self, g: &Gpu, room: &MqaRoom, m: usize, pos: usize, (grp, grp_len, g_off, g_stride): (&Handle, usize, usize, usize), (x, x_len, x_off, x_stride): (&Handle, usize, usize, usize), ask: impl FnOnce(&Handle, &Handle), y: &Handle, y_len: usize) -> Result<(), String> {
        let s = &self.shape;
        let (n, k, c, end) = (s.n, s.top_k, &g.client, pos + m);
        if m == 0 || m > room.block || end > self.cap || end > room.cap && end > k || room.top_k != k {
            return Err(format!("attention of {m} tokens from {pos}: room for {} and {} cells", room.block, self.cap.min(room.cap)));
        }
        assert!(g_off + (m - 1) * g_stride + Q + CELL <= grp_len && x_off + (m - 1) * x_stride + n <= x_len && m * Q <= y_len);
        let cst = 2 * n + IH * n + 2 * ID;
        let (qs, ps) = (room.block * Q, room.block * k * HEADS);
        unsafe {
            keep_kernel::launch(c, at(m, 1), CubeDim::new_1d(128), b!(grp, grp_len), b!(room.q, qs), b!(self.kc, self.cap * HD), b!(self.vc, self.cap * HD), b!(self.ik, self.cap * ID), b!(self.cst, cst), g_off as u32, g_stride as u32, pos as u32, (2 * n + IH * n) as u32, s.eps);
        }
        g.tr("nc_mqa_keep", m);
        let listed = end > k;
        // a row of scores: whole fours
        let row = end.next_multiple_of(4);
        if listed {
            unsafe {
                ask_kernel::launch(c, at(m, 1), CubeDim::new_1d(256), b!(x, x_len), b!(self.cst, cst), b!(room.ln, room.block * n), b!(room.iw, room.block * IH), n as u32, x_off as u32, x_stride as u32, (2 * n) as u32, s.eps, 1.0 / ((ID * IH) as f32).sqrt());
            }
            g.tr("nc_mqa_ask", m);
            ask(&room.ln, &room.iq);
            let tt = if m >= 16 { 16 } else { 1 };
            unsafe {
                score_kernel::launch(c, at(end.div_ceil(256 / tt), m.div_ceil(tt)), CubeDim::new_1d(256), b!(room.iq, room.block * IH * ID / 4), b!(room.iw, room.block), b!(self.ik, self.cap * ID / 4), b!(room.sc, room.block * room.cap), m as u32, pos as u32, row as u32, tt);
            }
            g.tr("nc_mqa_score", m * end);
            unsafe {
                pick_kernel::launch(c, at(m, 1), CubeDim::new_1d(256), b!(room.sc, room.block * room.cap / 4), b!(room.ids, room.block * k), pos as u32, row as u32, k as u32);
            }
            g.tr("nc_mqa_pick", m * end);
        }
        let most = end.min(k);
        // with few tokens the sum's cubes have 128 cells each
        let wide = if m <= FEW { most.div_ceil(128) } else { 1 };
        let parts = wide * 4;
        let part_len = (room.block * 4).max(room.block.min(FEW) * 64) * Q / 4;
        unsafe {
            dots_kernel::launch(c, at(most.div_ceil(16), m), CubeDim::new_1d(256), b!(room.q, qs / 4), b!(self.kc, self.cap * HD / 4), b!(room.ids, room.block * k), b!(room.p, ps), pos as u32, k as u32, listed);
            g.tr("nc_mqa_dots", m * most);
            soft_kernel::launch(c, at(m, 1), CubeDim::new_1d(256), b!(room.p, ps / 4), pos as u32, k as u32);
            g.tr("nc_mqa_soft", m * most);
            sum_kernel::launch(c, at(wide, m), CubeDim::new_1d(256), b!(room.p, ps / 4), b!(self.vc, self.cap * HD / 4), b!(room.ids, room.block * k / 4), b!(room.part, part_len), pos as u32, k as u32, listed);
            g.tr("nc_mqa_sum", m * most);
            join_kernel::launch(c, at(4, m), CubeDim::new_1d(256), b!(room.part, part_len), b!(y, y_len / 4), parts as u32);
            g.tr("nc_mqa_join", m * parts);
        }
        Ok(())
    }
}

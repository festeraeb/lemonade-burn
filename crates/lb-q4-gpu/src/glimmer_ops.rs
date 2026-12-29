//! Device ops of muse-glimmer for `m` consecutive tokens (1 while writing, a batch while a prompt is read). Buffers are token-major. Each op does
//! what one step of the CPU reference crate `lb-glimmer` (`math.rs`) does; `glimmer-ops` in that crate compares the two on a card.
//!
//! The projections of a token lie in one row `[q | gate | k | v]` ([`Proj`]). Keys and values of every position stay in two lists a layer,
//! `[key/value head][n_ctx][128]` as f16 pairs, the format llama.cpp's cache has too: nothing is overwritten, a sliding-window layer reads only
//! the last `window` of them, and a conversation can be cut back to any earlier token.
//!
//! No running maximum in the softmax: queries and keys are normed per head, so `|q . k| / sqrt(128)` cannot pass [`score_bound`] (43.8 for Muse
//! Glimmer 1.5), and `exp` of that and a sum of a million of them are ordinary f32 numbers. `sum(exp(s) v) / sum(exp(s))` is then the softmax's
//! weighted sum as it stands. The model is refused where the bound would not hold.

use crate::qsa_half::pair;
use crate::qwen_ops::sigmoid_f;
use crate::store::Gpu;
use cubecl::prelude::*;
use cubecl::server::Handle;

type V4F = Vector<f32, Const<4>>;
type V4U = Vector<u32, Const<4>>;
type V2H = Vector<half::f16, Const<2>>;
type V2F = Vector<f32, Const<2>>;

/// Values a head; the kernels are written for it.
pub const HD: usize = 128;
/// Query heads that share a key/value head; the kernels are written for it.
pub const GROUP: usize = 16;
/// `1 / sqrt(128)`
const SCALE: f32 = 0.088_388_35;
/// Keys a cube of [`one_kernel`] takes.
const KT: usize = 128;
/// Floats a cube of [`one_kernel`] leaves behind: `[16][128]` value sums, then 16 weight sums.
const PART: usize = GROUP * HD + GROUP;
/// The largest [`score_bound`] the attention kernels are right for: `exp(75) * 1e5 keys` is still a finite f32.
pub const MAX_BOUND: f32 = 75.0;

/// `max |q . k| / sqrt(128)` over all queries and keys normed with these weights (a rotation keeps lengths).
pub fn score_bound(q_norm: &[f32], k_norm: &[f32]) -> f32 {
    let m = |w: &[f32]| w.iter().fold(0f32, |a, v| a.max(v.abs()));
    (HD as f32).sqrt() * m(q_norm) * m(k_norm)
}

/// Sum over the 128 units of a cube; every unit gets the total.
#[cube]
fn sum128(sm: &mut Shared<[f32]>, v: f32) -> f32 {
    let u = UNIT_POS as usize;
    sm[u] = v;
    sync_cube();
    let mut s = 64usize;
    while s > 0usize {
        if u < s {
            sm[u] += sm[u + s];
        }
        sync_cube();
        s = s / 2usize;
    }
    let r = sm[0usize];
    sync_cube();
    r
}

/// The two f16 of a word as f32.
#[cube]
fn two(w: u32) -> V2F {
    V2F::cast_from(V2H::reinterpret(w))
}

/// Half `odd` of a word.
#[cube]
fn half_of(w: u32, odd: bool) -> f32 {
    let f = two(w);
    select(odd, f.extract(1usize), f.extract(0usize))
}

#[cube]
fn four(a: u32, b: u32) -> V4F {
    let (x, y) = (two(a), two(b));
    let mut v = V4F::new(x.extract(0usize));
    v.insert(1usize, x.extract(1usize));
    v.insert(2usize, y.extract(0usize));
    v.insert(3usize, y.extract(1usize));
    v
}

#[cube]
fn sum4(v: V4F) -> f32 {
    (v.extract(0usize) + v.extract(1usize)) + (v.extract(2usize) + v.extract(3usize))
}

/// `math::norm_heads` and `math::rope`, and the store. Cube (x = head, y = token), a unit a value: heads `0 .. nh` are queries (written back in
/// place), the ones after them keys (into the list at `pos + token`, with the values of the same head as they are). `w` = `[q_norm | k_norm]`;
/// `rope[position][64][cos, sin]`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn qk_kernel(p: &mut [f32], w: &[f32], rope: &[f32], kc: &mut [u32], vc: &mut [u32], nh: u32, k_off: u32, v_off: u32, stride: u32, pos: u32, cap: u32, eps: f32, #[comptime] turn: bool) {
    let mut sm = Shared::<[f32]>::new_slice(128usize);
    let u = UNIT_POS as usize;
    let h = CUBE_POS_X as usize;
    let t = CUBE_POS_Y as usize;
    let row = t * stride as usize;
    let key = h >= nh as usize;
    let mut kh = 0usize;
    let mut at = row + h * 128usize + u;
    let mut wi = u;
    if key {
        kh = h - nh as usize;
        at = row + k_off as usize + kh * 128usize + u;
        wi = 128usize + u;
    }
    let y = p[at];
    let r = 1.0f32 / Sqrt::sqrt(sum128(&mut sm, y * y) / 128.0f32 + eps);
    let mut z = y * r * w[wi];
    let here = pos as usize + t;
    if turn {
        sm[u] = z;
        sync_cube();
        let odd = u % 2usize;
        let other = sm[u + 1usize - 2usize * odd];
        let b = here * 128usize + u - odd;
        let c = rope[b];
        let s = rope[b + 1usize];
        z = select(odd == 1usize, other * s + z * c, z * c - other * s);
        sync_cube();
    }
    sm[u] = z;
    sync_cube();
    if key {
        if u < 64usize {
            let o = (kh * cap as usize + here) * 64usize + u;
            kc[o] = u32::reinterpret(pair(sm[2usize * u], sm[2usize * u + 1usize]));
            let v = row + v_off as usize + kh * 128usize + 2usize * u;
            vc[o] = u32::reinterpret(pair(p[v], p[v + 1usize]));
        }
    } else {
        p[at] = z;
    }
}

/// `math::attend` for one token, first half: cube (x = 128 keys from `lo + 128 x` on, y = key/value head) for the 16 query heads that read it.
/// First a unit is a key, then a channel. Leaves [`PART`] floats: the sums of `exp(score) * value` and of `exp(score)`.
#[cube(launch_unchecked)]
fn one_kernel(p: &[V4F], kc: &[V4U], vc: &[u32], part: &mut [f32], lo: u32, hi: u32, cap: u32) {
    let mut qs = Shared::<[V4F]>::new_slice(512usize); // [head][32]
    let mut ws = Shared::<[V4F]>::new_slice(512usize); // [key][4]: four heads each
    let u = UNIT_POS as usize;
    let kh = CUBE_POS_Y as usize;
    let first = lo as usize + CUBE_POS_X as usize * 128usize;
    let mut n = hi as usize - first;
    if n > 128usize {
        n = 128usize;
    }
    #[unroll]
    for j in 0..4usize {
        let i = u + 128usize * j;
        qs[i] = p[kh * 512usize + i];
    }
    sync_cube();
    let here = u < n;
    let zero = V4F::new(0.0f32);
    let mut s = Array::<V4F>::new(16usize);
    #[unroll]
    for h in 0..16usize {
        s[h] = zero;
    }
    if here {
        let kb = (kh * cap as usize + first + u) * 16usize;
        let mut k = Array::<V4U>::new(4usize);
        #[unroll]
        for g in 0..4usize {
            #[unroll]
            for i in 0..4usize {
                k[i] = kc[kb + g * 4usize + i];
            }
            #[unroll]
            for i in 0..4usize {
                let w = k[i];
                let a = four(w.extract(0usize), w.extract(1usize));
                let b = four(w.extract(2usize), w.extract(3usize));
                let c = comptime!((g * 4usize + i) * 2usize);
                #[unroll]
                for h in 0..16usize {
                    s[h] = fma(qs[h * 32usize + c], a, s[h]);
                    s[h] = fma(qs[h * 32usize + c + 1usize], b, s[h]);
                }
            }
        }
    }
    #[unroll]
    for j in 0..4usize {
        let mut w = zero;
        if here {
            #[unroll]
            for i in 0..4usize {
                w.insert(i, Exp::exp(sum4(s[j * 4usize + i]) * SCALE));
            }
        }
        ws[u * 4usize + j] = w;
    }
    sync_cube();
    let mut acc = Array::<V4F>::new(4usize);
    #[unroll]
    for j in 0..4usize {
        acc[j] = zero;
    }
    let vb = (kh * cap as usize + first) * 64usize + u / 2usize;
    let odd = u % 2usize == 1usize;
    let last = n - 1usize;
    let mut val = Array::<u32>::new(4usize);
    let mut i = 0usize;
    while i < n {
        // four reads under way at a time; the weights of keys past the last are zero
        #[unroll]
        for c in 0..4usize {
            val[c] = vc[vb + min(i + c, last) * 64usize];
        }
        #[unroll]
        for c in 0..4usize {
            let v = V4F::new(half_of(val[c], odd));
            #[unroll]
            for j in 0..4usize {
                acc[j] = fma(ws[(i + c) * 4usize + j], v, acc[j]);
            }
        }
        i += 4usize;
    }
    sync_cube();
    let mut st = 64usize;
    while st > 0usize {
        if u < st {
            #[unroll]
            for j in 0..4usize {
                let o = ws[(u + st) * 4usize + j];
                ws[u * 4usize + j] = ws[u * 4usize + j] + o;
            }
        }
        sync_cube();
        st = st / 2usize;
    }
    let b = (kh * CUBE_COUNT_X as usize + CUBE_POS_X as usize) * comptime!(PART);
    #[unroll]
    for h in 0..16usize {
        part[b + h * 128usize + u] = acc[h / 4usize].extract(comptime!(h % 4usize));
    }
    if u < 4usize {
        let d = ws[u];
        #[unroll]
        for i in 0..4usize {
            part[b + 2048usize + u * 4usize + i] = d.extract(i);
        }
    }
}

/// Second half: the parts together, times the sigmoid of the gate. Cube = query head, unit = channel.
#[cube(launch_unchecked)]
fn join_kernel(part: &[f32], p: &[f32], out: &mut [f32], tiles: u32, g_off: u32) {
    let h = CUBE_POS_X as usize;
    let u = UNIT_POS as usize;
    let b = h / 16usize * tiles as usize;
    let g = h % 16usize;
    let mut a = 0.0f32;
    let mut d = 0.0f32;
    for x in 0..tiles as usize {
        let o = (b + x) * comptime!(PART);
        a += part[o + g * 128usize + u];
        d += part[o + 2048usize + g];
    }
    let i = h * 128usize + u;
    out[i] = a / d * sigmoid_f(p[g_off as usize + i]);
}

/// `math::attend` and the gate for a batch: cube (x = query head, y = 32 tokens), 64 keys at a time. A unit has 4 tokens x 4 keys of the scores,
/// 32 channels a step; then, a unit a channel, the values are added up for all 32 tokens.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn rows_kernel(p: &[f32], kc: &[u32], vc: &[u32], out: &mut [f32], m: u32, pos: u32, cap: u32, window: u32, stride: u32, g_off: u32, nh: u32) {
    let mut qs = Shared::<[V4F]>::new_slice(1024usize); // [channel][8]: four tokens each
    let mut ks = Shared::<[V4F]>::new_slice(512usize); // keys [channel of 32][16], then weights [key][8]
    let u = UNIT_POS as usize;
    let tx = u % 16usize;
    let ty = u / 16usize;
    let h = CUBE_POS_X as usize;
    let t0 = CUBE_POS_Y as usize * 32usize;
    let mut nt = m as usize - t0;
    if nt > 32usize {
        nt = 32usize;
    }
    let p0 = pos as usize + t0;
    let hi = p0 + nt;
    let win = window as usize;
    let mut lo = 0usize;
    if p0 + 1usize > win {
        lo = p0 + 1usize - win;
    }
    let zero = V4F::new(0.0f32);
    let qb = t0 * stride as usize + h * 128usize + u;
    #[unroll]
    for b in 0..8usize {
        let mut v = zero;
        #[unroll]
        for i in 0..4usize {
            let t = comptime!(b * 4usize + i);
            if t < nt {
                v.insert(i, p[qb + t * stride as usize]);
            }
        }
        qs[u * 8usize + b] = v;
    }
    let mut acc = Array::<V4F>::new(8usize);
    #[unroll]
    for b in 0..8usize {
        acc[b] = zero;
    }
    let mut den = zero;
    let kv0 = (h / 16usize) * cap as usize;
    let last = hi - 1usize;
    let odd = u % 2usize == 1usize;
    let mut k0 = lo;
    while k0 < hi {
        let mut s = Array::<V4F>::new(4usize);
        #[unroll]
        for j in 0..4usize {
            s[j] = zero;
        }
        for slab in 0..4usize {
            #[unroll]
            for q in 0..2usize {
                let kb = ty + 8usize * q;
                let mut a = zero;
                let mut b = zero;
                #[unroll]
                for i in 0..4usize {
                    let key = min(k0 + 4usize * kb + i, last);
                    let f = two(kc[(kv0 + key) * 64usize + slab * 16usize + tx]);
                    a.insert(i, f.extract(0usize));
                    b.insert(i, f.extract(1usize));
                }
                ks[tx * 32usize + kb] = a;
                ks[tx * 32usize + 16usize + kb] = b;
            }
            sync_cube();
            let qo = slab * 256usize + ty;
            #[unroll]
            for c in 0..32usize {
                let a = qs[qo + c * 8usize];
                let b = ks[c * 16usize + tx];
                #[unroll]
                for j in 0..4usize {
                    s[j] = fma(a, V4F::new(b.extract(j)), s[j]);
                }
            }
            sync_cube();
        }
        #[unroll]
        for j in 0..4usize {
            let key = k0 + 4usize * tx + j;
            let mut w = zero;
            #[unroll]
            for i in 0..4usize {
                let t = ty * 4usize + i;
                let me = p0 + t;
                if t < nt && key <= me && me - key < win {
                    w.insert(i, Exp::exp(s[j].extract(i) * SCALE));
                }
            }
            den += w;
            ks[(4usize * tx + j) * 8usize + ty] = w;
        }
        sync_cube();
        let vb = kv0 * 64usize + u / 2usize;
        let mut val = Array::<u32>::new(4usize);
        for g in 0..16usize {
            let i = g * 4usize;
            #[unroll]
            for c in 0..4usize {
                val[c] = vc[vb + min(k0 + i + c, last) * 64usize];
            }
            #[unroll]
            for c in 0..4usize {
                let v = V4F::new(half_of(val[c], odd));
                #[unroll]
                for b in 0..8usize {
                    acc[b] = fma(ks[(i + c) * 8usize + b], v, acc[b]);
                }
            }
        }
        sync_cube();
        k0 += 64usize;
    }
    ks[u] = den;
    sync_cube();
    if tx == 0usize {
        let mut d = den;
        #[unroll]
        for x in 1..16usize {
            d += ks[u + x];
        }
        ks[128usize + ty] = d;
    }
    sync_cube();
    let gb = t0 * stride as usize + g_off as usize + h * 128usize + u;
    let ob = (t0 * nh as usize + h) * 128usize + u;
    #[unroll]
    for b in 0..8usize {
        let r = acc[b] / ks[128usize + b];
        #[unroll]
        for i in 0..4usize {
            let t = comptime!(b * 4usize + i);
            if t < nt {
                out[ob + t * nh as usize * 128usize] = r.extract(i) * sigmoid_f(p[gb + t * stride as usize]);
            }
        }
    }
}

/// The end of a block and the beginning of the next: `x[t] += rms(d[t], eps1) * w1`, then with `pre` `a[t] = rms(x[t], eps2) * w2`. `d[t]` comes in
/// `parts` rows to be added up. Cube = token, 128 units, `per` fours a unit.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn post_kernel(x: &mut [V4F], d: &[V4F], w1: &[V4F], w2: &[V4F], a: &mut [V4F], eps1: f32, eps2: f32, #[comptime] per: usize, #[comptime] parts: usize, #[comptime] pre: bool) {
    let mut sm = Shared::<[f32]>::new_slice(128usize);
    let u = UNIT_POS as usize;
    let n4 = comptime!(per * 128usize);
    let xb = CUBE_POS_X as usize * n4 + u;
    let db = CUBE_POS_X as usize * n4 * parts + u;
    let mut v = Array::<V4F>::new(per);
    let mut ss = V4F::new(0.0f32);
    #[unroll]
    for i in 0..per {
        let mut y = d[db + i * 128usize];
        #[unroll]
        for b in 1..parts {
            y += d[db + i * 128usize + b * n4];
        }
        v[i] = y;
        ss = fma(y, y, ss);
    }
    let inv = comptime!(1.0f32 / (per as f32 * 512.0));
    let r = 1.0f32 / Sqrt::sqrt(sum128(&mut sm, sum4(ss)) * inv + eps1);
    let mut s2 = V4F::new(0.0f32);
    #[unroll]
    for i in 0..per {
        let o = i * 128usize;
        let y = x[xb + o] + v[i] * V4F::new(r) * w1[u + o];
        x[xb + o] = y;
        v[i] = y;
        s2 = fma(y, y, s2);
    }
    if pre {
        let r = 1.0f32 / Sqrt::sqrt(sum128(&mut sm, sum4(s2)) * inv + eps2);
        #[unroll]
        for i in 0..per {
            let o = i * 128usize;
            a[xb + o] = v[i] * V4F::new(r) * w2[u + o];
        }
    }
}

/// `h[t][i] = silu(gu[t][i]) * gu[t][f + i] * scale`, `gu[m][2 f]`; `f4 = f / 4`.
#[cube(launch_unchecked)]
fn glu_kernel(gu: &[V4F], h: &mut [V4F], f4: u32, n: u32, scale: f32) {
    let i = ABSOLUTE_POS;
    if i < n as usize {
        let f = f4 as usize;
        let o = i / f * f + i;
        let g = gu[o];
        let one = V4F::new(1.0f32);
        h[i] = g / (one + Exp::exp(-g)) * gu[o + f] * V4F::new(scale);
    }
}

/// `[largest |x|, sum of squares]` of `n` floats, for checks.
#[cube(launch)]
fn peak_kernel(x: &[f32], out: &mut [f32], n: u32) {
    let mut sm = Shared::<[f32]>::new_slice(128usize);
    let u = UNIT_POS as usize;
    let mut b = 0.0f32;
    let mut i = u;
    while i < n as usize {
        let v = Abs::abs(x[i]);
        if v > b {
            b = v;
        }
        i += 128usize;
    }
    sm[u] = b;
    sync_cube();
    let mut st = 64usize;
    while st > 0usize {
        if u < st {
            sm[u] = max(sm[u], sm[u + st]);
        }
        sync_cube();
        st = st / 2usize;
    }
    if u == 0usize {
        out[0usize] = sm[0usize];
    }
}

/// Where the parts of a projection row lie, in floats: `[q | gate | k | v]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Proj {
    pub nh: usize,
    pub nkv: usize,
}

impl Proj {
    pub fn q(&self) -> usize {
        self.nh * HD
    }
    pub fn gate(&self) -> usize {
        self.q()
    }
    pub fn k(&self) -> usize {
        2 * self.q()
    }
    pub fn v(&self) -> usize {
        self.k() + self.nkv * HD
    }
    /// Floats a row.
    pub fn width(&self) -> usize {
        self.v() + self.nkv * HD
    }
}

/// Floats [`Gpu::gl_attend`] needs in `part` for a context of `n_ctx`.
pub fn part_len(nkv: usize, n_ctx: usize) -> usize {
    nkv * n_ctx.div_ceil(KT) * PART
}

/// Bytes of the keys (the values take as many) of one layer.
pub fn list_bytes(nkv: usize, n_ctx: usize) -> usize {
    nkv * n_ctx * HD * 2
}

macro_rules! b {
    ($h:expr, $n:expr) => {
        BufferArg::from_raw_parts($h.clone(), $n)
    };
}

#[allow(clippy::too_many_arguments)]
impl Gpu {
    /// Norm and rotation (`turn`) of the queries and keys of `m` tokens from position `pos` in the rows of `p`; keys and values into the lists of
    /// `cap` positions. `rope` = `[rope_rows][64][2]`.
    pub fn gl_qk(&self, p: &Handle, g: Proj, w: &Handle, rope: &Handle, rope_rows: usize, kc: &Handle, vc: &Handle, (pos, m, cap): (usize, usize, usize), eps: f32, turn: bool) {
        assert!(m > 0 && pos + m <= cap && pos + m <= rope_rows, "gl_qk: {m} tokens at {pos} of {cap}");
        let n = g.nkv * cap * HD / 2;
        unsafe {
            qk_kernel::launch_unchecked(&self.client, CubeCount::Static((g.nh + g.nkv) as u32, m as u32, 1), CubeDim::new_1d(HD as u32), b!(p, m * g.width()), b!(w, 2 * HD), b!(rope, rope_rows * HD), b!(kc, n), b!(vc, n), g.nh as u32, g.k() as u32, g.v() as u32, g.width() as u32, pos as u32, cap as u32, eps, turn);
        }
        self.tr("gl_qk", m);
    }

    /// What the heads of `m` tokens from position `pos` read, times the sigmoid of their gate: `out[m][nh * 128]`. Their own keys and values are in
    /// the lists already. `window`: how many positions back a token sees, itself counted. `part`: [`part_len`] floats.
    pub fn gl_attend(&self, p: &Handle, g: Proj, kc: &Handle, vc: &Handle, part: &Handle, part_floats: usize, out: &Handle, (pos, m, cap): (usize, usize, usize), window: usize) {
        assert!(g.nh == g.nkv * GROUP, "gl_attend: {} heads over {}", g.nh, g.nkv);
        assert!(m > 0 && pos + m <= cap && window > 0, "gl_attend: {m} tokens at {pos} of {cap}");
        let words = g.nkv * cap * HD / 2;
        if m == 1 {
            let hi = pos + 1;
            let lo = hi.saturating_sub(window);
            let tiles = (hi - lo).div_ceil(KT);
            let pl = g.nkv * tiles * PART;
            assert!(pl <= part_floats);
            unsafe {
                one_kernel::launch_unchecked(&self.client, CubeCount::Static(tiles as u32, g.nkv as u32, 1), CubeDim::new_1d(128), b!(p, g.q() / 4), b!(kc, words / 4), b!(vc, words), b!(part, pl), lo as u32, hi as u32, cap as u32);
                self.tr("gl_one", hi - lo);
                join_kernel::launch_unchecked(&self.client, CubeCount::Static(g.nh as u32, 1, 1), CubeDim::new_1d(HD as u32), b!(part, pl), b!(p, g.width()), b!(out, g.q()), tiles as u32, g.gate() as u32);
            }
            self.tr("gl_join", tiles);
        } else {
            let window = window.min(cap + 1);
            unsafe {
                rows_kernel::launch_unchecked(&self.client, CubeCount::Static(g.nh as u32, m.div_ceil(32) as u32, 1), CubeDim::new_1d(128), b!(p, m * g.width()), b!(kc, words), b!(vc, words), b!(out, m * g.q()), m as u32, pos as u32, cap as u32, window as u32, g.width() as u32, g.gate() as u32, g.nh as u32);
            }
            self.tr("gl_rows", m);
        }
    }

    /// `x[t] += rms(sum of the parts rows of d[t], eps.0) * w1`; with `next = Some((w2, a))` also `a[t] = rms(x[t], eps.1) * w2`. `n` values a row.
    pub fn gl_post(&self, x: &Handle, d: &Handle, parts: usize, w1: &Handle, next: Option<(&Handle, &Handle)>, m: usize, n: usize, eps: (f32, f32)) {
        assert!(n % 512 == 0 && m > 0 && parts > 0, "gl_post: rows of {n}");
        let (w2, a) = next.unwrap_or((w1, d));
        let al = if next.is_some() { m * n / 4 } else { 1 };
        unsafe {
            post_kernel::launch_unchecked(&self.client, CubeCount::Static(m as u32, 1, 1), CubeDim::new_1d(128), b!(x, m * n / 4), b!(d, m * parts * n / 4), b!(w1, n / 4), b!(w2, n / 4), b!(a, al), eps.0, eps.1, n / 512, parts, next.is_some());
        }
        self.tr("gl_post", m);
    }

    /// `h[m][f] = silu(gu[t][..f]) * gu[t][f..] * scale`.
    pub fn gl_glu(&self, gu: &Handle, h: &Handle, m: usize, f: usize, scale: f32) {
        assert!(f % 4 == 0);
        let n = m * f / 4;
        unsafe {
            glu_kernel::launch_unchecked(&self.client, crate::cube_count(n, 256), CubeDim::new_1d(256), b!(gu, 2 * n), b!(h, n), (f / 4) as u32, n as u32, scale);
        }
        self.tr("gl_glu", m);
    }

    /// The largest `|x|` of `n` floats (reads the card back: for checks).
    pub fn gl_peak(&self, x: &Handle, n: usize) -> Result<f32, String> {
        let out = self.upload_f32(&[0.0]);
        unsafe {
            peak_kernel::launch(&self.client, CubeCount::Static(1, 1, 1), CubeDim::new_1d(128), b!(x, n), b!(out, 1), n as u32);
        }
        Ok(self.read_all(vec![(out, 1)])?[0][0])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_projection_row_is_q_gate_k_v() {
        let g = Proj { nh: 32, nkv: 2 };
        assert_eq!((g.q(), g.gate(), g.k(), g.v(), g.width()), (4096, 4096, 8192, 8448, 8704));
    }

    #[test]
    fn the_bound_is_reached_by_a_query_and_a_key_that_point_the_same_way_and_never_passed() {
        let (qn, kn) = (vec![3.87f32; HD], vec![1.0f32; HD]);
        let b = score_bound(&qn, &kn);
        assert!((b - 43.784).abs() < 0.01, "{b}");
        // rms-normed: every value 1, times the weights
        let s: f32 = qn.iter().zip(&kn).map(|(a, b)| a * b).sum::<f32>() / (HD as f32).sqrt();
        assert!((s - b).abs() < 1e-3);
        assert!(b < MAX_BOUND);
        assert!((MAX_BOUND.exp() * 1.0e5).is_finite());
    }

    #[test]
    fn the_work_space_of_one_token_covers_every_key() {
        assert_eq!(part_len(2, 16384), 2 * 128 * 2064);
        assert_eq!(part_len(2, 1), 2 * 2064);
        assert_eq!(list_bytes(2, 16384), 8 << 20);
    }
}

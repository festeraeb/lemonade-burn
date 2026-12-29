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
/// Keys a cube of [`tile_kernel`] takes.
const KT: usize = 128;
/// Up to this many tokens read the keys tile by tile, all of them at the same time; more go through [`rows_kernel`], a head a cube, whose work is
/// that of 32 tokens for any number up to that.
const FEW: usize = 16;

/// Floats a cube of [`tile_kernel`] leaves behind for `4 fours` heads: their 128 value sums each, then their weight sums.
const fn part_of(fours: usize) -> usize {
    4 * fours * (HD + 1)
}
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

/// `math::attend` for few tokens, first half: cube (x = 128 keys from the token's first on, y = key/value head, z = token) for the `4 fours` query
/// heads that read it. First a unit is a key, then a channel. Leaves [`part_of`] floats: the sums of `exp(score) * value` and of `exp(score)`. A
/// token sees the `window` positions back from it, itself counted, up to itself or, with `end` > 0, all up to there (the draft model's block).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn tile_kernel(p: &[V4F], kc: &[V4U], vc: &[u32], part: &mut [f32], t0: u32, pos: u32, end: u32, window: u32, cap: u32, stride4: u32, #[comptime] fours: usize) {
    let mut qs = Shared::<[V4F]>::new_slice(comptime!(128usize * fours)); // [head][32]
    let mut ws = Shared::<[V4F]>::new_slice(comptime!(128usize * fours)); // [key][fours]: four heads each
    let u = UNIT_POS as usize;
    let kh = CUBE_POS_Y as usize;
    let t = (t0 + CUBE_POS_Z) as usize;
    let me = pos as usize + t;
    let win = window as usize;
    let mut lo = 0usize;
    if me + 1usize > win {
        lo = me + 1usize - win;
    }
    let mut hi = me + 1usize;
    if end > 0u32 {
        hi = end as usize;
    }
    // the tokens before the last one can have a cube less: this one then has no key
    let first = lo + CUBE_POS_X as usize * 128usize;
    let mut n = 0usize;
    if first < hi {
        n = min(hi - first, 128usize);
    }
    let qb = t * stride4 as usize + kh * comptime!(128usize * fours) + u;
    #[unroll]
    for j in 0..fours {
        let i = comptime!(128usize * j);
        qs[u + i] = p[qb + i];
    }
    sync_cube();
    let here = u < n;
    let zero = V4F::new(0.0f32);
    let mut s = Array::<V4F>::new(comptime!(4usize * fours));
    #[unroll]
    for h in 0..comptime!(4usize * fours) {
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
                for h in 0..comptime!(4usize * fours) {
                    s[h] = fma(qs[h * 32usize + c], a, s[h]);
                    s[h] = fma(qs[h * 32usize + c + 1usize], b, s[h]);
                }
            }
        }
    }
    #[unroll]
    for j in 0..fours {
        let mut w = zero;
        if here {
            #[unroll]
            for i in 0..4usize {
                w.insert(i, Exp::exp(sum4(s[j * 4usize + i]) * SCALE));
            }
        }
        ws[u * fours + j] = w;
    }
    sync_cube();
    let mut acc = Array::<V4F>::new(fours);
    #[unroll]
    for j in 0..fours {
        acc[j] = zero;
    }
    let vb = (kh * cap as usize + first) * 64usize + u / 2usize;
    let odd = u % 2usize == 1usize;
    let last = max(n, 1usize) - 1usize;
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
            for j in 0..fours {
                acc[j] = fma(ws[(i + c) * fours + j], v, acc[j]);
            }
        }
        i += 4usize;
    }
    sync_cube();
    let mut st = 64usize;
    while st > 0usize {
        if u < st {
            #[unroll]
            for j in 0..fours {
                let o = ws[(u + st) * fours + j];
                ws[u * fours + j] = ws[u * fours + j] + o;
            }
        }
        sync_cube();
        st = st / 2usize;
    }
    let b = ((CUBE_POS_Z * CUBE_COUNT_Y + CUBE_POS_Y) * CUBE_COUNT_X + CUBE_POS_X) as usize * comptime!(part_of(fours));
    #[unroll]
    for h in 0..comptime!(4usize * fours) {
        part[b + h * 128usize + u] = acc[h / 4usize].extract(comptime!(h % 4usize));
    }
    if u < fours {
        let d = ws[u];
        #[unroll]
        for i in 0..4usize {
            part[b + comptime!(512usize * fours) + u * 4usize + i] = d.extract(i);
        }
    }
}

/// Second half: the parts together, with `gated` times the sigmoid of the gate. Cube (x = query head, y = token), unit = channel.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn join_kernel(part: &[f32], p: &[f32], out: &mut [f32], t0: u32, tiles: u32, nkv: u32, stride: u32, g_off: u32, #[comptime] fours: usize, #[comptime] gated: bool) {
    let h = CUBE_POS_X as usize;
    let z = CUBE_POS_Y as usize;
    let t = t0 as usize + z;
    let u = UNIT_POS as usize;
    let b = (z * nkv as usize + h / comptime!(4usize * fours)) * tiles as usize;
    let g = h % comptime!(4usize * fours);
    let mut a = 0.0f32;
    let mut d = 0.0f32;
    for x in 0..tiles as usize {
        let o = (b + x) * comptime!(part_of(fours));
        a += part[o + g * 128usize + u];
        d += part[o + comptime!(512usize * fours) + g];
    }
    let i = h * 128usize + u;
    let mut y = a / d;
    if gated {
        y = y * sigmoid_f(p[t * stride as usize + g_off as usize + i]);
    }
    out[t * CUBE_COUNT_X as usize * 128usize + i] = y;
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

/// The end of a block and the beginning of the next: `x[t] += rms(d[t], eps1) * w1` (`set`: `=`), then with `pre` `a[t] = rms(x[t], eps2) * w2`. `d[t]`
/// comes in `parts` rows to be added up. Cube = token, 128 units, `per` fours a unit.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn post_kernel(x: &mut [V4F], d: &[V4F], w1: &[V4F], w2: &[V4F], a: &mut [V4F], eps1: f32, eps2: f32, #[comptime] per: usize, #[comptime] parts: usize, #[comptime] pre: bool, #[comptime] set: bool) {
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
        let mut y = v[i] * V4F::new(r) * w1[u + o];
        if !set {
            y += x[xb + o];
        }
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

/// The draft model's convolution over a block of tokens: `y[t][c] = scale * sum over tap 0, 1 of (base[side][tap][c] + dy[t][side][tap][c / 16]) *
/// d[t - tap][c]`, tokens before the block being zero. `d[t]` comes in `parts` rows to be added up. `add`: `y` on top of what `out` holds.
/// `e4` = channels / 4; `base[2][2][channels]`, `dy[t][2][2][channels / 16]`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn conv_kernel(d: &[V4F], dy: &[f32], base: &[V4F], out: &mut [V4F], e4: u32, n: u32, side: u32, scale: f32, #[comptime] parts: usize, #[comptime] add: bool) {
    let i = ABSOLUTE_POS;
    if i < n as usize {
        let e = e4 as usize;
        let groups = e / 4usize;
        let t = i / e;
        let c = i % e;
        let db = (t * 4usize + side as usize * 2usize) * groups + c / 4usize;
        let bb = side as usize * 2usize * e + c;
        let mut here = V4F::new(0.0f32);
        #[unroll]
        for b in 0..parts {
            here += d[(t * parts + b) * e + c];
        }
        let mut y = (base[bb] + V4F::new(dy[db])) * here;
        if t > 0usize {
            let mut back = V4F::new(0.0f32);
            #[unroll]
            for b in 0..parts {
                back += d[((t - 1usize) * parts + b) * e + c];
            }
            y += (base[bb + e] + V4F::new(dy[db + groups])) * back;
        }
        y = y * V4F::new(scale);
        if add {
            y += out[i];
        }
        out[i] = y;
    }
}

/// Rows of `from4` fours, one behind the other, to `out[off4 + t * to4 ..]`.
#[cube(launch_unchecked)]
fn put_kernel(x: &[V4F], out: &mut [V4F], from4: u32, to4: u32, off4: u32, n: u32) {
    let i = ABSOLUTE_POS;
    if i < n as usize {
        let w = from4 as usize;
        out[off4 as usize + i / w * to4 as usize + i % w] = x[i];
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

/// Where the parts of a projection row lie, in floats: `[q | gate | k | v]`, or `[q | k | v]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Proj {
    pub nh: usize,
    pub nkv: usize,
    pub gated: bool,
}

impl Proj {
    pub fn q(&self) -> usize {
        self.nh * HD
    }
    pub fn gate(&self) -> usize {
        self.q()
    }
    pub fn k(&self) -> usize {
        (1 + self.gated as usize) * self.q()
    }
    pub fn v(&self) -> usize {
        self.k() + self.nkv * HD
    }
    /// Floats a row.
    pub fn width(&self) -> usize {
        self.v() + self.nkv * HD
    }
}

/// Floats [`Gpu::gl_attend`] and [`Gpu::gl_attend_block`] need in `part` for a token that sees `keys` positions, `group` query heads a key/value head.
pub fn part_len(nkv: usize, group: usize, keys: usize) -> usize {
    nkv * keys.div_ceil(KT) * part_of(group / 4)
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
    /// the lists already. `window`: how many positions back a token sees, itself counted. `part`: work space of `part_floats`, at least [`part_len`];
    /// a few times that lets a few tokens read at the same time.
    pub fn gl_attend(&self, p: &Handle, g: Proj, kc: &Handle, vc: &Handle, part: &Handle, part_floats: usize, out: &Handle, (pos, m, cap): (usize, usize, usize), window: usize) {
        assert!(g.gated && g.nh == g.nkv * GROUP, "gl_attend: {} heads over {}", g.nh, g.nkv);
        assert!(m > 0 && pos + m <= cap && window > 0, "gl_attend: {m} tokens at {pos} of {cap}");
        if m <= FEW {
            return self.gl_tiles(p, g, kc, vc, (part, part_floats), out, (pos, m, cap), window, false);
        }
        let words = g.nkv * cap * HD / 2;
        unsafe {
            rows_kernel::launch_unchecked(&self.client, CubeCount::Static(g.nh as u32, m.div_ceil(32) as u32, 1), CubeDim::new_1d(128), b!(p, m * g.width()), b!(kc, words), b!(vc, words), b!(out, m * g.q()), m as u32, pos as u32, cap as u32, window.min(cap + 1) as u32, g.width() as u32, g.gate() as u32, g.nh as u32);
        }
        self.tr("gl_rows", m);
    }

    /// What the heads of the draft model's block read: each of the `m` tokens from position `pos` sees the `window` positions back from it and the
    /// whole block. No gate. Their own keys and values are in the lists already. `part` as for [`gl_attend`](Self::gl_attend).
    pub fn gl_attend_block(&self, p: &Handle, g: Proj, kc: &Handle, vc: &Handle, part: &Handle, part_floats: usize, out: &Handle, (pos, m, cap): (usize, usize, usize), window: usize) {
        assert!(!g.gated && g.nkv > 0 && g.nh % g.nkv == 0, "gl_attend_block: {g:?}");
        assert!(m > 0 && m <= window && pos + m <= cap, "gl_attend_block: {m} tokens at {pos} of {cap}");
        self.gl_tiles(p, g, kc, vc, (part, part_floats), out, (pos, m, cap), window, true);
    }

    fn gl_tiles(&self, p: &Handle, g: Proj, kc: &Handle, vc: &Handle, (part, part_floats): (&Handle, usize), out: &Handle, (pos, m, cap): (usize, usize, usize), window: usize, block: bool) {
        let group = g.nh / g.nkv;
        assert!(group % 4 == 0 && g.nh == group * g.nkv, "{g:?}: groups of four heads");
        let fours = group / 4;
        let words = g.nkv * cap * HD / 2;
        // the most keys a token sees: the last one in a batch, the first in a block
        let keys = if block { pos + m - (pos + 1).saturating_sub(window) } else { (pos + m).min(window) };
        let tiles = keys.div_ceil(KT);
        let one = g.nkv * tiles * part_of(fours);
        let n = (part_floats / one).min(m);
        assert!(n > 0, "{keys} keys need {one} floats of work space, not {part_floats}");
        for t0 in (0..m).step_by(n) {
            let n = n.min(m - t0);
            unsafe {
                tile_kernel::launch_unchecked(&self.client, CubeCount::Static(tiles as u32, g.nkv as u32, n as u32), CubeDim::new_1d(128), b!(p, m * g.width() / 4), b!(kc, words / 4), b!(vc, words), b!(part, n * one), t0 as u32, pos as u32, if block { (pos + m) as u32 } else { 0 }, window.min(cap + 1) as u32, cap as u32, (g.width() / 4) as u32, fours);
                self.tr("gl_tile", n * keys);
                join_kernel::launch_unchecked(&self.client, CubeCount::Static(g.nh as u32, n as u32, 1), CubeDim::new_1d(HD as u32), b!(part, n * one), b!(p, m * g.width()), b!(out, m * g.q()), t0 as u32, tiles as u32, g.nkv as u32, g.width() as u32, g.gate() as u32, fours, g.gated);
            }
            self.tr("gl_join", n * tiles);
        }
    }

    /// The draft model's convolution ([`conv_kernel`]) of `m` tokens of `e` channels, `d` in `parts` rows a token; into `out` or, with `add`, on top of it.
    pub fn gl_conv(&self, d: &Handle, parts: usize, dy: &Handle, base: &Handle, side: usize, out: &Handle, add: bool, m: usize, e: usize, scale: f32) {
        assert!(e % 16 == 0 && m > 0 && parts > 0 && side < 2);
        let n = m * e / 4;
        unsafe {
            conv_kernel::launch_unchecked(&self.client, crate::cube_count(n, 128), CubeDim::new_1d(128), b!(d, parts * n), b!(dy, m * e / 4), b!(base, e), b!(out, n), (e / 4) as u32, n as u32, side as u32, scale, parts, add);
        }
        self.tr("gl_conv", m);
    }

    /// `m` rows of `from` floats out of `x` into the rows of `to` floats of `out`, from column `off` on.
    pub fn gl_put(&self, x: &Handle, from: usize, out: &Handle, to: usize, off: usize, m: usize) {
        assert!(from % 4 == 0 && to % 4 == 0 && off % 4 == 0 && off + from <= to && m > 0);
        let n = m * from / 4;
        unsafe {
            put_kernel::launch_unchecked(&self.client, crate::cube_count(n, 128), CubeDim::new_1d(128), b!(x, n), b!(out, m * to / 4), (from / 4) as u32, (to / 4) as u32, (off / 4) as u32, n as u32);
        }
        self.tr("gl_put", m);
    }

    /// `x[t] += rms(sum of the parts rows of d[t], eps.0) * w1`; with `next = Some((w2, a))` also `a[t] = rms(x[t], eps.1) * w2`. `n` values a row.
    pub fn gl_post(&self, x: &Handle, d: &Handle, parts: usize, w1: &Handle, next: Option<(&Handle, &Handle)>, m: usize, n: usize, eps: (f32, f32)) {
        assert!(n % 512 == 0 && m > 0 && parts > 0, "gl_post: rows of {n}");
        let (w2, a) = next.unwrap_or((w1, d));
        let al = if next.is_some() { m * n / 4 } else { 1 };
        unsafe {
            post_kernel::launch_unchecked(&self.client, CubeCount::Static(m as u32, 1, 1), CubeDim::new_1d(128), b!(x, m * n / 4), b!(d, m * parts * n / 4), b!(w1, n / 4), b!(w2, n / 4), b!(a, al), eps.0, eps.1, n / 512, parts, next.is_some(), false);
        }
        self.tr("gl_post", m);
    }

    /// `x[t] = rms(sum of the parts rows of d[t], eps) * w`, `n` values a row.
    pub fn gl_norm(&self, d: &Handle, parts: usize, w: &Handle, x: &Handle, m: usize, n: usize, eps: f32) {
        assert!(n % 512 == 0 && m > 0 && parts > 0, "gl_norm: rows of {n}");
        unsafe {
            post_kernel::launch_unchecked(&self.client, CubeCount::Static(m as u32, 1, 1), CubeDim::new_1d(128), b!(x, m * n / 4), b!(d, m * parts * n / 4), b!(w, n / 4), b!(w, n / 4), b!(d, 1), eps, eps, n / 512, parts, false, true);
        }
        self.tr("gl_norm", m);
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
        let g = Proj { nh: 32, nkv: 2, gated: true };
        assert_eq!((g.q(), g.gate(), g.k(), g.v(), g.width()), (4096, 4096, 8192, 8448, 8704));
        let g = Proj { nh: 32, nkv: 8, gated: false };
        assert_eq!((g.q(), g.k(), g.v(), g.width()), (4096, 4096, 5120, 6144));
        // only keys and values: the context of the draft model
        let g = Proj { nh: 0, nkv: 8, gated: false };
        assert_eq!((g.k(), g.v(), g.width()), (0, 1024, 2048));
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
        assert_eq!(part_len(2, GROUP, 16384), 2 * 128 * 2064);
        assert_eq!(part_len(2, GROUP, 1), 2 * 2064);
        assert_eq!(part_len(8, 4, 2049), 8 * 17 * 516);
        assert_eq!(list_bytes(2, 16384), 8 << 20);
    }
}

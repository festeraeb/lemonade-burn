//! The sixteen-lane loop of [`crate::wave`] in Rust (AVX-512 F, BW, DQ, VL): one lane is one row of the weight matrix, as on a graphics card.
//!
//! A tile holds 16 rows x 256 columns:
//!
//! | byte | |
//! |---|---|
//! | 0 | scales, one signed byte a row: 8 groups of 32 columns x 16 rows (Q6_K, IQ2_S: 16 groups of 16 columns) |
//! | 128 | minimums, 8 x 16 (Q4_K, Q5_K) |
//! | 256, 320 | 16 x f32 `d`, 16 x f32 `dmin` |
//! | 384 | the values |
//!
//! The values are 32 words of 16 lanes, a lane = 8 codes of 4 bits of one row (i-quants: word `w` is columns `8w..8w + 8`, a code is magnitude
//! index | sign << 3; Q4_K, IQ4_XS: the file's own order), or for Q5_K and Q6_K one signed byte a value, 16 rows of column 0, 16 rows of
//! column 1, ... `vpermps` reads only the low four bits of its index, so a 4-bit code needs a shift and no mask.

use crate::iq_grids::{IQ2S_GRID, IQ3S_GRID, IQ3XXS_GRID};
use crate::types::IQ4_LEVELS;
use crate::wave::{block, tile_of as tile, Q4K, Q5K, Q6K, IQ2S, IQ3S, IQ3XXS, IQ4XS, ROWS};
use std::arch::x86_64::*;
use std::sync::LazyLock;

type V = __m512i;
type F = __m512;
/// Where the values of a tile begin, and the longest tile.
const VALUES: usize = 384;
const LONGEST: usize = VALUES + 4096;

const M2: [u8; 3] = [8, 25, 43];
const MX: [u8; 8] = [4, 12, 20, 28, 36, 44, 52, 62];
const M3: [u8; 8] = [1, 3, 5, 7, 9, 11, 13, 15];

/// Lookup tables of the i-quants: grid index -> magnitude indices, a nibble each.
#[repr(C, align(64))]
struct Tables {
    xxs: [u16; 256],
    s3: [u16; 512],
    s2: [u32; 1024],
    /// 4 sign bits -> bit 3 of 4 nibbles; twice, for an index with a stray bit 4
    sign: [u16; 32],
}

static TABLES: LazyLock<Box<Tables>> = LazyLock::new(|| {
    let nibbles = |grid: u64, n: usize, mags: &[u8]| (0..n).fold(0u32, |v, j| v | (mags.iter().position(|m| *m == (grid >> (8 * j)) as u8).expect("a magnitude of the grid") as u32) << (4 * j));
    Box::new(Tables {
        xxs: std::array::from_fn(|i| nibbles(IQ3XXS_GRID[i] as u64, 4, &MX) as u16),
        s3: std::array::from_fn(|i| nibbles(IQ3S_GRID[i] as u64, 4, &M3) as u16),
        s2: std::array::from_fn(|i| nibbles(IQ2S_GRID[i], 8, &M2)),
        sign: std::array::from_fn(|i| ((i & 1) << 3 | (i & 2) << 6 | (i & 4) << 9 | (i & 8) << 12) as u16),
    })
});

/// Can this processor run it?
pub fn can() -> bool {
    is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512dq") && is_x86_feature_detected!("avx512vl") && is_x86_feature_detected!("f16c")
}

/// 16 bytes of each of 16 rows -> four registers of 16 lanes, lane r = one dword of row r.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,f16c")]
unsafe fn dwords(p: *const u8, rb: usize) -> [V; 4] {
    let at = |r: usize| _mm_loadu_si128(p.add(r * rb) as *const __m128i);
    let row4 = |j: usize| {
        let v = _mm512_mask_broadcast_i32x4(_mm512_castsi128_si512(at(j)), 0x00f0, at(4 + j));
        _mm512_mask_broadcast_i32x4(_mm512_mask_broadcast_i32x4(v, 0x0f00, at(8 + j)), 0xf000, at(12 + j))
    };
    let (a, b, c, d) = (row4(0), row4(1), row4(2), row4(3));
    let (t0, t1) = (_mm512_unpacklo_epi32(a, b), _mm512_unpackhi_epi32(a, b));
    let (t2, t3) = (_mm512_unpacklo_epi32(c, d), _mm512_unpackhi_epi32(c, d));
    [_mm512_unpacklo_epi64(t0, t2), _mm512_unpackhi_epi64(t0, t2), _mm512_unpacklo_epi64(t1, t3), _mm512_unpackhi_epi64(t1, t3)]
}

/// The half-precision number at byte `at` of each row.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,f16c")]
unsafe fn halves(p: *const u8, rb: usize, at: usize) -> F {
    let h: [u16; 16] = std::array::from_fn(|r| (p.add(r * rb + at) as *const u16).read_unaligned());
    _mm512_cvtph_ps(_mm256_loadu_si256(h.as_ptr() as *const __m256i))
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,f16c")]
unsafe fn bytes16(to: *mut u8, v: V) {
    _mm_storeu_si128(to as *mut __m128i, _mm512_cvtepi32_epi8(v));
}

/// `v >> n`, and `v | (w & m)`.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,f16c")]
unsafe fn shr(v: V, n: usize) -> V {
    _mm512_srl_epi32(v, _mm_cvtsi32_si128(n as i32))
}
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,f16c")]
unsafe fn or_and(v: V, w: V, m: V) -> V {
    _mm512_ternarylogic_epi32::<0xf8>(v, w, m)
}

/// d, dmin and the 6-bit scales and minimums of Q4_K and Q5_K.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,f16c")]
unsafe fn head45(p: *const u8, rb: usize, t: *mut u8) {
    let (m6, m4, m2) = (_mm512_set1_epi32(0x3f3f3f3f), _mm512_set1_epi32(0x0f0f0f0f), _mm512_set1_epi32(0x30303030));
    let h = dwords(p, rb);
    _mm512_storeu_ps(t.add(256) as *mut f32, _mm512_cvtph_ps(_mm512_cvtepi32_epi16(h[0])));
    _mm512_storeu_ps(t.add(320) as *mut f32, _mm512_cvtph_ps(_mm512_cvtepi32_epi16(_mm512_srli_epi32::<16>(h[0]))));
    let (s0, n0) = (_mm512_and_si512(h[1], m6), _mm512_and_si512(h[2], m6));
    let s1 = or_and(_mm512_and_si512(h[3], m4), _mm512_srli_epi32::<2>(h[1]), m2);
    let n1 = or_and(_mm512_and_si512(_mm512_srli_epi32::<4>(h[3]), m4), _mm512_srli_epi32::<2>(h[2]), m2);
    for g in 0..4 {
        bytes16(t.add(16 * g), shr(s0, 8 * g));
        bytes16(t.add(16 * (g + 4)), shr(s1, 8 * g));
        bytes16(t.add(128 + 16 * g), shr(n0, 8 * g));
        bytes16(t.add(128 + 16 * (g + 4)), shr(n1, 8 * g));
    }
}

/// 128 bytes of 4-bit codes of each row, in the file's order.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,f16c")]
unsafe fn codes(p: *const u8, rb: usize, t: *mut u8) {
    for k in 0..8 {
        for (j, v) in dwords(p.add(16 * k), rb).into_iter().enumerate() {
            _mm512_storeu_si512(t.add(VALUES + 64 * (4 * k + j)) as *mut V, v);
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,f16c")]
unsafe fn unpack_q4k(p: *const u8, rb: usize, t: *mut u8) {
    head45(p, rb, t);
    codes(p.add(16), rb, t);
}

/// Four columns: byte i of each lane -> 16 bytes, for i = 0..4.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,f16c")]
unsafe fn columns4(to: *mut u8, v: V) {
    let v = _mm512_shuffle_epi8(v, _mm512_broadcast_i32x4(_mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15)));
    _mm512_storeu_si512(to as *mut V, _mm512_permutexvar_epi32(_mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15), v));
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,f16c")]
unsafe fn unpack_q5k(p: *const u8, rb: usize, t: *mut u8) {
    let (m4, m5) = (_mm512_set1_epi32(0x0f0f0f0f), _mm512_set1_epi32(0x10101010));
    head45(p, rb, t);
    let h = [dwords(p.add(16), rb), dwords(p.add(32), rb)];
    for k in 0..8 {
        for (j, o) in dwords(p.add(48 + 16 * k), rb).into_iter().enumerate() {
            let (g, w) = (k / 2, 4 * (k & 1) + j);
            // bit 2g of the high byte belongs to the low nibbles, bit 2g + 1 to the high ones
            let up = h[k & 1][j];
            let (u0, u1) = if g < 2 { (_mm512_sll_epi32(up, _mm_cvtsi32_si128(4 - 2 * g as i32)), _mm512_sll_epi32(up, _mm_cvtsi32_si128(3 - 2 * g as i32))) } else { (shr(up, 2 * g - 4), shr(up, 2 * g - 3)) };
            columns4(t.add(VALUES + 16 * (64 * g + 4 * w)), or_and(_mm512_and_si512(o, m4), u0, m5));
            columns4(t.add(VALUES + 16 * (64 * g + 32 + 4 * w)), or_and(_mm512_and_si512(_mm512_srli_epi32::<4>(o), m4), u1, m5));
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,f16c")]
unsafe fn unpack_q6k(p: *const u8, rb: usize, t: *mut u8) {
    let (m4, m6, half) = (_mm512_set1_epi32(0x0f0f0f0f), _mm512_set1_epi32(0x30303030), _mm512_set1_epi8(32));
    let s = dwords(p.add(192), rb);
    for g in 0..16 {
        bytes16(t.add(16 * g), shr(s[g / 4], 8 * (g & 3)));
    }
    _mm512_storeu_ps(t.add(256) as *mut f32, halves(p, rb, 208));
    for h in 0..2 {
        let l = [dwords(p.add(64 * h), rb), dwords(p.add(64 * h + 16), rb), dwords(p.add(64 * h + 32), rb), dwords(p.add(64 * h + 48), rb)];
        let u = [dwords(p.add(128 + 32 * h), rb), dwords(p.add(144 + 32 * h), rb)];
        for w in 0..8 {
            for g in 0..4 {
                // columns 32g + 4w..: low bits from ql[(g & 1) * 32 + 4w..], nibble g / 2; high bits 2g, 2g + 1 of qh[4w..]
                let (lo, hi) = (l[2 * (g & 1) + w / 4][w % 4], u[w / 4][w % 4]);
                let (lo, hi) = if g < 2 { (lo, _mm512_sll_epi32(hi, _mm_cvtsi32_si128(4 - 2 * g as i32))) } else { (_mm512_srli_epi32::<4>(lo), shr(hi, 2 * g - 4)) };
                columns4(t.add(VALUES + 16 * (128 * h + 32 * g + 4 * w)), _mm512_sub_epi8(or_and(_mm512_and_si512(lo, m4), hi, m6), half));
            }
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,f16c")]
unsafe fn unpack_iq4xs(p: *const u8, rb: usize, t: *mut u8) {
    let h = dwords(p, rb);
    _mm512_storeu_ps(t.add(256) as *mut f32, _mm512_cvtph_ps(_mm512_cvtepi32_epi16(h[0])));
    for g in 0..8 {
        let lo = _mm512_and_si512(shr(h[1], 4 * g), _mm512_set1_epi32(15));
        bytes16(t.add(16 * g), _mm512_sub_epi32(or_and(lo, shr(h[0], 12 + 2 * g), _mm512_set1_epi32(0x30)), _mm512_set1_epi32(32)));
    }
    codes(p.add(8), rb, t);
}

/// 32 lookups of 16 bits in a table of 256; the index is the low byte of each lane.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,f16c")]
unsafe fn look256(t: &[V; 8], i: V) -> V {
    let (b6, b7) = (_mm512_test_epi16_mask(i, _mm512_set1_epi16(64)), _mm512_test_epi16_mask(i, _mm512_set1_epi16(128)));
    let (a, b) = (_mm512_permutex2var_epi16(t[0], i, t[1]), _mm512_permutex2var_epi16(t[2], i, t[3]));
    let (c, d) = (_mm512_permutex2var_epi16(t[4], i, t[5]), _mm512_permutex2var_epi16(t[6], i, t[7]));
    _mm512_mask_blend_epi16(b7, _mm512_mask_blend_epi16(b6, a, b), _mm512_mask_blend_epi16(b6, c, d))
}
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,f16c")]
unsafe fn table8(p: *const u16) -> [V; 8] {
    std::array::from_fn(|i| _mm512_loadu_si512(p.add(32 * i) as *const V))
}
/// Bytes `k` and `l` of each lane, one in every 16-bit half.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,f16c")]
unsafe fn pair(v: V, k: usize, l: usize) -> V {
    let (k, l, z) = (k as i8, l as i8, -128i8);
    _mm512_shuffle_epi8(v, _mm512_broadcast_i32x4(_mm_setr_epi8(k, z, l, z, 4 + k, z, 4 + l, z, 8 + k, z, 8 + l, z, 12 + k, z, 12 + l, z)))
}
/// Sign byte `k` of each lane -> bit 3 of the eight nibbles.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,f16c")]
unsafe fn signs8(s: V, k: usize, table: V) -> V {
    _mm512_permutexvar_epi16(_mm512_srlv_epi16(pair(s, k, k), _mm512_set1_epi32(4 << 16)), table)
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,f16c")]
unsafe fn unpack_iq3xxs(p: *const u8, rb: usize, t: *mut u8, tb: &Tables) {
    let (tab, sg) = (table8(tb.xxs.as_ptr()), _mm512_loadu_si512(tb.sign.as_ptr() as *const V));
    _mm512_storeu_ps(t.add(256) as *mut f32, _mm512_mul_ps(halves(p, rb, 0), _mm512_set1_ps(0.25)));
    let s = [dwords(p.add(66), rb), dwords(p.add(82), rb)];
    for h in 0..4 {
        let q = dwords(p.add(2 + 16 * h), rb);
        for i in 0..2 {
            let g = 2 * h + i;
            let v = s[g / 4][g % 4];
            bytes16(t.add(16 * g), _mm512_or_si512(_mm512_slli_epi32::<1>(_mm512_srli_epi32::<28>(v)), _mm512_set1_epi32(1)));
            // 4 x 7 sign bits -> a byte each; the eighth sign makes their number even
            let mut y = _mm512_and_si512(v, _mm512_set1_epi32(0x7f));
            y = or_and(y, _mm512_slli_epi32::<1>(v), _mm512_set1_epi32(0x7f00));
            y = or_and(y, _mm512_slli_epi32::<2>(v), _mm512_set1_epi32(0x7f0000));
            y = or_and(y, _mm512_slli_epi32::<3>(v), _mm512_set1_epi32(0x7f000000));
            let mut e = _mm512_xor_si512(y, _mm512_srli_epi32::<4>(y));
            e = _mm512_xor_si512(e, _mm512_srli_epi32::<2>(e));
            e = _mm512_xor_si512(e, _mm512_srli_epi32::<1>(e));
            y = or_and(y, _mm512_slli_epi32::<7>(e), _mm512_set1_epi32(0x80808080u32 as i32));
            for k in 0..4 {
                let c = look256(&tab, pair(q[2 * i + k / 2], 2 * (k & 1), 2 * (k & 1) + 1));
                _mm512_storeu_si512(t.add(VALUES + 64 * (4 * g + k)) as *mut V, _mm512_or_si512(c, signs8(y, k, sg)));
            }
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,f16c")]
unsafe fn unpack_iq3s(p: *const u8, rb: usize, t: *mut u8, tb: &Tables) {
    let (lo, hi, sg) = (table8(tb.s3.as_ptr()), table8(tb.s3.as_ptr().add(256)), _mm512_loadu_si512(tb.sign.as_ptr() as *const V));
    _mm512_storeu_ps(t.add(256) as *mut f32, halves(p, rb, 0));
    let (a, b, c) = (dwords(p.add(62), rb), dwords(p.add(78), rb), dwords(p.add(94), rb));
    let s = [a[3], b[0], b[1], b[2], b[3], c[0], c[1], c[2]];
    for h in 0..4 {
        let q = dwords(p.add(2 + 16 * h), rb);
        for i in 0..2 {
            let g = 2 * h + i;
            bytes16(t.add(16 * g), or_and(_mm512_set1_epi32(1), _mm512_slli_epi32::<1>(shr(c[3], 4 * g)), _mm512_set1_epi32(30)));
            let ninth = pair(a[1 + g / 4], g & 3, g & 3);
            for k in 0..4 {
                let ix = pair(q[2 * i + k / 2], 2 * (k & 1), 2 * (k & 1) + 1);
                let up = _mm512_test_epi16_mask(ninth, _mm512_set1_epi32((1 << (2 * k)) | (2 << (2 * k)) << 16));
                let w = _mm512_mask_blend_epi16(up, look256(&lo, ix), look256(&hi, ix));
                _mm512_storeu_si512(t.add(VALUES + 64 * (4 * g + k)) as *mut V, _mm512_or_si512(w, signs8(s[g], k, sg)));
            }
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,f16c")]
unsafe fn unpack_iq2s(p: *const u8, rb: usize, t: *mut u8, tb: &Tables) {
    let sg = _mm512_loadu_si512(tb.sign.as_ptr() as *const V);
    _mm512_storeu_ps(t.add(256) as *mut f32, _mm512_mul_ps(halves(p, rb, 0), _mm512_set1_ps(0.125)));
    let (q, s, a) = ([dwords(p.add(2), rb), dwords(p.add(18), rb)], [dwords(p.add(34), rb), dwords(p.add(50), rb)], dwords(p.add(66), rb));
    let (one, m) = (_mm512_set1_epi32(1), _mm512_set1_epi32(30));
    for g in 0..8 {
        let (h, z) = (shr(a[g / 4], 8 * (g & 3)), shr(a[2 + g / 4], 8 * (g & 3)));
        bytes16(t.add(32 * g), or_and(one, _mm512_slli_epi32::<1>(z), m));
        bytes16(t.add(32 * g + 16), or_and(one, _mm512_srli_epi32::<3>(z), m));
        for k in 0..4 {
            let i = or_and(_mm512_and_si512(shr(q[g / 4][g % 4], 8 * k), _mm512_set1_epi32(255)), _mm512_sll_epi32(h, _mm_cvtsi32_si128(8 - 2 * k as i32)), _mm512_set1_epi32(0x300));
            let w = _mm512_i32gather_epi32::<4>(i, tb.s2.as_ptr() as *const i32);
            _mm512_storeu_si512(t.add(VALUES + 64 * (4 * g + k)) as *mut V, _mm512_or_si512(w, signs8(s[g / 4][g % 4], k, sg)));
        }
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,f16c")]
unsafe fn unpack<const TY: u32>(p: *const u8, rb: usize, t: *mut u8, tb: &Tables) {
    match TY {
        Q4K => unpack_q4k(p, rb, t),
        Q5K => unpack_q5k(p, rb, t),
        Q6K => unpack_q6k(p, rb, t),
        IQ4XS => unpack_iq4xs(p, rb, t),
        IQ3XXS => unpack_iq3xxs(p, rb, t, tb),
        IQ3S => unpack_iq3s(p, rb, t, tb),
        _ => unpack_iq2s(p, rb, t, tb),
    }
}

/// 16 signed bytes as f32.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,f16c")]
unsafe fn num(p: *const u8) -> F {
    _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(p as *const __m128i)))
}

/// Eight columns of 4-bit codes: nibble `n` of the lanes is column `col(n)`.
macro_rules! word {
    ($acc:ident, $q:expr, $x:expr, $lv:expr, $w:expr, [$($n:literal => $col:expr),*]) => {{
        let v = _mm512_loadu_si512($q.add(64 * $w) as *const V);
        $($acc[$n & 3] = _mm512_fmadd_ps(_mm512_permutexvar_ps(_mm512_srli_epi32::<{ 4 * $n }>(v), $lv), _mm512_set1_ps(*$x.add($col)), $acc[$n & 3]);)*
    }};
}
macro_rules! sum {
    ($a:expr) => {
        _mm512_add_ps(_mm512_add_ps($a[0], $a[1]), _mm512_add_ps($a[2], $a[3]))
    };
}

/// `y` + the 16 rows of a tile x 256 activations; `sums`: the activations' sums over 32 values (Q4_K, Q5_K).
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,f16c")]
unsafe fn mul<const TY: u32>(t: *const u8, x: *const f32, sums: *const f32, lv: F, y: F) -> F {
    let zero = _mm512_setzero_ps();
    let (mut s, q) = (zero, t.add(VALUES));
    if TY == Q4K {
        for h in 0..4 {
            let (q, x, mut a) = (q.add(512 * h), x.add(64 * h), [zero; 4]);
            for w in 0..8 {
                word!(a, q, x, lv, w, [0 => 4 * w, 1 => 4 * w + 32, 2 => 4 * w + 1, 3 => 4 * w + 33, 4 => 4 * w + 2, 5 => 4 * w + 34, 6 => 4 * w + 3, 7 => 4 * w + 35]);
            }
            s = _mm512_fmadd_ps(_mm512_add_ps(a[0], a[2]), num(t.add(32 * h)), s);
            s = _mm512_fmadd_ps(_mm512_add_ps(a[1], a[3]), num(t.add(32 * h + 16)), s);
        }
    } else {
        for g in 0..8 {
            let (x, mut a) = (x.add(32 * g), [zero; 4]);
            let halved = TY == Q6K || TY == IQ2S;
            for half in 0..2 {
                match TY {
                    Q5K | Q6K => {
                        for c in 16 * half..16 * half + 16 {
                            a[c & 3] = _mm512_fmadd_ps(num(q.add(512 * g + 16 * c)), _mm512_set1_ps(*x.add(c)), a[c & 3]);
                        }
                    }
                    IQ4XS => {
                        for w in 2 * half..2 * half + 2 {
                            word!(a, q.add(256 * g), x, lv, w, [0 => 4 * w, 1 => 4 * w + 16, 2 => 4 * w + 1, 3 => 4 * w + 17, 4 => 4 * w + 2, 5 => 4 * w + 18, 6 => 4 * w + 3, 7 => 4 * w + 19]);
                        }
                    }
                    _ => {
                        for w in 2 * half..2 * half + 2 {
                            word!(a, q.add(256 * g), x, lv, w, [0 => 8 * w, 1 => 8 * w + 1, 2 => 8 * w + 2, 3 => 8 * w + 3, 4 => 8 * w + 4, 5 => 8 * w + 5, 6 => 8 * w + 6, 7 => 8 * w + 7]);
                        }
                    }
                }
                if halved {
                    s = _mm512_fmadd_ps(sum!(a), num(t.add(32 * g + 16 * half)), s);
                    a = [zero; 4];
                }
            }
            if !halved {
                s = _mm512_fmadd_ps(sum!(a), num(t.add(16 * g)), s);
            }
        }
    }
    let mut y = y;
    if TY == Q4K || TY == Q5K {
        let n = (0..8).fold(zero, |n, g| _mm512_fmadd_ps(_mm512_set1_ps(*sums.add(g)), num(t.add(128 + 16 * g)), n));
        y = _mm512_fnmadd_ps(n, _mm512_loadu_ps(t.add(320) as *const f32), y);
    }
    _mm512_fmadd_ps(s, _mm512_loadu_ps(t.add(256) as *const f32), y)
}

/// The 16 values a 4-bit code stands for.
fn levels(ty: u32) -> [f32; 16] {
    let m: &[u8] = match ty {
        Q4K => return std::array::from_fn(|i| i as f32),
        IQ4XS => return std::array::from_fn(|i| IQ4_LEVELS[i] as f32),
        IQ3XXS => &MX,
        IQ3S => &M3,
        _ => &M2,
    };
    std::array::from_fn(|i| m.get(i & 7).map_or(0.0, |v| if i < 8 { *v as f32 } else { -(*v as f32) }))
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,f16c")]
unsafe fn rows<const TY: u32>(packed: bool, p: *const u8, len: usize, blocks: usize, x: *const f32, sums: *const f32, n: usize, y: *mut f32) {
    #[repr(C, align(64))]
    struct Buf([u8; LONGEST]);
    let (tb, lv, tile, bb) = (&**TABLES, _mm512_loadu_ps(levels(TY).as_ptr()), tile(TY), block(TY));
    let mut buf = std::mem::MaybeUninit::<Buf>::uninit();
    let buf = buf.as_mut_ptr() as *mut u8;
    let (rb, share) = (blocks * bb, if packed { tile } else { ROWS * bb });
    let here = blocks * share;
    // sixteen rows in step are sixteen streams the processor does not see coming: the first rows are fetched at once, and the 16 rows after
    // these while these are worked on
    (0..here).step_by(64).for_each(|o| _mm_prefetch::<_MM_HINT_T0>(p.add(o) as *const i8));
    for i in 0..len / here {
        let (p, y) = (p.add(i * here), y.add(i * ROWS * n));
        let mut one = _mm512_setzero_ps();
        (0..n).for_each(|t| _mm512_storeu_ps(y.add(ROWS * t), one));
        for b in 0..blocks {
            if (i + 1) * here < len {
                (0..share).step_by(64).for_each(|o| _mm_prefetch::<_MM_HINT_T0>(p.add(here + b * share + o) as *const i8));
            }
            let t = if packed { p.add(b * tile) } else { unpack::<TY>(p.add(b * bb), rb, buf, tb); buf as *const u8 };
            if n == 1 {
                one = mul::<TY>(t, x.add(256 * b), sums.add(8 * b), lv, one);
            } else {
                for k in 0..n {
                    let y = y.add(ROWS * k);
                    _mm512_storeu_ps(y, mul::<TY>(t, x.add(256 * (k * blocks + b)), sums.add(8 * (k * blocks + b)), lv, _mm512_loadu_ps(y)));
                }
            }
        }
        if n == 1 {
            _mm512_storeu_ps(y, one);
        }
    }
}

macro_rules! by_type {
    ($ty:expr, $f:ident($($a:expr),*)) => {
        match $ty {
            Q4K => $f::<Q4K>($($a),*),
            Q5K => $f::<Q5K>($($a),*),
            Q6K => $f::<Q6K>($($a),*),
            IQ4XS => $f::<IQ4XS>($($a),*),
            IQ3XXS => $f::<IQ3XXS>($($a),*),
            IQ3S => $f::<IQ3S>($($a),*),
            IQ2S => $f::<IQ2S>($($a),*),
            _ => unreachable!("weight type {}", $ty),
        }
    };
}

/// Rows times `n` activation rows, in the order of [`crate::wave::Wave::rows`].
///
/// # Safety
/// [`can`] is true and the lengths were checked with `wave::fits`.
pub unsafe fn run(ty: u32, packed: bool, bytes: &[u8], blocks: usize, x: &[f32], sums: &[f32], n: usize, y: &mut [f32]) {
    by_type!(ty, rows(packed, bytes.as_ptr(), bytes.len(), blocks, x.as_ptr(), sums.as_ptr(), n, y.as_mut_ptr()))
}

#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,f16c")]
unsafe fn pack_rows<const TY: u32>(p: *const u8, tiles: usize, blocks: usize, to: *mut u8) {
    let (tb, bb) = (&**TABLES, block(TY));
    for i in 0..tiles {
        for b in 0..blocks {
            unpack::<TY>(p.add((i * ROWS * blocks + b) * bb), blocks * bb, to.add((i * blocks + b) * tile(TY)), tb);
        }
    }
}

/// Rows of the file -> tiles.
///
/// # Safety
/// [`can`] is true, `bytes` holds `16 * tiles` rows of `blocks` blocks and `to` as many tiles.
pub unsafe fn pack(ty: u32, bytes: &[u8], tiles: usize, blocks: usize, to: &mut [u8]) {
    by_type!(ty, pack_rows(bytes.as_ptr(), tiles, blocks, to.as_mut_ptr()))
}

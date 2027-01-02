//! The loop of [`crate::wave`] for any SIMD width: AVX-512, AVX2 + FMA, or AVX alone. Like `wave16.rs` it gives every row of the matrix a lane
//! of its own; here sixteen rows are one register of 16 lanes or two of 8.
//!
//! A code never leaves its place in the 32-bit lane: it is masked there, converted, and multiplied by an activation that was divided by the
//! place's power of two before (`prepare`, once per activation row). All of that is exact in `f32`, and it needs no shift, which AVX alone
//! has not for 256 bits. What a code is away from its value (`code - 8` of Q4_0) is the same for all rows, so it is a sum over the activations,
//! added once per scale.
//!
//! A tile holds 16 rows x 256 columns: the scales (a signed byte a row, 16 rows of group 0, of group 1, ...; `f32` for the types with one number
//! per 32 values), the minimums, `d` and `dmin` of each row, and the values as words of 16 lanes.

use crate::iq_grids::{IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KSIGNS_IQ2XS};
use crate::types::{e8m0_half, IQ4_LEVELS, MXFP4_LEVELS};
use crate::wave::{block, step, IQ2S, IQ2XS, IQ2XXS, IQ3S, IQ3XXS, IQ4NL, IQ4XS, MXFP4, NVFP4, Q2K, Q3K, Q40, Q4K, Q5K, Q6K, Q80, ROWS};
use std::arch::x86_64::*;
use std::sync::LazyLock;

/// How the codes lie in a 32-bit lane.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Codes {
    /// eight of 4 bits, the value is linear in the code
    Nibbles,
    /// eight of 4 bits that stand for a number of a table
    Levels,
    /// four bytes
    Bytes,
}
struct Form {
    codes: Codes,
    /// columns under one scale
    group: usize,
    /// the low nibbles of a word belong to one scale, the high ones to another
    split: bool,
    /// one `f32` scale per group instead of a byte times `d`
    floats: bool,
    mins: bool,
}
const fn form(ty: u32) -> Form {
    use Codes::*;
    let (codes, group, split, floats, mins) = match ty {
        Q4K => (Nibbles, 32, true, false, true),
        Q5K => (Bytes, 32, false, false, true),
        Q6K => (Bytes, 16, false, false, false),
        Q2K => (Nibbles, 16, true, false, true),
        Q3K => (Nibbles, 16, true, false, false),
        IQ3S => (Nibbles, 32, false, false, false),
        IQ3XXS | IQ4XS => (Levels, 32, false, false, false),
        IQ2S | IQ2XS | IQ2XXS => (Levels, 16, false, false, false),
        Q40 => (Nibbles, 32, false, true, false),
        IQ4NL | MXFP4 => (Levels, 32, false, true, false),
        NVFP4 => (Levels, 16, false, true, false),
        _ => (Bytes, 32, false, true, false),
    };
    Form { codes, group, split, floats, mins }
}
const fn groups(ty: u32) -> usize {
    256 / form(ty).group
}
const fn at_mins(ty: u32) -> usize {
    16 * groups(ty)
}
const fn at_d(ty: u32) -> usize {
    16 * groups(ty) * if form(ty).mins { 2 } else { 1 }
}
const fn values(ty: u32) -> usize {
    if form(ty).floats { 64 * groups(ty) } else { at_d(ty) + if form(ty).mins { 128 } else { 64 } }
}
/// Bytes of a tile.
pub const fn tile(ty: u32) -> usize {
    values(ty) + if matches!(form(ty).codes, Codes::Bytes) { 4096 } else { 2048 }
}
const LONGEST: usize = 4608;

const M2: [i8; 8] = [8, 25, 43, 0, 0, 0, 0, 0];
const MX: [i8; 8] = [4, 12, 20, 28, 36, 44, 52, 62];

/// The bytes a 4-bit code is looked up as: its value + [`lift`], so that they are never negative (IQ4: the value itself).
const fn levels(ty: u32) -> [u8; 16] {
    let (mut l, mut i) = ([0u8; 16], 0);
    while i < 16 {
        let v = match ty {
            IQ4XS | IQ4NL => IQ4_LEVELS[i],
            MXFP4 | NVFP4 => MXFP4_LEVELS[i],
            _ => {
                let m = if ty == IQ3XXS { MX[i & 7] } else { M2[i & 7] };
                if i < 8 { m } else { -m }
            }
        };
        l[i] = (v as i32 + if wide(ty) { 0 } else { lift(ty) }) as u8;
        i += 1;
    }
    l
}
/// Values over all of a signed byte: bytes 0 to 2 of a lane are lifted by 128, byte 3 stays signed.
const fn wide(ty: u32) -> bool {
    matches!(ty, IQ4XS | IQ4NL | Q80)
}
const fn lift(ty: u32) -> i32 {
    match ty {
        IQ3XXS => 62,
        IQ2S | IQ2XS | IQ2XXS => 43,
        MXFP4 | NVFP4 => 12,
        Q6K => 32,
        _ => 128,
    }
}

/// Code `i` of a tile in the order the loop reads them: its column, the bit it starts at, and what its value is above the number read there.
const fn place(ty: u32, i: usize) -> (usize, u32, f32) {
    let (w, n) = (i / 8, i % 8);
    match ty {
        // words of four bytes, low nibbles then high ones
        Q4K => (64 * (w / 8) + 4 * (w % 8) + n / 2 + 32 * (n & 1), 4 * n as u32, if n == 7 { 8.0 } else { 0.0 }),
        Q2K | Q3K => {
            // eight words: four of the codes at bits 0 and 4, four of those at 2 and 6
            let (half, odd, l) = (w / 16, w % 8 / 4, 4 * (w % 4) + n / 2);
            (128 * half + 32 * (odd + 2 * (n & 1)) + 16 * (w % 16 / 8) + l, 4 * n as u32, if ty == Q3K { -4.0 } else { 0.0 })
        }
        Q40 => (32 * (w / 4) + 4 * (w % 4) + n / 2 + 16 * (n & 1), 4 * n as u32, if n == 7 { 0.0 } else { -8.0 }),
        IQ3S => (i, 4 * n as u32, if n == 7 { 0.5 } else { -7.5 }),
        IQ4XS | IQ4NL | MXFP4 => (32 * (w / 4) + 4 * (w % 4) + n % 4 + 16 * (n / 4), 8 * (n as u32 % 4), if !wide(ty) { -(lift(ty) as f32) } else if n % 4 == 3 { 0.0 } else { -128.0 }),
        NVFP4 => (16 * (w / 2) + 4 * (w % 2) + n % 4 + 8 * (n / 4), 8 * (n as u32 % 4), -(lift(ty) as f32)),
        // pairs of columns: low nibble, high nibble
        IQ3XXS | IQ2S | IQ2XS | IQ2XXS => (8 * w + 2 * (n % 4) + n / 4, 8 * (n as u32 % 4), -(lift(ty) as f32)),
        Q5K => (i, 8 * (n as u32 % 4), 0.0),
        Q6K => (i, 8 * (n as u32 % 4), -32.0),
        _ => (i, 8 * (n as u32 % 4), if n % 4 == 3 { 0.0 } else { -128.0 }),
    }
}

/// `f32` a prepared block of 256 activations takes: the activations in the loop's order, what the codes' distance from their values comes to
/// for each scale, and the sum over each scale's columns.
const PER: usize = 256 + 16 + 16;

struct Order {
    col: [u8; 256],
    by: [f32; 256],
    add: [f32; 256],
}
const fn order(ty: u32) -> Order {
    let (mut o, mut i) = (Order { col: [0; 256], by: [0.0; 256], add: [0.0; 256] }, 0);
    while i < 256 {
        let (c, bit, add) = place(ty, i);
        o.col[i] = c as u8;
        o.by[i] = f32::from_bits((127 - bit) << 23);
        o.add[c] = add;
        i += 1;
    }
    o
}
struct Orders<const TY: u32>;
impl<const TY: u32> Orders<TY> {
    const O: Order = order(TY);
}

/// Activation rows of `cols` values (any multiple of 32) for the loop.
fn prepare<const TY: u32>(x: &[f32], cols: usize) -> Vec<f32> {
    let o = &const { Orders::<TY>::O };
    let mut out = vec![0f32; x.len() / cols * cols.div_ceil(256) * PER];
    let blocks = x.chunks_exact(cols).flat_map(|x| x.chunks(256));
    for (x, to) in blocks.zip(out.chunks_exact_mut(PER)) {
        let mut b = [0f32; 256];
        b[..x.len()].copy_from_slice(x);
        for i in 0..256 {
            to[i] = b[o.col[i] as usize] * o.by[i];
        }
        let g = form(TY).group;
        for (i, (b, add)) in b.chunks_exact(g).zip(o.add.chunks_exact(g)).enumerate() {
            let (mut sum, mut off) = ([0f32; 8], [0f32; 8]);
            for (b, add) in b.chunks_exact(8).zip(add.chunks_exact(8)) {
                for k in 0..8 {
                    sum[k] += b[k];
                    off[k] += b[k] * add[k];
                }
            }
            to[256 + i] = off.iter().sum();
            to[272 + i] = sum.iter().sum();
        }
    }
    out
}

/// What the loop needs of an instruction set: `F` holds `NF` lanes of `f32`, `I` `NI` lanes of 32-bit integers.
///
/// # Safety
/// The methods of a level may run only on a processor that has it.
trait Lanes {
    type F: Copy;
    type I: Copy;
    const NF: usize;
    const NI: usize;
    unsafe fn zero() -> Self::F;
    unsafe fn load(p: *const f32) -> Self::F;
    unsafe fn store(p: *mut f32, v: Self::F);
    unsafe fn all(v: f32) -> Self::F;
    unsafe fn add(a: Self::F, b: Self::F) -> Self::F;
    /// `a * b + c`
    unsafe fn madd(a: Self::F, b: Self::F, c: Self::F) -> Self::F;
    /// `(v & mask)` as integers, to `f32`
    unsafe fn masked(v: Self::F, mask: u32) -> Self::F;
    /// `NF` signed bytes to `f32`
    unsafe fn small(p: *const u8) -> Self::F;
    /// The bytes that the low and the high nibbles of `NF` words stand for, `flip` xored on each word.
    unsafe fn look(p: *const u8, table: &[u8; 16], flip: u32) -> [Self::F; 2];
    /// 16 bytes of each of `NI` rows -> four registers, lane r = one word of row r
    unsafe fn words(p: *const u8, rb: usize) -> [Self::I; 4];
    unsafe fn put(p: *mut u8, v: Self::I);
    /// the low byte of each lane
    unsafe fn put_bytes(p: *mut u8, v: Self::I);
    unsafe fn same(v: u32) -> Self::I;
    unsafe fn and(a: Self::I, b: Self::I) -> Self::I;
    unsafe fn or(a: Self::I, b: Self::I) -> Self::I;
    unsafe fn xor(a: Self::I, b: Self::I) -> Self::I;
    unsafe fn sub(a: Self::I, b: Self::I) -> Self::I;
    /// shift right, or left where `n` is negative
    unsafe fn shr(v: Self::I, n: i32) -> Self::I;
    /// the bits of `v / 1024` as `f32`
    unsafe fn in_1024ths(v: Self::I) -> Self::I;
}

pub struct Avx;
pub struct Avx2;
pub struct Avx512;

macro_rules! floats256 {
    () => {
        type F = __m256;
        const NF: usize = 8;
        #[inline(always)]
        unsafe fn zero() -> __m256 {
            _mm256_setzero_ps()
        }
        #[inline(always)]
        unsafe fn load(p: *const f32) -> __m256 {
            _mm256_loadu_ps(p)
        }
        #[inline(always)]
        unsafe fn store(p: *mut f32, v: __m256) {
            _mm256_storeu_ps(p, v)
        }
        #[inline(always)]
        unsafe fn all(v: f32) -> __m256 {
            _mm256_set1_ps(v)
        }
        #[inline(always)]
        unsafe fn add(a: __m256, b: __m256) -> __m256 {
            _mm256_add_ps(a, b)
        }
        #[inline(always)]
        unsafe fn masked(v: __m256, mask: u32) -> __m256 {
            _mm256_cvtepi32_ps(_mm256_castps_si256(_mm256_and_ps(v, _mm256_set1_ps(f32::from_bits(mask)))))
        }
    };
}

/// 4 x 4 words, turned.
#[inline(always)]
unsafe fn words128(p: *const u8, rb: usize) -> [__m128i; 4] {
    let at = |r: usize| _mm_loadu_si128(p.add(r * rb) as *const __m128i);
    let (a, b, c, d) = (at(0), at(1), at(2), at(3));
    let (t0, t1, t2, t3) = (_mm_unpacklo_epi32(a, b), _mm_unpackhi_epi32(a, b), _mm_unpacklo_epi32(c, d), _mm_unpackhi_epi32(c, d));
    [_mm_unpacklo_epi64(t0, t2), _mm_unpackhi_epi64(t0, t2), _mm_unpacklo_epi64(t1, t3), _mm_unpackhi_epi64(t1, t3)]
}

impl Lanes for Avx {
    floats256!();
    type I = __m128i;
    const NI: usize = 4;
    #[inline(always)]
    unsafe fn madd(a: __m256, b: __m256, c: __m256) -> __m256 {
        _mm256_add_ps(_mm256_mul_ps(a, b), c)
    }
    #[inline(always)]
    unsafe fn small(p: *const u8) -> __m256 {
        let v = _mm_loadl_epi64(p as *const __m128i);
        _mm256_cvtepi32_ps(_mm256_insertf128_si256::<1>(_mm256_castsi128_si256(_mm_cvtepi8_epi32(v)), _mm_cvtepi8_epi32(_mm_srli_si128::<4>(v))))
    }
    #[inline(always)]
    unsafe fn look(p: *const u8, table: &[u8; 16], flip: u32) -> [__m256; 2] {
        let (t, m, f) = (_mm_loadu_si128(table.as_ptr() as *const __m128i), _mm_set1_epi8(15), _mm_set1_epi32(flip as i32));
        let (a, b) = (_mm_loadu_si128(p as *const __m128i), _mm_loadu_si128(p.add(16) as *const __m128i));
        let at = |i: __m128i| _mm_xor_si128(_mm_shuffle_epi8(t, _mm_and_si128(i, m)), f);
        let two = |a: __m128i, b: __m128i| _mm256_castsi256_ps(_mm256_insertf128_si256::<1>(_mm256_castsi128_si256(a), b));
        [two(at(a), at(b)), two(at(_mm_srli_epi16::<4>(a)), at(_mm_srli_epi16::<4>(b)))]
    }
    #[inline(always)]
    unsafe fn words(p: *const u8, rb: usize) -> [__m128i; 4] {
        words128(p, rb)
    }
    #[inline(always)]
    unsafe fn put(p: *mut u8, v: __m128i) {
        _mm_storeu_si128(p as *mut __m128i, v)
    }
    #[inline(always)]
    unsafe fn put_bytes(p: *mut u8, v: __m128i) {
        let v = _mm_shuffle_epi8(v, _mm_setr_epi8(0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1));
        (p as *mut i32).write_unaligned(_mm_cvtsi128_si32(v))
    }
    #[inline(always)]
    unsafe fn same(v: u32) -> __m128i {
        _mm_set1_epi32(v as i32)
    }
    #[inline(always)]
    unsafe fn and(a: __m128i, b: __m128i) -> __m128i {
        _mm_and_si128(a, b)
    }
    #[inline(always)]
    unsafe fn or(a: __m128i, b: __m128i) -> __m128i {
        _mm_or_si128(a, b)
    }
    #[inline(always)]
    unsafe fn xor(a: __m128i, b: __m128i) -> __m128i {
        _mm_xor_si128(a, b)
    }
    #[inline(always)]
    unsafe fn sub(a: __m128i, b: __m128i) -> __m128i {
        _mm_sub_epi32(a, b)
    }
    #[inline(always)]
    unsafe fn shr(v: __m128i, n: i32) -> __m128i {
        if n < 0 { _mm_sll_epi32(v, _mm_cvtsi32_si128(-n)) } else { _mm_srl_epi32(v, _mm_cvtsi32_si128(n)) }
    }
    #[inline(always)]
    unsafe fn in_1024ths(v: __m128i) -> __m128i {
        _mm_castps_si128(_mm_mul_ps(_mm_cvtepi32_ps(v), _mm_set1_ps(1.0 / 1024.0)))
    }
}

impl Lanes for Avx2 {
    floats256!();
    type I = __m256i;
    const NI: usize = 8;
    #[inline(always)]
    unsafe fn madd(a: __m256, b: __m256, c: __m256) -> __m256 {
        _mm256_fmadd_ps(a, b, c)
    }
    #[inline(always)]
    unsafe fn small(p: *const u8) -> __m256 {
        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(p as *const __m128i)))
    }
    #[inline(always)]
    unsafe fn look(p: *const u8, table: &[u8; 16], flip: u32) -> [__m256; 2] {
        let (t, m, f) = (_mm256_broadcastsi128_si256(_mm_loadu_si128(table.as_ptr() as *const __m128i)), _mm256_set1_epi8(15), _mm256_set1_epi32(flip as i32));
        let v = _mm256_loadu_si256(p as *const __m256i);
        let at = |i: __m256i| _mm256_castsi256_ps(_mm256_xor_si256(_mm256_shuffle_epi8(t, _mm256_and_si256(i, m)), f));
        [at(v), at(_mm256_srli_epi16::<4>(v))]
    }
    #[inline(always)]
    unsafe fn words(p: *const u8, rb: usize) -> [__m256i; 4] {
        let at = |r: usize| _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(_mm_loadu_si128(p.add(r * rb) as *const __m128i)), _mm_loadu_si128(p.add((r + 4) * rb) as *const __m128i));
        let (a, b, c, d) = (at(0), at(1), at(2), at(3));
        let (t0, t1, t2, t3) = (_mm256_unpacklo_epi32(a, b), _mm256_unpackhi_epi32(a, b), _mm256_unpacklo_epi32(c, d), _mm256_unpackhi_epi32(c, d));
        [_mm256_unpacklo_epi64(t0, t2), _mm256_unpackhi_epi64(t0, t2), _mm256_unpacklo_epi64(t1, t3), _mm256_unpackhi_epi64(t1, t3)]
    }
    #[inline(always)]
    unsafe fn put(p: *mut u8, v: __m256i) {
        _mm256_storeu_si256(p as *mut __m256i, v)
    }
    #[inline(always)]
    unsafe fn put_bytes(p: *mut u8, v: __m256i) {
        let k = _mm_setr_epi8(0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
        let v = _mm256_shuffle_epi8(v, _mm256_broadcastsi128_si256(k));
        (p as *mut i32).write_unaligned(_mm_cvtsi128_si32(_mm256_castsi256_si128(v)));
        (p.add(4) as *mut i32).write_unaligned(_mm_cvtsi128_si32(_mm256_extracti128_si256::<1>(v)));
    }
    #[inline(always)]
    unsafe fn same(v: u32) -> __m256i {
        _mm256_set1_epi32(v as i32)
    }
    #[inline(always)]
    unsafe fn and(a: __m256i, b: __m256i) -> __m256i {
        _mm256_and_si256(a, b)
    }
    #[inline(always)]
    unsafe fn or(a: __m256i, b: __m256i) -> __m256i {
        _mm256_or_si256(a, b)
    }
    #[inline(always)]
    unsafe fn xor(a: __m256i, b: __m256i) -> __m256i {
        _mm256_xor_si256(a, b)
    }
    #[inline(always)]
    unsafe fn sub(a: __m256i, b: __m256i) -> __m256i {
        _mm256_sub_epi32(a, b)
    }
    #[inline(always)]
    unsafe fn shr(v: __m256i, n: i32) -> __m256i {
        if n < 0 { _mm256_sll_epi32(v, _mm_cvtsi32_si128(-n)) } else { _mm256_srl_epi32(v, _mm_cvtsi32_si128(n)) }
    }
    #[inline(always)]
    unsafe fn in_1024ths(v: __m256i) -> __m256i {
        _mm256_castps_si256(_mm256_mul_ps(_mm256_cvtepi32_ps(v), _mm256_set1_ps(1.0 / 1024.0)))
    }
}

impl Lanes for Avx512 {
    type F = __m512;
    type I = __m512i;
    const NF: usize = 16;
    const NI: usize = 16;
    #[inline(always)]
    unsafe fn zero() -> __m512 {
        _mm512_setzero_ps()
    }
    #[inline(always)]
    unsafe fn load(p: *const f32) -> __m512 {
        _mm512_loadu_ps(p)
    }
    #[inline(always)]
    unsafe fn store(p: *mut f32, v: __m512) {
        _mm512_storeu_ps(p, v)
    }
    #[inline(always)]
    unsafe fn all(v: f32) -> __m512 {
        _mm512_set1_ps(v)
    }
    #[inline(always)]
    unsafe fn add(a: __m512, b: __m512) -> __m512 {
        _mm512_add_ps(a, b)
    }
    #[inline(always)]
    unsafe fn madd(a: __m512, b: __m512, c: __m512) -> __m512 {
        _mm512_fmadd_ps(a, b, c)
    }
    #[inline(always)]
    unsafe fn masked(v: __m512, mask: u32) -> __m512 {
        _mm512_cvtepi32_ps(_mm512_and_si512(_mm512_castps_si512(v), _mm512_set1_epi32(mask as i32)))
    }
    #[inline(always)]
    unsafe fn small(p: *const u8) -> __m512 {
        _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(p as *const __m128i)))
    }
    #[inline(always)]
    unsafe fn look(p: *const u8, table: &[u8; 16], flip: u32) -> [__m512; 2] {
        let (t, m, f) = (_mm512_broadcast_i32x4(_mm_loadu_si128(table.as_ptr() as *const __m128i)), _mm512_set1_epi8(15), _mm512_set1_epi32(flip as i32));
        let v = _mm512_loadu_si512(p as *const __m512i);
        let at = |i: __m512i| _mm512_castsi512_ps(_mm512_xor_si512(_mm512_shuffle_epi8(t, _mm512_and_si512(i, m)), f));
        [at(v), at(_mm512_srli_epi16::<4>(v))]
    }
    #[inline(always)]
    unsafe fn words(p: *const u8, rb: usize) -> [__m512i; 4] {
        let at = |r: usize| _mm_loadu_si128(p.add(r * rb) as *const __m128i);
        let row4 = |j: usize| {
            let v = _mm512_mask_broadcast_i32x4(_mm512_castsi128_si512(at(j)), 0x00f0, at(4 + j));
            _mm512_mask_broadcast_i32x4(_mm512_mask_broadcast_i32x4(v, 0x0f00, at(8 + j)), 0xf000, at(12 + j))
        };
        let (a, b, c, d) = (row4(0), row4(1), row4(2), row4(3));
        let (t0, t1, t2, t3) = (_mm512_unpacklo_epi32(a, b), _mm512_unpackhi_epi32(a, b), _mm512_unpacklo_epi32(c, d), _mm512_unpackhi_epi32(c, d));
        [_mm512_unpacklo_epi64(t0, t2), _mm512_unpackhi_epi64(t0, t2), _mm512_unpacklo_epi64(t1, t3), _mm512_unpackhi_epi64(t1, t3)]
    }
    #[inline(always)]
    unsafe fn put(p: *mut u8, v: __m512i) {
        _mm512_storeu_si512(p as *mut __m512i, v)
    }
    #[inline(always)]
    unsafe fn put_bytes(p: *mut u8, v: __m512i) {
        _mm_storeu_si128(p as *mut __m128i, _mm512_cvtepi32_epi8(v))
    }
    #[inline(always)]
    unsafe fn same(v: u32) -> __m512i {
        _mm512_set1_epi32(v as i32)
    }
    #[inline(always)]
    unsafe fn and(a: __m512i, b: __m512i) -> __m512i {
        _mm512_and_si512(a, b)
    }
    #[inline(always)]
    unsafe fn or(a: __m512i, b: __m512i) -> __m512i {
        _mm512_or_si512(a, b)
    }
    #[inline(always)]
    unsafe fn xor(a: __m512i, b: __m512i) -> __m512i {
        _mm512_xor_si512(a, b)
    }
    #[inline(always)]
    unsafe fn sub(a: __m512i, b: __m512i) -> __m512i {
        _mm512_sub_epi32(a, b)
    }
    #[inline(always)]
    unsafe fn shr(v: __m512i, n: i32) -> __m512i {
        if n < 0 { _mm512_sll_epi32(v, _mm_cvtsi32_si128(-n)) } else { _mm512_srl_epi32(v, _mm_cvtsi32_si128(n)) }
    }
    #[inline(always)]
    unsafe fn in_1024ths(v: __m512i) -> __m512i {
        _mm512_castps_si512(_mm512_mul_ps(_mm512_cvtepi32_ps(v), _mm512_set1_ps(1.0 / 1024.0)))
    }
}

/// `$b` for `$k` = 0 to 3, written out, so that what hangs on `$k` (shifts above all) is settled when the code is compiled.
macro_rules! four {
    ($k:ident => $b:expr) => {{
        { let $k = 0usize; $b; }
        { let $k = 1usize; $b; }
        { let $k = 2usize; $b; }
        { let $k = 3usize; $b; }
    }};
}
macro_rules! eight {
    ($k:ident => $b:expr) => {{
        four!(k => { let $k = k; $b; });
        four!(k => { let $k = k + 4; $b; });
    }};
}

/// Grid index -> eight codes of 4 bits, and the sign bits to put on them.
struct Tables {
    xxs3: [u16; 256],
    s3: [u16; 512],
    s2: [u32; 1024],
    xs2: [u32; 512],
    xxs2: [u32; 256],
    /// 8 sign bits -> bit 3 of 8 codes
    sign: [u32; 256],
    /// the same from 7 bits; the eighth makes the number of signs even
    sign7: [u32; 128],
    /// IQ3_S: magnitude index ^ 7 where negative, ^ 8 where not, is a code whose value is 2 * code - 15
    flip: [u32; 256],
    e8m0: [f32; 256],
}
static TABLES: LazyLock<Box<Tables>> = LazyLock::new(|| {
    let codes = |grid: u64, n: usize, mags: &[i8]| (0..n).fold(0u32, |v, j| v | (mags.iter().position(|m| *m as u8 == (grid >> (8 * j)) as u8).expect("a magnitude of the grid") as u32) << (4 * j));
    let spread = |bits: usize, one: u32, none: u32| (0..8).fold(0u32, |v, j| v | (if bits >> j & 1 == 1 { one } else { none }) << (4 * j));
    Box::new(Tables {
        xxs3: std::array::from_fn(|i| codes(IQ3XXS_GRID[i] as u64, 4, &MX) as u16),
        s3: std::array::from_fn(|i| codes(IQ3S_GRID[i] as u64, 4, &[1, 3, 5, 7, 9, 11, 13, 15]) as u16),
        s2: std::array::from_fn(|i| codes(IQ2S_GRID[i], 8, &M2)),
        xs2: std::array::from_fn(|i| codes(IQ2XS_GRID[i], 8, &M2)),
        xxs2: std::array::from_fn(|i| codes(IQ2XXS_GRID[i], 8, &M2)),
        sign: std::array::from_fn(|i| spread(i, 8, 0)),
        sign7: std::array::from_fn(|i| spread(KSIGNS_IQ2XS[i] as usize, 8, 0)),
        flip: std::array::from_fn(|i| spread(i, 7, 8)),
        e8m0: std::array::from_fn(|i| e8m0_half(i as u8)),
    })
});

/// The half-precision numbers at byte `at` of 16 rows, times `by`.
#[inline(always)]
unsafe fn halves(p: *const u8, rb: usize, at: usize, by: f32, to: *mut u8) {
    let h: [u16; 16] = std::array::from_fn(|r| (p.add(r * rb + at) as *const u16).read_unaligned());
    for i in 0..2 {
        let v = _mm256_cvtph_ps(_mm_loadu_si128(h.as_ptr().add(8 * i) as *const __m128i));
        _mm256_storeu_ps((to as *mut f32).add(8 * i), _mm256_mul_ps(v, _mm256_set1_ps(by)));
    }
}

/// 16 rows x 256 columns (`n` columns, for the types with blocks of 32 or 64) from the file's bytes at `p`, a row every `rb`, to a tile.
#[inline(always)]
unsafe fn unpack<L: Lanes, const TY: u32>(p: *const u8, rb: usize, n: usize, t: *mut u8, tb: &Tables) {
    let (v, d) = (t.add(values(TY)), t.add(at_d(TY)));
    match TY {
        Q4K | Q5K => (halves(p, rb, 0, 1.0, d), halves(p, rb, 2, 1.0, d.add(64))),
        Q2K => (halves(p, rb, 80, 1.0, d), halves(p, rb, 82, 1.0, d.add(64))),
        Q3K => (halves(p, rb, 108, 1.0, d), ()),
        Q6K => (halves(p, rb, 208, 1.0, d), ()),
        IQ4XS => (halves(p, rb, 0, 1.0, d), ()),
        IQ3S => (halves(p, rb, 0, 2.0, d), ()),
        IQ3XXS => (halves(p, rb, 0, 0.25, d), ()),
        IQ2S | IQ2XS | IQ2XXS => (halves(p, rb, 0, 0.125, d), ()),
        Q40 | IQ4NL | Q80 => ((0..n / 32).for_each(|g| halves(p, rb, g * step(TY), 1.0, t.add(64 * g))), ()),
        MXFP4 => {
            for b in 0..n / 32 {
                for r in 0..ROWS {
                    (t as *mut f32).add(16 * b + r).write(tb.e8m0[*p.add(r * rb + 17 * b) as usize]);
                }
            }
            ((), ())
        }
        _ => ((), ()), // NVFP4: below, in the lanes
    };
    for part in 0..ROWS / L::NI {
        let (p, v) = (p.add(part * L::NI * rb), v.add(part * L::NI * 4));
        let scale = |g: usize, s: L::I| L::put_bytes(t.add(16 * g + part * L::NI), s);
        let min = |g: usize, s: L::I| L::put_bytes(t.add(at_mins(TY) + 16 * g + part * L::NI), s);
        let put = |w: usize, i: L::I| L::put(v.add(64 * w), i);
        let words = |at: usize| L::words(p.add(at), rb);
        let (m4, one) = (L::same(0x0f0f0f0f), L::same(1));
        let odd = |v: L::I, n: i32| L::or(L::and(L::shr(v, n), L::same(30)), one); // 2 * (4 bits) + 1
        match TY {
            Q4K | Q5K => {
                let h = words(0);
                let (m6, m2) = (L::same(0x3f3f3f3f), L::same(0x30303030));
                let (s0, n0) = (L::and(h[1], m6), L::and(h[2], m6));
                let s1 = L::or(L::and(h[3], m4), L::and(L::shr(h[1], 2), m2));
                let n1 = L::or(L::and(L::shr(h[3], 4), m4), L::and(L::shr(h[2], 2), m2));
                four!(g => {
                    scale(g, L::shr(s0, 8 * g as i32));
                    scale(g + 4, L::shr(s1, 8 * g as i32));
                    min(g, L::shr(n0, 8 * g as i32));
                    min(g + 4, L::shr(n1, 8 * g as i32));
                });
                if TY == Q4K {
                    for k in 0..8 {
                        let w = words(16 + 16 * k);
                        for j in 0..4 {
                            put(4 * k + j, L::xor(w[j], L::same(1 << 31)));
                        }
                    }
                } else {
                    let (h, m5) = ([words(16), words(32)], L::same(0x10101010));
                    eight!(k => {
                        let w = words(48 + 16 * k);
                        for j in 0..4 {
                            // bit 2g of the high byte belongs to the low nibbles, bit 2g + 1 to the high ones
                            let (g, at, up) = (k / 2, 4 * (k & 1) + j, h[k & 1][j]);
                            put(16 * g + at, L::or(L::and(w[j], m4), L::and(L::shr(up, 2 * g as i32 - 4), m5)));
                            put(16 * g + 8 + at, L::or(L::and(L::shr(w[j], 4), m4), L::and(L::shr(up, 2 * g as i32 - 3), m5)));
                        }
                    });
                }
            }
            Q6K => {
                let s = words(192);
                four!(i => four!(j => scale(4 * i + j, L::shr(s[i], 8 * j as i32))));
                for h in 0..2 {
                    let l = [words(64 * h), words(64 * h + 16), words(64 * h + 32), words(64 * h + 48)];
                    let u = [words(128 + 32 * h), words(144 + 32 * h)];
                    four!(g => for w in 0..8 {
                        let (lo, hi) = (L::shr(l[2 * (g & 1) + w / 4][w % 4], 4 * (g / 2) as i32), L::shr(u[w / 4][w % 4], 2 * g as i32 - 4));
                        put(32 * h + 8 * g + w, L::or(L::and(lo, m4), L::and(hi, L::same(0x30303030))));
                    });
                }
            }
            Q2K => {
                let s = words(0);
                four!(i => four!(j => {
                    let s = L::shr(s[i], 8 * j as i32);
                    scale(4 * i + j, L::and(s, L::same(15)));
                    min(4 * i + j, L::and(L::shr(s, 4), L::same(15)));
                }));
                for k in 0..4 {
                    let w = words(16 + 16 * k);
                    for j in 0..4 {
                        put(8 * k + j, w[j]);
                        put(8 * k + 4 + j, L::shr(w[j], 2));
                    }
                }
            }
            Q3K => {
                let s = words(92); // the last 4 bytes of the values, then the scales
                let (a0, a1, up) = (s[1], s[2], s[3]);
                let low = [a0, a1, L::shr(a0, 4), L::shr(a1, 4)];
                four!(i => {
                    let a = L::or(L::and(low[i], m4), L::and(L::shr(up, 2 * i as i32 - 4), L::same(0x30303030)));
                    four!(j => scale(4 * i + j, L::sub(L::and(L::shr(a, 8 * j as i32), L::same(63)), L::same(32))));
                });
                let (h, low) = ([words(0), words(16)], L::same(0x33333333));
                let (b2, b6) = (L::same(0x04040404), L::same(0x40404040));
                four!(k => {
                    let (w, n) = (words(32 + 16 * k), 4 * (k / 2) as i32);
                    for j in 0..4 {
                        let h = h[k & 1][j];
                        let of = |w: L::I, j: i32| L::or(L::and(w, low), L::or(L::and(L::shr(h, n + j - 2), b2), L::and(L::shr(h, n + j + 2 - 6), b6)));
                        put(8 * k + j, of(w[j], 0));
                        put(8 * k + 4 + j, of(L::shr(w[j], 2), 1));
                    }
                });
            }
            IQ4XS => {
                let h = words(0);
                eight!(g => {
                    let lo = L::and(L::shr(h[1], 4 * g as i32), L::same(15));
                    scale(g, L::sub(L::or(lo, L::and(L::shr(h[0], 12 + 2 * g as i32), L::same(0x30))), L::same(32)));
                });
                for k in 0..8 {
                    let w = words(8 + 16 * k);
                    (0..4).for_each(|j| put(4 * k + j, w[j]));
                }
            }
            Q40 | IQ4NL | MXFP4 => {
                for g in 0..n / 32 {
                    let w = words(g * step(TY) + if TY == MXFP4 { 1 } else { 2 });
                    for j in 0..4 {
                        put(4 * g + j, if TY == Q40 { L::xor(w[j], L::same(1 << 31)) } else { w[j] });
                    }
                }
            }
            NVFP4 => {
                for b in 0..n / 64 {
                    let (d, w, u) = (words(36 * b)[0], words(36 * b + 4), words(36 * b + 20));
                    four!(g => {
                        // e << 3 | m, `ue4m3_half`: the bits of (1 + m / 8) * 2^(e - 8), m / 1024 where e is 0, and 0 for 127
                        let (x, zero) = (L::and(L::shr(d, 8 * g as i32), L::same(127)), L::same(0));
                        let add = |v: L::I, k: u32| L::sub(v, L::same(k.wrapping_neg()));
                        let whole = L::sub(zero, L::and(L::shr(add(L::and(x, L::same(120)), 120), 7), one));
                        let none = L::sub(L::and(L::shr(add(x, 1), 7), one), one); // all ones unless x is 127
                        let big = L::and(L::and(add(L::shr(x, -20), 119 << 23), whole), none);
                        let small = L::in_1024ths(L::and(x, L::xor(L::same(7), L::and(whole, L::same(7)))));
                        L::put(t.add(64 * (4 * b + g) + 4 * part * L::NI), L::or(big, small));
                    });
                    four!(j => { put(8 * b + j, w[j]); put(8 * b + 4 + j, u[j]) });
                }
            }
            Q80 => {
                let up = L::same(0x00808080);
                for g in 0..n / 32 {
                    let (w, u) = (words(34 * g + 2), words(34 * g + 18));
                    four!(j => { put(8 * g + j, L::xor(w[j], up)); put(8 * g + 4 + j, L::xor(u[j], up)) });
                }
            }
            IQ2S | IQ2XS => {
                let z = words(if TY == IQ2S { 66 } else { 58 });
                eight!(g => {
                    let z = L::shr(z[2 + g / 4], 8 * (g & 3) as i32);
                    scale(2 * g, odd(z, -1));
                    scale(2 * g + 1, odd(z, 3));
                });
            }
            IQ3XXS => {
                let z = [words(66), words(82)];
                (0..8).for_each(|g| scale(g, L::or(L::and(L::shr(z[g / 4][g % 4], 27), L::same(30)), one)));
            }
            IQ3S => {
                let z = words(94);
                eight!(g => scale(g, odd(z[3], 4 * g as i32 - 1)));
            }
            _ => {
                let z = [words(2), words(18), words(34), words(50)];
                for g in 0..8 {
                    let s = odd(z[g / 2][2 * (g & 1) + 1], 27);
                    scale(2 * g, s);
                    scale(2 * g + 1, s);
                }
            }
        }
    }
    // grids: one lookup a row and four or eight columns, whatever the width
    if matches!(TY, IQ2S | IQ2XS | IQ2XXS | IQ3S | IQ3XXS) {
        for r in 0..ROWS {
            let (p, v) = (p.add(r * rb), (v as *mut u32).add(r));
            let b = |i: usize| *p.add(i) as usize;
            let u32_at = |i: usize| (p.add(i) as *const u32).read_unaligned() as usize;
            // volatile, or the compiler makes gathers of these lookups, which many processors run in microcode since 2023
            let put = |w: usize, c: u32| v.add(16 * w).write_volatile(c);
            for g in 0..8 {
                match TY {
                    IQ2S => {
                        let h = b(66 + g) << 8;
                        four!(k => put(4 * g + k, tb.s2[b(2 + 4 * g + k) | h >> (2 * k) & 0x300] | tb.sign[b(34 + 4 * g + k)]));
                    }
                    IQ2XS => four!(k => {
                        let q = (p.add(2 + 8 * g + 2 * k) as *const u16).read_unaligned() as usize;
                        put(4 * g + k, tb.xs2[q & 511] | tb.sign7[q >> 9])
                    }),
                    IQ2XXS => {
                        let s = u32_at(6 + 8 * g);
                        four!(k => put(4 * g + k, tb.xxs2[b(2 + 8 * g + k)] | tb.sign7[s >> (7 * k) & 127]));
                    }
                    IQ3XXS => {
                        let s = u32_at(66 + 4 * g);
                        four!(k => put(4 * g + k, (tb.xxs3[b(2 + 8 * g + 2 * k)] as u32 | (tb.xxs3[b(3 + 8 * g + 2 * k)] as u32) << 16) | tb.sign7[s >> (7 * k) & 127]));
                    }
                    _ => {
                        let h = b(66 + g);
                        four!(k => {
                            let (i, j) = (b(2 + 8 * g + 2 * k) | h << (8 - 2 * k) & 256, b(3 + 8 * g + 2 * k) | h << (7 - 2 * k) & 256);
                            // the last code of a word is read as a signed number: 8 less
                            put(4 * g + k, (tb.s3[i] as u32 | (tb.s3[j] as u32) << 16) ^ tb.flip[b(74 + 4 * g + k)] ^ 1 << 31)
                        });
                    }
                }
            }
        }
    }
}

/// `y[0..16]` + the rows of a tile x a prepared block of activations of which `n` columns count.
#[inline(always)]
unsafe fn mul<L: Lanes, const TY: u32>(t: *const u8, x: *const f32, n: usize, y: *mut f32) {
    let f = const { form(TY) };
    let table = &const { levels(TY) };
    // words that share their scale (or two, with `split`), and how many such pieces there are
    let (per, pieces) = match f.codes {
        Codes::Bytes => (f.group / 4, n / f.group),
        _ if f.split => (f.group / 4, n / (2 * f.group)),
        _ => (f.group / 8, n / f.group),
    };
    let bits = if TY == Q2K { 3 } else { 15 };
    for part in 0..ROWS / L::NF {
        let mut s = L::zero();
        let lane = part * L::NF;
        let scale = |g: usize| if f.floats { L::load((t as *const f32).add(16 * g + lane)) } else { L::small(t.add(16 * g + lane)) };
        for i in 0..pieces {
            let mut a = [L::zero(); 8];
            for w in 0..per {
                let (q, x) = (t.add(values(TY) + 64 * (i * per + w) + 4 * lane), x.add((i * per + w) * if matches!(f.codes, Codes::Bytes) { 4 } else { 8 }));
                macro_rules! each {
                    ($v:expr, $mask:expr, $x:expr, $to:expr) => {
                        a[$to] = L::madd(L::masked($v, $mask), L::all(*x.add($x)), a[$to])
                    };
                }
                match f.codes {
                    Codes::Nibbles => {
                        let v = L::load(q as *const f32);
                        each!(v, bits, 0, 0);
                        each!(v, bits << 4, 1, 1);
                        each!(v, bits << 8, 2, 2);
                        each!(v, bits << 12, 3, 3);
                        each!(v, bits << 16, 4, 4);
                        each!(v, bits << 20, 5, 5);
                        each!(v, bits << 24, 6, 6);
                        each!(v, bits << 28, 7, 7);
                    }
                    Codes::Levels => {
                        let [u, v] = L::look(q, table, if wide(TY) { 0x00808080 } else { 0 });
                        each!(u, 0xff, 0, 0);
                        each!(u, 0xff00, 1, 1);
                        each!(u, 0xff0000, 2, 2);
                        each!(u, 0xff000000, 3, 3);
                        each!(v, 0xff, 4, 4);
                        each!(v, 0xff00, 5, 5);
                        each!(v, 0xff0000, 6, 6);
                        each!(v, 0xff000000, 7, 7);
                    }
                    Codes::Bytes => {
                        let (v, k) = (L::load(q as *const f32), 4 * (w & 1));
                        each!(v, 0xff, 0, k);
                        each!(v, 0xff00, 1, k + 1);
                        each!(v, 0xff0000, 2, k + 2);
                        each!(v, 0xff000000, 3, k + 3);
                    }
                }
            }
            let four = |a: L::F, b: L::F, c: L::F, d: L::F| L::add(L::add(a, b), L::add(c, d));
            let off = |g: usize, a: L::F| L::madd(L::add(a, L::all(*x.add(256 + g))), scale(g), s);
            if f.split {
                // Q4_K: groups 2i and 2i + 1. Q2_K, Q3_K: pieces run half, bit pair, 16 columns
                let (g, h) = if f.group == 32 { (2 * i, 2 * i + 1) } else { (8 * (i / 4) + 2 * (i % 2) + i % 4 / 2, 8 * (i / 4) + 2 * (i % 2) + i % 4 / 2 + 4) };
                s = off(g, four(a[0], a[2], a[4], a[6]));
                let off = |g: usize, a: L::F| L::madd(L::add(a, L::all(*x.add(256 + g))), scale(g), s);
                s = off(h, four(a[1], a[3], a[5], a[7]));
            } else {
                s = off(i, L::add(four(a[0], a[1], a[2], a[3]), four(a[4], a[5], a[6], a[7])));
            }
        }
        let y = y.add(lane);
        let mut out = L::load(y);
        if f.floats {
            out = L::add(out, s);
        } else {
            let d = (t.add(at_d(TY)) as *const f32).add(lane);
            out = L::madd(s, L::load(d), out);
            if f.mins {
                let m = (0..groups(TY)).fold(L::zero(), |m, g| L::madd(L::all(-*x.add(272 + g)), L::small(t.add(at_mins(TY) + 16 * g + lane)), m));
                out = L::madd(m, L::load(d.add(16)), out);
            }
        }
        L::store(y, out);
    }
}

/// The lengths of one call; checked by `wave::fits`.
#[derive(Clone, Copy)]
pub struct Call {
    pub packed: bool,
    pub rows: usize,
    pub cols: usize,
    /// from one row of the file to the next, in bytes
    pub rb: usize,
    pub tokens: usize,
}

#[inline(always)]
unsafe fn rows<L: Lanes, const TY: u32>(c: Call, p: *const u8, x: *const f32, y: *mut f32) {
    #[repr(C, align(64))]
    struct Buf([u8; LONGEST]);
    const { assert!(tile(TY) <= LONGEST) };
    let tb = &**TABLES;
    let mut buf = std::mem::MaybeUninit::<Buf>::uninit();
    let buf = buf.as_mut_ptr() as *mut u8;
    let (blocks, rb) = (c.cols.div_ceil(256), c.rb);
    // rows further apart than their own bytes: pieces of longer rows, each a stretch of its own
    let apart = !c.packed && rb > c.cols / 32 * block(TY) / 8;
    let here = if c.packed { blocks * tile(TY) } else { ROWS * rb };
    let share = if c.packed { tile(TY) } else { ROWS * block(TY) };
    let len = c.rows / ROWS * here;
    // as in wave16.rs: sixteen streams the processor does not see coming
    (0..if apart { 0 } else { here }).step_by(64).for_each(|o| _mm_prefetch::<_MM_HINT_T0>(p.add(o) as *const i8));
    std::slice::from_raw_parts_mut(y, c.rows * c.tokens).fill(0.0);
    for i in 0..c.rows / ROWS {
        let (p, y) = (p.add(i * here), y.add(i * ROWS * c.tokens));
        for b in 0..blocks {
            if apart {
                (0..if (i + 1) * here < len { ROWS } else { 0 }).for_each(|r| _mm_prefetch::<_MM_HINT_T0>(p.add(here + r * rb + b * block(TY)) as *const i8));
            } else if (i + 1) * here < len {
                (b * share..((b + 1) * share).min(here)).step_by(64).for_each(|o| _mm_prefetch::<_MM_HINT_T0>(p.add(here + o) as *const i8));
            }
            let n = (c.cols - 256 * b).min(256);
            let t = if c.packed {
                p.add(b * tile(TY))
            } else {
                unpack::<L, TY>(p.add(b * block(TY)), rb, n, buf, tb);
                buf as *const u8
            };
            (0..c.tokens).for_each(|k| mul::<L, TY>(t, x.add((k * blocks + b) * PER), n, y.add(ROWS * k)));
        }
    }
}

#[inline(always)]
unsafe fn pack_rows<L: Lanes, const TY: u32>(c: Call, p: *const u8, to: *mut u8) {
    let (blocks, rb, tb) = (c.cols.div_ceil(256), c.rb, &**TABLES);
    for (i, b) in (0..c.rows / ROWS).flat_map(|i| (0..blocks).map(move |b| (i, b))) {
        unpack::<L, TY>(p.add(i * ROWS * rb + b * block(TY)), rb, (c.cols - 256 * b).min(256), to.add((i * blocks + b) * tile(TY)), tb);
    }
}

macro_rules! by_type {
    ($ty:expr, $f:ident$(::<$l:ty>)?($($a:expr),*)) => { by_type!(@ $ty, $f, [$($l)?], ($($a),*), Q4K Q5K Q6K Q2K Q3K IQ4XS IQ3XXS IQ3S IQ2S IQ2XS IQ2XXS Q40 IQ4NL MXFP4 NVFP4 Q80) };
    (@ $ty:expr, $f:ident, [], $a:tt, $($t:ident)*) => { match $ty { $($t => by_type!(! $f::<$t> $a),)* _ => unreachable!("weight type {}", $ty) } };
    (@ $ty:expr, $f:ident, [$l:ty], $a:tt, $($t:ident)*) => { match $ty { $($t => by_type!(! $f::<$l, $t> $a),)* _ => unreachable!("weight type {}", $ty) } };
    (! $f:ident::<$($g:ty),*> ($($a:expr),*)) => { $f::<$($g),*>($($a),*) };
}

/// The activations as the loop wants them for a weight type.
pub fn ready(ty: u32, x: &[f32], cols: usize) -> Vec<f32> {
    by_type!(ty, prepare(x, cols))
}

macro_rules! level {
    ($l:ident, $run:ident, $pack:ident, $($feature:tt)*) => {
        /// Rows times `tokens` prepared activation rows, in the order of [`crate::wave::Wave::rows`].
        ///
        /// # Safety
        /// The processor has the level, and the lengths were checked with `wave::fits`.
        pub unsafe fn $run(ty: u32, c: Call, p: *const u8, x: &[f32], y: &mut [f32]) {
            #[target_feature($($feature)*)]
            unsafe fn of<const TY: u32>(c: Call, p: *const u8, x: *const f32, y: *mut f32) {
                rows::<$l, TY>(c, p, x, y)
            }
            by_type!(ty, of(c, p, x.as_ptr(), y.as_mut_ptr()))
        }
        /// Rows of the file -> tiles.
        ///
        /// # Safety
        /// As above.
        pub unsafe fn $pack(ty: u32, c: Call, bytes: &[u8], to: &mut [u8]) {
            #[target_feature($($feature)*)]
            unsafe fn of<const TY: u32>(c: Call, p: *const u8, to: *mut u8) {
                pack_rows::<$l, TY>(c, p, to)
            }
            by_type!(ty, of(c, bytes.as_ptr(), to.as_mut_ptr()))
        }
    };
}
level!(Avx, run_avx, pack_avx, enable = "avx,f16c");
level!(Avx2, run_avx2, pack_avx2, enable = "avx2,fma,f16c");
level!(Avx512, run_avx512, pack_avx512, enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma,f16c");

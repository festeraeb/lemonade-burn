//! Exact CPU row kernels for the K-quants (Q4_K, Q5_K, Q6_K) and the i-quants a mixed 2 to 3 bit file uses for its experts
//! (IQ2_S, IQ3_XXS, IQ3_S: grid values, a sign bit a value, a scale every 16 or 32 values): f32 activations, weights unpacked in SIMD registers.
//!
//! The arithmetic of `dequant_row` followed by a dot: no activation rounding. Only the summation order differs (lanes, fused
//! multiply-add, and the block minimums of Q4_K / Q5_K taken out of the sum: `sum((d q - m) x) = d sum(q x) - m sum(x)`, with
//! the sums of `x` over 32 values computed once an activation row, [`ActF32`]). Layouts: `types.rs`.
//! Two sets: AVX-512 (16 floats a register, fused multiply-add) and AVX (8 floats a register, 128-bit integer unpacking, no FMA: the
//! Sandy Bridge / Ivy Bridge Xeons, and every AVX2 CPU without AVX-512). Other CPUs and other types take the reference path, which the
//! caller can time and then avoid.

use crate::types::GgmlType;
#[cfg(target_arch = "x86_64")]
use half::f16;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// One activation row and its sums over groups of 32 values.
pub struct ActF32<'a> {
    pub x: &'a [f32],
    sums: Vec<f32>,
}

impl<'a> ActF32<'a> {
    pub fn new(x: &'a [f32]) -> Self {
        ActF32 { x, sums: x.chunks(32).map(|c| c.iter().sum()).collect() }
    }
}

/// Which K-quant row kernel runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KLevel {
    /// dequantise the row, then a scalar dot
    Reference,
    /// AVX + SSE4.1 (no AVX2, no FMA needed)
    Avx,
    /// AVX-512 F + BW
    Avx512,
}

/// The best K-quant kernel this CPU has.
pub fn k_level() -> KLevel {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") {
            return KLevel::Avx512;
        }
        if is_x86_feature_detected!("avx") && is_x86_feature_detected!("sse4.1") {
            return KLevel::Avx;
        }
    }
    KLevel::Reference
}

/// Every kernel this CPU can run, the reference first (for tests and timings).
pub fn k_levels() -> Vec<KLevel> {
    let mut v = vec![KLevel::Reference];
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx") && is_x86_feature_detected!("sse4.1") {
            v.push(KLevel::Avx);
        }
        if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") {
            v.push(KLevel::Avx512);
        }
    }
    v
}

/// Has this type a fast kernel on this CPU?
pub fn is_fast(ty: GgmlType) -> bool {
    matches!(ty, GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K | GgmlType::IQ2S | GgmlType::IQ3XXS | GgmlType::IQ3S) && k_level() != KLevel::Reference
}

/// Dot of one row with the activations on kernel `level` (panics if the CPU lacks it). `scratch` (`x.len()` values) is used by the
/// reference path only.
#[inline]
pub fn dot_row(level: KLevel, ty: GgmlType, row: &[u8], a: &ActF32<'_>, scratch: &mut [f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if level != KLevel::Reference {
        let per = match ty {
            GgmlType::Q4K => 144,
            GgmlType::Q5K => 176,
            GgmlType::Q6K => 210,
            GgmlType::IQ2S => 82,
            GgmlType::IQ3XXS => 98,
            GgmlType::IQ3S => 110,
            _ => 0,
        };
        if per != 0 {
            assert!(row.len() / per * 256 == a.x.len() && row.len() % per == 0);
            if level == KLevel::Avx512 {
                assert!(is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw"));
                // SAFETY: the features and the row's length were checked on the lines above
                return unsafe {
                    match ty {
                        GgmlType::Q4K => k45::<false>(row, a),
                        GgmlType::Q5K => k45::<true>(row, a),
                        GgmlType::IQ2S => iq::<82>(row, a),
                        GgmlType::IQ3XXS => iq::<98>(row, a),
                        GgmlType::IQ3S => iq::<110>(row, a),
                        _ => k6(row, a),
                    }
                };
            }
            assert!(is_x86_feature_detected!("avx") && is_x86_feature_detected!("sse4.1"));
            // SAFETY: the features and the row's length were checked on the lines above
            return unsafe {
                match ty {
                    GgmlType::Q4K => k45_avx::<false>(row, a),
                    GgmlType::Q5K => k45_avx::<true>(row, a),
                    GgmlType::IQ2S => iq_avx::<82>(row, a),
                    GgmlType::IQ3XXS => iq_avx::<98>(row, a),
                    GgmlType::IQ3S => iq_avx::<110>(row, a),
                    _ => k6_avx(row, a),
                }
            };
        }
    }
    let _ = level;
    let s = &mut scratch[..a.x.len()];
    ty.dequant_row(row, s);
    s.iter().zip(a.x).map(|(w, x)| w * x).sum()
}

/// The eight 6-bit scales and mins of a Q4_K / Q5_K block, one a byte.
#[cfg(target_arch = "x86_64")]
#[inline]
fn scales_mins(b: &[u8]) -> ([u8; 8], [u8; 8]) {
    let w = |i: usize| u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]);
    let (a, m, h) = (w(0), w(4), w(8));
    let s_hi = (h & 0x0f0f_0f0f) | (((a >> 6) & 0x0303_0303) << 4);
    let m_hi = ((h >> 4) & 0x0f0f_0f0f) | (((m >> 6) & 0x0303_0303) << 4);
    let j = |lo: u32, hi: u32| ((lo as u64) | ((hi as u64) << 32)).to_le_bytes();
    (j(a & 0x3f3f_3f3f, s_hi), j(m & 0x3f3f_3f3f, m_hi))
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx2,fma")]
unsafe fn sum32(q: __m256i, xp: *const f32) -> __m512 {
    let lo = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_castsi256_si128(q)));
    let hi = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_extracti128_si256(q, 1)));
    _mm512_fmadd_ps(hi, _mm512_loadu_ps(xp.add(16)), _mm512_mul_ps(lo, _mm512_loadu_ps(xp)))
}

/// Q4_K (`Q5 = false`: 144-byte blocks) and Q5_K (a fifth bit a value in 32 bytes before the nibbles).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx2,fma")]
unsafe fn k45<const Q5: bool>(row: &[u8], a: &ActF32<'_>) -> f32 {
    let per = if Q5 { 176 } else { 144 };
    let m4 = _mm256_set1_epi8(0x0f);
    let one = _mm256_set1_epi8(1);
    let (mut acc0, mut acc1) = (_mm512_setzero_ps(), _mm512_setzero_ps());
    let mut mins = _mm256_setzero_ps();
    for (bi, b) in row.chunks_exact(per).enumerate() {
        let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
        let dmin = f16::from_le_bytes([b[2], b[3]]).to_f32();
        let (sc, mn) = scales_mins(&b[4..16]);
        let mv = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(mn.as_ptr() as *const __m128i)));
        mins = _mm256_fmadd_ps(_mm256_mul_ps(mv, _mm256_set1_ps(dmin)), _mm256_loadu_ps(a.sums.as_ptr().add(bi * 8)), mins);
        let xp = a.x.as_ptr().add(bi * 256);
        let mut qh = if Q5 { _mm256_loadu_si256(b.as_ptr().add(16) as *const __m256i) } else { _mm256_setzero_si256() };
        let qs = b.as_ptr().add(per - 128);
        for j in 0..4 {
            let q = _mm256_loadu_si256(qs.add(32 * j) as *const __m256i);
            let mut lo = _mm256_and_si256(q, m4);
            let mut hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), m4);
            if Q5 {
                lo = _mm256_or_si256(lo, _mm256_slli_epi16(_mm256_and_si256(qh, one), 4));
                hi = _mm256_or_si256(hi, _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 1), one), 4));
                qh = _mm256_srli_epi16(qh, 2);
            }
            acc0 = _mm512_fmadd_ps(_mm512_set1_ps(d * sc[2 * j] as f32), sum32(lo, xp.add(64 * j)), acc0);
            acc1 = _mm512_fmadd_ps(_mm512_set1_ps(d * sc[2 * j + 1] as f32), sum32(hi, xp.add(64 * j + 32)), acc1);
        }
    }
    let mut m = [0f32; 8];
    _mm256_storeu_ps(m.as_mut_ptr(), mins);
    _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1)) - m.iter().sum::<f32>()
}

/// Q6_K: 210-byte blocks, a signed 8-bit scale every 16 values, values minus 32.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx2,fma")]
unsafe fn k6(row: &[u8], a: &ActF32<'_>) -> f32 {
    let m4 = _mm256_set1_epi8(0x0f);
    let m2 = _mm256_set1_epi8(3);
    let c32 = _mm512_set1_epi32(32);
    let mut acc = [_mm512_setzero_ps(); 4];
    for (bi, b) in row.chunks_exact(210).enumerate() {
        let d = f16::from_le_bytes([b[208], b[209]]).to_f32();
        for h in 0..2 {
            let ql0 = _mm256_loadu_si256(b.as_ptr().add(64 * h) as *const __m256i);
            let ql1 = _mm256_loadu_si256(b.as_ptr().add(64 * h + 32) as *const __m256i);
            let qh = _mm256_loadu_si256(b.as_ptr().add(128 + 32 * h) as *const __m256i);
            let top = |v: __m256i| _mm256_slli_epi16(_mm256_and_si256(v, m2), 4);
            let q = [
                _mm256_or_si256(_mm256_and_si256(ql0, m4), top(qh)),
                _mm256_or_si256(_mm256_and_si256(ql1, m4), top(_mm256_srli_epi16(qh, 2))),
                _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4), top(_mm256_srli_epi16(qh, 4))),
                _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4), top(_mm256_srli_epi16(qh, 6))),
            ];
            let xp = a.x.as_ptr().add(bi * 256 + 128 * h);
            for (g, v) in q.into_iter().enumerate() {
                let cv = |p: __m128i| _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(p), c32));
                let s0 = d * b[192 + 8 * h + 2 * g] as i8 as f32;
                let s1 = d * b[192 + 8 * h + 2 * g + 1] as i8 as f32;
                let p0 = _mm512_mul_ps(cv(_mm256_castsi256_si128(v)), _mm512_loadu_ps(xp.add(32 * g)));
                let p1 = _mm512_mul_ps(cv(_mm256_extracti128_si256(v, 1)), _mm512_loadu_ps(xp.add(32 * g + 16)));
                acc[g] = _mm512_fmadd_ps(_mm512_set1_ps(s0), p0, _mm512_fmadd_ps(_mm512_set1_ps(s1), p1, acc[g]));
            }
        }
    }
    _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(acc[0], acc[1]), _mm512_add_ps(acc[2], acc[3])))
}

/// Values 32 `ib` .. 32 `ib` + 32 of an i-quant block of `PER` bytes: the 32 magnitudes, the 32 sign bits (1 = negative), and the
/// scales of the first and the last 16 values, without the block's own scale. Layouts: `types.rs`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn iq_group<const PER: usize>(b: &[u8; PER], ib: usize) -> ([u64; 4], u32, f32, f32) {
    use crate::iq_grids::{IQ2S_GRID, IQ3S_GRID, IQ3XXS_GRID, KSIGNS_IQ2XS};
    let u32_at = |i: usize| u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]);
    let two = |lo: u32, hi: u32| lo as u64 | (hi as u64) << 32;
    if PER == 82 {
        let (h, sc) = (b[66 + ib] as usize, b[74 + ib]);
        let g = |l: usize| IQ2S_GRID[b[2 + 4 * ib + l] as usize | ((h << (8 - 2 * l)) & 0x300)];
        ([g(0), g(1), g(2), g(3)], u32_at(34 + 4 * ib), (0.5 + (sc & 15) as f32) * 0.25, (0.5 + (sc >> 4) as f32) * 0.25)
    } else if PER == 98 {
        let ss = u32_at(66 + 4 * ib);
        let g = |l: usize| two(IQ3XXS_GRID[b[2 + 8 * ib + 2 * l] as usize], IQ3XXS_GRID[b[3 + 8 * ib + 2 * l] as usize]);
        let k = |l: u32| (KSIGNS_IQ2XS[((ss >> (7 * l)) & 127) as usize] as u32) << (8 * l);
        let sc = (0.5 + (ss >> 28) as f32) * 0.5;
        ([g(0), g(1), g(2), g(3)], k(0) | k(1) | k(2) | k(3), sc, sc)
    } else {
        let h = b[66 + ib] as usize;
        let g = |l: usize| {
            let at = |i: usize| IQ3S_GRID[b[2 + 8 * ib + i] as usize | ((h << (8 - i)) & 256)];
            two(at(2 * l), at(2 * l + 1))
        };
        let sc = (1 + 2 * ((b[106 + ib / 2] >> (4 * (ib % 2))) & 15) as i32) as f32;
        ([g(0), g(1), g(2), g(3)], u32_at(74 + 4 * ib), sc, sc)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx2,fma")]
unsafe fn iq<const PER: usize>(row: &[u8], a: &ActF32<'_>) -> f32 {
    let zero = _mm512_setzero_ps();
    let (mut acc0, mut acc1) = (zero, zero);
    for (bi, b) in row.chunks_exact(PER).enumerate() {
        let b: &[u8; PER] = b.try_into().unwrap();
        let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
        let xp = a.x.as_ptr().add(bi * 256);
        for ib in 0..8 {
            let (g, signs, s0, s1) = iq_group::<PER>(b, ib);
            let mag = |i: usize| _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(g.as_ptr().add(i) as *const __m128i)));
            // the value's sign goes to the activation
            let act = |i: usize, k: u16| { let x = _mm512_loadu_ps(xp.add(32 * ib + i)); _mm512_mask_sub_ps(x, k, zero, x) };
            acc0 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_set1_ps(d * s0), mag(0)), act(0, signs as u16), acc0);
            acc1 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_set1_ps(d * s1), mag(2)), act(16, (signs >> 16) as u16), acc1);
        }
    }
    _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1))
}

/// For each byte of sign bits: the sign bit of eight floats.
#[cfg(target_arch = "x86_64")]
static SIGN8: [[u32; 8]; 256] = {
    let mut t = [[0u32; 8]; 256];
    let mut i = 0;
    while i < 256 {
        let mut j = 0;
        while j < 8 {
            t[i][j] = ((i as u32 >> j) & 1) << 31;
            j += 1;
        }
        i += 1;
    }
    t
};

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,sse4.1")]
unsafe fn iq_avx<const PER: usize>(row: &[u8], a: &ActF32<'_>) -> f32 {
    let mut acc = [_mm256_setzero_ps(); 4];
    for (bi, b) in row.chunks_exact(PER).enumerate() {
        let b: &[u8; PER] = b.try_into().unwrap();
        let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
        let xp = a.x.as_ptr().add(bi * 256);
        for ib in 0..8 {
            let (g, signs, s0, s1) = iq_group::<PER>(b, ib);
            for l in 0..4 {
                let sg = _mm256_loadu_ps(SIGN8[(signs >> (8 * l)) as usize & 255].as_ptr() as *const f32);
                let x = _mm256_xor_ps(_mm256_loadu_ps(xp.add(32 * ib + 8 * l)), sg);
                let m = f8(_mm_loadl_epi64(g.as_ptr().add(l) as *const __m128i));
                let s = _mm256_set1_ps(d * if l < 2 { s0 } else { s1 });
                acc[l] = _mm256_add_ps(acc[l], _mm256_mul_ps(_mm256_mul_ps(s, m), x));
            }
        }
    }
    hsum(_mm256_add_ps(_mm256_add_ps(acc[0], acc[1]), _mm256_add_ps(acc[2], acc[3])))
}

/// The low 8 bytes of `p` as 8 floats.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx,sse4.1")]
unsafe fn f8(p: __m128i) -> __m256 {
    _mm256_cvtepi32_ps(_mm256_set_m128i(_mm_cvtepu8_epi32(_mm_srli_si128(p, 4)), _mm_cvtepu8_epi32(p)))
}

/// `sum(q[i] * x[i])` over the 16 bytes of `q`, in 8 lanes.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx,sse4.1")]
unsafe fn dot16(q: __m128i, xp: *const f32) -> __m256 {
    _mm256_add_ps(_mm256_mul_ps(f8(q), _mm256_loadu_ps(xp)), _mm256_mul_ps(f8(_mm_srli_si128(q, 8)), _mm256_loadu_ps(xp.add(8))))
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx")]
unsafe fn hsum(v: __m256) -> f32 {
    let mut m = [0f32; 8];
    _mm256_storeu_ps(m.as_mut_ptr(), v);
    m.iter().sum()
}

/// Q4_K / Q5_K on AVX: the bytes are unpacked 16 at a time in SSE registers (AVX has no 256-bit integer operations), the products run
/// in 8 float lanes. Same sums as [`k45`], other lane order.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,sse4.1")]
unsafe fn k45_avx<const Q5: bool>(row: &[u8], a: &ActF32<'_>) -> f32 {
    let per = if Q5 { 176 } else { 144 };
    let m4 = _mm_set1_epi8(0x0f);
    let one = _mm_set1_epi8(1);
    let (mut acc0, mut acc1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
    let mut mins = _mm256_setzero_ps();
    for (bi, b) in row.chunks_exact(per).enumerate() {
        let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
        let dmin = f16::from_le_bytes([b[2], b[3]]).to_f32();
        let (sc, mn) = scales_mins(&b[4..16]);
        let mv = f8(_mm_loadl_epi64(mn.as_ptr() as *const __m128i));
        mins = _mm256_add_ps(mins, _mm256_mul_ps(_mm256_mul_ps(mv, _mm256_set1_ps(dmin)), _mm256_loadu_ps(a.sums.as_ptr().add(bi * 8))));
        let xp = a.x.as_ptr().add(bi * 256);
        // the fifth bits of Q5_K: two bits a value pair and group, read from the bottom as the groups go by
        let mut qh = if Q5 {
            [_mm_loadu_si128(b.as_ptr().add(16) as *const __m128i), _mm_loadu_si128(b.as_ptr().add(32) as *const __m128i)]
        } else {
            [_mm_setzero_si128(); 2]
        };
        let qs = b.as_ptr().add(per - 128);
        for j in 0..4 {
            let (mut slo, mut shi) = (_mm256_setzero_ps(), _mm256_setzero_ps());
            for t in 0..2 {
                let q = _mm_loadu_si128(qs.add(32 * j + 16 * t) as *const __m128i);
                let mut lo = _mm_and_si128(q, m4);
                let mut hi = _mm_and_si128(_mm_srli_epi16(q, 4), m4);
                if Q5 {
                    lo = _mm_or_si128(lo, _mm_slli_epi16(_mm_and_si128(qh[t], one), 4));
                    hi = _mm_or_si128(hi, _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh[t], 1), one), 4));
                    qh[t] = _mm_srli_epi16(qh[t], 2);
                }
                slo = _mm256_add_ps(slo, dot16(lo, xp.add(64 * j + 16 * t)));
                shi = _mm256_add_ps(shi, dot16(hi, xp.add(64 * j + 32 + 16 * t)));
            }
            acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(_mm256_set1_ps(d * sc[2 * j] as f32), slo));
            acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(_mm256_set1_ps(d * sc[2 * j + 1] as f32), shi));
        }
    }
    hsum(_mm256_add_ps(acc0, acc1)) - hsum(mins)
}

/// Q6_K on AVX: as [`k6`], 16 values (one scale) at a time.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,sse4.1")]
unsafe fn k6_avx(row: &[u8], a: &ActF32<'_>) -> f32 {
    let m4 = _mm_set1_epi8(0x0f);
    let m2 = _mm_set1_epi8(3);
    let c32 = _mm256_set1_ps(32.0);
    let mut acc = [_mm256_setzero_ps(); 4];
    for (bi, b) in row.chunks_exact(210).enumerate() {
        let d = f16::from_le_bytes([b[208], b[209]]).to_f32();
        for h in 0..2 {
            for t in 0..2 {
                let ql0 = _mm_loadu_si128(b.as_ptr().add(64 * h + 16 * t) as *const __m128i);
                let ql1 = _mm_loadu_si128(b.as_ptr().add(64 * h + 32 + 16 * t) as *const __m128i);
                let qh = _mm_loadu_si128(b.as_ptr().add(128 + 32 * h + 16 * t) as *const __m128i);
                let top = |v: __m128i| _mm_slli_epi16(_mm_and_si128(v, m2), 4);
                let q = [
                    _mm_or_si128(_mm_and_si128(ql0, m4), top(qh)),
                    _mm_or_si128(_mm_and_si128(ql1, m4), top(_mm_srli_epi16(qh, 2))),
                    _mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql0, 4), m4), top(_mm_srli_epi16(qh, 4))),
                    _mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql1, 4), m4), top(_mm_srli_epi16(qh, 6))),
                ];
                let xp = a.x.as_ptr().add(bi * 256 + 128 * h + 16 * t);
                for (g, v) in q.into_iter().enumerate() {
                    let s = d * b[192 + 8 * h + 2 * g + t] as i8 as f32;
                    let lo = _mm256_sub_ps(f8(v), c32);
                    let hi = _mm256_sub_ps(f8(_mm_srli_si128(v, 8)), c32);
                    let p = _mm256_add_ps(_mm256_mul_ps(lo, _mm256_loadu_ps(xp.add(32 * g))), _mm256_mul_ps(hi, _mm256_loadu_ps(xp.add(32 * g + 8))));
                    acc[g] = _mm256_add_ps(acc[g], _mm256_mul_ps(_mm256_set1_ps(s), p));
                }
            }
        }
    }
    hsum(_mm256_add_ps(_mm256_add_ps(acc[0], acc[1]), _mm256_add_ps(acc[2], acc[3])))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Random bytes are valid K-quant rows once the f16 scales are finite: every bit pattern of scales, mins and values is hit.
    #[test]
    fn fast_rows_agree_with_dequantise_then_dot() {
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let mut rnd = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        for (ty, per, at) in [(GgmlType::Q4K, 144usize, vec![0usize, 2]), (GgmlType::Q5K, 176, vec![0, 2]), (GgmlType::Q6K, 210, vec![208]), (GgmlType::IQ2S, 82, vec![0]), (GgmlType::IQ3XXS, 98, vec![0]), (GgmlType::IQ3S, 110, vec![0])] {
            for blocks in [1usize, 2, 8] {
                for _ in 0..50 {
                    let mut row: Vec<u8> = (0..blocks * per).map(|_| rnd() as u8).collect();
                    for b in row.chunks_exact_mut(per) {
                        for &o in &at {
                            b[o..o + 2].copy_from_slice(&half::f16::from_f32((rnd() % 1000) as f32 * 1e-5 + 1e-4).to_le_bytes());
                        }
                    }
                    let x: Vec<f32> = (0..blocks * 256).map(|_| (rnd() % 20001) as f32 / 10000.0 - 1.0).collect();
                    let mut w = vec![0f32; x.len()];
                    ty.dequant_row(&row, &mut w);
                    let want: f64 = w.iter().zip(&x).map(|(a, b)| *a as f64 * *b as f64).sum();
                    let size: f64 = w.iter().zip(&x).map(|(a, b)| (*a as f64 * *b as f64).abs()).sum();
                    for level in k_levels() {
                        let got = dot_row(level, ty, &row, &ActF32::new(&x), &mut vec![0f32; x.len()]) as f64;
                        assert!((got - want).abs() <= 2e-6 * size.max(1e-9), "{ty:?} {level:?} {blocks} blocks: {got} against {want}, size {size}");
                    }
                }
            }
        }
    }
}

//! Exact CPU row kernels for the K-quants (Q4_K, Q5_K, Q6_K): f32 activations, weights unpacked in SIMD registers.
//!
//! The arithmetic of `dequant_row` followed by a dot: no activation rounding. Only the summation order differs (lanes, fused
//! multiply-add, and the block minimums of Q4_K / Q5_K taken out of the sum: `sum((d q - m) x) = d sum(q x) - m sum(x)`, with
//! the sums of `x` over 32 values computed once an activation row, [`ActF32`]). Layouts: `types.rs`.
//! AVX-512 only; every other CPU and every other type takes the reference path, which the caller can time and then avoid.

use crate::kernels_i8::{simd_level, SimdLevel};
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

/// Has this type a fast kernel on this CPU?
pub fn is_fast(ty: GgmlType) -> bool {
    matches!(ty, GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K) && simd_level() == SimdLevel::Avx512
}

/// Dot of one row with the activations. `scratch` (`x.len()` values) is used by the reference path only.
#[inline]
pub fn dot_row(level: SimdLevel, ty: GgmlType, row: &[u8], a: &ActF32<'_>, scratch: &mut [f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if level == SimdLevel::Avx512 {
        let per = match ty {
            GgmlType::Q4K => 144,
            GgmlType::Q5K => 176,
            GgmlType::Q6K => 210,
            _ => 0,
        };
        if per != 0 {
            assert!(row.len() / per * 256 == a.x.len() && row.len() % per == 0);
            assert!(is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw"));
            // SAFETY: the features and the row's length were checked on the lines above
            return unsafe {
                match ty {
                    GgmlType::Q4K => k45::<false>(row, a),
                    GgmlType::Q5K => k45::<true>(row, a),
                    _ => k6(row, a),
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
        for (ty, per, at) in [(GgmlType::Q4K, 144usize, vec![0usize, 2]), (GgmlType::Q5K, 176, vec![0, 2]), (GgmlType::Q6K, 210, vec![208])] {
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
                    let got = dot_row(simd_level(), ty, &row, &ActF32::new(&x), &mut vec![0f32; x.len()]) as f64;
                    assert!((got - want).abs() <= 2e-6 * size.max(1e-9), "{ty:?} {blocks} blocks: {got} against {want}, size {size}");
                }
            }
        }
    }
}

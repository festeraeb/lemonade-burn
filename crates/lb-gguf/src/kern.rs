//! Products of quantised rows with f32 vectors on the processor, in exact f32 (the input is not rounded to 8 bits as ggml does), for one
//! token ([`rows_dot`]: straight from the quantised bytes) and for several ([`rows_mul`]: the rows are unpacked once and multiplied with
//! every token, 6 rows x 4 tokens at a time with AVX-512, 3 x 4 with AVX2). Q8_0 and MXFP4, the two types of a `nemochonk` file; any
//! other type goes through `QuantMat`'s own row reader.
//!
//! Also the element-wise functions of the pass (exp, SiLU, sigmoid, the clamped squared ReLU), written without branches so that the
//! compiler turns their loops into vector code.

use crate::{GgmlType, QuantMat};
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Simd {
    Avx512,
    Avx2,
    /// AVX without AVX2: the products of Q8_0 and MXFP4 go sixteen rows at a time (`lanes.rs`), the rest is as with `None`
    Avx,
    None,
}

/// What this processor has; `LB_NC_SIMD` = `avx2`, `avx` or `none` takes less (for tests and comparisons).
pub fn simd() -> Simd {
    static S: std::sync::OnceLock<Simd> = std::sync::OnceLock::new();
    *S.get_or_init(|| {
        let most = std::env::var("LB_NC_SIMD").unwrap_or_default();
        #[cfg(target_arch = "x86_64")]
        {
            let avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c");
            if most != "none" && most != "avx2" && most != "avx" && avx2 && is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512vl") && is_x86_feature_detected!("avx512dq") {
                return Simd::Avx512;
            }
            if most != "none" && most != "avx" && avx2 {
                return Simd::Avx2;
            }
            if most != "none" && is_x86_feature_detected!("avx") && is_x86_feature_detected!("f16c") {
                return Simd::Avx;
            }
        }
        let _ = most;
        Simd::None
    })
}

/// `2^(e - 128)` for every E8M0 byte (`lb_gguf::types::e8m0_half`).
static E8M0: std::sync::LazyLock<[f32; 256]> = std::sync::LazyLock::new(|| std::array::from_fn(|e| crate::types::e8m0_half(e as u8)));
/// `lb_gguf::types::MXFP4_LEVELS` as f32.
const LEVELS: [f32; 16] = [0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0, -12.0];

/// Bytes of a row of `cols` values.
pub fn row_bytes(ty: GgmlType, cols: usize) -> usize {
    QuantMat::new(ty, 0, cols, &[]).row_bytes()
}

/// A run of rows of one matrix, wherever its bytes lie (the mapped file or a copy near one processor).
#[derive(Clone, Copy)]
pub struct Rows {
    pub ty: GgmlType,
    pub ptr: *const u8,
    pub rows: usize,
    pub cols: usize,
    /// bytes from one row to the next
    pub rb: usize,
}

// SAFETY: read-only views; the engine keeps what they point into alive.
unsafe impl Send for Rows {}
unsafe impl Sync for Rows {}

impl Rows {
    pub fn of(m: &QuantMat<'_>) -> Self {
        Rows { ty: m.ty, ptr: m.bytes.as_ptr(), rows: m.rows, cols: m.cols, rb: m.row_bytes() }
    }
    pub fn part(&self, r0: usize, n: usize) -> Self {
        assert!(r0 + n <= self.rows);
        // SAFETY: inside the run
        Rows { ptr: unsafe { self.ptr.add(r0 * self.rb) }, rows: n, ..*self }
    }
    pub fn bytes(&self) -> usize {
        self.rows * self.rb
    }
    fn row(&self, r: usize) -> *const u8 {
        debug_assert!(r < self.rows);
        // SAFETY: inside the run
        unsafe { self.ptr.add(r * self.rb) }
    }
    /// One row for the plain reader. Row by row, because rows may lie further apart than their own bytes (a piece out of longer rows).
    fn view(&self, r: usize) -> QuantMat<'_> {
        // SAFETY: the bytes of row `r`, inside the run
        QuantMat::new(self.ty, 1, self.cols, unsafe { std::slice::from_raw_parts(self.row(r), row_bytes(self.ty, self.cols)) })
    }
}

/// `out[r] = row r . x`.
///
/// # Safety
/// `out` has room for `m.rows` values nobody else writes, `x` holds `m.cols`.
pub unsafe fn rows_dot(s: Simd, m: &Rows, x: *const f32, out: *mut f32) {
    #[cfg(target_arch = "x86_64")]
    {
        let nb = m.cols / 32;
        match (s, m.ty) {
            (Simd::Avx512, GgmlType::Q8_0) => return (0..m.rows).for_each(|r| *out.add(r) = q8_dot_512(m.row(r), nb, x)),
            (Simd::Avx512, GgmlType::MXFP4) => {
                let t = &*E8M0;
                // some blocks out of each of many long rows: too far apart for the processor's own look-ahead
                let gap = m.rb > nb * 17;
                return (0..m.rows).for_each(|r| {
                    if gap {
                        let p = m.ptr.wrapping_add((r + 10) * m.rb);
                        _mm_prefetch::<_MM_HINT_T0>(p as *const i8);
                        _mm_prefetch::<_MM_HINT_T0>(p.wrapping_add(nb * 17 - 1) as *const i8);
                    }
                    *out.add(r) = fp4_dot_512(m.row(r), nb, x, t)
                });
            }
            (Simd::Avx2, GgmlType::Q8_0) => return (0..m.rows).for_each(|r| *out.add(r) = q8_dot_256(m.row(r), nb, x)),
            (Simd::Avx2, GgmlType::MXFP4) => {
                let t = &*E8M0;
                return (0..m.rows).for_each(|r| *out.add(r) = fp4_dot_256(m.row(r), nb, x, t));
            }
            (Simd::Avx, GgmlType::Q8_0 | GgmlType::MXFP4) if m.cols % 32 == 0 => return rows_avx(m, &[x], &[out]),
            _ => {}
        }
    }
    let x = std::slice::from_raw_parts(x, m.cols);
    for r in 0..m.rows {
        *out.add(r) = m.view(r).dot(0, x);
    }
}

/// `outs[t][r] = row r . xs[t]` with AVX alone: sixteen rows at a time, the rows left over one by one.
#[cfg(target_arch = "x86_64")]
unsafe fn rows_avx(m: &Rows, xs: &[*const f32], outs: &[*mut f32]) {
    for r in crate::wave::Wave::AVX.rows_at(m, xs, outs)..m.rows {
        for (x, out) in xs.iter().zip(outs) {
            *out.add(r) = m.view(r).dot(0, std::slice::from_raw_parts(*x, m.cols));
        }
    }
}

/// Row `r` as f32.
unsafe fn unpack(s: Simd, m: &Rows, r: usize, out: *mut f32) {
    #[cfg(target_arch = "x86_64")]
    {
        let nb = m.cols / 32;
        match (s, m.ty) {
            (Simd::Avx512, GgmlType::Q8_0) => return q8_unpack_512(m.row(r), nb, out),
            (Simd::Avx512, GgmlType::MXFP4) => return fp4_unpack_512(m.row(r), nb, out, &E8M0),
            (Simd::Avx2, GgmlType::Q8_0) => return q8_unpack_256(m.row(r), nb, out),
            (Simd::Avx2, GgmlType::MXFP4) => return fp4_unpack_256(m.row(r), nb, out, &E8M0),
            _ => {}
        }
    }
    m.view(r).dequant_row(0, std::slice::from_raw_parts_mut(out, m.cols));
}

/// Values unpacked at a time: a group of rows over this many columns stays in the first cache while it meets the tokens.
const COLS: usize = 1024;
/// Tokens worked on together: their inputs stay in the second cache.
const TILE: usize = 64;
/// Most rows of a group.
const MR: usize = 6;

/// `out[t * so + r] = row r . x[t * sx ..]` for `n` tokens.
///
/// # Safety
/// `x` holds `n` vectors of `m.cols` values `sx` apart; `out[t * so + r]` belongs to the caller for every token and row.
pub unsafe fn rows_mul(s: Simd, m: &Rows, x: *const f32, sx: usize, n: usize, out: *mut f32, so: usize) {
    if n == 1 {
        return rows_dot(s, m, x, out);
    }
    let xs: Vec<*const f32> = (0..n).map(|t| x.add(t * sx)).collect();
    let outs: Vec<*mut f32> = (0..n).map(|t| out.add(t * so)).collect();
    rows_mul_at(s, m, &xs, &outs)
}

/// [`rows_mul`] for inputs and outputs that lie anywhere: `outs[t][r] = row r . xs[t]`.
///
/// # Safety
/// Every `xs[t]` holds `m.cols` values; every `outs[t]` has room for `m.rows` values nobody else writes.
pub unsafe fn rows_mul_at(s: Simd, m: &Rows, xs: &[*const f32], outs: &[*mut f32]) {
    let n = xs.len();
    assert_eq!(n, outs.len());
    if n == 0 {
        return;
    }
    if n == 1 {
        return rows_dot(s, m, xs[0], outs[0]);
    }
    #[cfg(target_arch = "x86_64")]
    if s == Simd::Avx && matches!(m.ty, GgmlType::Q8_0 | GgmlType::MXFP4) && m.cols % 32 == 0 {
        return rows_avx(m, xs, outs);
    }
    let group = if s == Simd::Avx512 { 6 } else { 3 };
    // rows unpacked together, at 64-byte steps
    let stride = m.cols.next_multiple_of(16);
    thread_local!(static BUF: std::cell::RefCell<Vec<Lane>> = const { std::cell::RefCell::new(Vec::new()) });
    BUF.with(|b| {
        let mut b = b.borrow_mut();
        // the unpacked rows, and the running sums of a tile
        let need = MR * stride / 16 + TILE * MR;
        if b.len() < need {
            b.resize(need, Lane([0.0; 16]));
        }
        let rows_at = b.as_mut_ptr() as *mut f32;
        let sums = b.as_mut_ptr().add(MR * stride / 16);
        let mut t0 = 0;
        while t0 < n {
            let tn = (n - t0).min(TILE);
            let mut r0 = 0;
            while r0 < m.rows {
                let rn = (m.rows - r0).min(group);
                for r in 0..rn {
                    unpack(s, m, r0 + r, rows_at.add(r * stride));
                }
                std::ptr::write_bytes(sums, 0, tn * MR);
                let mut c0 = 0;
                while c0 < m.cols {
                    let cn = (m.cols - c0).min(COLS);
                    let mut t = 0;
                    while t < tn {
                        let k = (tn - t).min(4);
                        let x: [*const f32; 4] = std::array::from_fn(|i| if i < k { xs[t0 + t + i].add(c0) } else { std::ptr::null() });
                        micro(s, rn, k, rows_at.add(c0), stride, &x, cn, sums.add(t * MR));
                        t += k;
                    }
                    c0 += cn;
                }
                for t in 0..tn {
                    put_sums(s, sums.add(t * MR), rn, outs[t0 + t].add(r0));
                }
                r0 += rn;
            }
            t0 += tn;
        }
    })
}

/// Sixteen running sums.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Lane([f32; 16]);

impl Lane {
    #[inline(always)]
    fn sum(&self, _s: Simd) -> f32 {
        let a = &self.0;
        let mut h = [0f32; 8];
        for i in 0..8 {
            h[i] = a[i] + a[i + 8];
        }
        let q = [h[0] + h[4], h[1] + h[5], h[2] + h[6], h[3] + h[7]];
        (q[0] + q[2]) + (q[1] + q[3])
    }
}

/// `out[r]` = the total of `sums[r]` for `rn` rows; the sums after them (up to [`MR`]) are zeros.
#[inline]
unsafe fn put_sums(s: Simd, sums: *const Lane, rn: usize, out: *mut f32) {
    #[cfg(target_arch = "x86_64")]
    if s == Simd::Avx512 {
        return put_sums_512(sums, rn, out);
    }
    for r in 0..rn {
        *out.add(r) = (*sums.add(r)).sum(s);
    }
}

/// Six totals at a time: 20 instructions instead of about ten for each. The short rows of an expert's second product (128 values, eight
/// multiplications) would otherwise spend as long on their totals as on their products.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn put_sums_512(sums: *const Lane, rn: usize, out: *mut f32) {
    let at = |r: usize| _mm512_load_ps(sums.add(r) as *const f32);
    // two rows in turn, then four, in every quarter
    let two = |a: __m512, b: __m512| _mm512_add_ps(_mm512_unpacklo_ps(a, b), _mm512_unpackhi_ps(a, b));
    let four = |a: __m512, b: __m512| _mm512_add_ps(_mm512_shuffle_ps::<0x44>(a, b), _mm512_shuffle_ps::<0xEE>(a, b));
    let p = four(two(at(0), at(1)), two(at(2), at(3)));
    let q = four(two(at(4), at(5)), _mm512_setzero_ps());
    // the four quarters into one
    let w = _mm512_add_ps(_mm512_shuffle_f32x4::<0x88>(p, q), _mm512_shuffle_f32x4::<0xDD>(p, q));
    let w = _mm512_add_ps(_mm512_shuffle_f32x4::<0x08>(w, w), _mm512_shuffle_f32x4::<0x0D>(w, w));
    _mm512_mask_storeu_ps(out, (1u16 << rn) - 1, w);
}

/// `sums[t * MR + r] += rows[r] . x[t]` over `cols` columns.
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn micro(s: Simd, r: usize, t: usize, a: *const f32, sa: usize, x: &[*const f32; 4], cols: usize, sums: *mut Lane) {
    #[cfg(target_arch = "x86_64")]
    {
        macro_rules! pick {
            ($f:ident, $($r:literal)*) => {
                match (r, t) {
                    $(($r, 4) => return $f::<$r, 4>(a, sa, x, cols, sums),
                      ($r, 3) => return $f::<$r, 3>(a, sa, x, cols, sums),
                      ($r, 2) => return $f::<$r, 2>(a, sa, x, cols, sums),
                      ($r, 1) => return $f::<$r, 1>(a, sa, x, cols, sums),)*
                    _ => unreachable!(),
                }
            };
        }
        match s {
            Simd::Avx512 => pick!(micro_512, 1 2 3 4 5 6),
            Simd::Avx2 => pick!(micro_256, 1 2 3),
            _ => {}
        }
    }
    let _ = s;
    for tt in 0..t {
        for rr in 0..r {
            let l = &mut *sums.add(tt * MR + rr);
            for c in 0..cols {
                l.0[c % 16] += *a.add(rr * sa + c) * *x[tt].add(c);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn micro_512<const R: usize, const T: usize>(a: *const f32, sa: usize, x: &[*const f32; 4], cols: usize, sums: *mut Lane) {
    let mut acc = [[_mm512_setzero_ps(); R]; T];
    for t in 0..T {
        for r in 0..R {
            acc[t][r] = _mm512_load_ps(sums.add(t * MR + r) as *const f32);
        }
    }
    let mut c = 0;
    while c < cols {
        let mut av = [_mm512_setzero_ps(); R];
        for r in 0..R {
            av[r] = _mm512_load_ps(a.add(r * sa + c));
        }
        for t in 0..T {
            let xv = _mm512_loadu_ps(x[t].add(c));
            for r in 0..R {
                acc[t][r] = _mm512_fmadd_ps(av[r], xv, acc[t][r]);
            }
        }
        c += 16;
    }
    for t in 0..T {
        for r in 0..R {
            _mm512_store_ps(sums.add(t * MR + r) as *mut f32, acc[t][r]);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn micro_256<const R: usize, const T: usize>(a: *const f32, sa: usize, x: &[*const f32; 4], cols: usize, sums: *mut Lane) {
    let mut acc = [[_mm256_setzero_ps(); R]; T];
    for t in 0..T {
        for r in 0..R {
            acc[t][r] = _mm256_load_ps(sums.add(t * MR + r) as *const f32);
        }
    }
    let mut c = 0;
    while c < cols {
        let mut av = [_mm256_setzero_ps(); R];
        for r in 0..R {
            av[r] = _mm256_load_ps(a.add(r * sa + c));
        }
        for t in 0..T {
            let xv = _mm256_loadu_ps(x[t].add(c));
            for r in 0..R {
                acc[t][r] = _mm256_fmadd_ps(av[r], xv, acc[t][r]);
            }
        }
        c += 8;
    }
    for t in 0..T {
        for r in 0..R {
            _mm256_store_ps(sums.add(t * MR + r) as *mut f32, acc[t][r]);
        }
    }
}

// ---- Q8_0: 34 bytes a block (half-precision scale, 32 signed bytes) ----

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,f16c")]
unsafe fn q8_dot_512(row: *const u8, nb: usize, x: *const f32) -> f32 {
    let mut acc = _mm512_setzero_ps();
    for b in 0..nb {
        let p = row.add(34 * b);
        let d = _mm512_broadcastss_ps(_mm_cvtph_ps(_mm_cvtsi32_si128((p as *const u16).read_unaligned() as i32)));
        let q0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(p.add(2) as *const __m128i)));
        let q1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(p.add(18) as *const __m128i)));
        let t = _mm512_mul_ps(q0, _mm512_loadu_ps(x.add(32 * b)));
        let t = _mm512_fmadd_ps(q1, _mm512_loadu_ps(x.add(32 * b + 16)), t);
        acc = _mm512_fmadd_ps(t, d, acc);
    }
    _mm512_reduce_add_ps(acc)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,f16c")]
unsafe fn q8_unpack_512(row: *const u8, nb: usize, out: *mut f32) {
    for b in 0..nb {
        let p = row.add(34 * b);
        let d = _mm512_broadcastss_ps(_mm_cvtph_ps(_mm_cvtsi32_si128((p as *const u16).read_unaligned() as i32)));
        for h in 0..2 {
            let q = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(p.add(2 + 16 * h) as *const __m128i)));
            _mm512_storeu_ps(out.add(32 * b + 16 * h), _mm512_mul_ps(q, d));
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn hsum_256(v: __m256) -> f32 {
    let q = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
    let d = _mm_add_ps(q, _mm_movehl_ps(q, q));
    _mm_cvtss_f32(_mm_add_ss(d, _mm_shuffle_ps::<1>(d, d)))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn q8_dot_256(row: *const u8, nb: usize, x: *const f32) -> f32 {
    let mut acc = _mm256_setzero_ps();
    for b in 0..nb {
        let p = row.add(34 * b);
        let d = _mm256_broadcastss_ps(_mm_cvtph_ps(_mm_cvtsi32_si128((p as *const u16).read_unaligned() as i32)));
        let q = |i: usize| _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(p.add(2 + 8 * i) as *const __m128i)));
        let xv = |i: usize| _mm256_loadu_ps(x.add(32 * b + 8 * i));
        let t = _mm256_fmadd_ps(q(1), xv(1), _mm256_mul_ps(q(0), xv(0)));
        let u = _mm256_fmadd_ps(q(3), xv(3), _mm256_mul_ps(q(2), xv(2)));
        acc = _mm256_fmadd_ps(_mm256_add_ps(t, u), d, acc);
    }
    hsum_256(acc)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn q8_unpack_256(row: *const u8, nb: usize, out: *mut f32) {
    for b in 0..nb {
        let p = row.add(34 * b);
        let d = _mm256_broadcastss_ps(_mm_cvtph_ps(_mm_cvtsi32_si128((p as *const u16).read_unaligned() as i32)));
        for i in 0..4 {
            let q = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(p.add(2 + 8 * i) as *const __m128i)));
            _mm256_storeu_ps(out.add(32 * b + 8 * i), _mm256_mul_ps(q, d));
        }
    }
}

// ---- MXFP4: 17 bytes a block (exponent byte, then 16 bytes: low nibble = value j, high nibble = value j + 16) ----

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn fp4_dot_512(row: *const u8, nb: usize, x: *const f32, e8: &[f32; 256]) -> f32 {
    let lev = _mm512_loadu_ps(LEVELS.as_ptr());
    let mut acc = _mm512_setzero_ps();
    for b in 0..nb {
        let p = row.add(17 * b);
        let d = _mm512_set1_ps(*e8.get_unchecked(*p as usize));
        // the permutation reads the low four bits of each index
        let i = _mm512_cvtepu8_epi32(_mm_loadu_si128(p.add(1) as *const __m128i));
        let lo = _mm512_permutexvar_ps(i, lev);
        let hi = _mm512_permutexvar_ps(_mm512_srli_epi32::<4>(i), lev);
        let t = _mm512_mul_ps(lo, _mm512_loadu_ps(x.add(32 * b)));
        let t = _mm512_fmadd_ps(hi, _mm512_loadu_ps(x.add(32 * b + 16)), t);
        acc = _mm512_fmadd_ps(t, d, acc);
    }
    _mm512_reduce_add_ps(acc)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn fp4_unpack_512(row: *const u8, nb: usize, out: *mut f32, e8: &[f32; 256]) {
    let lev = _mm512_loadu_ps(LEVELS.as_ptr());
    for b in 0..nb {
        let p = row.add(17 * b);
        let d = _mm512_set1_ps(*e8.get_unchecked(*p as usize));
        let i = _mm512_cvtepu8_epi32(_mm_loadu_si128(p.add(1) as *const __m128i));
        _mm512_storeu_ps(out.add(32 * b), _mm512_mul_ps(_mm512_permutexvar_ps(i, lev), d));
        _mm512_storeu_ps(out.add(32 * b + 16), _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_srli_epi32::<4>(i), lev), d));
    }
}

/// The 32 levels of a block as signed bytes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fp4_bytes(p: *const u8) -> (__m128i, __m128i) {
    let lev = _mm_loadu_si128(crate::types::MXFP4_LEVELS.as_ptr() as *const __m128i);
    let low = _mm_set1_epi8(15);
    let v = _mm_loadu_si128(p.add(1) as *const __m128i);
    (_mm_shuffle_epi8(lev, _mm_and_si128(v, low)), _mm_shuffle_epi8(lev, _mm_and_si128(_mm_srli_epi16::<4>(v), low)))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn wide(v: __m128i) -> (__m256, __m256) {
    (_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v)), _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(v))))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn fp4_dot_256(row: *const u8, nb: usize, x: *const f32, e8: &[f32; 256]) -> f32 {
    let mut acc = _mm256_setzero_ps();
    for b in 0..nb {
        let p = row.add(17 * b);
        let d = _mm256_set1_ps(*e8.get_unchecked(*p as usize));
        let (lo, hi) = fp4_bytes(p);
        let ((a0, a1), (a2, a3)) = (wide(lo), wide(hi));
        let xv = |i: usize| _mm256_loadu_ps(x.add(32 * b + 8 * i));
        let t = _mm256_fmadd_ps(a1, xv(1), _mm256_mul_ps(a0, xv(0)));
        let u = _mm256_fmadd_ps(a3, xv(3), _mm256_mul_ps(a2, xv(2)));
        acc = _mm256_fmadd_ps(_mm256_add_ps(t, u), d, acc);
    }
    hsum_256(acc)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fp4_unpack_256(row: *const u8, nb: usize, out: *mut f32, e8: &[f32; 256]) {
    for b in 0..nb {
        let p = row.add(17 * b);
        let d = _mm256_set1_ps(*e8.get_unchecked(*p as usize));
        let (lo, hi) = fp4_bytes(p);
        let ((a0, a1), (a2, a3)) = (wide(lo), wide(hi));
        for (i, a) in [a0, a1, a2, a3].into_iter().enumerate() {
            _mm256_storeu_ps(out.add(32 * b + 8 * i), _mm256_mul_ps(a, d));
        }
    }
}

// ---- plain f32 vectors ----

/// Runs `$body` compiled for the best instruction set there is: the loops inside become vector code.
macro_rules! vectorised {
    ($(#[$doc:meta])* pub fn $name:ident($($a:ident: $t:ty),* $(,)?) $(-> $ret:ty)? $body:block) => {
        $(#[$doc])*
        pub fn $name(s: Simd, $($a: $t),*) $(-> $ret)? {
            #[inline(always)]
            fn plain($($a: $t),*) $(-> $ret)? $body
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx2,fma")]
                unsafe fn v512($($a: $t),*) $(-> $ret)? { plain($($a),*) }
                #[target_feature(enable = "avx2,fma")]
                unsafe fn v256($($a: $t),*) $(-> $ret)? { plain($($a),*) }
                match s {
                    // SAFETY: `simd()` found the features
                    Simd::Avx512 => return unsafe { v512($($a),*) },
                    Simd::Avx2 => return unsafe { v256($($a),*) },
                    _ => {}
                }
            }
            let _ = s;
            plain($($a),*)
        }
    };
}

/// `e^x`: `2^n` times a polynomial on [-ln2/2, ln2/2] (Cephes' coefficients); 0 below -87.3, the largest finite power above 88.3.
#[inline(always)]
pub fn exp1(x: f32) -> f32 {
    let x = x.clamp(-87.336_54, 88.376_26);
    // the nearest integer: adding 1.5 * 2^23 leaves it in the low bits
    let k = x * std::f32::consts::LOG2_E + 12_582_912.0;
    let n = k - 12_582_912.0;
    let r = x - n * 0.693_359_4;
    let r = r + n * 2.121_944_4e-4;
    let mut p = 1.987_569_2e-4f32;
    p = p * r + 1.398_199_9e-3;
    p = p * r + 8.333_452e-3;
    p = p * r + 4.166_579_6e-2;
    p = p * r + 1.666_666_5e-1;
    p = p * r + 5.0e-1;
    let y = p * r * r + r + 1.0;
    let scale = f32::from_bits(((k.to_bits() as i32).wrapping_sub(0x4B40_0000).wrapping_add(127) << 23) as u32);
    y * scale
}

/// `tanh` (Cephes: an odd polynomial below 0.625, `1 - 2 / (e^2x + 1)` above).
#[inline(always)]
pub fn tanh1(x: f32) -> f32 {
    let a = x.abs();
    let z = a * a;
    let mut p = -5.704_988_7e-3f32;
    p = p * z + 2.063_908_9e-2;
    p = p * z - 5.373_971_6e-2;
    p = p * z + 1.333_144_2e-1;
    p = p * z - 3.333_328e-1;
    let small = p * z * a + a;
    let large = 1.0 - 2.0 / (exp1(2.0 * a) + 1.0);
    let y = if a < 0.625 { small } else { large };
    if x < 0.0 { -y } else { y }
}

vectorised! {
    /// `x = x / (1 + e^-x)`.
    pub fn silu(x: &mut [f32]) {
        for v in x.iter_mut() {
            *v /= 1.0 + exp1(-*v);
        }
    }
}

vectorised! {
    /// `x = 1 / (1 + e^-x)`.
    pub fn sigmoid(x: &mut [f32]) {
        for v in x.iter_mut() {
            *v = 1.0 / (1.0 + exp1(-*v));
        }
    }
}

vectorised! {
    /// `relu(limit * tanh(x / limit))^2`; no clamp when `limit` is 0.
    pub fn relu_sqr(x: &mut [f32], limit: f32) {
        if limit > 0.0 {
            let inv = 1.0 / limit;
            for v in x.iter_mut() {
                let c = tanh1(v.max(0.0) * inv) * limit;
                *v = c * c;
            }
        } else {
            for v in x.iter_mut() {
                let c = v.max(0.0);
                *v = c * c;
            }
        }
    }
}

vectorised! {
    /// `e^x`.
    pub fn exp(x: &mut [f32]) {
        for v in x.iter_mut() {
            *v = exp1(*v);
        }
    }
}

vectorised! {
    /// Sum of squares: 32 running sums.
    pub fn sum_sq(x: &[f32]) -> f32 {
        let mut a = [0f32; 32];
        let c = x.chunks_exact(32);
        let rest: f32 = c.remainder().iter().map(|v| v * v).sum();
        for x in c {
            for i in 0..32 {
                a[i] += x[i] * x[i];
            }
        }
        let mut h = [0f32; 8];
        for i in 0..32 {
            h[i % 8] += a[i];
        }
        h.iter().sum::<f32>() + rest
    }
}

vectorised! {
    pub fn dot(x: &[f32], y: &[f32]) -> f32 {
        let mut a = [0f32; 32];
        let (cx, cy) = (x.chunks_exact(32), y.chunks_exact(32));
        let rest: f32 = cx.remainder().iter().zip(cy.remainder()).map(|(a, b)| a * b).sum();
        for (x, y) in cx.zip(cy) {
            for i in 0..32 {
                a[i] = x[i].mul_add(y[i], a[i]);
            }
        }
        let mut h = [0f32; 8];
        for i in 0..32 {
            h[i % 8] += a[i];
        }
        h.iter().sum::<f32>() + rest
    }
}

vectorised! {
    /// `y += a * x`.
    pub fn axpy(a: f32, x: &[f32], y: &mut [f32]) {
        for (y, x) in y.iter_mut().zip(x) {
            *y = a.mul_add(*x, *y);
        }
    }
}

vectorised! {
    /// `y = b * y + a * x`.
    pub fn scale_axpy(a: f32, x: &[f32], b: f32, y: &mut [f32]) {
        for (y, x) in y.iter_mut().zip(x) {
            *y = a.mul_add(*x, b * *y);
        }
    }
}

vectorised! {
    /// `y += x * w`, element by element.
    pub fn add_mul(x: &[f32], w: &[f32], y: &mut [f32]) {
        for ((y, x), w) in y.iter_mut().zip(x).zip(w) {
            *y = x.mul_add(*w, *y);
        }
    }
}

/// The sum of 32 running sums, pairwise (a chain of 5 additions instead of 31).
#[inline(always)]
fn fold32(a: &[f32; 32]) -> f32 {
    let mut b = [0f32; 16];
    for i in 0..16 {
        b[i] = a[i] + a[i + 16];
    }
    let mut c = [0f32; 8];
    for i in 0..8 {
        c[i] = b[i] + b[i + 8];
    }
    let mut d = [0f32; 4];
    for i in 0..4 {
        d[i] = c[i] + c[i + 4];
    }
    (d[0] + d[2]) + (d[1] + d[3])
}

/// `x . y` with 32 running sums folded pairwise: short rows (a hundred values) are bound by the chain of additions, not by the products.
#[inline(always)]
fn dot32(x: &[f32], y: &[f32]) -> f32 {
    let mut acc = [0f32; 32];
    let (cx, cy) = (x.chunks_exact(32), y.chunks_exact(32));
    let rest: f32 = cx.remainder().iter().zip(cy.remainder()).map(|(a, b)| a * b).sum();
    for (a, b) in cx.zip(cy) {
        for i in 0..32 {
            acc[i] = a[i].mul_add(b[i], acc[i]);
        }
    }
    fold32(&acc) + rest
}

vectorised! {
    /// One head of a gated delta-net step (`math::delta_token`): the state `sh` (`[v][d]`) takes `r` updates with the keys `ks[u]`,
    /// values `vs[u]` and gates `beta[u]`; the decay applies on the first update only; after the last one the state is read with
    /// `qh` into `oh` (`[v]`). `t` is room for `v` values. An update is two sweeps over the rows (all the products with the key,
    /// then all the rows' changes): the rows do not wait for each other.
    pub fn delta_head(sh: &mut [f32], qh: &[f32], ks: &[&[f32]], vs: &[&[f32]], beta: &[f32], decay: f32, scale: f32, oh: &mut [f32], t: &mut [f32]) {
        let d = qh.len();
        let r = ks.len();
        for u in 0..r {
            let (kh, vv, b) = (ks[u], vs[u], beta[u]);
            let dec = if u == 0 { decay } else { 1.0 };
            for (row, tj) in sh.chunks_exact(d).zip(t.iter_mut()) {
                *tj = dot32(row, kh);
            }
            // (decay * row) . k = decay * (row . k)
            for (j, row) in sh.chunks_exact_mut(d).enumerate() {
                let delta = (vv[j] - dec * t[j]) * b;
                for (x, kk) in row.iter_mut().zip(kh) {
                    *x = delta.mul_add(*kk, dec * *x);
                }
            }
        }
        for (row, o) in sh.chunks_exact(d).zip(oh.iter_mut()) {
            *o = dot32(row, qh) * scale;
        }
    }
}

/// The RMS norm of `x` in place, then the weight.
pub fn rms_norm_w(s: Simd, x: &mut [f32], w: &[f32], eps: f32) {
    let scale = 1.0 / (sum_sq(s, x) / x.len() as f32 + eps).sqrt();
    scale_by(s, x, w, scale);
}

vectorised! {
    /// `x = x * scale * w`.
    pub fn scale_by(x: &mut [f32], w: &[f32], scale: f32) {
        for (x, w) in x.iter_mut().zip(w) {
            *x = *x * scale * *w;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A repeatable stream of numbers.
    pub fn rng(seed: u64) -> impl FnMut() -> u32 {
        let mut x = seed | 1;
        move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 21) as u32
        }
    }

    fn levels() -> Vec<Simd> {
        let mut v = vec![Simd::None];
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx") && is_x86_feature_detected!("f16c") {
            v.push(Simd::Avx);
        }
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c") {
                v.push(Simd::Avx2);
            }
            if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512vl") && is_x86_feature_detected!("avx512dq") {
                v.push(Simd::Avx512);
            }
        }
        eprintln!("instruction sets tested: {v:?}");
        v
    }

    /// Rows with plausible scales, every nibble and byte value.
    fn matrix(ty: GgmlType, rows: usize, cols: usize, seed: u64) -> Vec<u8> {
        let mut r = rng(seed);
        let mut out = Vec::new();
        for _ in 0..rows * cols / 32 {
            match ty {
                GgmlType::Q8_0 => {
                    let d = half::f16::from_f32(1e-3 * (1.0 + (r() % 1000) as f32 / 500.0));
                    out.extend(d.to_le_bytes());
                    out.extend((0..32).map(|_| r() as u8));
                }
                GgmlType::MXFP4 => {
                    out.push(118 + (r() % 8) as u8);
                    out.extend((0..16).map(|_| r() as u8));
                }
                _ => unreachable!(),
            }
        }
        out
    }

    #[test]
    fn products_are_those_of_the_row_reader() {
        for ty in [GgmlType::Q8_0, GgmlType::MXFP4] {
            let (rows, cols) = (23, 1536);
            let bytes = matrix(ty, rows, cols, 7);
            let q = QuantMat::new(ty, rows, cols, &bytes);
            let mut r = rng(9);
            let n = 71;
            let x: Vec<f32> = (0..n * cols).map(|_| (r() % 2001) as f32 / 1000.0 - 1.0).collect();
            // the exact sums in f64
            let want: Vec<f64> = (0..n * rows)
                .map(|i| {
                    let (t, r) = (i / rows, i % rows);
                    let mut row = vec![0f32; cols];
                    q.dequant_row(r, &mut row);
                    row.iter().zip(&x[t * cols..]).map(|(a, b)| *a as f64 * *b as f64).sum()
                })
                .collect();
            let size = want.iter().fold(0f64, |m, v| m.max(v.abs()));
            for s in levels() {
                let m = Rows::of(&q);
                for n in [1usize, 2, 3, 4, 5, 9, 71] {
                    let mut out = vec![0f32; n * (rows + 3)];
                    // SAFETY: sized above
                    unsafe { rows_mul(s, &m, x.as_ptr(), cols, n, out.as_mut_ptr(), rows + 3) };
                    for t in 0..n {
                        for r in 0..rows {
                            let (got, want) = (out[t * (rows + 3) + r] as f64, want[t * rows + r]);
                            assert!((got - want).abs() < 2e-6 * size, "{ty:?} {s:?} n {n} token {t} row {r}: {got} against {want}");
                        }
                        assert!(out[t * (rows + 3) + rows..][..3].iter().all(|v| *v == 0.0), "written past the rows");
                    }
                }
            }
        }
    }

    /// Some blocks out of each of many longer rows, as a piece of an expert's way down takes them, on every instruction set and without any.
    #[test]
    fn rows_that_lie_apart_are_those_of_the_row_reader() {
        for ty in [GgmlType::Q8_0, GgmlType::MXFP4] {
            let (rows, long, cols) = (23, 512, 96);
            let bytes = matrix(ty, rows, long, 11);
            let q = QuantMat::new(ty, rows, long, &bytes);
            let mut r = rng(13);
            for first in [0usize, 64, long - cols] {
                for n in [1usize, 2, 5] {
                    let x: Vec<f32> = (0..n * cols).map(|_| (r() % 2001) as f32 / 1000.0 - 1.0).collect();
                    let want: Vec<f64> = (0..n * rows)
                        .map(|i| {
                            let mut row = vec![0f32; long];
                            q.dequant_row(i % rows, &mut row);
                            row[first..first + cols].iter().zip(&x[i / rows * cols..]).map(|(a, b)| *a as f64 * *b as f64).sum()
                        })
                        .collect();
                    let size = want.iter().fold(0f64, |m, v| m.max(v.abs()));
                    for s in levels() {
                        // SAFETY: the piece begins inside the first row, `cols` values fit behind `first`
                        let m = Rows { ptr: unsafe { bytes.as_ptr().add(row_bytes(ty, first)) }, cols, ..Rows::of(&q) };
                        let mut out = vec![0f32; n * rows];
                        // SAFETY: sized above
                        unsafe { rows_mul(s, &m, x.as_ptr(), cols, n, out.as_mut_ptr(), rows) };
                        for (i, (got, want)) in out.iter().zip(&want).enumerate() {
                            assert!((*got as f64 - want).abs() < 2e-6 * size, "{ty:?} {s:?} from {first}, n {n}, value {i}: {got} against {want}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn functions_match_the_plain_ones() {
        let xs: Vec<f32> = (-4000..4000).map(|i| i as f32 * 0.0217).collect();
        for s in levels() {
            let mut e = xs.clone();
            exp(s, &mut e);
            let mut sl = xs.clone();
            silu(s, &mut sl);
            let mut sg = xs.clone();
            sigmoid(s, &mut sg);
            let mut rq = xs.clone();
            relu_sqr(s, &mut rq, 16.0);
            let mut want = xs.clone();
            want.iter_mut().for_each(|v| {
                let c = (v.max(0.0) * (1.0 / 16.0)).tanh() * 16.0;
                *v = c * c;
            });
            for (i, &x) in xs.iter().enumerate() {
                let rel = |a: f32, b: f32| (a - b).abs() / b.abs().max(1e-30);
                if (-86.0..87.0).contains(&x) {
                    assert!(rel(e[i], x.exp()) < 3e-7, "exp {x}: {} {}", e[i], x.exp());
                    assert!(rel(sl[i], (x / (1.0 + (-x).exp()))) < 5e-7 || x < -80.0, "silu {x}: {} {}", sl[i], (x / (1.0 + (-x).exp())));
                    assert!(rel(sg[i], (1.0 / (1.0 + (-x).exp()))) < 5e-7, "sigmoid {x}");
                }
                assert!(rel(rq[i], want[i]) < 8e-7 || want[i] == 0.0 && rq[i] == 0.0, "relu_sqr {x}: {} {}", rq[i], want[i]);
            }
            let y: Vec<f32> = xs.iter().map(|v| v * 0.5 + 0.1).collect();
            let want: f64 = xs.iter().zip(&y).map(|(a, b)| *a as f64 * *b as f64).sum();
            assert!(((dot(s, &xs, &y) as f64 - want) / want).abs() < 1e-6);
            let want: f64 = xs.iter().map(|a| *a as f64 * *a as f64).sum();
            assert!(((sum_sq(s, &xs) as f64 - want) / want).abs() < 1e-6);
        }
    }
}

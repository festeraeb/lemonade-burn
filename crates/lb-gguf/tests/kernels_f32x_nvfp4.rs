//! NVFP4 row dots: scalar vs dequantise-then-dot, every SIMD level vs scalar, activation rounding, row layout.
use lb_gguf::act::{act_round, q8_0_roundtrip};
use lb_gguf::kernels::dot_nvfp4;
use lb_gguf::kernels_f32x::dot_nvfp4_at;
use lb_gguf::kernels_i8::{simd_level, SimdLevel};
use lb_gguf::types::dequant_nvfp4_block;
use lb_gguf::GgmlType;

fn lcg(seed: &mut u64) -> f32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
}

/// Random NVFP4 row of `nb` blocks: random nibbles, UE4M3 scale bytes in a moderate range (0x20..0x50).
fn random_row(nb: usize, s: &mut u64) -> Vec<u8> {
    let mut row = Vec::with_capacity(nb * 36);
    for _ in 0..nb {
        for i in 0..36 {
            let v = ((lcg(s) * 0.5 + 0.5) * 255.99) as u8;
            row.push(if i < 4 { 0x20 + v % 0x30 } else { v });
        }
    }
    row
}

fn dequant_dot(row: &[u8], x: &[f32]) -> (f32, f32) {
    let (mut sum, mut mag) = (0f32, 0f32);
    let mut buf = [0f32; 64];
    for (b, xs) in row.chunks_exact(36).zip(x.chunks_exact(64)) {
        dequant_nvfp4_block(b, &mut buf);
        for (w, v) in buf.iter().zip(xs) {
            sum += w * v;
            mag += (w * v).abs();
        }
    }
    (sum, mag)
}

#[test]
fn nvfp4_dot_matches_dequantized_f32() {
    let mut s = 3u64;
    for _ in 0..8 {
        let row = random_row(4, &mut s);
        let x: Vec<f32> = (0..256).map(|_| lcg(&mut s) * 3.0).collect();
        let (want, mag) = dequant_dot(&row, &x);
        let got = dot_nvfp4(&row, &x);
        assert!((got - want).abs() <= 1e-5 * mag + 1e-12, "{got} vs {want} (mag {mag})");
    }
}

#[test]
fn nvfp4_dot_all_levels_match_scalar() {
    let levels = match simd_level() {
        SimdLevel::Avx512 => vec![SimdLevel::Scalar, SimdLevel::Avx2, SimdLevel::Avx512],
        SimdLevel::Avx2 => vec![SimdLevel::Scalar, SimdLevel::Avx2],
        SimdLevel::Scalar => vec![SimdLevel::Scalar],
    };
    eprintln!("levels exercised: {levels:?}");
    let mut s = 17u64;
    for &nb in &[1usize, 3, 36] {
        for _ in 0..8 {
            let row = random_row(nb, &mut s);
            let x: Vec<f32> = (0..nb * 64).map(|_| lcg(&mut s) * 3.0).collect();
            let (_, mag) = dequant_dot(&row, &x);
            let want = dot_nvfp4(&row, &x);
            for &lv in &levels {
                let got = dot_nvfp4_at(lv, &row, &x);
                assert!((got - want).abs() <= 1e-5 * mag + 1e-12, "nb {nb} {lv:?}: {got} vs scalar {want} (mag {mag})");
            }
        }
    }
}

#[test]
fn act_round_nvfp4_is_q8_0() {
    let mut s = 29u64;
    let x: Vec<f32> = (0..256).map(|i| lcg(&mut s) * if i == 70 { 40.0 } else { 2.0 }).collect();
    let mut a = x.clone();
    act_round(GgmlType::NVFP4, &mut a, 64);
    let mut b = x.clone();
    q8_0_roundtrip(&mut b);
    assert_eq!(a, b);
    assert_ne!(a, x, "rounding must change something");
}

#[test]
fn nvfp4_row_bytes_and_two_block_dequant_row() {
    assert_eq!(GgmlType::NVFP4.row_bytes(4096), Some(4096 / 64 * 36));
    let mut s = 41u64;
    let row = random_row(2, &mut s);
    let mut got = vec![0f32; 128];
    GgmlType::NVFP4.dequant_row(&row, &mut got);
    let mut want = vec![0f32; 128];
    dequant_nvfp4_block(&row[..36], &mut want[..64]);
    dequant_nvfp4_block(&row[36..], &mut want[64..]);
    assert_eq!(got, want);
}

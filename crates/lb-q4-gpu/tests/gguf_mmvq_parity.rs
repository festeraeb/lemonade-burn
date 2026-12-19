//! Parity test for all 19 GGUF quants in `lb_q4_gpu::gguf_mmvq`:
//! - `quantize_q8_1_matches_cpu`
//! - `mmvq_q8_1` across all 19 GGUF quant types vs `Q8_1`-CPU and `f32`-CPU (`lb_gguf::QuantMat::dequant_row`)
//! - `fused_moe_mmvq_q8_1_parity` (`top_k = 4` of 8 experts)

use lb_gguf::{GgmlType, QuantMat};
use lb_q4_gpu::gguf_mmvq::{
    mmvq_q8_1, moe_mmvq_q8_1, quantize_q8_1, GgufMat, Q8_1_WORDS_PER_BLK,
};
use lb_q4_gpu::iq::tables;
use lb_q4_gpu::Gpu;

const ALL_19_QUANTS: [GgmlType; 19] = [
    GgmlType::Q4_0,
    GgmlType::Q4_1,
    GgmlType::Q5_0,
    GgmlType::Q5_1,
    GgmlType::Q8_0,
    GgmlType::Q2K,
    GgmlType::Q3K,
    GgmlType::Q4K,
    GgmlType::Q5K,
    GgmlType::Q6K,
    GgmlType::IQ4NL,
    GgmlType::IQ4XS,
    GgmlType::IQ3XXS,
    GgmlType::IQ3S,
    GgmlType::IQ2XXS,
    GgmlType::IQ2XS,
    GgmlType::IQ2S,
    GgmlType::IQ1S,
    GgmlType::IQ1M,
];

fn next_u64(seed: &mut u64) -> u64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed
}

fn rand_f32(seed: &mut u64) -> f32 {
    let v = (next_u64(seed) >> 40) as f32 / (1u64 << 24) as f32;
    v * 2.0 - 1.0
}

fn set_f16(b: &mut [u8], off: usize, seed: &mut u64) {
    // Normal finite f16 in ~[0.125, 1.5]
    let choices: [u16; 8] = [0x3000, 0x3200, 0x3400, 0x3600, 0x3800, 0x3A00, 0x3C00, 0x3D00];
    let idx = (next_u64(seed) as usize) % choices.len();
    let le = choices[idx].to_le_bytes();
    b[off] = le[0];
    b[off + 1] = le[1];
}

fn make_finite_blocks(ty: GgmlType, total_rows: usize, cols: usize, seed: &mut u64) -> Vec<u8> {
    let rb = ty.row_bytes(cols).expect("row_bytes");
    let mut bytes = vec![0u8; total_rows * rb];
    for b in bytes.iter_mut() {
        *b = (next_u64(seed) & 0xFF) as u8;
    }
    let (bsz, tsz) = ty.block().expect("block");
    let nblk = (total_rows * rb) / tsz;
    for blk in 0..nblk {
        let s = &mut bytes[blk * tsz..(blk + 1) * tsz];
        match ty {
            GgmlType::Q4_0 | GgmlType::Q5_0 | GgmlType::IQ4NL | GgmlType::IQ2XXS | GgmlType::IQ2XS | GgmlType::IQ2S | GgmlType::IQ3XXS | GgmlType::IQ3S | GgmlType::IQ1S => {
                set_f16(s, 0, seed);
            }
            GgmlType::Q4_1 | GgmlType::Q5_1 | GgmlType::Q4K | GgmlType::Q5K => {
                set_f16(s, 0, seed);
                set_f16(s, 2, seed);
            }
            GgmlType::Q8_0 => {
                set_f16(s, 0, seed);
            }
            GgmlType::Q2K => {
                set_f16(s, 80, seed);
                set_f16(s, 82, seed);
            }
            GgmlType::Q3K => {
                set_f16(s, 108, seed);
            }
            GgmlType::Q6K => {
                set_f16(s, 208, seed);
            }
            GgmlType::IQ4XS => {
                set_f16(s, 0, seed);
            }
            GgmlType::IQ1M => {
                // scales[0..8]: top 4 bits of each u16 form d_bits; keep exp in [12..15) => 0x3C00
                // d_bits = 0x3C00 => sc0=0x0000, sc1=0x0000, sc2=0xC000, sc3=0x3000
                s[48] &= 0xFF;
                s[49] &= 0x0F;
                s[50] &= 0xFF;
                s[51] &= 0x0F;
                s[52] &= 0xFF;
                s[53] = (s[53] & 0x0F) | 0xC0;
                s[54] &= 0xFF;
                s[55] = (s[55] & 0x0F) | 0x30;
            }
            _ => {}
        }
        let _ = bsz;
    }
    bytes
}

fn cpu_quantize_q8_1(x: &[f32]) -> (Vec<i8>, Vec<f32>) {
    let nsb = x.len() / 32;
    let mut qs = vec![0i8; x.len()];
    let mut ds = vec![0f32; nsb];
    for sb in 0..nsb {
        let blk = &x[sb * 32..(sb + 1) * 32];
        let max_abs = blk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let d = if max_abs > 0.0 { max_abs / 127.0 } else { 0.0 };
        let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
        ds[sb] = d;
        for i in 0..32 {
            let q = if inv_d != 0.0 {
                (blk[i] * inv_d).round().clamp(-127.0, 127.0) as i8
            } else {
                0
            };
            qs[sb * 32 + i] = q;
        }
    }
    (qs, ds)
}

#[test]
fn quantize_q8_1_matches_cpu() {
    let Ok(gpu) = Gpu::open() else {
        eprintln!("No GPU available, skipping quantize_q8_1_matches_cpu");
        return;
    };
    let cols = 256usize;
    let mut seed = 0xfeed_face_cafe_beefu64;
    let x: Vec<f32> = (0..cols).map(|_| rand_f32(&mut seed) * 2.5).collect();
    let x_h = gpu.upload_f32(&x);
    let q8_h = quantize_q8_1(&gpu, &x_h, cols);
    let words = (cols / 32) * Q8_1_WORDS_PER_BLK;
    let raw_bytes = gpu.client.read_one(q8_h).expect("read q8");
    let got_words: Vec<u32> = raw_bytes
        .chunks_exact(4)
        .take(words)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    let (cpu_qs, cpu_ds) = cpu_quantize_q8_1(&x);
    for sb in 0..(cols / 32) {
        let base = sb * Q8_1_WORDS_PER_BLK;
        let gpu_d = f32::from_bits(got_words[base + 8]);
        assert!((gpu_d - cpu_ds[sb]).abs() < 1e-6, "sb {sb} d mismatch: {gpu_d} vs {}", cpu_ds[sb]);
        for k in 0..8 {
            let w = got_words[base + k];
            for j in 0..4 {
                let gq = ((w >> (8 * j)) & 0xFF) as u8 as i8;
                let cq = cpu_qs[sb * 32 + k * 4 + j];
                assert!((gq as i32 - cq as i32).abs() <= 1, "sb {sb} q mismatch: {gq} vs {cq}");
            }
        }
    }
    println!("quantize_q8_1_matches_cpu: PASS (cols={cols})");
}

#[test]
fn all_19_quants_mmvq_q8_1_parity() {
    let Ok(gpu) = Gpu::open() else {
        eprintln!("No GPU available, skipping all_19_quants_mmvq_q8_1_parity");
        return;
    };
    let tab = tables(&gpu);
    let rows = 16usize;
    let cols = 256usize;
    let mut seed = 0x1234_5678_9abc_def0u64;
    let x: Vec<f32> = (0..cols).map(|_| rand_f32(&mut seed) * 2.0).collect();
    let x_h = gpu.upload_f32(&x);
    let q8_h = quantize_q8_1(&gpu, &x_h, cols);
    let (cpu_qs, cpu_ds) = cpu_quantize_q8_1(&x);

    for ty in ALL_19_QUANTS {
        let bytes = make_finite_blocks(ty, rows, cols, &mut seed);
        let mat = GgufMat::upload(&gpu, ty, rows, cols, &bytes).expect("upload");
        let out_h = gpu.upload_f32(&vec![0f32; rows]);
        mmvq_q8_1(&gpu, &tab, &mat, &q8_h, &out_h);
        let got = gpu.read_all(vec![(out_h, rows)]).unwrap().remove(0);

        let cpu = QuantMat::new(ty, rows, cols, &bytes);
        let mut buf = vec![0f32; cols];
        let (mut worst_q8_rel, mut worst_f32_rel) = (0.0f64, 0.0f64);
        for r in 0..rows {
            cpu.dequant_row(r, &mut buf);
            let mut want_q8 = 0.0f64;
            let mut want_f32 = 0.0f64;
            let mut mag = 0.0f64;
            for sb in 0..(cols / 32) {
                let d_x = cpu_ds[sb] as f64;
                let mut sb_acc = 0.0f64;
                for i in 0..32 {
                    let idx = sb * 32 + i;
                    let wv = buf[idx] as f64;
                    sb_acc += wv * (cpu_qs[idx] as f64);
                    want_f32 += wv * (x[idx] as f64);
                    mag += (wv * (x[idx] as f64)).abs();
                }
                want_q8 += sb_acc * d_x;
            }
            let dq8 = (got[r] as f64 - want_q8).abs() / mag.max(1e-12);
            let df32 = (got[r] as f64 - want_f32).abs() / mag.max(1e-12);
            worst_q8_rel = worst_q8_rel.max(dq8);
            worst_f32_rel = worst_f32_rel.max(df32);
        }
        println!(
            "  {:<8} max_rel_vs_q8={:.3e}  max_rel_vs_f32={:.3e}",
            ty.name(),
            worst_q8_rel,
            worst_f32_rel
        );
        assert!(worst_q8_rel < 1e-4, "{} vs Q8_1-CPU: {worst_q8_rel}", ty.name());
        assert!(worst_f32_rel < 2e-2, "{} vs f32-CPU: {worst_f32_rel}", ty.name());
    }
}

#[test]
fn fused_moe_mmvq_q8_1_parity() {
    let Ok(gpu) = Gpu::open() else {
        eprintln!("No GPU available, skipping fused_moe_mmvq_q8_1_parity");
        return;
    };
    let tab = tables(&gpu);
    let n_experts = 8usize;
    let top_k = 4usize;
    let rows = 16usize;
    let cols = 256usize;
    let ty = GgmlType::IQ1M;
    let rb = ty.row_bytes(cols).unwrap();
    let e_stride = rows * rb;

    let mut seed = 0xdead_beef_1234_5678u64;
    let bytes = make_finite_blocks(ty, n_experts * rows, cols, &mut seed);
    let mat = GgufMat::upload(&gpu, ty, rows, cols, &bytes[..e_stride]).unwrap();
    // Upload full stacked expert slab as GgufMat with rows=rows, w containing all 8 experts
    let mut words = vec![0u32; bytes.len().div_ceil(4) + 1];
    for (i, c) in bytes.chunks(4).enumerate() {
        let mut b = [0u8; 4];
        b[..c.len()].copy_from_slice(c);
        words[i] = u32::from_le_bytes(b);
    }
    let moe_mat = GgufMat {
        w_words: words.len(),
        w: gpu.upload_u32(words),
        kind: mat.kind,
        rows,
        cols,
        row_bytes: rb,
    };

    let x: Vec<f32> = (0..cols).map(|_| rand_f32(&mut seed) * 2.0).collect();
    let x_h = gpu.upload_f32(&x);
    let q8_h = quantize_q8_1(&gpu, &x_h, cols);
    let (cpu_qs, cpu_ds) = cpu_quantize_q8_1(&x);

    let chosen = [6usize, 1, 7, 3];
    let mut ids_words = Vec::with_capacity(top_k * 2);
    for &eid in &chosen {
        ids_words.push(eid as u32);
        ids_words.push(1.0f32.to_bits());
    }
    let ids_h = gpu.upload_u32(ids_words);
    let out_h = gpu.upload_f32(&vec![0f32; top_k * rows]);
    moe_mmvq_q8_1(&gpu, &tab, &moe_mat, &q8_h, &out_h, &ids_h, top_k, e_stride);
    let got = gpu.read_all(vec![(out_h, top_k * rows)]).unwrap().remove(0);

    let mut worst_rel = 0.0f64;
    let mut buf = vec![0f32; cols];
    for (k_idx, &eid) in chosen.iter().enumerate() {
        let cpu = QuantMat::new(ty, rows, cols, &bytes[eid * e_stride..(eid + 1) * e_stride]);
        for r in 0..rows {
            cpu.dequant_row(r, &mut buf);
            let mut want = 0.0f64;
            let mut mag = 0.0f64;
            for sb in 0..(cols / 32) {
                let d_x = cpu_ds[sb] as f64;
                let mut sb_acc = 0.0f64;
                for i in 0..32 {
                    let idx = sb * 32 + i;
                    let wv = buf[idx] as f64;
                    sb_acc += wv * (cpu_qs[idx] as f64);
                    mag += (wv * (x[idx] as f64)).abs();
                }
                want += sb_acc * d_x;
            }
            let rel = (got[k_idx * rows + r] as f64 - want).abs() / mag.max(1e-12);
            worst_rel = worst_rel.max(rel);
        }
    }
    println!("fused_moe_mmvq_q8_1_parity: PASS (worst_rel={worst_rel:.3e})");
    assert!(worst_rel < 1e-4, "moe worst_rel={worst_rel}");
}

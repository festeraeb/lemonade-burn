//! The generic quantised matvec (`lb_q4_gpu::iq`) against `lb_gguf` dequantisation, on real tensors of the Qwen4 files.
//! `QWEN4_MODEL=<first shard>` (the Q4_K_XL shard 1 adds nothing the IQ2_M one lacks except more of Q4_K/Q5_K/Q6_K rows); without it the
//! test is skipped. Run on a card: `LB_CUDA_DEVICE=1 cargo test --release --features cuda -p lb-q4-gpu --test iq_matvec -- --nocapture`.
use lb_gguf::{GgufSet, QuantMat};
use lb_q4_gpu::iq::{qmv, tables, IqMat};
use lb_q4_gpu::Gpu;
use std::path::Path;

#[test]
fn iq_matvec_matches_cpu_dequant_on_real_tensors() {
    let Ok(p) = std::env::var("QWEN4_MODEL") else { eprintln!("QWEN4_MODEL not set, skipped"); return };
    let g = GgufSet::open(Path::new(&p)).unwrap();
    let gpu = Gpu::open().expect("device");
    let tab = tables(&gpu);
    // (tensor, first row, rows)
    let cases = [
        ("blk.0.ffn_gate_inp.weight", 0, 64), // F32
        ("blk.0.hc_attn_down_inject.weight", 0, 260), // Q8_0
        ("blk.1.ple_key.weight", 0, 100), // BF16
        ("blk.0.ffn_gate_exps.weight", 131072 / 2, 512), // IQ2_S, rows of expert 128
        ("blk.10.ffn_gate_exps.weight", 0, 512), // IQ3_XXS
        ("blk.10.ffn_down_exps.weight", 2048 * 7, 2048), // IQ3_S
        ("blk.0.ffn_down_shexp.weight", 0, 2048), // Q5_K
        ("blk.0.attn_qkv_gate.weight", 0, 777), // Q4_K
        ("blk.0.ssm_out.weight", 0, 2048), // Q6_K
    ];
    let mut seed = 0x1234_5678_9abc_def1u64;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        ((seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    };
    for (name, r0, nr) in cases {
        let (f, t) = g.find(name).unwrap_or_else(|| panic!("{name}"));
        let cols = t.dims[0];
        let all = QuantMat::new(t.ty, t.n_elems() / cols, cols, f.tensor_bytes(t));
        let rb = all.row_bytes();
        let bytes = &all.bytes[r0 * rb..(r0 + nr) * rb];
        let m = IqMat::upload(&gpu, t.ty, nr, cols, bytes).unwrap();
        let x: Vec<f32> = (0..cols).map(|_| rnd() * 3.0).collect();
        let xh = gpu.upload_f32(&x);
        let out = gpu.upload_f32(&vec![0f32; nr]);
        qmv(&gpu, &tab, &m, &xh, cols, 0, &out, nr, 0);
        let got = gpu.read_all(vec![(out, nr)]).unwrap().remove(0);
        let cpu = QuantMat::new(t.ty, nr, cols, bytes);
        let mut buf = vec![0f32; cols];
        let (mut worst, mut worst_rel) = (0f64, 0f64);
        for r in 0..nr {
            cpu.dequant_row(r, &mut buf);
            let (mut want, mut mag) = (0f64, 0f64);
            for (a, b) in buf.iter().zip(&x) {
                want += *a as f64 * *b as f64;
                mag += (*a as f64 * *b as f64).abs();
            }
            let d = (got[r] as f64 - want).abs();
            worst = worst.max(d);
            worst_rel = worst_rel.max(d / mag.max(1e-30));
        }
        println!("{name} ({}): {nr} rows x {cols}: max |diff| {worst:.3e}, max diff / sum|w x| {worst_rel:.3e}", t.ty.name());
        assert!(worst_rel < 1e-5, "{name}: {worst_rel}");
    }
}

/// More than 65535 * 4 rows (F32 kind, seeded): the launch needs the 2-D grid, since wgpu caps one dispatch dimension at
/// 65535 groups. Needs no model file.
#[test]
fn iq_matvec_tall_grid() {
    let gpu = Gpu::open().expect("device");
    let tab = tables(&gpu);
    let (rows, cols) = (65535 * 4 + 4093, 32usize);
    let mut seed = 0x0bad_cafe_1234_5678u64;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        ((seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    };
    let w: Vec<f32> = (0..rows * cols).map(|_| rnd()).collect();
    let bytes: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
    let m = IqMat::upload(&gpu, lb_gguf::GgmlType::F32, rows, cols, &bytes).unwrap();
    let x: Vec<f32> = (0..cols).map(|_| rnd() * 3.0).collect();
    let xh = gpu.upload_f32(&x);
    let out = gpu.upload_f32(&vec![0f32; rows]);
    qmv(&gpu, &tab, &m, &xh, cols, 0, &out, rows, 0);
    let got = gpu.read_all(vec![(out, rows)]).unwrap().remove(0);
    let mut worst_rel = 0f64;
    for r in 0..rows {
        let (mut want, mut mag) = (0f64, 0f64);
        for c in 0..cols {
            let p = w[r * cols + c] as f64 * x[c] as f64;
            want += p;
            mag += p.abs();
        }
        worst_rel = worst_rel.max((got[r] as f64 - want).abs() / mag.max(1e-30));
    }
    println!("F32 tall {rows} x {cols}: max diff / sum|w x| {worst_rel:.3e}");
    assert!(worst_rel < 1e-5, "tall: {worst_rel}");
}

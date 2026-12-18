//! Auto-tuner for DeepSeek-V4.1-Flash fused IQ MoE kernels (`qmv_gate_up_swiglu_clamp` + `qmv` down).
//!
//! Benchmarks real DeepSeek-V4.1-Flash routed-expert shapes (`[2304, 5120]` gate+up + `[5120, 2304]` down)
//! across `LB_IQ_CUBE` ∈ {64, 128, 256} and quant types (`IQ2_XXS`, `IQ1_S`, `IQ2_XS`, `IQ1_M`) on the
//! selected GPU (`LB_WGPU_DEVICE` / `LB_CUDA_DEVICE`), verifies numerical parity against the CPU reference,
//! and prints the measured fastest `LB_IQ_CUBE` + effective HBM/GDDR bandwidth.

use lb_gguf::{GgmlType, QuantMat, matvec_f32};
use lb_q4_gpu::Gpu;
use lb_q4_gpu::iq::{IqMat, qmv, qmv_gate_up_swiglu_clamp, tables};
use std::time::Instant;

fn det_bytes(seed: u64, n: usize) -> Vec<u8> {
    let mut s = seed | 1;
    let mut out = vec![0u8; n];
    for b in &mut out {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *b = (s >> 33) as u8;
    }
    out
}

fn fix_scales(ty: GgmlType, bytes: &mut [u8]) {
    let bsz = ty.row_bytes(256).expect("256-elem superblock");
    for blk in bytes.chunks_exact_mut(bsz) {
        // Set f16 d = 0x3800 (0.5) so values stay finite and well-scaled
        match ty {
            GgmlType::IQ2XXS | GgmlType::IQ2XS | GgmlType::IQ1S => {
                blk[0] = 0x00;
                blk[1] = 0x38;
            }
            GgmlType::IQ1M => {
                // High nibbles of scales[0..8] encode f16 d = 0x3800
                blk[49] = (blk[49] & 0x0F) | 0x00;
                blk[51] = (blk[51] & 0x0F) | 0x00;
                blk[53] = (blk[53] & 0x0F) | 0x80;
                blk[55] = (blk[55] & 0x0F) | 0x30;
            }
            _ => {}
        }
    }
}

fn swiglu_clamp(g: f32, u: f32, lim: f32) -> f32 {
    let g = g.min(lim);
    let u = u.clamp(-lim, lim);
    (g / (1.0 + (-g).exp())) * u
}

fn main() {
    let gpu = match std::env::var("LB_WGPU_DEVICE") {
        Ok(s) if !s.is_empty() => Gpu::open_wgpu(&s).expect("open wgpu"),
        _ => Gpu::open().expect("open GPU"),
    };
    let tab = tables(&gpu);
    let d = 5120usize;
    let ff = 2304usize;
    let limit = 7.0f32;
    let iters: usize = std::env::var("LB_TUNE_ITERS").ok().and_then(|s| s.parse().ok()).unwrap_or(40);
    let x: Vec<f32> = (0..d).map(|i| ((i as f32 * 0.013).sin()) * 0.25).collect();
    let xh = gpu.upload_f32(&x);
    let mid = gpu.upload_f32(&vec![0f32; ff]);
    let out = gpu.upload_f32(&vec![0f32; d]);
    let id0 = gpu.upload_u32(vec![0u32, 0u32]);

    println!("autotune_iq: plane_size={:?} shape=[{ff}x{d} -> {d}x{ff}] iters={iters}", gpu.plane_size);
    let types = [
        ("IQ2_XXS", GgmlType::IQ2XXS),
        ("IQ1_S", GgmlType::IQ1S),
        ("IQ2_XS", GgmlType::IQ2XS),
        ("IQ1_M", GgmlType::IQ1M),
    ];
    let cubes: &[u32] = if gpu.plane_size.0 >= 64 { &[64, 128, 256] } else { &[64, 128, 256] };

    for (tname, ty) in types {
        let row_bytes_gu = ty.row_bytes(d).expect("row_bytes gu");
        let row_bytes_dn = ty.row_bytes(ff).expect("row_bytes dn");
        let mut g_bytes = det_bytes(11, ff * row_bytes_gu);
        let mut u_bytes = det_bytes(22, ff * row_bytes_gu);
        let mut d_bytes = det_bytes(33, d * row_bytes_dn);
        fix_scales(ty, &mut g_bytes);
        fix_scales(ty, &mut u_bytes);
        fix_scales(ty, &mut d_bytes);

        let g_mat = IqMat::upload(&gpu, ty, ff, d, &g_bytes).expect("upload gate");
        let u_mat = IqMat::upload(&gpu, ty, ff, d, &u_bytes).expect("upload up");
        let d_mat = IqMat::upload(&gpu, ty, d, ff, &d_bytes).expect("upload down");
        let total_bytes = (g_bytes.len() + u_bytes.len() + d_bytes.len()) as f64;

        // CPU reference once for parity check
        let mut cg = vec![0f32; ff];
        let mut cu = vec![0f32; ff];
        matvec_f32(QuantMat::new(ty, ff, d, &g_bytes), &x, 1, &mut cg);
        matvec_f32(QuantMat::new(ty, ff, d, &u_bytes), &x, 1, &mut cu);
        for i in 0..ff {
            cg[i] = swiglu_clamp(cg[i], cu[i], limit);
        }
        let mut ref_out = vec![0f32; d];
        matvec_f32(QuantMat::new(ty, d, ff, &d_bytes), &cg, 1, &mut ref_out);

        let mut best_cube = 128u32;
        let mut best_us = f64::INFINITY;
        for &cube in cubes {
            unsafe { std::env::set_var("LB_IQ_CUBE", cube.to_string()) };
            // Warmup + parity
            qmv_gate_up_swiglu_clamp(&gpu, &tab, &g_mat, &u_mat, &xh, d, 0, &mid, ff, 0, 1, 0, 0, &id0, 2, limit);
            qmv(&gpu, &tab, &d_mat, &mid, ff, 0, &out, d, 0);
            let got = gpu.read_all(vec![(out.clone(), d)]).expect("read").remove(0);
            let max_err = got.iter().zip(&ref_out).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let max_ref = ref_out.iter().map(|b| b.abs()).fold(1.0f32, f32::max);
            let rel_err = max_err / max_ref;

            let t0 = Instant::now();
            for _ in 0..iters {
                qmv_gate_up_swiglu_clamp(&gpu, &tab, &g_mat, &u_mat, &xh, d, 0, &mid, ff, 0, 1, 0, 0, &id0, 2, limit);
                qmv(&gpu, &tab, &d_mat, &mid, ff, 0, &out, d, 0);
            }
            let _ = gpu.read_all(vec![(out.clone(), 1)]).expect("sync");
            let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
            let gbs = (total_bytes / 1e9) / (us * 1e-6);
            println!("  {tname:7} LB_IQ_CUBE={cube:3}: {us:7.1} us/expert  {gbs:6.1} GB/s  rel_err={rel_err:.2e}");
            if rel_err < 1e-4 && us < best_us {
                best_us = us;
                best_cube = cube;
            }
        }
        println!("  -> BEST {tname}: LB_IQ_CUBE={best_cube} ({best_us:.1} us/expert)");
    }
}

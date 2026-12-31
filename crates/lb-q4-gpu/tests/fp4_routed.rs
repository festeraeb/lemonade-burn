//! The routed NVFP4 / MXFP4 matvecs (`fp4::qmv_multi`, `fp4::nv_multi`) against `lb_gguf`, and their time on the expert shapes of
//! Inkling-2-Mini: `LB_CUDA_DEVICE=1 cargo test --release --features cuda -p lb-q4-gpu --test fp4_routed -- --nocapture --test-threads=1`.
use lb_gguf::{GgmlType, QuantMat};
use lb_q4_gpu::fp4::{nv_multi, qmv_multi, Fp4Mat};
use lb_q4_gpu::Gpu;
use std::time::Instant;

fn rnd(s: &mut u64) -> u64 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    *s
}

#[test]
fn routed() {
    let gpu = Gpu::open().expect("device");
    let mut s = 0x1357_9bdf_2468_ace1u64;
    let (ne, nk) = (40usize, 8usize);
    for (ty, rows, cols) in [(GgmlType::NVFP4, 2304usize, 2304usize), (GgmlType::NVFP4, 2304, 1152), (GgmlType::NVFP4, 64, 64), (GgmlType::MXFP4, 64, 96)] {
        let rb = ty.row_bytes(cols).unwrap();
        let mut bytes = vec![0u8; ne * rows * rb];
        for b in bytes.iter_mut() {
            *b = (rnd(&mut s) >> 20) as u8;
        }
        if ty == GgmlType::MXFP4 {
            bytes.chunks_mut(17).for_each(|b| b[0] = 110 + b[0] % 30);
        }
        let mut m = Fp4Mat::upload(&gpu, ty, ne * rows, cols, &bytes).unwrap();
        m.rows = rows;
        let ids: Vec<u32> = (0..nk).flat_map(|_| [(rnd(&mut s) >> 9) as u32 % ne as u32, 0]).collect();
        let x: Vec<f32> = (0..nk * cols).map(|_| ((rnd(&mut s) >> 40) as f32 / (1u64 << 24) as f32) * 6.0 - 3.0).collect();
        let (xh, ih) = (gpu.upload_f32(&x), gpu.upload_u32(ids.clone()));
        let mut runs: Vec<(usize, bool)> = vec![(0, false)];
        if ty == GgmlType::NVFP4 {
            runs.extend([32usize, 16, 8, 4].iter().flat_map(|&l| [(l, false), (l, true)]));
            // the form that builds on f32 subnormals is only for a runtime that keeps them (`fp4::nv_multi`)
            runs.retain(|r| !r.1 || gpu.is_cuda());
        }
        for (lanes, sub) in runs {
            let out = gpu.upload_f32(&vec![0f32; nk * rows]);
            let go = || if lanes == 0 { qmv_multi(&gpu, &m, &xh, x.len(), &out, nk, rows * rb, cols, &ih) } else { nv_multi(&gpu, &m, &xh, x.len(), &out, nk, rows * rb, (cols, 1), &ih, lanes, sub) };
            go();
            let got = gpu.read_all(vec![(out.clone(), nk * rows)]).unwrap().remove(0);
            let (mut worst, mut buf) = (0f64, vec![0f32; cols]);
            for k in 0..nk {
                let e = ids[2 * k] as usize;
                let cpu = QuantMat::new(ty, rows, cols, &bytes[e * rows * rb..(e + 1) * rows * rb]);
                for r in (0..rows).step_by(rows / 64) {
                    cpu.dequant_row(r, &mut buf);
                    let (mut want, mut mag) = (0f64, 0f64);
                    for (a, b) in buf.iter().zip(&x[k * cols..]) {
                        want += *a as f64 * *b as f64;
                        mag += (*a as f64 * *b as f64).abs();
                    }
                    worst = worst.max((got[k * rows + r] as f64 - want).abs() / mag.max(1e-20));
                }
            }
            let t = Instant::now();
            for _ in 0..200 {
                go();
            }
            gpu.sync().unwrap();
            let us = t.elapsed().as_secs_f64() * 1e6 / 200.0;
            println!("{} {rows} x {cols} x {nk} lanes {lanes} subnormal {sub}: worst {worst:.1e}, {us:.0} us, {:.0} GB/s", ty.name(), (nk * rows * rb) as f64 / us / 1e3);
            assert!(worst < 1e-5);
        }
    }
}

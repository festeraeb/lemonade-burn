//! `q8mv::Q8Mat` against `lb_gguf`, with its time beside the generic `iq::qmv`.
//! `LB_CUDA_DEVICE=1 cargo test --release --features cuda -p lb-q4-gpu --test q8mv -- --nocapture --test-threads=1`.
use lb_gguf::{GgmlType, QuantMat};
use lb_q4_gpu::{iq, q8mv::Q8Mat, Gpu};
use std::time::Instant;

fn rnd(s: &mut u64) -> u64 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    *s
}

#[test]
fn q8() {
    let gpu = Gpu::open().expect("device");
    let tab = iq::tables(&gpu);
    let mut s = 0x2468_ace1_1357_9bdfu64;
    for (n, nk, rows, cols) in [(1usize, 1usize, 3072usize, 2304usize), (1, 1, 1024, 2304), (1, 1, 384, 2304), (1, 1, 2304, 3072), (1, 1, 201024, 2304), (1, 1, 37, 64), (12, 8, 2304, 2304), (12, 8, 2304, 1152)] {
        let rb = cols / 32 * 34;
        let mut bytes = vec![0u8; n * rows * rb];
        for b in bytes.chunks_mut(34) {
            for c in b.chunks_mut(8) {
                let v = rnd(&mut s).to_le_bytes();
                c.copy_from_slice(&v[..c.len()]);
            }
            let d = half::f16::from_f32(0.001 + (rnd(&mut s) >> 48) as f32 * 1e-7);
            b[..2].copy_from_slice(&d.to_le_bytes());
        }
        let w = QuantMat::new(GgmlType::Q8_0, n * rows, cols, &bytes);
        let m = Q8Mat::upload(&gpu, &w, n).unwrap();
        let ids: Vec<u32> = (0..nk).flat_map(|_| [(rnd(&mut s) >> 9) as u32 % n as u32, 0]).collect();
        let x: Vec<f32> = (0..nk * cols).map(|_| ((rnd(&mut s) >> 40) as f32 / (1u64 << 24) as f32) * 6.0 - 3.0).collect();
        let (xh, ih) = (gpu.upload_f32(&x), gpu.upload_u32(ids.clone()));
        let old = iq::IqMat::upload(&gpu, w.ty, w.rows, w.cols, w.bytes).unwrap();
        for lanes in [0usize, 16, 8, 4] {
            let out = gpu.upload_f32(&vec![0f32; nk * rows]);
            let go = || if lanes == 0 { let mut o = old.clone(); o.rows = rows; iq::qmv_multi(&gpu, &tab, &o, &xh, x.len(), 0, &out, nk * rows, 0, nk, rows * rb, cols, &ih, 2 * nk) } else { m.go(&gpu, &xh, x.len(), (0, cols, 1), &out, nk * rows, (0, rows), nk, &ih, 2 * nk, lanes) };
            go();
            let got = gpu.read_all(vec![(out.clone(), nk * rows)]).unwrap().remove(0);
            let (mut worst, mut buf) = (0f64, vec![0f32; cols]);
            for k in 0..nk {
                for r in (0..rows).step_by((rows / 64).max(1)) {
                    w.dequant_row(ids[2 * k] as usize * rows + r, &mut buf);
                    let (mut want, mut mag) = (0f64, 0f64);
                    for (a, b) in buf.iter().zip(&x[k * cols..]) {
                        want += *a as f64 * *b as f64;
                        mag += (*a as f64 * *b as f64).abs();
                    }
                    worst = worst.max((got[k * rows + r] as f64 - want).abs() / mag);
                }
            }
            let t = Instant::now();
            for _ in 0..100 {
                go();
            }
            gpu.sync().unwrap();
            let us = t.elapsed().as_secs_f64() * 1e4;
            println!("Q8 {rows} x {cols} x {nk} lanes {lanes}: worst {worst:.1e}, {us:.0} us, {:.0} GB/s", (nk * rows * rb) as f64 / us / 1e3);
            assert!(worst < 1e-5);
        }
    }
}

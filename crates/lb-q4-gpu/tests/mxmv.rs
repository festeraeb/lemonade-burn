//! `mxmv::MxMat` against `lb_gguf`, with its time beside the generic `fp4::qmv_multi`, on the two shapes of a `nemochonk` expert
//! (`up` 4096 x 768, `down` 768 x 4096) and a small one.
//! `LB_CUDA_DEVICE=1 cargo test --release --features cuda -p lb-q4-gpu --test mxmv -- --nocapture --test-threads=1`, or
//! `LB_WGPU_DEVICE=discrete:1 cargo test --release --features vulkan ...`.
use lb_gguf::{GgmlType, QuantMat};
use lb_q4_gpu::{fp4, mxmv::MxMat, Gpu};
use std::time::Instant;

fn rnd(s: &mut u64) -> u64 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    *s
}

#[test]
fn mx() {
    let gpu = Gpu::open().expect("device");
    let mut s = 0x2468_ace1_1357_9bdfu64;
    for (n, nk, rows, cols) in [(1usize, 1usize, 4096usize, 768usize), (1, 1, 768, 4096), (1, 1, 37, 64), (24, 10, 4096, 768), (24, 10, 768, 4096), (24, 3, 768, 4096)] {
        let rb = cols / 32 * 17;
        let mut bytes = vec![0u8; n * rows * rb];
        for b in bytes.chunks_mut(17) {
            for c in b[1..].chunks_mut(8) {
                c.copy_from_slice(&rnd(&mut s).to_le_bytes());
            }
            // scales of a real file lie well inside this range; 0 and 1 (subnormal scales) appear now and then
            b[0] = if rnd(&mut s) % 97 == 0 { (rnd(&mut s) % 2) as u8 } else { 112 + (rnd(&mut s) % 12) as u8 };
        }
        let w = QuantMat::new(GgmlType::MXFP4, n * rows, cols, &bytes);
        let m = MxMat::upload(&gpu, &w, n).unwrap();
        assert_eq!(m.n, n);
        let ids: Vec<u32> = (0..nk).flat_map(|_| [(rnd(&mut s) >> 9) as u32 % n as u32, 0]).collect();
        let x: Vec<f32> = (0..nk * cols).map(|_| ((rnd(&mut s) >> 40) as f32 / (1u64 << 24) as f32) * 6.0 - 3.0).collect();
        let (xh, ih) = (gpu.upload_f32(&x), gpu.upload_u32(ids.clone()));
        // the same inputs named by the second word instead of by the product's number
        let named = gpu.upload_u32(ids.iter().enumerate().map(|(i, v)| if i % 2 == 1 { (i / 2) as u32 } else { *v }).collect());
        let old = fp4::Fp4Mat::upload(&gpu, w.ty, w.rows, w.cols, w.bytes).unwrap();
        let old = fp4::Fp4Mat { rows, ..old };
        let mut ways = vec![(0usize, false)];
        for lanes in [32usize, 16, 8, 4, 2, 1] {
            if m.lanes_ok(lanes, nk) {
                ways.push((lanes, false));
                if m.sub_ok(&gpu) {
                    ways.push((lanes, true));
                }
            }
        }
        for (lanes, sub) in ways {
            let out = gpu.upload_f32(&vec![0f32; nk * rows]);
            let go = || {
                if lanes == 0 {
                    if rows % 4 == 0 {
                        fp4::qmv_multi(&gpu, &old, &xh, x.len(), &out, nk, rows * rb, cols, &ih)
                    } else {
                        fp4::qmv(&gpu, &old, &xh, x.len(), 0, &out, rows, 0)
                    }
                } else {
                    m.go(&gpu, &xh, x.len(), (0, cols, 1), &out, nk * rows, (0, rows), nk, (&ih, 2 * nk, 0), lanes, sub)
                }
            };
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
            if lanes > 0 {
                let o2 = gpu.upload_f32(&vec![0f32; nk * rows]);
                m.go(&gpu, &xh, x.len(), (0, cols, nk), &o2, nk * rows, (0, rows), nk, (&named, 2 * nk, 0), lanes, sub);
                assert_eq!(gpu.read_all(vec![(o2, nk * rows)]).unwrap().remove(0), got, "inputs by name, lanes {lanes}");
            }
            let t = Instant::now();
            for _ in 0..100 {
                go();
            }
            gpu.sync().unwrap();
            let us = t.elapsed().as_secs_f64() * 1e4;
            println!("MX {rows} x {cols} x {nk} lanes {lanes}{}: worst {worst:.1e}, {us:.0} us, {:.1} GB/s", if sub { " sub" } else { "" }, (nk * rows * rb) as f64 / us / 1e3);
            assert!(worst < 1e-5, "lanes {lanes} sub {sub}: {worst:e}");
        }
    }
}

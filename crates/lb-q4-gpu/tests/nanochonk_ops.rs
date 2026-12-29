//! `nanochonk_ops` against plain f32 on the host.
//! `LB_WGPU_DEVICE=discrete:1 cargo test --release --features vulkan -p lb-q4-gpu --test nanochonk_ops -- --nocapture`.
use lb_q4_gpu::nanochonk_ops::{affine_norm, relu_sqr, wsum_norm, Terms};
use lb_q4_gpu::Gpu;

fn rnd(s: &mut u64) -> f32 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    ((*s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
}

fn worst(got: &[f32], want: &[f32]) -> f32 {
    let top = want.iter().fold(0f32, |m, v| m.max(v.abs()));
    got.iter().zip(want).fold(0f32, |m, (a, b)| m.max((a - b).abs())) / top
}

fn norm(v: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let ms = v.iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>() / v.len() as f64;
    let r = 1.0 / (ms as f32 + eps).sqrt();
    v.iter().zip(w).map(|(x, w)| x * r * w).collect()
}

#[test]
fn steps() {
    let gpu = Gpu::open().expect("device");
    let mut s = 0x1357_9bdf_2468_ace1u64;
    let eps = 1e-6f32;
    for n in [3072usize, 768, 100] {
        // affine_norm: base and weight in h behind some other floats, three updates in src
        let h: Vec<f32> = (0..7 + 2 * n).map(|_| rnd(&mut s) * 3.0).collect();
        let src: Vec<f32> = (0..5 + 3 * n).map(|_| rnd(&mut s) * 4.0).collect();
        for coef in [[0.7f32, -1.3, 0.2], [1.1, 0.0, 0.0], [0.0, 0.0, 0.0], [0.4, 0.0, -2.0]] {
            let t = Terms { off: [5, 5 + n, 5 + 2 * n], coef };
            let out = gpu.upload_f32(&vec![9f32; 3 + n]);
            affine_norm(&gpu, &gpu.upload_f32(&h), h.len(), (7, 7 + n), &gpu.upload_f32(&src), src.len(), &t, &out, 3 + n, 3, n, eps);
            let got = gpu.read_all(vec![(out, 3 + n)]).unwrap().remove(0);
            let v: Vec<f32> = (0..n).map(|i| h[7 + i] + coef[0] * src[5 + i] + coef[1] * src[5 + n + i] + coef[2] * src[5 + 2 * n + i]).collect();
            let d = worst(&got[3..], &norm(&v, &h[7 + n..], eps));
            println!("affine_norm n {n} coef {coef:?}: {d:.1e}");
            assert!(d < 2e-6 && got[..3] == [9.0; 3]);
        }
        // wsum_norm: 0, 1 and 10 outputs
        for k in [0usize, 1, 10] {
            let h: Vec<f32> = (0..2 * n + 16).map(|_| rnd(&mut s)).collect();
            let ys: Vec<f32> = (0..16 * n).map(|_| rnd(&mut s) * 5.0).collect();
            let out = gpu.upload_f32(&vec![0f32; n]);
            wsum_norm(&gpu, &gpu.upload_f32(&h), h.len(), (0, n, 2 * n), &gpu.upload_f32(&ys), ys.len(), k, &out, n, eps);
            let got = gpu.read_all(vec![(out, n)]).unwrap().remove(0);
            let v: Vec<f32> = (0..n).map(|i| h[i] + (0..k).map(|p| h[2 * n + p] * ys[p * n + i]).sum::<f32>()).collect();
            let d = worst(&got, &norm(&v, &h[n..2 * n], eps));
            println!("wsum_norm n {n} k {k}: {d:.1e}");
            assert!(d < 2e-6);
        }
    }
    // relu_sqr: a stretch inside a buffer, with and without the clamp
    for (n, limit) in [(4096usize, 16.0f32), (10 * 4096, 16.0), (300, 0.0)] {
        let x: Vec<f32> = (0..n + 9).map(|_| rnd(&mut s) * 40.0).collect();
        let xb = gpu.upload_f32(&x);
        relu_sqr(&gpu, &xb, x.len(), 4, n, limit);
        let got = gpu.read_all(vec![(xb, x.len())]).unwrap().remove(0);
        let want: Vec<f32> = x[4..4 + n]
            .iter()
            .map(|v| {
                let c = if limit > 0.0 { (v.max(0.0) / limit).tanh() * limit } else { v.max(0.0) };
                c * c
            })
            .collect();
        let d = worst(&got[4..4 + n], &want);
        println!("relu_sqr n {n} limit {limit}: {d:.1e}");
        assert!(d < 2e-6 && got[..4] == x[..4] && got[4 + n..] == x[4 + n..]);
    }
}

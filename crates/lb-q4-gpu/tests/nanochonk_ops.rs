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

/// The delta-net layer on the card against plain f32, several tokens in a row so that the window and the state carry on.
#[test]
fn delta_net() {
    use lb_q4_gpu::nanochonk_ops::{DeltaNet, DeltaShape};
    let gpu = Gpu::open().expect("device");
    let mut s = 0x0f1e_2d3c_4b5a_6978u64;
    for sh in [DeltaShape { heads: 3, d: 32, v: 16, r: 3, kd: 4, decay_min: -5.0, eps: 1e-6 }, DeltaShape { heads: 24, d: 128, v: 64, r: 3, kd: 4, decay_min: -5.0, eps: 1e-6 }] {
        let (h, d, v, r, kd, ch) = (sh.heads, sh.d, sh.v, sh.r, sh.kd, sh.channels());
        let taps: Vec<f32> = (0..kd * ch).map(|_| rnd(&mut s) * 0.5).collect();
        let dt_b: Vec<f32> = (0..h).map(|_| rnd(&mut s)).collect();
        let a: Vec<f32> = (0..h).map(|_| -rnd(&mut s).abs()).collect();
        let norm: Vec<f32> = (0..h * v).map(|_| rnd(&mut s)).collect();
        let mut net = DeltaNet::new(&gpu, sh, &taps, &dt_b, &a, &norm).unwrap();
        let g_off = 5usize;
        let (mx, y) = (gpu.upload_f32(&vec![0f32; ch]), gpu.upload_f32(&vec![0f32; h * v]));
        // the reference's window and state
        let (mut win, mut st) = (vec![0f32; (kd - 1) * ch], vec![0f32; h * v * d]);
        let mut worst = 0f32;
        for tok in 0..6 {
            // another number of units a row every token: all of them have to carry the same state on
            net.lanes = [8usize, 1, 4, 16, 64, 32][tok];
            let grp: Vec<f32> = (0..g_off + sh.group_len()).map(|_| rnd(&mut s) * 2.0).collect();
            let gh = gpu.upload_f32(&grp);
            net.step(&gpu, &gh, grp.len(), g_off, &mx, ch, &y, h * v);
            let got = gpu.read_all(vec![(y.clone(), h * v)]).unwrap().remove(0);
            // ---- plain f32
            let x = &grp[g_off..g_off + ch];
            let mut mixed = vec![0f32; ch];
            for c in 0..ch {
                let mut sum = x[c] * taps[(kd - 1) * ch + c];
                for t in 0..kd - 1 {
                    sum += win[t * ch + c] * taps[t * ch + c];
                }
                mixed[c] = sum / (1.0 + (-sum).exp());
            }
            win.copy_within(ch.., 0);
            win[(kd - 2) * ch..].copy_from_slice(x);
            for c in mixed[..h * d * (1 + r)].chunks_mut(d) {
                let n = (c.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt();
                c.iter_mut().for_each(|x| *x /= n);
            }
            let (beta, alpha, gate) = (&grp[g_off + ch..], &grp[g_off + ch + r * h..], &grp[g_off + ch + r * h + h..]);
            let mut want = vec![0f32; h * v];
            for hh in 0..h {
                let sp = |x: f32| if x > 20.0 { x } else { x.exp().ln_1p() };
                let decay = (sp(alpha[hh] + dt_b[hh]) * a[hh]).clamp(sh.decay_min, 0.0).exp();
                for j in 0..v {
                    let row = &mut st[(hh * v + j) * d..][..d];
                    for u in 0..r {
                        let k = &mixed[(h + u * h + hh) * d..][..d];
                        let b = 1.0 / (1.0 + (-beta[u * h + hh]).exp());
                        let dec = if u == 0 { decay } else { 1.0 };
                        let dot: f32 = row.iter().zip(k).map(|(x, y)| x * y).sum();
                        let delta = (mixed[h * d * (1 + r) + (u * h + hh) * v + j] - dec * dot) * b;
                        row.iter_mut().zip(k).for_each(|(x, kk)| *x = dec * *x + delta * kk);
                    }
                    let o: f32 = row.iter().zip(&mixed[hh * d..][..d]).map(|(x, y)| x * y).sum();
                    let z = gate[hh * v + j];
                    want[hh * v + j] = o / (d as f32).sqrt() * (z / (1.0 + (-z).exp()));
                }
                let hv = &mut want[hh * v..(hh + 1) * v];
                let rr = 1.0 / (hv.iter().map(|x| x * x).sum::<f32>() / v as f32 + sh.eps).sqrt();
                hv.iter_mut().zip(&norm[hh * v..]).for_each(|(x, w)| *x = *x * rr * w);
            }
            worst = worst.max(self::worst(&got, &want));
        }
        // the state the card holds is the reference's
        let got_state = gpu.read_all(vec![(net.state.clone(), sh.state_len()), (net.conv.clone(), sh.conv_len())]).unwrap();
        let (ds, dc) = (self::worst(&got_state[0], &st), self::worst(&got_state[1], &win));
        // the time of a token's step, launches one after the other without a read in between, by the units a row
        let grp: Vec<f32> = (0..g_off + sh.group_len()).map(|_| rnd(&mut s) * 2.0).collect();
        let gh = gpu.upload_f32(&grp);
        let mut times = String::new();
        let mut net = net;
        for lanes in [1usize, 2, 4, 8, 16, 32, 64] {
            net.lanes = lanes;
            net.step(&gpu, &gh, grp.len(), g_off, &mx, ch, &y, h * v);
            gpu.sync().unwrap();
            let t = std::time::Instant::now();
            for _ in 0..100 {
                net.step(&gpu, &gh, grp.len(), g_off, &mx, ch, &y, h * v);
            }
            gpu.sync().unwrap();
            times += &format!(" {lanes}: {:.0}", t.elapsed().as_secs_f64() * 1e4);
        }
        println!("delta-net {h} heads x {v} x {d}: outputs of 6 tokens {worst:.1e}, state {ds:.1e}, window {dc:.1e}; a step in us by lanes{times}");
        assert!(worst < 2e-4 && ds < 2e-4 && dc < 1e-6);
    }
}

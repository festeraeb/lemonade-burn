//! GPU parity tests for `lb_q4_gpu::deepseek4_ops` against CPU reference formulas from `lb-deepseek4`.
//! Runs on any GPU selected by `LB_WGPU_DEVICE` / `LB_CUDA_DEVICE`, no model file required.

use lb_q4_gpu::deepseek4_ops::*;
use lb_q4_gpu::Gpu;

fn lcg(seed: &mut u64) -> f32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
}

fn sigmoid_cpu(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

#[test]
fn deepseek4_ops_match_cpu_reference() {
    let gpu = Gpu::open().expect("device");
    let mut s = 0xdead_beef_1214_4100u64;

    // 1. Hyper-connections: hc_mix_params + hc_pre + hc_post
    {
        let mixes: Vec<f32> = (0..24).map(|_| lcg(&mut s) * 2.0).collect();
        let scale = vec![0.25f32, 0.5, 0.75];
        let base: Vec<f32> = (0..24).map(|_| lcg(&mut s) * 0.5).collect();
        let eps = 1e-6f32;
        let iters = 20usize;

        let h_m = gpu.upload_f32(&mixes);
        let h_sc = gpu.upload_f32(&scale);
        let h_b = gpu.upload_f32(&base);
        let h_out = gpu.upload_f32(&vec![0f32; 24]);
        hc_mix_params(&gpu, &h_m, &h_sc, &h_b, &h_out, eps, iters as u32);
        let got_mix = gpu.read_all(vec![(h_out.clone(), 24)]).unwrap().remove(0);

        // CPU reference
        let mut want_mix = vec![0f32; 24];
        for j in 0..4 {
            want_mix[j] = sigmoid_cpu(mixes[j] * scale[0] + base[j]) + eps;
            want_mix[4 + j] = sigmoid_cpu(mixes[4 + j] * scale[1] + base[4 + j]) * 2.0;
        }
        let mut c = [0f32; 16];
        for i in 0..16 {
            c[i] = mixes[8 + i] * scale[2] + base[8 + i];
        }
        for src in 0..4 {
            let mx = (0..4).map(|dst| c[dst + 4 * src]).fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0f32;
            for dst in 0..4 {
                c[dst + 4 * src] = (c[dst + 4 * src] - mx).exp();
                sum += c[dst + 4 * src];
            }
            for dst in 0..4 {
                c[dst + 4 * src] = c[dst + 4 * src] / sum + eps;
            }
        }
        let norm_cols = |c: &mut [f32; 16]| {
            for dst in 0..4 {
                let sum: f32 = eps + (0..4).map(|src| c[dst + 4 * src]).sum::<f32>();
                for src in 0..4 {
                    c[dst + 4 * src] /= sum;
                }
            }
        };
        let norm_rows = |c: &mut [f32; 16]| {
            for src in 0..4 {
                let sum: f32 = eps + (0..4).map(|dst| c[dst + 4 * src]).sum::<f32>();
                for dst in 0..4 {
                    c[dst + 4 * src] /= sum;
                }
            }
        };
        norm_cols(&mut c);
        for _ in 1..iters {
            norm_rows(&mut c);
            norm_cols(&mut c);
        }
        want_mix[8..24].copy_from_slice(&c);
        let d_mix = max_diff(&got_mix, &want_mix);
        println!("hc_mix_params: max_diff={d_mix:.3e}");
        assert!(d_mix < 1e-5, "hc_mix_params: {d_mix}");

        // hc_pre + hc_post
        let d = 5120usize;
        let x: Vec<f32> = (0..4 * d).map(|_| lcg(&mut s)).collect();
        let sub_out: Vec<f32> = (0..d).map(|_| lcg(&mut s)).collect();
        let h_x = gpu.upload_f32(&x);
        let h_pre_out = gpu.upload_f32(&vec![0f32; d]);
        hc_pre(&gpu, &h_x, &h_out, 24, 0, &h_pre_out, d);
        let got_pre = gpu.read_all(vec![(h_pre_out, d)]).unwrap().remove(0);
        let mut want_pre = vec![0f32; d];
        for i in 0..d {
            want_pre[i] = (0..4).map(|st| x[st * d + i] * want_mix[st]).sum();
        }
        let d_pre = max_diff(&got_pre, &want_pre);
        println!("hc_pre: max_diff={d_pre:.3e}");
        assert!(d_pre < 1e-5, "hc_pre: {d_pre}");

        let h_sub = gpu.upload_f32(&sub_out);
        let h_post_out = gpu.upload_f32(&vec![0f32; 4 * d]);
        hc_post(&gpu, &h_sub, &h_x, &h_out, &h_post_out, d);
        let got_post = gpu.read_all(vec![(h_post_out, 4 * d)]).unwrap().remove(0);
        let mut want_post = vec![0f32; 4 * d];
        for dst in 0..4 {
            for i in 0..d {
                let mut acc = sub_out[i] * want_mix[4 + dst];
                for src in 0..4 {
                    acc += x[src * d + i] * want_mix[8 + dst + 4 * src];
                }
                want_post[dst * d + i] = acc;
            }
        }
        let d_post = max_diff(&got_post, &want_post);
        println!("hc_post: max_diff={d_post:.3e}");
        assert!(d_post < 1e-5, "hc_post: {d_post}");
    }

    // 2. Engram apply
    {
        let d = 5120usize;
        let eps = 1e-20f32;
        let x0: Vec<f32> = (0..4 * d).map(|_| lcg(&mut s)).collect();
        let kv: Vec<f32> = (0..5 * d).map(|_| lcg(&mut s)).collect();
        let gw: Vec<f32> = (0..4 * d).map(|_| lcg(&mut s)).collect();
        let h_x = gpu.upload_f32(&x0);
        let h_kv = gpu.upload_f32(&kv);
        let h_gw = gpu.upload_f32(&gw);
        engram_apply(&gpu, &h_x, &h_kv, &h_gw, d, eps);
        let got = gpu.read_all(vec![(h_x, 4 * d)]).unwrap().remove(0);

        let mut want = x0.clone();
        for st in 0..4 {
            let xs = &x0[st * d..(st + 1) * d];
            let ks = &kv[st * d..(st + 1) * d];
            let rx = 1.0 / ((xs.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>() / d as f64) as f32 + eps).sqrt();
            let rk = 1.0 / ((ks.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>() / d as f64) as f32 + eps).sqrt();
            let dot = (0..d).map(|i| ((xs[i] * rx) * (ks[i] * rk) * gw[st * d + i]) as f64).sum::<f64>() as f32 / (d as f32).sqrt();
            let g = sigmoid_cpu(dot.abs().max(1e-6).sqrt() * if -dot > 0.0 { -1.0 } else { 1.0 });
            for i in 0..d {
                want[st * d + i] += kv[4 * d + i] * g;
            }
        }
        let d_eg = max_diff(&got, &want);
        println!("engram_apply: max_diff={d_eg:.3e}");
        assert!(d_eg < 1e-5, "engram_apply: {d_eg}");
    }

    // 3. NORM RoPE + de-rope round-trip
    {
        let (nh, hd, off, nrot) = (64usize, 512usize, 448usize, 64usize);
        let x0: Vec<f32> = (0..nh * hd).map(|_| lcg(&mut s)).collect();
        let mut cs_fwd = vec![0f32; nrot];
        let mut cs_bwd = vec![0f32; nrot];
        for p in 0..nrot / 2 {
            let th = 7.0f32 * 160000.0f32.powf(-2.0 * p as f32 / nrot as f32);
            cs_fwd[2 * p] = th.cos();
            cs_fwd[2 * p + 1] = th.sin();
            cs_bwd[2 * p] = th.cos();
            cs_bwd[2 * p + 1] = -th.sin();
        }
        let h_x = gpu.upload_f32(&x0);
        let h_f = gpu.upload_f32(&cs_fwd);
        let h_b = gpu.upload_f32(&cs_bwd);
        rope_norm(&gpu, &h_x, &h_f, nh, hd, off, nrot);
        rope_norm(&gpu, &h_x, &h_b, nh, hd, off, nrot);
        let got = gpu.read_all(vec![(h_x, nh * hd)]).unwrap().remove(0);
        let d_rp = max_diff(&got, &x0);
        println!("rope_norm roundtrip: max_diff={d_rp:.3e}");
        assert!(d_rp < 1e-5, "rope_norm: {d_rp}");
    }

    // 4. MQA decode (64 heads x 512, raw + comp + sinks)
    {
        let (nh, hd, raw_n, comp_n) = (64usize, 512usize, 19usize, 7usize);
        let q: Vec<f32> = (0..nh * hd).map(|_| lcg(&mut s) * 0.5).collect();
        let raw_kv: Vec<f32> = (0..(raw_n + 4) * hd).map(|_| lcg(&mut s) * 0.5).collect();
        let comp_kv: Vec<f32> = (0..comp_n * hd).map(|_| lcg(&mut s) * 0.5).collect();
        let sinks: Vec<f32> = (0..nh).map(|_| lcg(&mut s) * 2.0).collect();
        let scale = 1.0f32 / (hd as f32).sqrt();
        let raw_lo = 4usize;

        let h_q = gpu.upload_f32(&q);
        let h_rk = gpu.upload_f32(&raw_kv);
        let h_ck = gpu.upload_f32(&comp_kv);
        let h_sk = gpu.upload_f32(&sinks);
        let h_o = gpu.upload_f32(&vec![0f32; nh * hd]);
        mqa_decode(&gpu, &h_q, nh, &h_rk, raw_n + 4, raw_lo, raw_n, &h_ck, comp_n, comp_n, &h_sk, &h_o, scale);
        let got = gpu.read_all(vec![(h_o, nh * hd)]).unwrap().remove(0);

        let mut want = vec![0f32; nh * hd];
        for h in 0..nh {
            let qh = &q[h * hd..(h + 1) * hd];
            let mut mx = f32::NEG_INFINITY;
            let mut s_sum = 0f32;
            let o = &mut want[h * hd..(h + 1) * hd];
            for k in (raw_lo..raw_lo + raw_n).map(|j| &raw_kv[j * hd..(j + 1) * hd]).chain((0..comp_n).map(|j| &comp_kv[j * hd..(j + 1) * hd])) {
                let dot = (0..hd).map(|i| (qh[i] as f64) * (k[i] as f64)).sum::<f64>() as f32 * scale;
                let (mut ms, mut vs) = (1f32, 1f32);
                if dot > mx {
                    ms = (mx - dot).exp();
                    mx = dot;
                    o.iter_mut().for_each(|v| *v *= ms);
                } else {
                    vs = (dot - mx).exp();
                }
                for i in 0..hd {
                    o[i] += k[i] * vs;
                }
                s_sum = s_sum * ms + vs;
            }
            let sk = sinks[h];
            let (mut ms, mut vs) = (1f32, 1f32);
            if sk > mx {
                ms = (mx - sk).exp();
                o.iter_mut().for_each(|v| *v *= ms);
            } else {
                vs = (sk - mx).exp();
            }
            s_sum = s_sum * ms + vs;
            o.iter_mut().for_each(|v| *v /= s_sum);
        }
        let d_mqa = max_diff(&got, &want);
        println!("mqa_decode: max_diff={d_mqa:.3e}");
        assert!(d_mqa < 1e-5, "mqa_decode: {d_mqa}");
    }

    // 5. KV compress ratio-2
    {
        let hd = 512usize;
        let eps = 1e-20f32;
        let v0: Vec<f32> = (0..hd).map(|_| lcg(&mut s)).collect();
        let v1: Vec<f32> = (0..hd).map(|_| lcg(&mut s)).collect();
        let s0: Vec<f32> = (0..hd).map(|_| lcg(&mut s) * 2.0).collect();
        let s1: Vec<f32> = (0..hd).map(|_| lcg(&mut s) * 2.0).collect();
        let nw: Vec<f32> = (0..hd).map(|_| lcg(&mut s) + 1.0).collect();
        let h_v0 = gpu.upload_f32(&v0);
        let h_v1 = gpu.upload_f32(&v1);
        let h_s0 = gpu.upload_f32(&s0);
        let h_s1 = gpu.upload_f32(&s1);
        let h_nw = gpu.upload_f32(&nw);
        let h_out = gpu.upload_f32(&vec![0f32; hd]);
        kv_compress_ratio2(&gpu, &h_v0, &h_v1, &h_s0, &h_s1, &h_nw, &h_out, hd, 0, eps);
        let got = gpu.read_all(vec![(h_out, hd)]).unwrap().remove(0);

        let mut c = vec![0f32; hd];
        for i in 0..hd {
            let mx = s0[i].max(s1[i]);
            let e0 = (s0[i] - mx).exp();
            let e1 = (s1[i] - mx).exp();
            let inv = 1.0 / (e0 + e1);
            c[i] = v0[i] * (e0 * inv) + v1[i] * (e1 * inv);
        }
        let r = 1.0 / ((c.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>() / hd as f64) as f32 + eps).sqrt();
        let want: Vec<f32> = (0..hd).map(|i| (c[i] * r) * nw[i]).collect();
        let d_cp = max_diff(&got, &want);
        println!("kv_compress_ratio2: max_diff={d_cp:.3e}");
        assert!(d_cp < 1e-5, "kv_compress_ratio2: {d_cp}");
    }

    // 6. Router sqrt(softplus) + SwiGLU clamp + MoE combine
    {
        let (ne, k, d) = (384usize, 6usize, 5120usize);
        let logits: Vec<f32> = (0..ne).map(|_| lcg(&mut s) * 8.0).collect();
        let bias: Vec<f32> = (0..ne).map(|_| lcg(&mut s) * 0.5).collect();
        let h_l = gpu.upload_f32(&logits);
        let h_b = gpu.upload_f32(&bias);
        let h_iw = gpu.upload_u32(vec![0u32; 2 * k]);
        route_sqrt_softplus(&gpu, &h_l, &h_b, &h_iw, ne, k, 1.5, true);
        let got_iw_f = gpu.read_all(vec![(h_iw.clone(), 2 * k)]).unwrap().remove(0);

        let probs: Vec<f32> = logits.iter().map(|&x| (if x > 20.0 { x } else { x.exp().ln_1p() }).sqrt()).collect();
        let biased: Vec<f32> = probs.iter().zip(&bias).map(|(p, b)| p + b).collect();
        let mut idx: Vec<usize> = (0..ne).collect();
        idx.sort_by(|&a, &b| biased[b].partial_cmp(&biased[a]).unwrap().then(a.cmp(&b)));
        idx.truncate(k);
        let sum: f32 = idx.iter().map(|&e| probs[e]).sum::<f32>() + 1e-20;
        for j in 0..k {
            let gid = got_iw_f[2 * j].to_bits() as usize;
            let gw = got_iw_f[2 * j + 1];
            let ww = probs[idx[j]] / sum * 1.5;
            assert_eq!(gid, idx[j], "route slot {j}: id {gid} != {}", idx[j]);
            assert!((gw - ww).abs() < 1e-5, "route slot {j}: w {gw} != {ww}");
        }
        println!("route_sqrt_softplus(384, top-6): exact top-k ids + weights");

        // swiglu_clamp
        let gate: Vec<f32> = (0..2304).map(|_| lcg(&mut s) * 20.0).collect();
        let up: Vec<f32> = (0..2304).map(|_| lcg(&mut s) * 20.0).collect();
        let h_g = gpu.upload_f32(&gate);
        let h_u = gpu.upload_f32(&up);
        let h_so = gpu.upload_f32(&vec![0f32; 2304]);
        swiglu_clamp(&gpu, &h_g, &h_u, &h_so, 2304, 10.0);
        let got_sw = gpu.read_all(vec![(h_so, 2304)]).unwrap().remove(0);
        let want_sw: Vec<f32> = gate.iter().zip(&up).map(|(&g, &u)| {
            let gc = g.min(10.0);
            (gc / (1.0 + (-gc).exp())) * u.clamp(-10.0, 10.0)
        }).collect();
        let d_sw = got_sw.iter().zip(&want_sw).map(|(a, b)| (a - b).abs() / b.abs().max(1.0)).fold(0.0f32, f32::max);
        println!("swiglu_clamp: max_rel={d_sw:.3e}");
        assert!(d_sw < 1e-5, "swiglu_clamp: {d_sw}");

        // moe_combine_add
        let sh: Vec<f32> = (0..d).map(|_| lcg(&mut s)).collect();
        let eo: Vec<f32> = (0..k * d).map(|_| lcg(&mut s)).collect();
        let h_sh = gpu.upload_f32(&sh);
        let h_eo = gpu.upload_f32(&eo);
        let h_co = gpu.upload_f32(&vec![0f32; d]);
        moe_combine_add(&gpu, &h_sh, &h_eo, &h_iw, &h_co, d, k);
        let got_co = gpu.read_all(vec![(h_co, d)]).unwrap().remove(0);
        let mut want_co = sh.clone();
        for j in 0..k {
            let w = got_iw_f[2 * j + 1];
            for i in 0..d {
                want_co[i] += eo[j * d + i] * w;
            }
        }
        let d_co = max_diff(&got_co, &want_co);
        println!("moe_combine_add: max_diff={d_co:.3e}");
        assert!(d_co < 1e-5, "moe_combine_add: {d_co}");
    }
}

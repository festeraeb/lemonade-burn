//! Fast tests, no model file: each op of the CPU pass against a plain f64 reference written here from the formulas in the module doc, on
//! seeded random tiny shapes with F32 weights (so the only difference is f32 against f64 arithmetic). Model-backed parity is in
//! `tests/parity.rs` (`#[ignore]`).

use super::*;
use half::f16;

/// xorshift64*: a seeded stream of f32 in `[-1, 1)`.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let v = self.0.wrapping_mul(0x2545F4914F6CDD1D) >> 40;
        v as f32 / (1u64 << 23) as f32 - 1.0
    }
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.next() * scale).collect()
    }
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// Owns the bytes of an F32 matrix so tests can lend `QuantMat`s.
struct Mat {
    rows: usize,
    cols: usize,
    f: Vec<f32>,
    b: Vec<u8>,
}
impl Mat {
    fn new(rng: &mut Rng, rows: usize, cols: usize, scale: f32) -> Self {
        let f = rng.vec(rows * cols, scale);
        let b = f32_bytes(&f);
        Mat { rows, cols, f, b }
    }
    fn q(&self) -> QuantMat<'_> {
        QuantMat::new(GgmlType::F32, self.rows, self.cols, &self.b)
    }
    fn mul(&self, x: &[f32]) -> Vec<f64> {
        (0..self.rows).map(|r| (0..self.cols).map(|c| self.f[r * self.cols + c] as f64 * x[c] as f64).sum()).collect()
    }
}

fn tiny_cfg() -> Config {
    Config {
        n_layer: 1,
        n_embd: 16,
        n_head: 2,
        eps: 1e-5,
        n_expert: 8,
        n_used: 3,
        ff_exp: 8,
        ff_dense: 8,
        n_dense_lead: 0,
        w_scale: 2.446,
        gating: 2,
        d_conv: 4,
        kda_dim: 8,
        kv_lora: 8,
        n_rot: 4,
        k_mla: 12,
        v_mla: 6,
        vocab: 4,
        recurrent: vec![true],
    }
}

fn model(cfg: Config) -> Model<'static> {
    let empty = QuantMat::new(GgmlType::F32, 0, 1, &[]);
    Model { cfg, tok_embd: empty, output: empty, output_norm: Vec::new(), layers: Vec::new() }
}

fn sig(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}
fn silu64(x: f64) -> f64 {
    x * sig(x)
}
fn rms64(x: &[f64], w: &[f32], eps: f32) -> Vec<f64> {
    let ms = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    let r = 1.0 / (ms + eps as f64).sqrt();
    x.iter().zip(w).map(|(v, w)| v * r * *w as f64).collect()
}

fn assert_close(what: &str, got: &[f32], want: &[f64], rel: f64) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let scale = want.iter().fold(0f64, |m, v| m.max(v.abs())).max(1e-6);
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((*g as f64 - w).abs() <= rel * scale, "{what}[{i}]: got {g}, want {w} (scale {scale})");
    }
}

#[test]
fn kda_two_steps_match_naive_reference() {
    let mut rng = Rng(0x4b44_4131);
    let cfg = tiny_cfg();
    let (ne, nh, hd, kd) = (cfg.n_embd, cfg.n_head, cfg.kda_dim, cfg.d_conv);
    let di = cfg.d_inner();
    let (wq, wk, wv) = (Mat::new(&mut rng, di, ne, 0.4), Mat::new(&mut rng, di, ne, 0.4), Mat::new(&mut rng, di, ne, 0.4));
    let conv: [Vec<f32>; 3] = [rng.vec(di * kd, 0.5), rng.vec(di * kd, 0.5), rng.vec(di * kd, 0.5)];
    let (f_a, f_b) = (Mat::new(&mut rng, hd, ne, 0.4), Mat::new(&mut rng, di, hd, 0.4));
    let (g_a, g_b) = (Mat::new(&mut rng, hd, ne, 0.4), Mat::new(&mut rng, di, hd, 0.4));
    let beta_m = Mat::new(&mut rng, nh, ne, 0.4);
    let a: Vec<f32> = (0..nh).map(|_| -(rng.next().abs() + 0.1)).collect(); // already -exp(A_log)
    let dt_bias = rng.vec(di, 0.5);
    let o_norm: Vec<f32> = (0..hd).map(|_| 1.0 + rng.next() * 0.2).collect();
    let wo = Mat::new(&mut rng, ne, di, 0.4);
    let w = KdaW { q: wq.q(), k: wk.q(), v: wv.q(), q_conv: conv[0].clone(), k_conv: conv[1].clone(), v_conv: conv[2].clone(), f_a: f_a.q(), f_b: f_b.q(), g_a: g_a.q(), g_b: g_b.q(), beta: beta_m.q(), a: a.clone(), dt_bias: dt_bias.clone(), o_norm: o_norm.clone(), o: wo.q() };
    let m = model(cfg.clone());

    // device under test state
    let mut st_conv = [vec![0f32; (kd - 1) * di], vec![0f32; (kd - 1) * di], vec![0f32; (kd - 1) * di]];
    let mut st_s = vec![0f32; nh * hd * hd];
    // reference state: history of the raw projections per stream (oldest first) and S[h][j][i]
    let mut hist: [Vec<Vec<f64>>; 3] = [vec![vec![0.0; di]; kd - 1], vec![vec![0.0; di]; kd - 1], vec![vec![0.0; di]; kd - 1]];
    let mut s_ref = vec![0f64; nh * hd * hd];

    for step in 0..2 {
        let x = rng.vec(ne, 1.0);
        let got = m.kda(&w, &x, &mut st_conv, &mut st_s);

        let proj = [wq.mul(&x), wk.mul(&x), wv.mul(&x)];
        let mut act: Vec<Vec<f64>> = Vec::new();
        for s in 0..3 {
            let mut o = vec![0f64; di];
            for ch in 0..di {
                let mut sum = 0.0;
                for t in 0..kd - 1 {
                    sum += hist[s][t][ch] * conv[s][ch * kd + t] as f64;
                }
                sum += proj[s][ch] * conv[s][ch * kd + kd - 1] as f64;
                o[ch] = silu64(sum);
            }
            hist[s].remove(0);
            hist[s].push(proj[s].clone());
            act.push(o);
        }
        let (mut q, mut k, v) = (act[0].clone(), act[1].clone(), act[2].clone());
        for h in 0..nh {
            for vecx in [&mut q, &mut k] {
                let n = (vecx[h * hd..(h + 1) * hd].iter().map(|x| x * x).sum::<f64>() + cfg.eps as f64).sqrt();
                vecx[h * hd..(h + 1) * hd].iter_mut().for_each(|x| *x /= n);
            }
        }
        let fa: Vec<f32> = f_a.mul(&x).iter().map(|&v| v as f32).collect();
        let g: Vec<f64> = f_b.mul(&fa).iter().enumerate().map(|(i, &v)| (1.0 + (v + dt_bias[i] as f64).exp()).ln() * a[i / hd] as f64).collect();
        let beta: Vec<f64> = beta_m.mul(&x).iter().map(|&v| sig(v)).collect();
        let mut out = vec![0f64; di];
        for h in 0..nh {
            for j in 0..hd {
                let row = &mut s_ref[h * hd * hd + j * hd..h * hd * hd + (j + 1) * hd];
                for i in 0..hd {
                    row[i] *= g[h * hd + i].exp();
                }
                let sk: f64 = (0..hd).map(|i| row[i] * k[h * hd + i]).sum();
                let d = (v[h * hd + j] - sk) * beta[h];
                for i in 0..hd {
                    row[i] += k[h * hd + i] * d;
                }
                out[h * hd + j] = (0..hd).map(|i| row[i] * q[h * hd + i]).sum::<f64>() / (hd as f64).sqrt();
            }
        }
        let ga: Vec<f32> = g_a.mul(&x).iter().map(|&v| v as f32).collect();
        let g2 = g_b.mul(&ga);
        let mut gated = vec![0f32; di];
        for h in 0..nh {
            let n = rms64(&out[h * hd..(h + 1) * hd], &o_norm, cfg.eps);
            for i in 0..hd {
                gated[h * hd + i] = (n[i] * sig(g2[h * hd + i])) as f32;
            }
        }
        let want = wo.mul(&gated);
        assert_close(&format!("kda step {step} output"), &got, &want, 2e-4);
        assert_close(&format!("kda step {step} delta state"), &st_s, &s_ref, 2e-4);
    }
    // conv history ends as the last d_conv-1 raw projections, oldest first
    for s in 0..3 {
        let want: Vec<f64> = hist[s].iter().flatten().copied().collect();
        assert_close(&format!("kda conv history {s}"), &st_conv[s], &want, 2e-4);
    }
}

#[test]
fn mla_three_steps_match_naive_reference() {
    if kv_q8() {
        eprintln!("skipped: LB_KIMI_KV=q8 changes the cache format this reference does not model");
        return;
    }
    let mut rng = Rng(0x4d4c_4131);
    let cfg = tiny_cfg();
    let (ne, nh, nope, rope, lora, vd, kmla) = (cfg.n_embd, cfg.n_head, cfg.nope(), cfg.n_rot, cfg.kv_lora, cfg.v_mla, cfg.k_mla);
    let wq = Mat::new(&mut rng, nh * kmla, ne, 0.5);
    let kv_a = Mat::new(&mut rng, lora + rope, ne, 0.5);
    let kv_a_norm: Vec<f32> = (0..lora).map(|_| 1.0 + rng.next() * 0.2).collect();
    let wk_b = Mat::new(&mut rng, nh * lora, nope, 0.5);
    let wv_b = Mat::new(&mut rng, nh * vd, lora, 0.5);
    let wo = Mat::new(&mut rng, ne, nh * vd, 0.5);
    let w = MlaW { q: wq.q(), kv_a: kv_a.q(), kv_a_norm: kv_a_norm.clone(), wk_b: wk_b.q(), wv_b: wv_b.q(), o: wo.q() };
    let m = model(cfg.clone());
    let round = |v: f64| if kv16_on() { f16::from_f32(v as f32).to_f32() as f64 } else { v };

    let mut cache: Vec<f32> = Vec::new();
    let mut cells: Vec<Vec<f64>> = Vec::new(); // reference cache: [lora normed | rope] per position
    for step in 0..3 {
        let x = rng.vec(ne, 1.0);
        let got = m.mla(&w, &x, &mut cache);
        let q = wq.mul(&x);
        let kvp = kv_a.mul(&x);
        let c = rms64(&kvp[..lora], &kv_a_norm, cfg.eps);
        cells.push(c.iter().chain(&kvp[lora..]).map(|&v| round(v)).collect());
        assert_eq!(cache.len(), cells.len() * (lora + rope), "cache grows one cell a token");
        let mut vout = vec![0f32; nh * vd];
        for h in 0..nh {
            let qn: Vec<f32> = q[h * kmla..h * kmla + nope].iter().map(|&v| v as f32).collect();
            let qpe = &q[h * kmla + nope..(h + 1) * kmla];
            let qabs: Vec<f64> = (0..lora).map(|r| (0..nope).map(|j| wk_b.f[(h * lora + r) * nope + j] as f64 * qn[j] as f64).sum()).collect();
            let sc: Vec<f64> = cells.iter().map(|cell| ((0..lora).map(|r| qabs[r] * cell[r]).sum::<f64>() + (0..rope).map(|r| qpe[r] * cell[lora + r]).sum::<f64>()) / (kmla as f64).sqrt()).collect();
            let mx = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let e: Vec<f64> = sc.iter().map(|s| (s - mx).exp()).collect();
            let z: f64 = e.iter().sum();
            let ctx: Vec<f32> = (0..lora).map(|r| cells.iter().zip(&e).map(|(cell, e)| cell[r] * e / z).sum::<f64>() as f32).collect();
            for j in 0..vd {
                vout[h * vd + j] = (0..lora).map(|r| wv_b.f[(h * vd + j) * lora + r] as f64 * ctx[r] as f64).sum::<f64>() as f32;
            }
        }
        let want = wo.mul(&vout);
        assert_close(&format!("mla step {step}"), &got, &want, 2e-4);
    }
}

/// `route` against a plain top-k: selection on sigmoid + bias, weights the UNbiased sigmoids renormalised to sum w_scale.
#[test]
fn router_selects_on_biased_scores_and_weights_unbiased() {
    let mut rng = Rng(0x5254_5231);
    let cfg = tiny_cfg();
    for trial in 0..20 {
        let router = rng.vec(cfg.n_expert * cfg.n_embd, 1.0);
        let probs_b = rng.vec(cfg.n_expert, 0.6);
        let h = rng.vec(cfg.n_embd, 1.0);
        let (ids, ws) = route(&cfg, &router, &probs_b, &h);
        let p: Vec<f64> = (0..cfg.n_expert).map(|e| sig((0..cfg.n_embd).map(|i| router[e * cfg.n_embd + i] as f64 * h[i] as f64).sum())).collect();
        let mut order: Vec<usize> = (0..cfg.n_expert).collect();
        order.sort_by(|&a, &b| (p[b] + probs_b[b] as f64).partial_cmp(&(p[a] + probs_b[a] as f64)).unwrap());
        assert_eq!(ids, order[..cfg.n_used], "trial {trial}: picked experts");
        let sum: f64 = ids.iter().map(|&i| p[i]).sum();
        for (k, &i) in ids.iter().enumerate() {
            assert!((ws[k] as f64 - p[i] / sum * cfg.w_scale as f64).abs() < 1e-5, "trial {trial}: weight of expert {i}");
        }
        assert!((ws.iter().sum::<f32>() - cfg.w_scale).abs() < 1e-4, "weights sum to w_scale");
    }
}

#[test]
fn router_bias_can_pick_a_weak_expert_without_raising_its_weight() {
    let cfg = Config { n_expert: 4, n_used: 2, n_embd: 2, ..tiny_cfg() };
    // logits: e0 = +2, e1 = +1, e2 = -3, e3 = 0 (router rows scale h = [1, 0])
    let router = vec![2.0, 0.0, 1.0, 0.0, -3.0, 0.0, 0.0, 0.0];
    let h = [1.0, 0.0];
    let (ids, _) = route(&cfg, &router, &[0.0; 4], &h);
    assert_eq!(ids, vec![0, 1]);
    let (ids, ws) = route(&cfg, &router, &[0.0, 0.0, 5.0, 0.0], &h);
    assert_eq!(ids, vec![2, 0], "the biased expert wins the pick");
    let (p2, p0) = (sig(-3.0), sig(2.0));
    assert!((ws[0] as f64 - p2 / (p2 + p0) * cfg.w_scale as f64).abs() < 1e-5, "its weight uses the unbiased sigmoid");
    // equal scores: the lower index first
    let (ids, _) = route(&cfg, &[0.0; 8], &[0.0; 4], &h);
    assert_eq!(ids, vec![0, 1]);
}

/// The MoE layer: routed experts weighted by the router plus one shared SwiGLU expert, added after.
#[test]
fn moe_mixes_routed_experts_and_shared_expert() {
    let mut rng = Rng(0x4d4f_4531);
    let cfg = tiny_cfg();
    let (ne, ff, nx) = (cfg.n_embd, cfg.ff_exp, cfg.n_expert);
    let router = Mat::new(&mut rng, nx, ne, 1.0);
    let probs_b = rng.vec(nx, 0.5);
    let (ge, ue, de) = (Mat::new(&mut rng, nx * ff, ne, 0.4), Mat::new(&mut rng, nx * ff, ne, 0.4), Mat::new(&mut rng, nx * ne, ff, 0.4));
    let (sg, su, sd) = (Mat::new(&mut rng, ff, ne, 0.4), Mat::new(&mut rng, ff, ne, 0.4), Mat::new(&mut rng, ne, ff, 0.4));
    let layer = Layer {
        attn_norm: vec![],
        ffn_norm: vec![],
        mixer: Mixer::Kda(empty_kda()),
        ffn: Ffn::Moe { router: router.f.clone(), probs_b: probs_b.clone(), gate_exps: ge.q(), up_exps: ue.q(), down_exps: de.q(), sh_gate: sg.q(), sh_up: su.q(), sh_down: sd.q() },
    };
    let m = model(cfg.clone());
    let h = rng.vec(ne, 1.0);
    let mut seen: Vec<String> = Vec::new();
    let mut tap = |name: &str, _il: usize, _v: &[f32]| seen.push(name.to_string());
    let got = {
        let mut tap_opt: Option<Tap<'_>> = Some(&mut tap);
        m.moe(0, &layer, &h, &mut tap_opt)
    };
    assert_eq!(seen, ["ffn_moe_out", "ffn_shexp"]);

    let (ids, ws) = route(&cfg, &router.f, &probs_b, &h);
    let swi = |g: &Mat, u: &Mat, d: &Mat, row0: usize, drow0: usize| -> Vec<f64> {
        let sub = |m: &Mat, r0: usize, n: usize| Mat { rows: n, cols: m.cols, f: m.f[r0 * m.cols..(r0 + n) * m.cols].to_vec(), b: vec![] };
        let (gs, us, ds) = (sub(g, row0, ff), sub(u, row0, ff), sub(d, drow0, ne));
        let hid: Vec<f32> = gs.mul(&h).iter().zip(us.mul(&h)).map(|(g, u)| (silu64(*g) * u) as f32).collect();
        ds.mul(&hid)
    };
    let mut want = vec![0f64; ne];
    for (k, &e) in ids.iter().enumerate() {
        let y = swi(&ge, &ue, &de, e * ff, e * ne);
        for i in 0..ne {
            want[i] += ws[k] as f64 * y[i];
        }
    }
    let sh = swi(&sg, &su, &sd, 0, 0);
    for i in 0..ne {
        want[i] += sh[i];
    }
    assert_close("moe output", &got, &want, 3e-4);
}

fn empty_kda() -> KdaW<'static> {
    let e = QuantMat::new(GgmlType::F32, 0, 1, &[]);
    KdaW { q: e, k: e, v: e, q_conv: vec![], k_conv: vec![], v_conv: vec![], f_a: e, f_b: e, g_a: e, g_b: e, beta: e, a: vec![], dt_bias: vec![], o_norm: vec![], o: e }
}

/// Q5_0 dequant against a bit-by-bit reference: element `i` of a block is a 5-bit value (nibble `i % 16` of byte `i % 16`, low for i < 16
/// and high for i >= 16, plus bit `i` of `qh` as the 5th bit), minus 16, times the f16 scale.
#[test]
fn q5_0_dequant_matches_bitwise_reference() {
    let mut rng = Rng(0x5135_3030);
    let nblk = 12;
    let mut bytes = Vec::new();
    for b in 0..nblk {
        bytes.extend_from_slice(&f16::from_f32(rng.next() * 0.3 + if b == 0 { 0.0 } else { 0.01 }).to_le_bytes());
        for _ in 0..20 {
            bytes.push(((rng.next() + 1.0) * 127.99) as u8);
        }
    }
    // extremes: a block of all-zero 5-bit values and one of all-ones
    bytes.extend_from_slice(&f16::from_f32(1.0).to_le_bytes());
    bytes.extend_from_slice(&[0u8; 20]);
    bytes.extend_from_slice(&f16::from_f32(1.0).to_le_bytes());
    bytes.extend_from_slice(&[0xffu8; 20]);
    let n = nblk + 2;
    let mut got = vec![0f32; n * 32];
    GgmlType::Q5_0.dequant_row(&bytes, &mut got);
    for blk in 0..n {
        let b = &bytes[blk * 22..(blk + 1) * 22];
        let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
        let qh = u32::from_le_bytes([b[2], b[3], b[4], b[5]]);
        for i in 0..32 {
            let nib = if i < 16 { b[6 + i] & 0x0f } else { b[6 + i - 16] >> 4 } as i32;
            let hi = ((qh >> i) & 1) as i32;
            let want = d * ((nib | (hi << 4)) - 16) as f32;
            assert_eq!(got[blk * 32 + i], want, "block {blk} element {i}");
        }
    }
    assert_eq!(&got[(n - 2) * 32..(n - 1) * 32], &[-16.0f32; 32], "all-zero 5-bit values are -16 * d");
    assert_eq!(&got[(n - 1) * 32..], &[15.0f32; 32], "all-ones are +15 * d");
}

#[test]
fn argmax_takes_the_first_largest() {
    assert_eq!(argmax(&[1.0, 3.0, 3.0, 2.0]), 1);
    assert_eq!(argmax(&[-5.0, -1.0, -9.0]), 1);
}

//! `qwen4-pick-check`: the QSA block pick on the card (`Gpu::qsa_select`) against the host's (`lb_qwen4::qsa::pick_cells`), on score
//! lists made here: no model is loaded, so it runs in seconds on any card. Every list is picked on the card, read back and compared
//! cell by cell. The lists cover what breaks a selection: ties at the cut (few distinct values), many exact zeros (a block none of whose
//! heads fires scores 0.0), all scores equal, sorted both ways, one block more than the budget, every tail length, and block counts up
//! to the model's full context (1,048,576 tokens = 262,144 blocks). Then the gather attention (`Gpu::qsa_attention_sel`): over the list
//! `0..n` it must give the bits of the dense attention (it is the same arithmetic), and over a real selection it is compared with
//! the portable gather kernel and with a host sum in f64. The whole-batch forms
//! (`lb_q4_gpu::qsa_rows`) are run over the same tokens in batches and compared with the one-token kernels: same keys, same lists, close sums. Exit status 1 when any list differs or an attention check fails.
use anyhow::Result;
use clap::Parser;
use lb_qwen4::qsa::pick_cells;
use lb_q4_gpu::cubecl_server::Handle;
use std::time::Instant;

#[derive(Parser)]
struct Args {
    /// random lists per shape
    #[arg(long, default_value_t = 40)]
    rounds: usize,
    /// also time the pick at these block counts (comma separated), 200 picks each
    #[arg(long, value_delimiter = ',', default_value = "640,2048,8192,65536,262144")]
    time_blocks: Vec<usize>,
    #[arg(long, default_value_t = 1)]
    seed: u64,
    /// only the delta rule of the mixers over a batch of this many tokens: the grouped forms against the one-row form and a host run in f64
    #[arg(long)]
    delta: Option<usize>,
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        // xorshift64*
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// One list of `nv` scores of the given kind.
fn scores(kind: usize, nv: usize, rng: &mut Rng) -> Vec<f32> {
    match kind {
        0 => (0..nv).map(|_| rng.unit() * 8.0).collect(),                              // all different (almost surely)
        1 => (0..nv).map(|_| (rng.next() % 5) as f32 * 0.25).collect(),                // five values: ties everywhere
        2 => (0..nv).map(|_| if rng.next() % 4 == 0 { rng.unit() } else { 0.0 }).collect(), // three quarters exact zeros
        3 => vec![1.5; nv],                                                           // all equal: the first blocks win
        4 => (0..nv).map(|j| j as f32).collect(),                                     // rising: the last blocks win
        5 => (0..nv).map(|j| (nv - j) as f32).collect(),                              // falling: the first blocks win
        6 => (0..nv).map(|j| if j % 257 == 0 { 2.0 } else { 1.0 }).collect(),         // the cut falls inside a long run of equals
        7 => (0..nv).map(|_| f32::from_bits(0x0000_0001 + (rng.next() % 3) as u32)).collect(), // the smallest positive numbers
        _ => (0..nv).map(|_| rng.unit() * 1.0e30).collect(),                           // very large
    }
}

/// The whole-batch kernels against the one-token kernels on `total` random tokens, in batches of the given lengths (repeated). Returns the number of faults.
fn check_rows(g: &lb_q4_gpu::Gpu, rng: &mut Rng, (kp, top_k): (usize, usize), total: usize, cuts: &[usize]) -> Result<usize> {
    use lb_q4_gpu::qsa_rows::QsaGeom;
    let (nh, nkv, hd, half, nq) = (16usize, 2usize, 256usize, 32usize, 4usize);
    let cap = total.div_ceil(kp) * kp;
    let ge = QsaGeom { kp, n_top: top_k / kp, blocks: cap / kp, nq, half, eps: 1e-6, theta_scale: 0.75 };
    let smax = ge.smax();
    let e = |e| anyhow::anyhow!("{e}");
    let rnd = |rng: &mut Rng, n: usize| -> Vec<f32> { (0..n).map(|_| (rng.unit() - 0.5) * 2.0).collect() };
    let (ik, iq) = (rnd(rng, total * 128), rnd(rng, total * nq * 128));
    let (qf, kr, vr) = (rnd(rng, total * nh * 2 * hd), rnd(rng, total * nkv * hd), rnd(rng, total * nkv * hd));
    let w = g.upload_f32(&(0..hd).map(|_| 1.0 + (rng.unit() - 0.5) * 0.2).collect::<Vec<_>>());
    let new = |n: usize| g.upload_f32(&vec![0f32; n]);
    let state = || (new(kp * 128), new(ge.blocks * 128), new(cap * nkv * hd), new(cap * nkv * hd));
    let (r1, p1, k1, v1) = state();
    let (r2, p2, k2, v2) = state();
    let (sel1, cnt) = (g.upload_u32(vec![0; smax]), g.upload_u32(vec![0, 0]));
    let (mut lists_bad, mut past, mut worst, mut largest) = (0usize, 0usize, 0f32, 0f32);
    let mut p0 = 0usize;
    let mut ci = 0usize;
    while p0 < total {
        let m = cuts[ci % cuts.len()].min(total - p0);
        ci += 1;
        // only the tokens around the budget and the last ones are compared one by one; the state is built by both paths for every token
        let compare = (p0 + m) / kp >= ge.n_top || p0 == 0;
        let (pp1, pp2) = (g.upload_u32(vec![p0 as u32]), g.upload_u32(vec![p0 as u32, m as u32]));
        let part = |v: &[f32], w: usize| g.upload_f32(&v[p0 * w..(p0 + m) * w]);
        g.qsa_keys_rows(&part(&ik, 128), &w, &r2, &p2, &pp2, p0, m, ge);
        let (qo, gate) = g.qp_attn_prep_rows(&part(&qf, nh * 2 * hd), &part(&kr, nkv * hd), &part(&vr, nkv * hd), &w, &w, &k2, &v2, &pp1, m, (nh, nkv, hd, half, cap), ge.eps, ge.theta_scale);
        let (mut lists, mut outs) = (Vec::new(), Vec::new());
        if compare {
            let q = part(&iq, nq * 128);
            let sel = g.qsa_select_rows(((p0 + m) / kp > ge.n_top).then_some(&q), &w, &p2, &pp2, p0, m, ge);
            let o = g.qsa_attention_rows(&qo, &gate, &k2, &v2, &sel, &pp2, p0 + m, m, (nh, nkv, hd, cap), ge);
            lists = g.read_u32(&sel, m * smax).map_err(e)?;
            outs = g.read_all(vec![(o, m * nh * hd)]).map_err(e)?.remove(0);
        }
        for i in 0..m {
            let pos = p0 + i;
            let ph = g.upload_u32(vec![pos as u32]);
            let row = |v: &[f32], w: usize| g.upload_f32(&v[pos * w..(pos + 1) * w]);
            g.qsa_key(&row(&ik, 128), &w, &r1, &p1, &ph, (kp, half, ge.blocks), ge.eps, ge.theta_scale);
            let (qo, gate) = g.qsa_attn_prep(&row(&qf, nh * 2 * hd), &row(&kr, nkv * hd), &row(&vr, nkv * hd), &w, &w, &k1, &v1, &ph, (nh, nkv, hd, half, cap), ge.eps, ge.theta_scale);
            if !compare {
                continue;
            }
            let nv = (pos + 1) / kp;
            let want: Vec<u32> = if nv <= ge.n_top {
                (0..=pos as u32).collect()
            } else {
                past += 1;
                let n_sel = top_k + (pos + 1 - nv * kp);
                g.qw_write_u32(&cnt, &[nv as u32, n_sel as u32]);
                let sc = g.qsa_scores(&row(&iq, nq * 128), &w, &p1, &ph, &cnt, nv, (nq, half, ge.blocks), ge.eps, ge.theta_scale);
                g.qsa_select(&sc, &sel1, &cnt, (kp, ge.n_top, ge.blocks, smax));
                g.read_u32(&sel1, n_sel).map_err(e)?
            };
            if lists[i * smax..i * smax + want.len()] != want[..] {
                lists_bad += 1;
                if lists_bad <= 5 {
                    eprintln!("DIFFERENT: token {pos} (batch at {p0}, {m} long): the batch pick is another list");
                }
            }
            let mut l = want.clone();
            l.resize(smax, 0);
            let (s, c) = (g.upload_u32(l), g.upload_u32(vec![nv as u32, want.len() as u32]));
            let o = g.qsa_attention_sel(&qo, &gate, &k1, &v1, &s, &c, (nh, nkv, hd, cap, smax));
            let o = g.read_all(vec![(o, nh * hd)]).map_err(e)?.remove(0);
            for (a, b) in o.iter().zip(&outs[i * nh * hd..(i + 1) * nh * hd]) {
                worst = if (a - b).is_finite() { worst.max((a - b).abs()) } else { f32::INFINITY };
                largest = largest.max(a.abs());
            }
        }
        g.sync().map_err(e)?;
        g.recycle();
        p0 += m;
    }
    let same = |a: &Handle, b: &Handle, n: usize| -> Result<bool> {
        let v = g.read_all(vec![(a.clone(), n), (b.clone(), n)]).map_err(|e| anyhow::anyhow!(e))?;
        Ok(v[0].iter().zip(&v[1]).all(|(x, y)| x.to_bits() == y.to_bits()))
    };
    let (sp, sr) = (same(&p1, &p2, (total / kp) * 128)?, same(&r1, &r2, kp * 128)?);
    let (sk, sv) = (same(&k1, &k2, total * nkv * hd)?, same(&v1, &v2, total * nkv * hd)?);
    let far = worst > if g.half_read() { 2e-3 } else { 1e-5 } * largest.max(1.0);
    println!("batch forms, blocks of {kp}, budget {top_k}, {total} tokens in batches of {cuts:?}: pooled keys {}, ring {}, K cache {}, V cache {}; {past} tokens past the budget, {lists_bad} lists different; attention max abs difference {worst:.2e}, largest value {largest:.3}",
        if sp { "same bits" } else { "DIFFERENT" }, if sr { "same bits" } else { "DIFFERENT" }, if sk { "same bits" } else { "DIFFERENT" }, if sv { "same bits" } else { "DIFFERENT" });
    if past == 0 {
        println!("NOTHING CHECKED past the budget: the case is too short");
    }
    Ok(lists_bad + usize::from(!sp) + usize::from(!sr) + usize::from(!sk) + usize::from(!sv) + usize::from(far) + usize::from(past == 0))
}

/// Time of the attention work of one layer for `m` tokens after `p0` others: token by token against the batch forms (indexer keys, scores, pick, attention; the
/// matrix products are the same in both and left out).
fn time_rows(g: &lb_q4_gpu::Gpu, rng: &mut Rng, p0: usize, m: usize) -> Result<()> {
    let (nh, nkv, hd, half, nq, kp, n_top) = (16usize, 2usize, 256usize, 32usize, 4usize, 4usize, 512usize);
    let cap = p0 + m;
    let ge = lb_q4_gpu::qsa_rows::QsaGeom { kp, n_top, blocks: cap.div_ceil(kp), nq, half, eps: 1e-6, theta_scale: 0.75 };
    let e = |e| anyhow::anyhow!("{e}");
    let mut rnd = |n: usize| g.upload_f32(&(0..n).map(|_| (rng.unit() - 0.5) * 2.0).collect::<Vec<_>>());
    let (ik, iq, qf, kr, vr) = (rnd(m * 128), rnd(m * nq * 128), rnd(m * nh * 2 * hd), rnd(m * nkv * hd), rnd(m * nkv * hd));
    let (w, ring, pool, kc, vc) = (rnd(hd), rnd(kp * 128), rnd(ge.blocks * 128), rnd(cap * nkv * hd), rnd(cap * nkv * hd));
    let (pp1, pp2) = (g.upload_u32(vec![p0 as u32]), g.upload_u32(vec![p0 as u32, m as u32]));
    let (sel, cnt) = (g.upload_u32(vec![0; ge.smax()]), g.upload_u32(vec![0, 0]));
    let pos: Vec<Handle> = (0..m).map(|i| g.upload_u32(vec![(p0 + i) as u32])).collect();
    let vw = |h: &Handle, i: usize, st: usize| h.clone().offset_start((i * st * 4) as u64);
    let single = || {
        for i in 0..m {
            let n = p0 + i + 1;
            let nv = n / kp;
            g.qsa_key(&vw(&ik, i, 128), &w, &ring, &pool, &pos[i], (kp, half, ge.blocks), ge.eps, ge.theta_scale);
            g.qw_write_u32(&cnt, &[nv as u32, (n_top * kp + n - nv * kp) as u32]);
            let sc = g.qsa_scores(&vw(&iq, i, nq * 128), &w, &pool, &pos[i], &cnt, nv, (nq, half, ge.blocks), ge.eps, ge.theta_scale);
            let (qo, gate) = g.qsa_attn_prep(&vw(&qf, i, nh * 2 * hd), &vw(&kr, i, nkv * hd), &vw(&vr, i, nkv * hd), &w, &w, &kc, &vc, &pos[i], (nh, nkv, hd, half, cap), ge.eps, ge.theta_scale);
            g.qsa_select(&sc, &sel, &cnt, (kp, n_top, ge.blocks, ge.smax()));
            let _ = g.qsa_attention_sel(&qo, &gate, &kc, &vc, &sel, &cnt, (nh, nkv, hd, cap, ge.smax()));
        }
    };
    let rows = || {
        g.qsa_keys_rows(&ik, &w, &ring, &pool, &pp2, p0, m, ge);
        let (qo, gate) = g.qp_attn_prep_rows(&qf, &kr, &vr, &w, &w, &kc, &vc, &pp1, m, (nh, nkv, hd, half, cap), ge.eps, ge.theta_scale);
        let sel = g.qsa_select_rows(Some(&iq), &w, &pool, &pp2, p0, m, ge);
        let _ = g.qsa_attention_rows(&qo, &gate, &kc, &vc, &sel, &pp2, p0 + m, m, (nh, nkv, hd, cap), ge);
    };
    let time = |f: &dyn Fn(), reps: usize| -> Result<f64> {
        f();
        g.sync().map_err(e)?;
        g.recycle();
        let t = Instant::now();
        for _ in 0..reps {
            f();
            g.sync().map_err(e)?;
            g.recycle();
        }
        Ok(t.elapsed().as_secs_f64() * 1e3 / (reps * m) as f64)
    };
    let (a, b) = (time(&single, 2)?, time(&rows, 6)?);
    println!("one layer's attention work, {m} tokens after {p0}: token by token {a:.3} ms a token, batch forms {b:.3} ms a token ({:.1} times)", a / b);
    Ok(())
}

/// The delta rule over `m` random tokens in the model's sizes (32 heads of 128 on 16 key heads).
fn check_delta(g: &lb_q4_gpu::Gpu, rng: &mut Rng, m: usize) -> Result<()> {
    let (nk, nv, hk) = (16usize, 32usize, 128usize);
    let ch = (2 * nk + nv) * hk;
    let e = |e| anyhow::anyhow!("{e}");
    let mut rnd = |n: usize| -> Vec<f32> { (0..n).map(|_| (rng.unit() - 0.5) * 2.0).collect() };
    let mut conv = rnd(m * ch);
    for t in 0..m {
        for h in 0..2 * nk {
            let v = &mut conv[t * ch + h * hk..][..hk];
            let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            v.iter_mut().for_each(|x| *x /= n);
        }
    }
    let s0: Vec<f32> = rnd(nv * hk * hk).iter().map(|x| x * 0.1).collect();
    let beta: Vec<f32> = rnd(m * nv).iter().map(|x| 0.5 + 0.49 * x).collect();
    let gg: Vec<f32> = rnd(m * nv).iter().map(|x| -0.02 * (1.0 + x)).collect();
    // host, f64, the first, a middle and the last head
    let heads = [0usize, 17, nv - 1];
    let host = |h: usize| -> (Vec<f64>, Vec<f64>) {
        let mut s: Vec<f64> = s0[h * hk * hk..][..hk * hk].iter().map(|&x| x as f64).collect();
        let mut out = vec![0f64; m * hk];
        for t in 0..m {
            let c = &conv[t * ch..][..ch];
            let (q, k, v) = (&c[(h % nk) * hk..][..hk], &c[(nk + h % nk) * hk..][..hk], &c[(2 * nk + h) * hk..][..hk]);
            let (dec, bt) = ((gg[t * nv + h] as f64).exp(), beta[t * nv + h] as f64);
            for i in 0..hk {
                let r = &mut s[i * hk..][..hk];
                r.iter_mut().for_each(|x| *x *= dec);
                let d = (v[i] as f64 - r.iter().zip(k).map(|(a, b)| a * *b as f64).sum::<f64>()) * bt;
                r.iter_mut().zip(k).for_each(|(a, b)| *a += d * *b as f64);
                out[t * hk + i] = r.iter().zip(q).map(|(a, b)| a * *b as f64).sum::<f64>() / (hk as f64).sqrt();
            }
        }
        (s, out)
    };
    let want: Vec<_> = heads.iter().map(|&h| host(h)).collect();
    let (c, b, gh) = (g.upload_f32(&conv), g.upload_f32(&beta), g.upload_f32(&gg));
    let raw = g.upload_f32(&vec![0f32; m * nv * hk]);
    let mut bad = false;
    for r in [1usize, 4, 8] {
        let run = |s: &Handle| if r == 1 { g.dn_one_row(s, &c, &b, &gh, &raw, m, (ch, nk, nv, hk), None) } else { g.dn_group_rows(s, &c, &b, &gh, &raw, m, (ch, nk, nv, hk), r) };
        let s = g.upload_f32(&s0);
        run(&s);
        let v = g.read_all(vec![(s.clone(), nv * hk * hk), (raw.clone(), m * nv * hk)]).map_err(e)?;
        let (mut ds, mut dout, mut top) = (0f64, 0f64, 0f64);
        for (&h, (ws, wo)) in heads.iter().zip(&want) {
            for i in 0..hk * hk {
                ds = ds.max((v[0][h * hk * hk + i] as f64 - ws[i]).abs());
            }
            for t in 0..m {
                for i in 0..hk {
                    let d = (v[1][(t * nv + h) * hk + i] as f64 - wo[t * hk + i]).abs();
                    dout = if d.is_finite() { dout.max(d) } else { f64::INFINITY };
                    top = top.max(wo[t * hk + i].abs());
                }
            }
        }
        bad |= !(ds < 1e-5 && dout < 1e-5);
        let t = Instant::now();
        for _ in 0..5 {
            run(&s);
            g.sync().map_err(e)?;
            g.recycle();
        }
        println!("delta rule, {m} tokens, {r} rows a plane: {:.2} ms a layer; against the host in f64: state {ds:.1e}, output {dout:.1e} (largest output {top:.2})", t.elapsed().as_secs_f64() * 1e3 / 5.0);
    }
    anyhow::ensure!(!bad, "DIFFERENT: the delta rule is off");
    Ok(())
}

fn main() -> Result<()> {
    let a = Args::parse();
    let g = lb_q4_gpu::Gpu::open().map_err(|e| anyhow::anyhow!(e))?;
    let mut rng = Rng(a.seed.max(1) * 0x9E37_79B9_7F4A_7C15);
    if let Some(m) = a.delta {
        return check_delta(&g, &mut rng, m);
    }
    // (tokens a block, cell budget): the model's own geometry, and small ones that put the cut and the unit runs in odd places
    let geoms = [(4usize, 2048usize), (4, 64), (4, 8), (1, 7), (3, 12), (8, 64)];
    let mut lists = 0usize;
    let mut bad = 0usize;
    for &(kp, top_k) in &geoms {
        let n_top = top_k / kp;
        let smax = top_k + kp;
        let mut shapes: Vec<usize> = vec![n_top + 1, n_top + 2, n_top + 255, n_top + 256, n_top + 257, 2 * n_top + 3, 4 * n_top + 1, 1000, 4097];
        if kp == 4 && top_k == 2048 {
            shapes.extend([16384, 262144]);
        }
        shapes.retain(|&nv| nv > n_top);
        shapes.dedup();
        for &nv in &shapes {
            let rounds = if nv > 20000 { a.rounds.min(6) } else { a.rounds };
            for round in 0..rounds {
                let kind = round % 9;
                let tail = round % kp;
                let n = nv * kp + tail;
                let sc = scores(kind, nv, &mut rng);
                let want: Vec<u32> = pick_cells(kp, top_k, &sc, n).expect("more blocks than the budget").iter().map(|&c| c as u32).collect();
                let n_sel = top_k + tail;
                assert_eq!(want.len(), n_sel);
                let sc_h = g.upload_f32(&sc);
                let sel_h = g.upload_u32(vec![u32::MAX; smax]);
                let cnt_h = g.upload_u32(vec![nv as u32, n_sel as u32]);
                g.qsa_select(&sc_h, &sel_h, &cnt_h, (kp, n_top, nv, smax));
                let got = g.read_u32(&sel_h, smax).map_err(|e| anyhow::anyhow!(e))?;
                lists += 1;
                if got[..n_sel] != want[..] {
                    bad += 1;
                    let at = got[..n_sel].iter().zip(&want).position(|(x, y)| x != y).unwrap();
                    if bad <= 12 {
                        eprintln!("DIFFERENT: kp {kp} budget {top_k} blocks {nv} tail {tail} kind {kind}: first difference at entry {at}: card {} host {}", got[at], want[at]);
                    }
                }
            }
        }
    }
    println!("block pick on the card against the host: {lists} lists, {bad} different");
    // time: the pick alone, at the model's geometry
    let (kp, top_k) = (4usize, 2048usize);
    let (n_top, smax) = (top_k / kp, top_k + kp);
    for &nv in &a.time_blocks {
        if nv <= n_top {
            continue;
        }
        let sc = scores(0, nv, &mut rng);
        let sc_h = g.upload_f32(&sc);
        let sel_h = g.upload_u32(vec![0u32; smax]);
        let cnt_h = g.upload_u32(vec![nv as u32, top_k as u32]);
        g.qsa_select(&sc_h, &sel_h, &cnt_h, (kp, n_top, nv, smax));
        g.sync().map_err(|e| anyhow::anyhow!(e))?;
        let reps = 200;
        let t = Instant::now();
        for _ in 0..reps {
            g.qsa_select(&sc_h, &sel_h, &cnt_h, (kp, n_top, nv, smax));
        }
        g.sync().map_err(|e| anyhow::anyhow!(e))?;
        let card = t.elapsed().as_secs_f64() / reps as f64;
        let t = Instant::now();
        for _ in 0..reps {
            let s = g.read_all(vec![(sc_h.clone(), nv)]).map_err(|e| anyhow::anyhow!(e))?.remove(0);
            let cells: Vec<u32> = pick_cells(kp, top_k, &s, nv * kp).unwrap().iter().map(|&c| c as u32).collect();
            g.qw_write_u32(&sel_h, &cells);
        }
        g.sync().map_err(|e| anyhow::anyhow!(e))?;
        let host = t.elapsed().as_secs_f64() / reps as f64;
        println!("  {nv:>7} blocks ({:>8} tokens of context): on the card {:.3} ms a pick; read back + host pick + write {:.3} ms", nv * kp, card * 1e3, host * 1e3);
    }
    // ---- the gather attention against the dense attention, at Qwen 4's sizes (16 query heads on 2 K/V heads, 256 a head)
    let (nh, nkv, hd, half, cap) = (16usize, 2usize, 256usize, 32usize, 4096usize);
    let (eps, ts) = (1e-6f32, 0.75f32);
    let rnd = |rng: &mut Rng, n: usize, scale: f32| -> Vec<f32> { (0..n).map(|_| (rng.unit() - 0.5) * 2.0 * scale).collect() };
    let kc0 = rnd(&mut rng, cap * nkv * hd, 1.0);
    let vc0 = rnd(&mut rng, cap * nkv * hd, 1.0);
    let ones: Vec<f32> = (0..hd).map(|_| 1.0 + (rng.unit() - 0.5) * 0.2).collect();
    let (qn, kn) = (g.upload_f32(&ones), g.upload_f32(&ones));
    let bits = |v: &[f32]| -> Vec<u32> { v.iter().map(|x| x.to_bits()).collect() };
    let mut attn_bad = 0usize;
    let mut attn_cases = 0usize;
    for &n in &[1usize, 3, 4, 5, 63, 64, 65, 255, 256, 257, 1000, 2052, 4095] {
        let qf = g.upload_f32(&rnd(&mut rng, nh * 2 * hd, 1.0));
        let kraw = g.upload_f32(&rnd(&mut rng, nkv * hd, 1.0));
        let vraw = g.upload_f32(&rnd(&mut rng, nkv * hd, 1.0));
        let pos = g.upload_u32(vec![(n - 1) as u32]);
        let (kc, vc) = (g.upload_f32(&kc0), g.upload_f32(&vc0));
        // dense: the token at position n - 1 attends to cells 0..n
        let d = g.qw_attention(&qf, &kraw, &vraw, &qn, &kn, &kc, &vc, &pos, (nh, nkv, hd, half, cap), eps, ts);
        let dense = g.read_all(vec![(d, nh * hd)]).map_err(|e| anyhow::anyhow!(e))?.remove(0);
        // gather over the list 0..n: must be the same bits
        let mut list: Vec<u32> = (0..n as u32).collect();
        list.resize(cap, 0);
        let (sel, cnt) = (g.upload_u32(list), g.upload_u32(vec![0, n as u32]));
        let (qo, gate) = g.qsa_attn_prep(&qf, &kraw, &vraw, &qn, &kn, &kc, &vc, &pos, (nh, nkv, hd, half, cap), eps, ts);
        let o = g.qsa_attention_sel(&qo, &gate, &kc, &vc, &sel, &cnt, (nh, nkv, hd, cap, cap));
        let gathered = g.read_all(vec![(o, nh * hd)]).map_err(|e| anyhow::anyhow!(e))?.remove(0);
        attn_cases += 1;
        if bits(&dense) != bits(&gathered) {
            attn_bad += 1;
            let maxd = dense.iter().zip(&gathered).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            eprintln!("DIFFERENT: gather over 0..{n} against the dense attention: max abs difference {maxd:e}");
        }
    }
    println!("gather attention over the list 0..n against the dense attention, 13 lengths from 1 to 4,095: {attn_cases} cases, {attn_bad} not bit-identical");
    // a real selection (2,052 of 2,500 cells, in position order): against the portable gather kernel and against a host sum in f64
    {
        let n_all = 2500usize;
        let n = 2052usize;
        let mut keep: Vec<u32> = (0..n_all as u32).collect();
        for i in 0..n_all - n {
            let j = (rng.next() as usize) % (n_all - i);
            keep.remove(j);
        }
        let qf = g.upload_f32(&rnd(&mut rng, nh * 2 * hd, 1.0));
        let kraw = g.upload_f32(&rnd(&mut rng, nkv * hd, 1.0));
        let vraw = g.upload_f32(&rnd(&mut rng, nkv * hd, 1.0));
        let pos = g.upload_u32(vec![(n_all - 1) as u32]);
        let (kc, vc) = (g.upload_f32(&kc0), g.upload_f32(&vc0));
        let mut list = keep.clone();
        *list.last_mut().unwrap() = (n_all - 1) as u32; // the token itself is always in its own list (the tail)
        list.resize(cap, 0);
        let (sel, cnt) = (g.upload_u32(list.clone()), g.upload_u32(vec![0, n as u32]));
        let (qo, gate) = g.qsa_attn_prep(&qf, &kraw, &vraw, &qn, &kn, &kc, &vc, &pos, (nh, nkv, hd, half, cap), eps, ts);
        let run = |portable: bool| -> Result<Vec<f32>> {
            if portable {
                std::env::set_var("LB_Q4_QSA_ATTN", "portable");
            } else {
                std::env::remove_var("LB_Q4_QSA_ATTN");
            }
            let o = g.qsa_attention_sel(&qo, &gate, &kc, &vc, &sel, &cnt, (nh, nkv, hd, cap, cap));
            Ok(g.read_all(vec![(o, nh * hd)]).map_err(|e| anyhow::anyhow!(e))?.remove(0))
        };
        let fast = run(false)?;
        let port = run(true)?;
        std::env::remove_var("LB_Q4_QSA_ATTN");
        // host reference from the card's own prepared query, gate and caches (the token's K and V are in the caches after the prep)
        let mut rd = g.read_all(vec![(qo.clone(), nh * hd), (gate.clone(), nh * hd), (kc.clone(), cap * nkv * hd), (vc.clone(), cap * nkv * hd)]).map_err(|e| anyhow::anyhow!(e))?.into_iter();
        let (q, gt, kcv, vcv) = (rd.next().unwrap(), rd.next().unwrap(), rd.next().unwrap(), rd.next().unwrap());
        let mut reference = vec![0f32; nh * hd];
        for h in 0..nh {
            let kvh = h / (nh / nkv);
            let sc: Vec<f64> = list[..n].iter().map(|&t| (0..hd).map(|k| q[h * hd + k] as f64 * kcv[(t as usize * nkv + kvh) * hd + k] as f64).sum::<f64>() / (hd as f64).sqrt()).collect();
            let mx = sc.iter().cloned().fold(f64::MIN, f64::max);
            let e: Vec<f64> = sc.iter().map(|s| (s - mx).exp()).collect();
            let tot: f64 = e.iter().sum();
            for dd in 0..hd {
                let o: f64 = list[..n].iter().zip(&e).map(|(&t, e)| e / tot * vcv[(t as usize * nkv + kvh) * hd + dd] as f64).sum();
                reference[h * hd + dd] = (o * (1.0 / (1.0 + (-(gt[h * hd + dd] as f64)).exp()))) as f32;
            }
        }
        let md = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        let scale = reference.iter().map(|x| x.abs()).fold(0f32, f32::max);
        let same_kernel = bits(&fast) == bits(&port);
        println!("gather attention over 2,052 of 2,500 cells: against a host sum in f64, max abs difference {:.2e} (this card's kernel) and {:.2e} (portable kernel), largest value {:.3}{}", md(&fast, &reference), md(&port, &reference), scale, if same_kernel { "; this card uses the portable kernel" } else { "" });
        if md(&fast, &reference) > 1e-4 * scale.max(1.0) || md(&port, &reference) > 1e-4 * scale.max(1.0) {
            attn_bad += 1;
            eprintln!("DIFFERENT: the gather attention is further from the host sum than 1e-4 of the largest value");
        }
        // time: dense at 2,052 cells, the gather with this card's kernel, the gather with the portable kernel
        let pos_d = g.upload_u32(vec![(n - 1) as u32]);
        let reps = 300;
        let mut timed = |what: &str, f: &dyn Fn()| -> Result<()> {
            f();
            g.sync().map_err(|e| anyhow::anyhow!(e))?;
            let t = Instant::now();
            for _ in 0..reps {
                f();
            }
            g.sync().map_err(|e| anyhow::anyhow!(e))?;
            println!("  {what}: {:.3} ms a call", t.elapsed().as_secs_f64() / reps as f64 * 1e3);
            Ok(())
        };
        timed("dense attention, 2,052 cells (prep + attention)", &|| {
            let _ = g.qw_attention(&qf, &kraw, &vraw, &qn, &kn, &kc, &vc, &pos_d, (nh, nkv, hd, half, cap), eps, ts);
        })?;
        timed("gather, this card's kernel (prep + attention over the list)", &|| {
            let (qo, gate) = g.qsa_attn_prep(&qf, &kraw, &vraw, &qn, &kn, &kc, &vc, &pos, (nh, nkv, hd, half, cap), eps, ts);
            let _ = g.qsa_attention_sel(&qo, &gate, &kc, &vc, &sel, &cnt, (nh, nkv, hd, cap, cap));
        })?;
        std::env::set_var("LB_Q4_QSA_ATTN", "portable");
        timed("gather, portable kernel", &|| {
            let (qo, gate) = g.qsa_attn_prep(&qf, &kraw, &vraw, &qn, &kn, &kc, &vc, &pos, (nh, nkv, hd, half, cap), eps, ts);
            let _ = g.qsa_attention_sel(&qo, &gate, &kc, &vc, &sel, &cnt, (nh, nkv, hd, cap, cap));
        })?;
        std::env::remove_var("LB_Q4_QSA_ATTN");
    }
    let mut rows_bad = 0usize;
    if g.qsa_rows_ok() {
        // small budgets put many tokens past the cut quickly; the last case is the model's own geometry, crossing 2,048 cells inside a batch
        rows_bad += check_rows(&g, &mut rng, (4, 64), 300, &[1, 2, 3, 5, 37, 64])?;
        rows_bad += check_rows(&g, &mut rng, (3, 12), 200, &[7, 50, 1])?;
        rows_bad += check_rows(&g, &mut rng, (8, 64), 260, &[100, 3])?;
        rows_bad += check_rows(&g, &mut rng, (4, 2048), 2300, &[256])?;
        for p0 in [2560usize, 14000] {
            time_rows(&g, &mut rng, p0, 256)?;
        }
    } else {
        println!("batch forms: not run, this card has no 32-wide planes");
    }
    if bad > 0 || attn_bad > 0 || rows_bad > 0 {
        std::process::exit(1);
    }
    Ok(())
}

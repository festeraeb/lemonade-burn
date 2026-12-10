//! `qwen4-pick-check`: the QSA block pick on the card (`Gpu::qsa_select`) against the host's (`lb_qwen4::qsa::pick_cells`), on score
//! lists made here: no model is loaded, so it runs in seconds on any card. Every list is picked on the card, read back and compared
//! cell by cell. The lists cover what breaks a selection: ties at the cut (few distinct values), many exact zeros (a block none of whose
//! heads fires scores 0.0), all scores equal, sorted both ways, one block more than the budget, every tail length, and block counts up
//! to the model's full context (1,048,576 tokens = 262,144 blocks). Then the gather attention (`Gpu::qsa_attention_sel`): over the list
//! `0..n` it must give the bits of the dense attention (it is the same arithmetic), and over a real selection it is compared with
//! the portable gather kernel and with a host sum in f64. Exit status 1 when any list differs or an attention check fails.
use anyhow::Result;
use clap::Parser;
use lb_qwen4::qsa::pick_cells;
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

fn main() -> Result<()> {
    let a = Args::parse();
    let g = lb_q4_gpu::Gpu::open().map_err(|e| anyhow::anyhow!(e))?;
    let mut rng = Rng(a.seed.max(1) * 0x9E37_79B9_7F4A_7C15);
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
    if bad > 0 || attn_bad > 0 {
        std::process::exit(1);
    }
    Ok(())
}

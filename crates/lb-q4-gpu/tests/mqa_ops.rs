//! `mqa_ops` against plain f32 on the host: the cache, the indexer's scores and its choice (exactly, equal scores too), and what attention hands on.
//! `LB_WGPU_DEVICE=discrete:1 cargo test --release --features vulkan -p lb-q4-gpu --test mqa_ops -- --nocapture`; `LB_MQA_TIME=1 ... --ignored`: times.
use lb_q4_gpu::mqa_ops::{cells_for, Mqa, MqaRoom, MqaShape, CELL, HD, HEADS, ID, IH, Q};
use lb_q4_gpu::Gpu;

static CARD: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn rnd(s: &mut u64) -> f32 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    ((*s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
}

fn worst(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    let top = want.iter().fold(0f32, |m, v| m.max(v.abs()));
    // (a NaN is not a small difference)
    got.iter().zip(want).fold(0f32, |m, (a, b)| if (a - b).abs() <= m { m } else if a.is_nan() { f32::INFINITY } else { (a - b).abs() }) / top
}

fn layer_norm(x: &[f32], w: &[f32], b: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len() as f64;
    let mean = x.iter().map(|&v| v as f64).sum::<f64>() / n;
    let var = x.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / n;
    x.iter().zip(w).zip(b).map(|((&v, &w), &b)| ((v as f64 - mean) / (var + eps as f64).sqrt() * w as f64 + b as f64) as f32).collect()
}

fn dot(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b).map(|(x, y)| *x as f64 * *y as f64).sum()
}

struct Case {
    s: MqaShape,
    cst: [Vec<f32>; 5],
}

impl Case {
    fn new(top_k: usize, n: usize, r: &mut u64) -> Self {
        let mut v = |n: usize, a: f32| (0..n).map(|_| rnd(r) * a).collect::<Vec<f32>>();
        Case { s: MqaShape { heads: HEADS, head_dim: HD, idx_heads: IH, idx_dim: ID, top_k, n, eps: 1e-6 }, cst: [v(n, 1.0), v(n, 0.3), v(IH * n, 0.2), v(ID, 1.0), v(ID, 0.2)] }
    }
    fn layer(&self, g: &Gpu, cap: usize) -> Mqa {
        Mqa::new(g, self.s, [&self.cst[0], &self.cst[1], &self.cst[2], &self.cst[3], &self.cst[4]], cap).unwrap()
    }
}

/// Several blocks of a sequence, across the place where the indexer begins to choose.
#[test]
fn attention_with_its_cache() {
    let _one = CARD.lock().unwrap_or_else(|e| e.into_inner());
    let g = Gpu::open().expect("device");
    let mut r = 0x1234_5678_9abc_def1u64;
    // the last two start with a text already in the cache
    for (top_k, n, before, blocks) in [(8usize, 256usize, 0usize, vec![1usize, 3, 2, 1, 5, 20, 1, 40]), (64, 512, 0, vec![33, 40, 1, 7, 64, 1]), (2048, 3072, 0, vec![64, 1, 2]), (2048, 3072, 2040, vec![6, 1, 3, 40, 1]), (2048, 3072, 9001, vec![1, 100, 1])] {
        let c = Case::new(top_k, n, &mut r);
        let total: usize = before + blocks.iter().sum::<usize>();
        let big = *blocks.iter().max().unwrap();
        let cap = cells_for(total, 0);
        let mut net = c.layer(&g, cap);
        let room = MqaRoom::new(&g, &c.s, big, cap);
        let mut v = |n: usize| (0..n).map(|_| rnd(&mut r)).collect::<Vec<f32>>();
        let (mut kc, mut vc, mut ik) = (v(before * HD), v(before * HD), v(before * ID));
        net.put(&g, &kc, &vc, &ik).unwrap();
        let (off, stride) = (5usize, Q + CELL + 11);
        let mut pos = before;
        for (bi, &m) in blocks.iter().enumerate() {
            let mut grp: Vec<f32> = (0..off + m * stride).map(|_| rnd(&mut r)).collect();
            // some tokens leave the indexer key of the token before them: equal scores
            for t in 1..m {
                if t % 3 != 0 {
                    let (a, b) = (off + (t - 1) * stride + Q + 2 * HD, off + t * stride + Q + 2 * HD);
                    grp.copy_within(a..a + ID, b);
                }
            }
            let xs = n + 3;
            let x: Vec<f32> = (0..2 + m * xs).map(|_| rnd(&mut r) * 2.0).collect();
            let iq: Vec<f32> = (0..m * IH * ID).map(|_| rnd(&mut r)).collect();
            let (gh, xh, y) = (g.upload_f32(&grp), g.upload_f32(&x), g.upload_f32(&vec![9f32; big * Q]));
            let mut asked = false;
            net.steps(&g, &room, m, pos, (&gh, grp.len(), off, stride), (&xh, x.len(), 2, xs), |_, to| { asked = true; g.write_f32(&lb_q4_gpu::store::first_bytes(to.clone(), iq.len() * 4), &iq) }, &y, big * Q).unwrap();
            assert_eq!(asked, pos + m > top_k);
            let got = g.read_all(vec![(gh, grp.len()), (y, m * Q)]).unwrap();
            let row = (pos + m).next_multiple_of(4);
            let (ln, sc, ids) = if asked {
                let mut v = g.read_all(vec![(room.ln.clone(), m * n), (room.sc.clone(), m * row), (room.ids.clone(), m * top_k)]).unwrap().into_iter();
                (v.next().unwrap(), v.next().unwrap(), v.next().unwrap().into_iter().map(|f| f.to_bits() as usize).collect::<Vec<_>>())
            } else {
                Default::default()
            };
            let (mut far, mut far_ln, mut far_sc, mut far_key, mut equal) = (0f32, 0f32, 0f32, 0f32, 0usize);
            for t in 0..m {
                let gr = &grp[off + t * stride..];
                kc.extend_from_slice(&gr[Q..Q + HD]);
                vc.extend_from_slice(&gr[Q + HD..Q + 2 * HD]);
                let key = layer_norm(&gr[Q + 2 * HD..Q + CELL], &c.cst[3], &c.cst[4], 1e-6);
                far_key = far_key.max(worst(&got[0][off + t * stride + Q + 2 * HD..][..ID], &key));
                ik.extend(&key);
                let cells = pos + t + 1;
                let list: Vec<usize> = if cells > top_k {
                    let xt = &x[2 + t * xs..][..n];
                    far_ln = far_ln.max(worst(&ln[t * n..(t + 1) * n], &layer_norm(xt, &c.cst[0], &c.cst[1], 1e-6)));
                    let w: Vec<f64> = (0..IH).map(|h| dot(&c.cst[2][h * n..(h + 1) * n], xt) / ((ID * IH) as f64).sqrt()).collect();
                    let want: Vec<f32> = (0..cells).map(|i| (0..IH).map(|h| dot(&iq[(t * IH + h) * ID..][..ID], &ik[i * ID..][..ID]).max(0.0) * w[h]).sum::<f64>() as f32).collect();
                    let mine = &sc[t * row..][..cells];
                    far_sc = far_sc.max(worst(mine, &want));
                    // the choice from the card's own scores
                    let mut o: Vec<usize> = (0..cells).collect();
                    o.sort_by(|&a, &b| mine[b].total_cmp(&mine[a]).then(a.cmp(&b)));
                    equal += usize::from(mine[o[top_k - 1]] == mine[o[top_k]]);
                    o.truncate(top_k);
                    o.sort_unstable();
                    assert_eq!(o, ids[t * top_k..][..top_k], "top_k {top_k}, block {bi}, token {t}: other cells");
                    o
                } else {
                    (0..cells).collect()
                };
                if asked && cells <= top_k {
                    assert_eq!(list, ids[t * top_k..][..cells]);
                }
                let mut want = Vec::with_capacity(Q);
                for q in gr[..Q].chunks_exact(HD) {
                    let s: Vec<f64> = list.iter().map(|&i| dot(q, &kc[i * HD..][..HD]) / 16.0).collect();
                    let top = s.iter().copied().fold(f64::MIN, f64::max);
                    let e: Vec<f64> = s.iter().map(|v| (v - top).exp()).collect();
                    let sum: f64 = e.iter().sum();
                    want.extend((0..HD).map(|d| (e.iter().zip(&list).map(|(e, &i)| e * vc[i * HD + d] as f64).sum::<f64>() / sum) as f32));
                }
                far = far.max(worst(&got[1][t * Q..(t + 1) * Q], &want));
            }
            println!("top_k {top_k} block {bi}: {m} tokens from {pos}: y {far:.1e} keys {far_key:.1e} query norm {far_ln:.1e} scores {far_sc:.1e}, {equal} with an equal score at the edge");
            assert!(far < 5e-6 && far_key < 2e-6 && far_ln < 2e-6 && far_sc < 5e-6);
            pos += m;
            // the cache as the host would give it back: half of the blocks go on from there, in a larger one
            if bi % 2 == 1 {
                net.resize(&g, cells_for(total, net.cap));
                net.put(&g, &kc, &vc, &ik).unwrap();
            }
        }
    }
}

/// The time of the steps with a long text behind them.
#[test]
#[ignore]
fn times() {
    let _one = CARD.lock().unwrap_or_else(|e| e.into_inner());
    let g = Gpu::open().expect("device");
    let mut r = 0x1234_5678_9abc_def1u64;
    let c = Case::new(2048, 3072, &mut r);
    for cells in [1000usize, 4000, 32000, 120_000] {
        let cap = cells_for(cells + 300, 0);
        let net = c.layer(&g, cap);
        let room = MqaRoom::new(&g, &c.s, 256, cap);
        let v = |n: usize, r: &mut u64| (0..n).map(|_| rnd(r)).collect::<Vec<f32>>();
        net.put(&g, &v(cells * HD, &mut r), &v(cells * HD, &mut r), &v(cells * ID, &mut r)).unwrap();
        let stride = Q + CELL;
        let (grp, x, y) = (g.upload_f32(&v(256 * stride, &mut r)), g.upload_f32(&v(256 * 3072, &mut r)), g.upload_f32(&vec![0f32; 256 * Q]));
        g.write_f32(&room.iq, &v(256 * IH * ID, &mut r));
        g.sync().unwrap();
        for (m, times) in [(1usize, 64usize), (4, 32), (256, 4)] {
            let mut best = f64::MAX;
            for _ in 0..3 {
                let t0 = std::time::Instant::now();
                for _ in 0..times {
                    net.steps(&g, &room, m, cells, (&grp, 256 * stride, 0, stride), (&x, 256 * 3072, 0, 3072), |_, _| (), &y, 256 * Q).unwrap();
                }
                g.sync().unwrap();
                best = best.min(t0.elapsed().as_secs_f64() / times as f64);
            }
            println!("{cells} cells, {m} tokens: {:.0} us a layer, {:.1} us a token", best * 1e6, best * 1e6 / m as f64);
        }
    }
}

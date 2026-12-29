//! Attention of a prompt batch with every key read once a tile (`Gpu::ik_attend_rows`) against the kernels that read them once a token and head
//! (`Gpu::ik_attend`, checked against the CPU crate by `inkling2-gpu check`), with the time of both.
//! `CUDA_VISIBLE_DEVICES=GPU-... cargo test --release --features cuda -p lb-q4-gpu --test inkling_rows -- --nocapture`; `LB_SHARED_TIMES=0`: no timing.
use lb_q4_gpu::inkling_ops::ik_chunks;
use lb_q4_gpu::inkling_rows::{part_floats, rows_of};
use lb_q4_gpu::iqgemm::Groups;
use lb_q4_gpu::{iq, Gpu};
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

mod common;
use common::Rng;

const SMALL: (usize, usize, usize) = (24, 8, 16); // heads, key heads, bias width of Inkling 2 Mini

struct Case {
    name: &'static str,
    cap: usize,
    window: usize,
    extent: usize,
    pos: usize,
    m: usize,
    /// Floats of the scores' buffer: how many tokens go in a round.
    lg: usize,
}

#[test]
fn rows_agree_with_one_at_a_time() {
    let gpu = Gpu::open().expect("device");
    let tab = iq::tables(&gpu);
    let times = std::env::var("LB_SHARED_TIMES").map_or(true, |v| v != "0");
    let (nh, nkv, rl) = SMALL;
    let qd = nh * 128;
    let stride = 2 * qd + rl * nh + 2 * nkv * 128;
    let big = nh * 64 * 4096;
    let cases = [
        Case { name: "window, start", cap: 2048, window: 1024, extent: 1024, pos: 0, m: 256, lg: big },
        Case { name: "window, second batch", cap: 2048, window: 1024, extent: 1024, pos: 900, m: 100, lg: big },
        Case { name: "window, ring wraps", cap: 2048, window: 1024, extent: 1024, pos: 3990, m: 256, lg: big },
        Case { name: "window, one past the wrap", cap: 2048, window: 1024, extent: 512, pos: 4096, m: 3, lg: big },
        Case { name: "window as long as the ring", cap: 700, window: 1024, extent: 1024, pos: 600, m: 90, lg: big },
        Case { name: "global, start", cap: 4000, window: 4000, extent: 1024, pos: 0, m: 7, lg: big },
        Case { name: "global, one token", cap: 4000, window: 4000, extent: 1024, pos: 2500, m: 1, lg: big },
        Case { name: "global, middle", cap: 4000, window: 4000, extent: 1024, pos: 2000, m: 256, lg: big },
        Case { name: "global, long", cap: 10_500, window: 10_500, extent: 1024, pos: 10_000, m: 192, lg: big },
        Case { name: "global, small scratch", cap: 4000, window: 4000, extent: 1024, pos: 3000, m: 20, lg: nh * 4000 },
    ];
    let mut r = Rng(0x5a17_33c9_0b2d_e841);
    let mut kept: HashMap<usize, Arc<Groups>> = HashMap::new();
    for c in cases {
        let (cap, m, n) = (c.cap, c.m, (c.pos + c.m).min(c.cap));
        let kvn = 2 * nkv * 128 * cap;
        // keys of the length the model clips them to, values of rms 1
        let kv: Vec<f32> = (0..kvn).map(|i| if i < kvn / 2 { 0.6 * r.unit() } else { 1.7 * r.unit() }).collect();
        let pj: Vec<f32> = (0..m * stride).map(|_| 4.0 * r.unit()).collect();
        let rb: Vec<f32> = (0..c.extent * rl).map(|_| 0.3 * r.unit()).collect();
        let sink: Vec<f32> = (0..m * nh).map(|_| r.unit()).collect();
        let (kv, pjh, rb, sink) = (gpu.upload_f32(&kv), gpu.upload_f32(&pj), gpu.upload_f32(&rb), gpu.upload_f32(&sink));
        let from = |off: usize| (pjh.clone().offset_start(4 * off as u64), m * stride - off);
        let ((q, ql), (g, gl), (rel, rel_l)) = (from(0), from(qd), from(2 * qd));
        let z = |n: usize| gpu.upload_f32(&vec![0f32; n]);
        let (lg0, part0, out0) = (z(m * nh * n), z(m * nh * ik_chunks(n) * 128), z(m * qd));
        let old = || gpu.ik_attend((&q, ql), (&rel, rel_l), (&g, gl), stride, &sink, &kv, &rb, &lg0, &part0, &out0, (nh, nkv, rl), (c.pos, m, cap), (c.extent, c.window));
        old();
        let want = gpu.read_all(vec![(out0.clone(), m * qd)]).unwrap().remove(0);
        let part_len = part_floats(nh, cap).max(c.lg / 2);
        let (lg1, part1, qs, out1) = (z(c.lg), z(part_len), z(m * qd), z(m * qd));
        let sizes = std::cell::RefCell::new(&mut kept);
        let new = || {
            gpu.ik_attend_rows(
                &tab, (&q, ql), (&rel, rel_l), (&g, gl), stride, &sink, &kv, &rb, &qs, (&lg1, c.lg), (&part1, part_len), &out1, (nh, nkv, rl), (c.pos, m, cap), (c.extent, c.window),
                &mut |t| sizes.borrow_mut().entry(t).or_insert_with(|| Arc::new(rows_of(&gpu, t, nh, nkv))).clone(),
            )
        };
        new();
        let got = gpu.read_all(vec![(out1.clone(), m * qd)]).unwrap().remove(0);
        let rms = (want.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / want.len() as f64).sqrt();
        let (mut bad, mut at) = (0f64, 0);
        for (i, (a, b)) in want.iter().zip(&got).enumerate() {
            assert!(a.is_finite() && b.is_finite(), "{}: token {} channel {}: {a} {b}", c.name, i / qd, i % qd);
            let e = (*a as f64 - *b as f64).abs() / rms;
            if e > bad {
                (bad, at) = (e, i);
            }
        }
        let took = if times {
            let ms = |go: &dyn Fn()| {
                go();
                gpu.sync().unwrap();
                let t = Instant::now();
                (0..10).for_each(|_| go());
                gpu.sync().unwrap();
                t.elapsed().as_secs_f64() * 100.0
            };
            format!(", {:.2} ms (one at a time {:.2})", ms(&new), ms(&old))
        } else {
            String::new()
        };
        println!("{}: {m} tokens from {}, {n} keys: worst {bad:.1e} of rms {rms:.2e} (token {}, channel {}){took}", c.name, c.pos, at / qd, at % qd);
        assert!(bad < 2e-4);
    }
}

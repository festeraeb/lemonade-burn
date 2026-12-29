//! The single-token steps with the position in a buffer (`inkling_one.rs`) against the ones that take it as a parameter (`inkling_ops.rs`), over tokens that follow
//! one another: the states and key columns one token leaves are what the next one reads.
//! `CUDA_VISIBLE_DEVICES=GPU-... cargo test --release --features cuda -p lb-q4-gpu --test inkling_one -- --nocapture`
use lb_q4_gpu::inkling_one::one_part_floats;
use lb_q4_gpu::inkling_ops::{ik_chunks, NO_PUSH};
use lb_q4_gpu::{Gpu, Handle};

mod common;
use common::Rng;

const HEADS: (usize, usize, usize) = (24, 8, 16); // heads, key heads, bias width of Inkling 2 Mini

fn far(a: &[f32], b: &[f32]) -> f64 {
    let (mut d, mut n) = (0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        assert!(x.is_finite() && y.is_finite(), "{x} against {y}");
        d += (*x as f64 - *y as f64).powi(2);
        n += (*y as f64).powi(2);
    }
    (d / n.max(1e-30)).sqrt()
}

#[test]
fn position_in_a_buffer_changes_nothing() {
    let gpu = Gpu::open().expect("device");
    let (nh, nkv, rl) = HEADS;
    let (qd, ch, e) = (nh * 128, nkv * 128, 2304usize);
    let stride = 2 * qd + rl * nh + 2 * ch;
    let mut r = Rng(0x71c3_0b2d_5a17_e841);
    let mut some = |n: usize, scale: f32| -> Vec<f32> { (0..n).map(|_| scale * r.unit()).collect() };
    // name, ring, window, bias distances, first position, span of the launches
    for (name, cap, window, extent, first, span) in [
        ("window, start", 2048, 1024, 1024, 0usize, 1024),
        ("window, up to the end of its span", 2048, 1024, 1024, 1020, 1024),
        ("window, ring wraps", 2048, 1024, 1024, 4094, 2048),
        ("short ring", 700, 1024, 1024, 698, 700),
        ("global, start", 4000, 4000, 1024, 0, 1024),
        ("global, middle", 4000, 4000, 1024, 2558, 4000),
        ("global, long", 10_500, 10_500, 1024, 8190, 10_500),
    ] {
        let kv0: Vec<f32> = some(2 * ch * cap, 0.6);
        let (st0, cs0, cur0) = (some(6 * ch, 1.0), some(3 * e, 1.0), some(e, 1.0));
        let up = |v: &[f32]| gpu.upload_f32(v);
        let (w, cw, rb) = (up(&some(8 * ch, 0.5)), up(&some(4 * e, 0.5)), up(&some(extent * rl, 0.3)));
        // [parameter, buffer]: keys, conv states, the residual stream, the depth states
        let two = |v: &[f32]| [up(v), up(v)];
        let (kv, st, cs, cur, blk) = (two(&kv0), two(&st0), two(&cs0), two(&cur0), two(&vec![0f32; 2 * e]));
        let span = window.min(cap).min(span);
        assert!((first + 4).min(window).min(cap) <= span, "{name}: the span is too short for its positions");
        let z = |n: usize| up(&vec![0f32; n]);
        let (lg, part, part1, out) = (z(nh * cap), z(nh * ik_chunks(cap) * 128), z(one_part_floats(nh, span)), [z(qd), z(qd)]);
        let at = gpu.upload_u32(vec![0]);
        let mut worst = 0f64;
        for t in 0..4 {
            let pos = first + t;
            let dynamic = t % 2 == 1;
            let (pj, dy, sink, x) = (up(&some(stride, 4.0)), up(&some(8 * nkv, 0.4)), up(&some(nh, 1.0)), up(&some(e, 1.0)));
            let from = |off: usize| (pj.clone().offset_start(4 * off as u64), stride - off);
            let ((q, ql), (g, gl), (rel, rel_l), (pre, pre_l)) = (from(0), from(qd), from(2 * qd), from(2 * qd + rl * nh));
            gpu.write_u32(&at, &[pos as u32]);
            gpu.ik_kv((&pre, pre_l, stride), &w, &dy, dynamic, &st[0], 6 * ch, &kv[0], nkv, cap, pos, 1, 0.9, 1e-6);
            gpu.ik_kv_one((&pre, pre_l), &w, &dy, dynamic, &st[1], 6 * ch, &kv[1], nkv, cap, &at, 0.9, 1e-6);
            gpu.ik_attend((&q, ql), (&rel, rel_l), (&g, gl), stride, &sink, &kv[0], &rb, &lg, &part, &out[0], (nh, nkv, rl), (pos, 1, cap), (extent, window));
            gpu.ik_attend_one((&q, ql), (&rel, rel_l), (&g, gl), &sink, &kv[1], &rb, &lg, &part1, &out[1], (nh, nkv, rl), &at, (span, cap), extent);
            let push = if t == 2 { e } else { NO_PUSH };
            gpu.ik_conv_add(&x, &cw, &cs[0], 3 * e, 0, &cur[0], &blk[0], 2 * e, push, e, 1);
            gpu.ik_conv_add_one(&x, &cw, &cs[1], 3 * e, 0, &cur[1], &blk[1], 2 * e, push, e);
            // a mix of up to six states, for three queries at once
            let (states, now, query) = (up(&some(5 * e, 2.0)), up(&some(e, 3.0)), up(&some(3 * e, 0.2)));
            let (mix, ns) = ([z(3 * e), z(3 * e)], 1 + t);
            gpu.ik_mix(&states, 5 * e, (5 - ns, ns), &now, &query, &mix[0], 3, 1, e, 1e-6);
            gpu.ik_mix_one(&states, 5 * e, (5 - ns, ns), &now, &query, &mix[1], 3, e, 1e-6);
            let pairs: [(&str, &[Handle; 2], usize); 7] =
                [("depth mix", &mix, 3 * e), ("attention", &out, qd), ("keys", &kv, 2 * ch * cap), ("key state", &st, 6 * ch), ("conv state", &cs, 3 * e), ("stream", &cur, e), ("depth states", &blk, 2 * e)];
            for (what, h, n) in pairs {
                let got = gpu.read_all(vec![(h[0].clone(), n), (h[1].clone(), n)]).unwrap();
                let d = far(&got[1], &got[0]);
                assert!(d < 2e-6, "{name}, position {pos}, {what}: {d:.2e} apart");
                worst = worst.max(d);
            }
        }
        println!("{name}: four tokens from {first}, worst difference {worst:.1e}");
    }
}

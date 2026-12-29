//! The card kernels of muse-glimmer (`lb_q4_gpu::glimmer_ops`) against the reference functions in `math.rs`, on a real card:
//! `CUDA_VISIBLE_DEVICES=<uuid> cargo test --release --features cuda -p lb-glimmer --test dev_ops -- --nocapture --test-threads=1`
//! (`LB_CUDA_DEVICE` picks another one of the visible cards). Without a card the tests fail; they do not pass by skipping.
#![cfg(feature = "cuda")]

use lb_glimmer::math::{attend, f16r, norm_heads, norm_row, rope, rope_table, sigmoid, silu};
use lb_q4_gpu::glimmer_ops::{list_bytes, part_len, Proj, GROUP};
use lb_q4_gpu::{Gpu, Handle};

const HD: usize = 128;
const G: Proj = Proj { nh: 32, nkv: 2, gated: true };

struct Rnd(u64);
impl Rnd {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }
    /// uniform in -a .. a
    fn vec(&mut self, n: usize, a: f32) -> Vec<f32> {
        (0..n).map(|_| (self.next() * 2.0 - 1.0) * a).collect()
    }
}

fn card() -> Gpu {
    let i = std::env::var("LB_CUDA_DEVICE").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    Gpu::open_cuda(i).expect("a CUDA card")
}

/// Largest difference over the largest wanted value.
fn off(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    let top = want.iter().fold(0f32, |a, v| a.max(v.abs())).max(1e-30);
    got.iter().zip(want).fold(0f32, |a, (g, w)| if g.is_finite() { a.max((g - w).abs()) } else { f32::INFINITY }) / top
}

fn halves(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(2).map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32()).collect()
}

/// `[kv head][cap][128]` f16 pairs from rows `[position][kv head][128]`.
fn list(rows: &[f32], cap: usize) -> Vec<u32> {
    list_of(rows, G.nkv, cap)
}

fn list_of(rows: &[f32], nkv: usize, cap: usize) -> Vec<u32> {
    let n = rows.len() / (nkv * HD);
    let mut out = vec![0u32; nkv * cap * HD / 2];
    for p in 0..n {
        for h in 0..nkv {
            for c in 0..HD / 2 {
                let at = (p * nkv + h) * HD + 2 * c;
                let w = |v: f32| half::f16::from_f32(v).to_bits() as u32;
                out[(h * cap + p) * HD / 2 + c] = w(rows[at]) | w(rows[at + 1]) << 16;
            }
        }
    }
    out
}

fn rope_all(n: usize, base: f32) -> Vec<f32> {
    (0..n).flat_map(|p| rope_table(p, HD, base).into_iter().flat_map(|(c, s)| [c, s])).collect()
}

#[test]
fn queries_and_keys_are_normed_turned_and_stored() {
    let g = card();
    let mut r = Rnd(0x1234_5678_9abc_def1);
    let (qn, kn) = (r.vec(HD, 3.9), r.vec(HD, 1.0));
    let w = g.upload_f32(&[qn.clone(), kn.clone()].concat());
    let cap = 2600;
    let rp = g.upload_f32(&rope_all(cap, 500_000.0));
    for (pos, m, turn) in [(0usize, 1usize, true), (0, 1, false), (2047, 1, true), (2590, 7, true), (77, 33, false), (77, 33, true)] {
        let p = r.vec(m * G.width(), 30.0);
        let ph = g.upload_f32(&p);
        let lists = [g.upload_u32(vec![0; list_bytes(G.nkv, cap) / 4]), g.upload_u32(vec![0; list_bytes(G.nkv, cap) / 4])];
        g.gl_qk(&ph, G, &w, &rp, cap, &lists[0], &lists[1], (pos, m, cap), 1e-5, turn);
        let got = g.read_all(vec![(ph.clone(), p.len())]).unwrap().remove(0);
        let kv = g.read_raw(vec![(lists[0].clone(), list_bytes(G.nkv, cap)), (lists[1].clone(), list_bytes(G.nkv, cap))]).unwrap();
        let (k, v) = (halves(&kv[0]), halves(&kv[1]));
        let (mut wq, mut gq, mut wk, mut gk, mut wv, mut gv) = (vec![], vec![], vec![], vec![], vec![], vec![]);
        for t in 0..m {
            let row = &p[t * G.width()..(t + 1) * G.width()];
            let (mut a, mut b) = (row[..G.q()].to_vec(), row[G.k()..G.v()].to_vec());
            norm_heads(&mut a, &qn, 1e-5);
            norm_heads(&mut b, &kn, 1e-5);
            if turn {
                let tab = rope_table(pos + t, HD, 500_000.0);
                rope(&mut a, HD, &tab);
                rope(&mut b, HD, &tab);
            }
            wq.extend(a);
            wk.extend(b.iter().map(|&x| f16r(x)));
            wv.extend(row[G.v()..].iter().map(|&x| f16r(x)));
            gq.extend_from_slice(&got[t * G.width()..t * G.width() + G.q()]);
            for h in 0..G.nkv {
                let at = (h * cap + pos + t) * HD;
                gk.extend_from_slice(&k[at..at + HD]);
                gv.extend_from_slice(&v[at..at + HD]);
            }
            // the gate between them is not touched
            assert_eq!(&got[t * G.width() + G.gate()..t * G.width() + G.k()], &row[G.gate()..G.k()]);
        }
        let (a, b, c) = (off(&gq, &wq), off(&gk, &wk), off(&gv, &wv));
        println!("qk pos {pos} m {m} turn {turn}: q {a:.1e} k {b:.1e} v {c:.1e}");
        // k may round to the f16 next door
        assert!(a < 1e-6 && b < 1.1e-3 && c == 0.0);
        // no other position was written
        let used = |x: &[f32]| x.chunks(HD).filter(|c| c.iter().any(|v| *v != 0.0)).count();
        assert_eq!((used(&k), used(&v)), (2 * m, 2 * m));
    }
}

struct Seq {
    k: Vec<f32>,
    v: Vec<f32>,
    p: Vec<f32>,
    kh: Handle,
    vh: Handle,
    ph: Handle,
}

/// `n` stored positions and `m` query rows (normed as the model norms them, so that the scores have its range).
fn seq(g: &Gpu, r: &mut Rnd, n: usize, m: usize, cap: usize) -> Seq {
    let mut k = r.vec(n * G.nkv * HD, 1.0);
    norm_heads(&mut k, &vec![1.0; HD], 1e-5);
    let mut v = r.vec(n * G.nkv * HD, 5.0);
    k.iter_mut().chain(v.iter_mut()).for_each(|x| *x = f16r(*x));
    let mut p = r.vec(m * G.width(), 4.0);
    for t in 0..m {
        norm_heads(&mut p[t * G.width()..t * G.width() + G.q()], &vec![3.87; HD], 1e-5);
        // a third of the heads point at a key of their own, for the sharp case
        for h in (0..G.nh).step_by(3) {
            let at = (h * 7 + t * 3) % (n - m + t + 1);
            let src = (at * G.nkv + h / 16) * HD;
            for c in 0..HD {
                p[t * G.width() + h * HD + c] = 3.87 * k[src + c];
            }
        }
    }
    Seq { kh: g.upload_u32(list(&k, cap)), vh: g.upload_u32(list(&v, cap)), ph: g.upload_f32(&p), k, v, p }
}

fn want(s: &Seq, pos: usize, m: usize, window: Option<usize>) -> Vec<f32> {
    let n = s.k.len() / (G.nkv * HD);
    let at: Vec<usize> = (0..n).collect();
    let rows: Vec<Vec<f32>> = std::thread::scope(|sc| {
        let jobs: Vec<_> = (0..m)
            .map(|t| {
                let at = &at;
                sc.spawn(move || {
                    let row = &s.p[t * G.width()..(t + 1) * G.width()];
                    let mut o = attend(&row[..G.q()], &s.k, &s.v, at, pos + t, window, G.nh, G.nkv, HD);
                    o.iter_mut().zip(&row[G.gate()..]).for_each(|(o, g)| *o *= sigmoid(*g));
                    o
                })
            })
            .collect();
        jobs.into_iter().map(|j| j.join().unwrap()).collect()
    });
    rows.concat()
}

fn attention(cases: &[(usize, usize)], cap: usize, tokens: usize) {
    let g = card();
    let mut r = Rnd(0x0fed_cba9_8765_4321);
    // room for one token at the full context, or for a few
    let floats = tokens * part_len(G.nkv, GROUP, cap);
    let part = g.upload_f32(&vec![0.0; floats]);
    for &(pos, m) in cases {
        let s = seq(&g, &mut r, pos + m, m, cap);
        for window in [None, Some(2048usize)] {
            let out = g.upload_f32(&vec![f32::NAN; m * G.q()]);
            g.gl_attend(&s.ph, G, &s.kh, &s.vh, &part, floats, &out, (pos, m, cap), window.unwrap_or(cap + 1));
            let got = g.read_all(vec![(out, m * G.q())]).unwrap().remove(0);
            let e = off(&got, &want(&s, pos, m, window));
            println!("attention pos {pos} m {m} window {window:?}: {e:.1e}");
            assert!(e < 2e-5, "pos {pos} m {m} window {window:?}: {e}");
        }
    }
}

#[test]
fn one_token_reads_every_key_before_it_and_no_more_than_the_window() {
    attention(&[(0, 1), (4, 1), (126, 1), (127, 1), (128, 1), (1000, 1), (2046, 1), (2047, 1), (2048, 1), (2175, 1), (2999, 1)], 3000, 1);
}

#[test]
fn a_batch_reads_what_each_of_its_tokens_would_read_alone() {
    attention(&[(0, 2), (0, 5), (0, 32), (0, 33), (0, 64), (63, 2), (100, 45), (2040, 20), (2047, 33), (2500, 100)], 2600, 1);
}

/// Tokens of one pass that see a different number of keys, tiles of keys that only the later ones need, work space for some of them at a time.
#[test]
fn a_few_tokens_read_what_each_would_read_alone() {
    let cases = [(0, 2), (0, 16), (120, 16), (126, 3), (127, 2), (128, 4), (1000, 4), (1020, 16), (2040, 16), (2045, 4), (2047, 2), (2500, 4), (2559, 3), (2700, 16)];
    attention(&cases, 2720, 1);
    attention(&cases, 2720, 4);
}

/// The block of the draft model: every token sees the window back from it and all of the block; four heads a key/value head, no gate.
#[test]
fn a_draft_block_sees_all_of_itself() {
    let g = card();
    let mut r = Rnd(0x1357_9bdf_0246_8ace);
    let (nh, nkv, cap, window) = (32usize, 8usize, 2700usize, 2048usize);
    let pj = Proj { nh, nkv, gated: false };
    let (q, kvd) = (nh * HD, nkv * HD);
    for (pos, m) in [(0usize, 1usize), (0, 16), (5, 4), (126, 4), (1000, 8), (2040, 16), (2047, 4), (2300, 4), (2600, 16)] {
        let n = pos + m;
        let mut k = r.vec(n * kvd, 1.0);
        norm_heads(&mut k, &vec![1.0; HD], 1e-5);
        let mut v = r.vec(n * kvd, 5.0);
        k.iter_mut().chain(v.iter_mut()).for_each(|x| *x = f16r(*x));
        let mut p = r.vec(m * pj.width(), 4.0);
        for t in 0..m {
            norm_heads(&mut p[t * pj.width()..t * pj.width() + q], &vec![3.87; HD], 1e-5);
        }
        let mut want = Vec::new();
        for t in 0..m {
            let row = &p[t * pj.width()..][..q];
            for h in 0..nh {
                let (qh, kh) = (&row[h * HD..(h + 1) * HD], h / (nh / nkv) * HD);
                let lo = (pos + t + 1).saturating_sub(window);
                let s: Vec<f64> = (lo..n).map(|i| (qh.iter().zip(&k[i * kvd + kh..][..HD]).map(|(a, b)| (a * b) as f64).sum::<f64>() / (HD as f64).sqrt()).exp()).collect();
                let all: f64 = s.iter().sum();
                want.extend((0..HD).map(|c| (s.iter().zip(lo..n).map(|(w, i)| w * v[i * kvd + kh + c] as f64).sum::<f64>() / all) as f32));
            }
        }
        for tokens in [1, 4] {
            let floats = tokens * part_len(nkv, nh / nkv, window + 16);
            let part = g.upload_f32(&vec![0.0; floats]);
            let out = g.upload_f32(&vec![f32::NAN; m * q]);
            g.gl_attend_block(&g.upload_f32(&p), pj, &g.upload_u32(list_of(&k, nkv, cap)), &g.upload_u32(list_of(&v, nkv, cap)), &part, floats, &out, (pos, m, cap), window);
            let got = g.read_all(vec![(out, m * q)]).unwrap().remove(0);
            let e = off(&got, &want);
            println!("draft block pos {pos} m {m}, room for {tokens}: {e:.1e}");
            assert!(e < 2e-5, "pos {pos} m {m}: {e}");
        }
    }
}

#[test]
fn a_batch_that_crosses_the_window_from_position_0() {
    attention(&[(0, 2304)], 2304, 1);
}

#[test]
fn a_block_ends_in_a_normed_sum_and_the_next_begins_with_a_norm() {
    let g = card();
    let mut r = Rnd(77);
    let n = 6656;
    for (m, parts) in [(1usize, 1usize), (1, 3), (5, 1), (40, 3)] {
        let (x, d) = (r.vec(m * n, 9.0), r.vec(m * parts * n, 0.3));
        let (w1, w2) = (r.vec(n, 2.0), r.vec(n, 1.5));
        let mut wx = x.clone();
        for t in 0..m {
            let mut s: Vec<f32> = (0..n).map(|i| (0..parts).map(|b| d[(t * parts + b) * n + i]).sum()).collect();
            norm_row(&mut s, &w1, 1e-8);
            wx[t * n..(t + 1) * n].iter_mut().zip(&s).for_each(|(a, b)| *a += b);
        }
        let mut wa = wx.clone();
        wa.chunks_exact_mut(n).for_each(|c| norm_row(c, &w2, 1e-5));
        for next in [true, false] {
            let (xh, dh, ah) = (g.upload_f32(&x), g.upload_f32(&d), g.upload_f32(&vec![0.0; m * n]));
            let (h1, h2) = (g.upload_f32(&w1), g.upload_f32(&w2));
            g.gl_post(&xh, &dh, parts, &h1, next.then_some((&h2, &ah)), m, n, (1e-8, 1e-5));
            let got = g.read_all(vec![(xh, m * n), (ah, m * n)]).unwrap();
            let (a, b) = (off(&got[0], &wx), if next { off(&got[1], &wa) } else { 0.0 });
            println!("post m {m} parts {parts} next {next}: x {a:.1e} a {b:.1e}");
            assert!(a < 1e-6 && b < 1e-6);
            assert!(next || got[1].iter().all(|v| *v == 0.0), "the next block's input was written");
        }
    }
}

#[test]
fn the_feed_forward_gate_is_silu_times_up() {
    let g = card();
    let mut r = Rnd(99);
    let f = 19968;
    for m in [1usize, 7] {
        let mut gu = r.vec(m * 2 * f, 12.0);
        gu[3] = -200.0; // exp of it is infinite: the product must be 0
        let mut want = Vec::new();
        for t in 0..m {
            let row = &gu[t * 2 * f..(t + 1) * 2 * f];
            want.extend((0..f).map(|i| silu(row[i]) * row[f + i] * 0.125));
        }
        let out = g.upload_f32(&vec![0.0; m * f]);
        g.gl_glu(&g.upload_f32(&gu), &out, m, f, 0.125);
        let got = g.read_all(vec![(out, m * f)]).unwrap().remove(0);
        let e = off(&got, &want);
        println!("glu m {m}: {e:.1e}");
        assert!(e < 1e-6);
    }
}

#[test]
fn the_peak_is_the_largest_size() {
    let g = card();
    let mut x = Rnd(5).vec(1000, 1.0);
    x[777] = -7.5;
    assert_eq!(g.gl_peak(&g.upload_f32(&x), 1000).unwrap(), 7.5);
}

//! Real experts of a GGUF file on this machine's processor, the row kernels against sixteen rows at a time:
//! `wave_expert FILE.gguf LAYER[,LAYER..] [threads,..]`. Checks that both give the same values, then times them in turns (A-B-B-A) on
//! experts that were not used just before, with a pause between calls like a layer's time on the card. Three ways: today, sixteen rows from
//! the file's bytes, sixteen rows from tiles packed beforehand. `WARM=1`: the same experts again and again, from the processor's own memory.
use lb_expert_host::spin::{swiglu_batch_any, swiglu_jobs, wave_jobs, SpinPool};
use lb_gguf::{wave, GgufSet, QuantMat};
use std::time::{Duration, Instant};

type Ex<'a> = (QuantMat<'a>, QuantMat<'a>, QuantMat<'a>);

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let layers: Vec<usize> = a[2].split(',').map(|v| v.parse().unwrap()).collect();
    let threads: Vec<usize> = a.get(3).map_or("1,2,4,8,12", |v| v).split(',').map(|v| v.parse().unwrap()).collect();
    let set = GgufSet::open(std::path::Path::new(&a[1])).expect("open");
    for il in layers {
        // private copies, so that the disk plays no part
        let part = |p: &str| {
            let n = format!("blk.{il}.ffn_{p}_exps.weight");
            let t = set.tensor(&n).expect("tensor").clone();
            let b = set.tensor_bytes(&n).unwrap().to_vec();
            (t.ty, t.dims[1] as usize, t.dims[0] as usize, t.dims[2] as usize, b)
        };
        // some files keep gate and up in one matrix of twice the rows: the halves are taken as the two, for the arithmetic it is the same
        let joint = set.tensor(&format!("blk.{il}.ffn_gate_up_exps.weight")).is_some();
        let (g, u, d) = if joint {
            let (ty, rows, cols, n, b) = part("gate_up");
            let e = b.len() / n;
            let half = |k: usize| (ty, rows / 2, cols, n, b.chunks_exact(e).flat_map(|b| &b[k * e / 2..(k + 1) * e / 2]).copied().collect::<Vec<u8>>());
            (half(0), half(1), part("down"))
        } else {
            (part("gate"), part("up"), part("down"))
        };
        let n_ex = g.3;
        let one = |m: &'static (lb_gguf::GgmlType, usize, usize, usize, Vec<u8>), e: usize| { let s = m.4.len() / m.3; QuantMat::new(m.0, m.1, m.2, &m.4[e * s..(e + 1) * s]) };
        let (g, u, d): (&'static _, &'static _, &'static _) = (Box::leak(Box::new(g)), Box::leak(Box::new(u)), Box::leak(Box::new(d)));
        let ex = |e: usize| -> Ex<'static> { (one(g, e % n_ex), one(u, e % n_ex), one(d, e % n_ex)) };
        let bytes = { let e = ex(0); e.0.bytes.len() + e.1.bytes.len() + e.2.bytes.len() };
        println!("layer {il}: gate {}, up {}, down {}, {} x {}, {n_ex} experts of {:.2} MB", g.0.name(), u.0.name(), d.0.name(), g.2, g.1, bytes as f64 / 1e6);
        let mut s = 7u64;
        let mut rnd = || { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0 };
        let xs: Vec<Vec<f32>> = (0..8).map(|_| (0..g.2).map(|_| rnd()).collect()).collect();
        let xr: Vec<&[f32]> = xs.iter().map(|x| &x[..]).collect();
        // the same values?
        let pool = SpinPool::new(4, Duration::from_millis(5));
        let (mut worst, mut worst_batch) = (0f64, 0f64);
        let diff = |a: &[Vec<f32>], b: &[Vec<f32>]| a.iter().zip(b).map(|(a, b)| { let n = (a.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / a.len() as f64).sqrt(); a.iter().zip(b).map(|(a, b)| (*a as f64 - *b as f64).abs()).fold(0.0, f64::max) / n }).fold(0.0, f64::max);
        for e in 0..n_ex {
            let (mut p, mut q) = (vec![Vec::new()], vec![Vec::new()]);
            wave::set_on(false);
            swiglu_batch_any(&pool, &[ex(e)], &xs[e % 8], &mut p);
            wave::set_on(true);
            assert!(wave::get().is_some(), "LB_WAVE");
            swiglu_batch_any(&pool, &[ex(e)], &xs[e % 8], &mut q);
            worst = worst.max(diff(&p, &q));
        }
        // tokens that share experts: 24 uses of 7 experts
        let jobs: Vec<(Ex<'static>, usize)> = (0..24).map(|i| (ex(i * i % 7), i % 8)).collect();
        let (mut p, mut q) = (vec![Vec::new(); 24], vec![Vec::new(); 24]);
        wave::set_on(false);
        swiglu_jobs(&pool, &jobs, &xr, &mut p);
        wave::set_on(true);
        swiglu_jobs(&pool, &jobs, &xr, &mut q);
        worst_batch = f64::max(worst_batch, diff(&p, &q));
        println!("  largest difference, in units of the output's own size: {worst:.1e} over {n_ex} experts, {worst_batch:.1e} in a batch of 24 uses");
        drop(pool);
        // the same experts as tiles, every matrix at a multiple of 64
        let w = wave::get().unwrap();
        let tiles: Vec<[(usize, Vec<u8>); 3]> = (0..n_ex).map(|e| { let e = ex(e); [e.0, e.1, e.2].map(|m| {
            let n = m.rows * w.row_bytes(m.ty, m.cols, true);
            let mut v = vec![0u8; n + 64];
            let o = v.as_ptr().align_offset(64);
            w.pack(m.ty, m.bytes, m.cols, &mut v[o..o + n]);
            (o, v)
        }) }).collect();
        let packed = |e: usize| -> Ex<'_> { let (m, t) = (ex(e), &tiles[e % n_ex]); let q = |m: QuantMat<'static>, t: &'_ (usize, Vec<u8>)| -> QuantMat<'_> { let n = m.rows * w.row_bytes(m.ty, m.cols, true); QuantMat { ty: m.ty, rows: m.rows, cols: m.cols, bytes: unsafe { std::slice::from_raw_parts(t.1[t.0..].as_ptr(), n) } } }; (q(m.0, &t[0]), q(m.1, &t[1]), q(m.2, &t[2])) };
        let warm = std::env::var("WARM").is_ok();
        for &t in &threads {
            let pool = SpinPool::new(t, Duration::from_millis(5));
            let mut at = 0usize;
            let mut line = format!("  {t:>2} threads, ms a call (today / sixteen rows / packed):");
            for k in [1usize, 3, 8] {
                let mut ms = [Vec::new(), Vec::new(), Vec::new()];
                let mut out = vec![Vec::new(); k];
                for turn in 0..120 {
                    for way in if turn % 2 == 0 { [0usize, 1, 2] } else { [2, 1, 0] } {
                        wave::set_on(way > 0);
                        let m: Vec<Ex<'_>> = (0..k).map(|i| if way == 2 { packed(at + i * 31) } else { ex(at + i * 31) }).collect();
                        let jobs: Vec<(Ex<'_>, usize)> = m.iter().map(|m| (*m, 0)).collect();
                        if !warm { at += 97 }
                        let w = Instant::now();
                        while w.elapsed() < Duration::from_micros(200) { std::hint::spin_loop() }
                        let w = Instant::now();
                        if way == 2 { wave_jobs(wave::get().unwrap(), &pool, true, &jobs, &[&xs[turn % 8]], &mut out) } else { swiglu_batch_any(&pool, &m, &xs[turn % 8], &mut out) }
                        ms[way].push(w.elapsed().as_secs_f64() * 1e3);
                    }
                }
                let med = |v: &mut Vec<f64>| { v.sort_by(f64::total_cmp); v[v.len() / 2] };
                let (p, q, r) = (med(&mut ms[0]), med(&mut ms[1]), med(&mut ms[2]));
                line += &format!("   {k} expert{} {p:.3} / {q:.3} / {r:.3} (x{:.2}, x{:.2})", if k == 1 { "" } else { "s" }, p / q, p / r);
            }
            println!("{line}");
        }
    }
}

//! Where the time of one job on the spinning pool goes: `spin_trace THREADS TASKS KIND PAUSE_US WIDTH`; KIND 0: arithmetic only (5 us a task),
//! 1: 32 KB of a socket's own memory a task, another place every time, 2: as 1 and every task reads one shared vector of 16 KB that the job
//! before wrote. PAUSE_US: the time between two jobs. WIDTH: 512 or 256 bit additions.
use lb_expert_host::spin::SpinPool;
use std::arch::x86_64::*;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::time::{Duration, Instant};

#[target_feature(enable = "avx512f")]
unsafe fn sum(p: *const f32, n: usize) -> f32 {
    let mut a = [_mm512_setzero_ps(); 4];
    for i in 0..n / 64 {
        for (j, a) in a.iter_mut().enumerate() {
            *a = _mm512_add_ps(*a, _mm512_loadu_ps(p.add(i * 64 + 16 * j)));
        }
    }
    _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a[0], a[1]), _mm512_add_ps(a[2], a[3])))
}

#[target_feature(enable = "avx2")]
unsafe fn sum256(p: *const f32, n: usize) -> f32 {
    let mut a = [_mm256_setzero_ps(); 8];
    for i in 0..n / 64 {
        for (j, a) in a.iter_mut().enumerate() {
            *a = _mm256_add_ps(*a, _mm256_loadu_ps(p.add(i * 64 + 8 * j)));
        }
    }
    let mut t = [0f32; 8];
    a.iter().map(|v| { _mm256_storeu_ps(t.as_mut_ptr(), *v); t.iter().sum::<f32>() }).sum()
}

fn main() {
    let v: Vec<usize> = std::env::args().skip(1).map(|a| a.parse().unwrap()).collect();
    let (threads, tasks, kind) = (v[0], v[1], v[2]);
    let (pause, width) = (*v.get(3).unwrap_or(&60) as u64, *v.get(4).unwrap_or(&512));
    let sockets = lb_expert_host::bank::sockets();
    let k = sockets.len();
    let pool = SpinPool::placed((1..threads).map(|i| sockets[i % k].1.clone()).collect(), Duration::from_millis(5));
    let mem: Vec<f32> = vec![1.0; 400 << 18]; // 400 MB
    let shared: Vec<AtomicU64> = (0..2048).map(|_| AtomicU64::new(0)).collect();
    let t0 = Instant::now();
    let now = || t0.elapsed().as_nanos() as u64;
    let rec: Vec<[AtomicU64; 3]> = (0..tasks).map(|_| [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)]).collect();
    let seat = AtomicUsize::new(0);
    thread_local!(static ME: std::cell::Cell<usize> = const { std::cell::Cell::new(usize::MAX) });
    let sink = AtomicU64::new(0);
    let mut rows: Vec<[f64; 7]> = Vec::new();
    for r in 0..600usize {
        // the job before writes the shared vector, as the hidden values of an expert are written
        if kind == 2 {
            pool.run(64, &|i| (0..32).for_each(|j| shared[i * 32 + j].store((r + j) as u64, Relaxed)));
        }
        let at = now();
        pool.run(tasks, &|i| {
            let a = now();
            let me = ME.with(|m| { if m.get() == usize::MAX { m.set(seat.fetch_add(1, Relaxed)); } m.get() });
            let mut s = 0.0;
            if kind == 0 {
                while now() - a < 5000 {}
            } else {
                if kind == 2 {
                    s += shared.iter().map(|v| v.load(Relaxed)).sum::<u64>() as f32;
                }
                let place = ((r * tasks + i) * 7919) % (400 * 32);
                let p = unsafe { mem.as_ptr().add(place * 8192) };
                s += unsafe { if width == 512 { sum(p, 8192) } else { sum256(p, 8192) } };
            }
            sink.fetch_add(s as u64, Relaxed);
            rec[i][0].store(a, Relaxed);
            rec[i][1].store(now(), Relaxed);
            rec[i][2].store(me as u64, Relaxed);
        });
        let end = now();
        if r >= 50 {
            let t: Vec<(u64, u64, u64)> = rec.iter().map(|v| (v[0].load(Relaxed), v[1].load(Relaxed), v[2].load(Relaxed))).collect();
            let caller = ME.with(|m| m.get()) as u64;
            let mut who: Vec<u64> = t.iter().map(|x| x.2).collect();
            who.sort();
            who.dedup();
            let mut dur: Vec<u64> = t.iter().map(|x| x.1 - x.0).collect();
            dur.sort();
            let first_worker = t.iter().filter(|x| x.2 != caller).map(|x| x.0).min().unwrap_or(end) - at;
            let last_taken = t.iter().map(|x| x.0).max().unwrap() - at;
            rows.push([(end - at) as f64 / 1e3, first_worker as f64 / 1e3, last_taken as f64 / 1e3, dur[dur.len() / 2] as f64 / 1e3, dur[dur.len() - 1] as f64 / 1e3, who.len() as f64, dur.iter().sum::<u64>() as f64 / 1e3]);
        }
        let t = Instant::now();
        while t.elapsed() < Duration::from_micros(pause) {}
    }
    let q = |c: usize, p: usize| { let mut v: Vec<f64> = rows.iter().map(|r| r[c]).collect(); v.sort_by(|a, b| a.total_cmp(b)); v[(v.len() * p / 100).min(v.len() - 1)] };
    println!("{threads:>2} threads, {tasks} tasks, kind {kind}, every {pause:>4} us, {width} bit: job {:>6.0} / {:>6.0} us | first worker {:>5.1} | last task taken {:>6.1} | a task {:>5.1}, the longest {:>6.1} / {:>7.1} | threads that worked {:>2.0} | work in all {:>6.0} us", q(0, 50), q(0, 90), q(1, 50), q(2, 50), q(3, 50), q(4, 50), q(4, 90), q(5, 50), q(6, 50));
}

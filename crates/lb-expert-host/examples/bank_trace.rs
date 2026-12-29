//! One expert of the `nemochonk` shape out of a bank, 768 -> 4096 -> 768 in MXFP4: `bank_trace THREADS EXPERTS PAUSE_US [VISITS]`; with
//! VISITS only the visits are timed (for a profiler).
//! Prints the time of a visit, and what the same rows cost on one thread from its cache and from memory.
use lb_expert_host::bank::{Act, Bank, Job, Mat, Shape};
use lb_gguf::{kern, GgmlType};
use std::time::{Duration, Instant};

fn med(v: &mut Vec<f64>) -> (f64, f64) {
    v.sort_by(|a, b| a.total_cmp(b));
    (v[v.len() / 2], v[v.len() * 9 / 10])
}

fn main() {
    let v: Vec<usize> = std::env::args().skip(1).map(|a| a.parse().unwrap()).collect();
    let (threads, n, pause) = (v[0], v[1], v[2] as u64);
    let shape = Shape { gate: None, up: Mat { ty: GgmlType::MXFP4, rows: 4096, cols: 768 }, down: Mat { ty: GgmlType::MXFP4, rows: 768, cols: 4096 }, act: Act::ReluSqr(16.0) };
    let mut s = 0x9e37_79b9_7f4a_7c15u64;
    let mut rnd = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    let mut one = |m: &Mat| -> Vec<u8> {
        let mut b: Vec<u8> = (0..m.bytes()).map(|_| (rnd() >> 32) as u8).collect();
        b.chunks_mut(17).for_each(|c| c[0] = 118 + (c[0] & 3));
        b
    };
    let (up, down) = (one(&shape.up), one(&shape.down));
    let mut bank = Bank::new(shape, n, threads, Duration::from_millis(5)).unwrap();
    bank.fill((0..n).map(|e| ((0u16, e as u16), [&[][..], &up[..], &down[..]]))).unwrap();
    let mut x: Vec<f32> = (0..768).map(|i| (i % 7) as f32 * 0.1 - 0.3).collect();
    let mut us = Vec::new();
    let only = v.get(3).copied();
    for r in 0..only.unwrap_or(400) {
        x[r % 768] += 0.01;
        let t = Instant::now();
        let y = bank.run(&[Job { key: (0, (r * 7919 % n) as u16), x: &x, bytes: None }]).unwrap();
        if r >= 20 {
            us.push(t.elapsed().as_secs_f64() * 1e6);
        }
        std::hint::black_box(y);
        let t = Instant::now();
        while t.elapsed() < Duration::from_micros(pause) {}
    }
    let (m, p) = med(&mut us);
    if only.is_some() {
        return println!("{threads:>2} threads, {n} experts, every {pause:>4} us: a visit {m:>6.0} / {p:>6.0} us");
    }
    // the plain rows on this thread: the same 32 KB again and again (cache), and a walk through 256 MB (memory)
    let sd = kern::simd();
    let mut out = vec![0f32; 4096];
    let rows = kern::Rows { ty: GgmlType::MXFP4, ptr: up.as_ptr(), rows: 80, cols: 768, rb: 408 };
    let t = Instant::now();
    (0..2000).for_each(|_| unsafe { kern::rows_dot(sd, &rows, x.as_ptr(), out.as_mut_ptr()) });
    let hot = t.elapsed().as_secs_f64() * 1e6 / 2000.0;
    let big: Vec<u8> = up.iter().copied().cycle().take(256 << 20).collect();
    let k = big.len() / (80 * 408);
    let t = Instant::now();
    (0..k).for_each(|i| unsafe { kern::rows_dot(sd, &kern::Rows { ptr: big.as_ptr().add(i * 80 * 408), ..rows }, x.as_ptr(), out.as_mut_ptr()) });
    let cold = t.elapsed().as_secs_f64() * 1e6 / k as f64;
    println!("{threads:>2} threads, {n} experts, every {pause:>4} us: a visit {m:>6.0} / {p:>6.0} us | 32 KB of rows on one thread: from cache {hot:.1} us, from memory {cold:.1} us -> an expert {:.0} us", cold * 3.34e6 / 32640.0);
}

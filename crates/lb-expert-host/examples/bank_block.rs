//! A reading block's experts out of a bank, `nemochonk` shape (768 -> 4096 -> 768, MXFP4): `bank_block THREADS EXPERTS TOKENS [PICKS]`.
//! Every one of TOKENS tokens wants PICKS (10) different ones of EXPERTS experts. Prints the time of a visit, for each token and for each
//! job, once with all tokens together and once token by token.
use lb_expert_host::bank::{Act, Bank, Job, Mat, Shape};
use lb_gguf::GgmlType;
use std::time::{Duration, Instant};

fn main() {
    let v: Vec<usize> = std::env::args().skip(1).map(|a| a.parse().unwrap()).collect();
    let (threads, n, tokens, picks) = (v[0], v[1], v[2], v.get(3).copied().unwrap_or(10));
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
    let xs: Vec<Vec<f32>> = (0..tokens).map(|t| (0..768).map(|i| ((i * 7 + t * 13) % 17) as f32 * 0.05 - 0.4).collect()).collect();
    let jobs: Vec<Job<'_>> = (0..tokens)
        .flat_map(|t| {
            let mut mine: Vec<u16> = Vec::new();
            while mine.len() < picks.min(n) {
                let e = (rnd() >> 20) as usize % n;
                if !mine.contains(&(e as u16)) {
                    mine.push(e as u16);
                }
            }
            mine.into_iter().map(move |e| (t, e))
        })
        .map(|(t, e)| Job { key: (0, e), x: &xs[t], bytes: None })
        .collect();
    let mut time = |step: usize| {
        let mut ms: Vec<f64> = (0..9)
            .map(|_| {
                let t = Instant::now();
                jobs.chunks(step).for_each(|j| {
                    std::hint::black_box(bank.run(j).unwrap());
                });
                t.elapsed().as_secs_f64() * 1e3
            })
            .collect();
        ms.sort_by(|a, b| a.total_cmp(b));
        ms[4]
    };
    let (all, each) = (time(jobs.len()), time(picks.min(n)));
    println!("{threads} threads, {n} experts, {tokens} tokens x {picks}: together {all:.2} ms ({:.0} us a token, {:.1} us a job), token by token {each:.2} ms", all * 1e3 / tokens as f64, all * 1e3 / jobs.len() as f64);
}

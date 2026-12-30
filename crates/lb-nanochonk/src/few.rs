//! A dense product for a few tokens at once (a token and its drafts): which of the kernels takes it, and the check that measured them
//! (`nanochonk-gpu --few-check`). The tiled GEMM (`lb_q4_gpu::iqgemm`) works in tiles of 16 tokens at least: two tokens cost it as much as
//! sixteen (measured on two MI25s, 2026-12-30: a pass of 1 token 52 ms, of 2 tokens 175 ms, of 8 tokens 250 ms).

use lb_gguf::QuantMat;
use lb_q4_gpu::iq::{self, IqMat};
use lb_q4_gpu::spans::{self, Job, Shape};
use lb_q4_gpu::{iqgemm, several, Gpu, Handle};
use std::time::Instant;

type R<T> = Result<T, String>;

/// A kernel for `m` tokens through one matrix.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Way {
    /// tiles of 16, 32 or 64 tokens
    Tiles,
    /// one launch in which every token reads the matrix for itself
    Spans(Shape),
    /// a weight is read once for up to four tokens
    Several(Shape),
    /// `iq`'s kernel for up to eight tokens
    Iq,
}

/// Rows of tokens in a buffer: the buffer, its length, where the first begins and how far apart they are, in floats.
pub type Rows<'h> = (&'h Handle, usize, usize, usize);

/// Launch `out[t] = W . x[t]` for `m` tokens in this way.
pub fn go(g: &Gpu, tab: &Handle, w: &IqMat, m: usize, (x, x_len, x_off, x_stride): Rows<'_>, (out, out_len, o_off, o_stride): Rows<'_>, way: Way) {
    let job = |t0: usize, nk: usize| Job { x, x_len, x_off: x_off + t0 * x_stride, x_stride, x_div: 1, out, out_len, o_off: o_off + t0 * o_stride, o_stride, nk, act: 0, xscale: 1.0, experts: None };
    match way {
        Way::Tiles => iqgemm::iq_gemm_full(g, tab, w, m, x, x_len, x_off, x_stride, out, out_len, o_off, o_stride),
        Way::Iq => iq::qmvn(g, tab, w, m, x, x_len, x_off, x_stride, out, out_len, o_off, o_stride),
        Way::Spans(s) => spans::launch(g, w, &job(0, m), s),
        Way::Several(s) => {
            let mut t0 = 0;
            while t0 < m {
                let nk = (m - t0).min(several::MOST);
                match (nk, spans::pick(g, w, &job(t0, 1))) {
                    (1, Some(one)) => spans::launch(g, w, &job(t0, 1), one),
                    (1, None) => iq::qmv(g, tab, w, x, x_len, x_off + t0 * x_stride, out, out_len, o_off + t0 * o_stride),
                    _ => several::launch(g, w, &job(t0, nk), s),
                }
                t0 += nk;
            }
        }
    }
}

/// Most tokens [`pick`] knows a way for.
pub const MOST: usize = 8;

/// The way for `m` tokens (2 to [`MOST`]) through `w`. AMD cards (wgpu, HIP): measured on an MI25 with every kind of dense matrix of this model,
/// 2026-12-30 (`--few-check`): all of a pass's dense products for 2 tokens 20.2 ms (one token: 21.4), 3: 24.1, 4: 26.9, 8: 49.8, in tiles
/// 119 to 124 whatever the number. CUDA: `iq`'s choice up to four tokens, else tiles (as the Qwen 4 engine has it).
pub fn pick(g: &Gpu, w: &IqMat, m: usize) -> Way {
    if g.compute_capability.is_some() {
        return if m <= several::MOST { Way::Iq } else { Way::Tiles };
    }
    let n = spans::spans(w);
    let few = |lanes, rows, direct| Way::Several(Shape { lanes, rows, direct });
    let each = |lanes| Way::Spans(Shape { lanes, rows: 2, direct: false });
    let way = match w.kind {
        iq::K_F32 => few(32, 2, true),
        iq::K_Q8_0 => match (n, w.rows) {
            (..=32, _) => each(4),
            (33..=127, ..=1024) => each(if m > 4 { 8 } else { 16 }),
            (64.., _) if n < 128 => each(if m == 2 { 8 } else { 4 }),
            (33..=63, ..=8192) if m <= 3 => each(4),
            (33..=63, _) if m == 2 => few(8, 2, false),
            (33..=63, _) if m == 3 => few(4, 4, false),
            _ => few(16, 4, true),
        },
        _ => Way::Iq,
    };
    // a shape the matrix or the last launch of an odd number cannot take: `iq`'s kernel takes everything
    let job = |nk: usize| Job { x: &w.w, x_len: 0, x_off: 0, x_stride: w.cols, x_div: 1, out: &w.w, out_len: 0, o_off: 0, o_stride: w.rows, nk, act: 0, xscale: 1.0, experts: None };
    let ok = match way {
        Way::Several(s) => [m.min(several::MOST), m % several::MOST].into_iter().filter(|&k| k > 1).all(|k| several::can(w, &job(k), s)),
        Way::Spans(s) => spans::can(w, &job(m), s),
        _ => true,
    };
    if ok { way } else { Way::Iq }
}

/// Time every way for 2, 3, 4 and 8 tokens on each of `mats` (name, how many of its kind the model has, matrix) and compare the results with
/// the processor's. Prints the fastest ones and, for each number of tokens, the sum over the model with the best way and with tiles.
pub fn check(g: &Gpu, mats: &[(String, usize, QuantMat<'_>)], bound: f32) -> R<usize> {
    let tab = iq::tables(g);
    let mut bad = 0;
    let mut sums = std::collections::BTreeMap::<usize, [f64; 3]>::new();
    for (name, times, q) in mats {
        let w = IqMat::upload(g, q.ty, q.rows, q.cols, q.bytes)?;
        let (rows, cols) = (q.rows, q.cols);
        let reps = (400_000_000 / q.bytes.len()).clamp(3, 40);
        let xs: Vec<f32> = (0..8 * cols as u64).map(|i| ((i + 77).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) as f32 / 8_388_608.0 - 1.0).collect();
        let (x, out) = (g.upload_f32(&xs), g.upload_f32(&vec![0f32; 8 * rows]));
        // some rows spread over the matrix, for every token
        let probe: Vec<usize> = (0..64.min(rows)).map(|i| i * rows / 64.min(rows)).collect();
        let want: Vec<Vec<f32>> = (0..8).map(|t| probe.iter().map(|&r| q.dot(r, &xs[t * cols..(t + 1) * cols])).collect()).collect();
        let timed = |f: &dyn Fn()| -> R<f64> {
            f();
            g.sync()?;
            let t = Instant::now();
            for _ in 0..reps {
                f();
            }
            g.sync()?;
            Ok(t.elapsed().as_secs_f64() * 1e6 / reps as f64)
        };
        let job = |nk: usize| Job { x: &x, x_len: 8 * cols, x_off: 0, x_stride: cols, x_div: 1, out: &out, out_len: 8 * rows, o_off: 0, o_stride: rows, nk, act: 0, xscale: 1.0, experts: None };
        let one = timed(&|| match spans::pick(g, &w, &job(1)) {
            Some(s) => spans::launch(g, &w, &job(1), s),
            None => iq::qmv(g, &tab, &w, &x, 8 * cols, 0, &out, 8 * rows, 0),
        })?;
        println!("{name} {} {rows} x {cols} ({times} in the model): one token {one:.0} us", q.ty.name());
        for m in [2usize, 3, 4, 8] {
            let mut ways = vec![Way::Tiles, Way::Iq];
            for direct in [true, false] {
                for lanes in [4usize, 8, 16, 32, 64] {
                    for r in [1usize, 2, 4] {
                        let s = Shape { lanes, rows: r, direct };
                        if !(1..=16).contains(&(spans::spans(&w) / lanes)) {
                            continue;
                        }
                        if [m.min(several::MOST), if m == 3 { 3 } else { 2 }].iter().all(|&nk| several::can(&w, &job(nk), s)) {
                            ways.push(Way::Several(s));
                        }
                        if r == 2 && spans::can(&w, &job(m), s) {
                            ways.push(Way::Spans(s));
                        }
                    }
                }
            }
            let mut runs: Vec<(f64, Way)> = Vec::new();
            for way in ways {
                g.write_f32(&out, &vec![0f32; 8 * rows]);
                let us = timed(&|| go(g, &tab, &w, m, (&x, 8 * cols, 0, cols), (&out, 8 * rows, 0, rows), way))?;
                let got = g.read_all(vec![(out.clone(), m * rows)])?.remove(0);
                for (t, want) in want[..m].iter().enumerate() {
                    let rms = (want.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / want.len() as f64).sqrt().max(1e-30) as f32;
                    let d = probe.iter().zip(want).map(|(&r, v)| (got[t * rows + r] - v).abs()).fold(0f32, f32::max) / rms;
                    if !(d <= bound) {
                        println!("  {way:?}, token {t} of {m}: {d:.1e} from the processor  <-- FAIL");
                        bad += 1;
                    }
                }
                runs.push((us, way));
            }
            runs.sort_by(|a, b| a.0.total_cmp(&b.0));
            let of = |w: Way| runs.iter().find(|r| r.1 == w).map_or(f64::NAN, |r| r.0);
            println!("  {m} tokens: tiles {:.0} us, iq {:.0}; {}", of(Way::Tiles), of(Way::Iq), runs.iter().take(4).map(|(us, w)| format!("{us:.0} {w:?}")).collect::<Vec<_>>().join("; "));
            let e = sums.entry(m).or_default();
            e[0] += *times as f64 * one / 1e3;
            e[1] += *times as f64 * runs[0].0 / 1e3;
            e[2] += *times as f64 * of(Way::Tiles) / 1e3;
        }
    }
    for (m, [one, best, tiles]) in &sums {
        println!("all dense products of a pass, {m} tokens: best {best:.1} ms, tiles {tiles:.1} ms (one token {one:.1} ms)");
    }
    Ok(bad)
}

//! `qwen4-gpu-check`: the device forward against the CPU path (and optionally the logits of a CPU run) on the same token sequences.
//!   qwen4-gpu-check --model M --tokens SEQ.u32 --out gpu.f32 [--limit N] [--budget-mb MB] [--cap 2048]
//! The logits of every position go to `--out` (f32 [pos][vocab]); `qwen4-check compare` then gives the same metrics as for the CPU path.
use anyhow::{Context, Result};
use clap::Parser;
use lb_gguf::GgufSet;
use lb_qwen4::dev::{DevModel, Want};
use lb_qwen4::{argmax, Model};
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser)]
struct Args {
    #[arg(long)]
    model: PathBuf,
    /// token file(s), comma separated: each one is a fresh sequence (state reset), run in turn in this process (one model load)
    #[arg(long)]
    tokens: PathBuf,
    /// logits file; with several token files `OUT.<i>`
    #[arg(long)]
    out: PathBuf,
    /// reference logits (f32 `[pos][vocab]`), one per token file, comma separated: top-1 agreement and logit deltas are printed
    #[arg(long)]
    refs: Option<String>,
    #[arg(long)]
    limit: Option<usize>,
    #[arg(long, default_value_t = 9000)]
    budget_mb: usize,
    #[arg(long, default_value_t = 2048)]
    cap: usize,
    /// after the teacher-forced pass, greedy-decode this many tokens and report tok/s
    #[arg(long, default_value_t = 0)]
    gen: usize,
    /// teacher-forced pass in batches of this many tokens (0 = one token at a time)
    #[arg(long, default_value_t = 0)]
    batch: usize,
    /// speculative decoding test: `--tokens` is a PROMPT; greedy-decode `--gen` tokens without and with the MTP block (k drafts per verify step,
    /// needs LB_Q4_MTP=1) and compare the two token streams and the speed
    /// (several k, comma separated, run in turn; `--tokens` may name several prompts, comma separated)
    #[arg(long, value_delimiter = ',')]
    spec: Vec<usize>,
    /// smallest probability of a chain of drafts that is still checked (several, comma separated: each k runs with each)
    #[arg(long, value_delimiter = ',', default_value = "0")]
    floor: Vec<f32>,
    /// drafts test: `--tokens` is a PROMPT; greedy-decode `--gen` tokens one a pass, then the same text in passes that check this many
    /// drafts, right and wrong in turn, the wrong ones taken back; every position's logits are compared with the one-token passes'
    #[arg(long, default_value_t = 0)]
    drafts: usize,
    /// time passes of 1 to this many tokens: one after the other, nothing overlapping, as an answer is written. `--tokens` is read 64 tokens in and
    /// goes on from there; each length returns nothing, the last position, every position's word, and that with a state that can be taken back
    #[arg(long, default_value_t = 0)]
    passes: usize,
    /// only say what would go where on cards with this many MB free each, comma separated, in stage order: `--cap` and `--batch` (0: 256) count.
    /// No card is opened; `--tokens` and `--out` are not read
    #[arg(long, value_delimiter = ',')]
    plan: Vec<usize>,
}

/// See `--plan`: the layers of every card, and how much of what it is asked to hold it has room for.
fn plan(m: &Model<'_>, a: &Args) -> Result<()> {
    let need = lb_qwen4::dev::need(m, if a.batch == 0 { 256 } else { a.batch }, a.cap);
    let free: Vec<usize> = a.plan.iter().map(|f| f * 1_000_000).collect();
    let (split, left) = need.split(&free).context("more cards than layers")?;
    let mb = |b: usize| b / 1_000_000;
    let mut l0 = 0;
    for (i, (&n, &f)) in split.iter().zip(&free).enumerate() {
        let (r, x) = (l0..l0 + n, need.card(l0..l0 + n, false));
        let e = need.card(r.clone(), true) - x;
        println!("card {i}: {} MB free, layers {r:?}: {} MB without experts, {} MB of experts, {}", mb(f), mb(x), mb(e), if x + e <= f { format!("{} MB left", mb(f - x - e)) } else if x <= f { format!("{} MB of them stay in RAM", mb(x + e - f)) } else { "does not fit".into() });
        l0 += n;
    }
    println!("split {split:?}, {}", if left >= 0 { "every expert on a card" } else { "not every expert fits" });
    Ok(())
}

/// See `--passes`. The middle one of 16 passes; the first two of a kind compile and are left out. With `LB_Q4_BPROF` the sections too.
fn passes(p: &mut lb_qwen4::pipe::Pipe<'_, '_>, a: &Args) -> Result<()> {
    let b = std::fs::read(&a.tokens).context("tokens")?;
    let seq: Vec<u32> = b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    anyhow::ensure!(seq.len() >= 64 + 18 * a.passes, "--tokens: {} are too few", seq.len());
    let start = seq.len().min(64);
    for n in 0..=a.passes {
        for want in [Want::None, Want::Last, Want::Argmax, Want::Check] {
            // 0: the one-token path that writes an answer
            if (n == 0 && want != Want::Last) || (n == 1 && want == Want::Check) || (want == Want::Check && n > p.check_most()) {
                continue;
            }
            p.reset();
            p.forward_batch(&seq[..start], 0, &seq[..start], Want::Last)?;
            let (mut at, mut ms) = (start, Vec::new());
            for i in 0..18 {
                if i == 2 {
                    p.stages.iter().for_each(|s| s.bprof.iter().for_each(|b| b.set(0.0)));
                }
                let e = at + n.max(1);
                let t = Instant::now();
                if n == 0 {
                    p.forward_opt(seq[at], at, &seq[..e], true)?;
                } else {
                    p.forward_batch(&seq[at..e], at, &seq[..e], want)?;
                }
                if i >= 2 {
                    ms.push(t.elapsed().as_secs_f64() * 1e3);
                }
                at = e;
            }
            let row = ms.iter().map(|t| format!("{t:.1}")).collect::<Vec<_>>().join(" ");
            ms.sort_unstable_by(|a, b| a.total_cmp(b));
            println!("pass of {} {}: {:.2} ms (fastest {:.2}, slowest {:.2}; in turn {row})", n.max(1), if n == 0 { "as written".into() } else { format!("{want:?}") }, ms[ms.len() / 2], ms[0], ms[ms.len() - 1]);
            // `LB_Q4_LAUNCHES`: what every kernel of four such passes took on the cards, events around each launch
            if std::env::var_os("LB_Q4_LAUNCHES").is_some() && matches!((n, want), (0, _) | (2.., Want::Check)) {
                p.reset();
                p.forward_batch(&seq[..start], 0, &seq[..start], Want::Last)?;
                launches(p, 5, &mut |p, i| {
                    let (at, e) = (start + i * n.max(1), start + (i + 1) * n.max(1));
                    if n == 0 { p.forward_opt(seq[at], at, &seq[..e], true)? } else { p.forward_batch(&seq[at..e], at, &seq[..e], want)? };
                    Ok(())
                })?;
            }
            if n > 0 && std::env::var_os("LB_Q4_BPROF").is_some() {
                let names = ["ple", "hc", "delta-net", "route+shared", "experts", "slot layers", "waits", "attention", "host input", "streams out"];
                for (i, s) in p.stages.iter().enumerate() {
                    println!("  card {i}, ms a pass: {}", names.iter().zip(&s.bprof).map(|(k, b)| format!("{k} {:.2}", b.get() * 1e3 / 16.0)).collect::<Vec<_>>().join(", "));
                }
            }
        }
    }
    if p.has_mtp() {
        draft_times(p, &seq, start, a.passes.max(1))?;
    }
    Ok(())
}

/// What every kernel of `times` - 1 calls of `f` took on the cards, a call (the first opens the event windows), with events around each launch.
fn launches<'m, 'a>(p: &mut lb_qwen4::pipe::Pipe<'m, 'a>, times: usize, f: &mut dyn FnMut(&mut lb_qwen4::pipe::Pipe<'m, 'a>, usize) -> Result<()>) -> Result<()> {
    let mut sums: std::collections::BTreeMap<(usize, &str, usize), (usize, f64)> = Default::default();
    for i in 0..times {
        p.stages.iter().for_each(|s| s.gpu().trace_start(true));
        f(p, i)?;
        for (k, s) in p.stages.iter().enumerate() {
            for r in s.gpu().trace_take().into_iter().filter(|r| i > 0 && r.dev_us.is_finite()) {
                let e = sums.entry((k, r.name, r.tag)).or_default();
                *e = (e.0 + 1, e.1 + r.dev_us);
            }
        }
    }
    let calls = (times - 1) as f64;
    for k in 0..p.stages.len() {
        let mut v: Vec<_> = sums.iter().filter(|(q, _)| q.0 == k).collect();
        v.sort_by(|a, b| b.1 .1.total_cmp(&a.1 .1));
        println!("  card {k}: {:.0} launches a pass, {:.2} ms", v.iter().map(|x| x.1 .0).sum::<usize>() as f64 / calls, v.iter().map(|x| x.1 .1).sum::<f64>() / calls / 1e3);
        v.iter().for_each(|((_, name, tag), (c, us))| println!("    {name:<16} {tag:>7} rows {:>5.1} a pass {:>7.1} us each {:>6.2} ms", *c as f64 / calls, us / *c as f64, us / calls / 1e3));
    }
    Ok(())
}

/// Part of `--passes` with the draft layer loaded: one draft after a pass of 1 to `most` tokens, which the layer catches up with in the same batch.
fn draft_times(p: &mut lb_qwen4::pipe::Pipe<'_, '_>, seq: &[u32], start: usize, most: usize) -> Result<()> {
    for n in 1..=most {
        p.reset();
        p.forward_batch(&seq[..start], 0, &seq[..start], Want::Last)?;
        let mut ms = Vec::new();
        let mut at = start;
        for _ in 0..18 {
            let e = at + n;
            p.forward_batch(&seq[at..e], at, &seq[..e], if n > 1 { Want::Check } else { Want::Last })?;
            let t = Instant::now();
            p.mtp_drafts(&seq[..e], seq[e], 1, &mut |_| true)?;
            ms.push(t.elapsed().as_secs_f64() * 1e3);
            at = e;
        }
        ms.drain(..2);
        ms.sort_unstable_by(|a, b| a.total_cmp(b));
        println!("a draft after a pass of {n}: {:.2} ms (fastest {:.2}, slowest {:.2})", ms[ms.len() / 2], ms[0], ms[ms.len() - 1]);
        if std::env::var_os("LB_Q4_LAUNCHES").is_some() && n <= 2 {
            // the draft alone: asked again for the same place, it works one row
            launches(p, 5, &mut |p, _| p.mtp_drafts(&seq[..at], seq[at], 1, &mut |_| true).map(|_| ()))?;
        }
    }
    // the layer was not asked for a while: it catches up in the pass or with the draft (twice: the first may compile)
    p.reset();
    p.forward_batch(&seq[..start], 0, &seq[..start], Want::Last)?;
    let mut at = start;
    for rest in [5, 17, 34, 5, 17, 34] {
        let mut slow = 0f64;
        for _ in 0..rest {
            let t = Instant::now();
            p.forward_opt(seq[at], at, &seq[..at + 1], true)?;
            slow = slow.max(t.elapsed().as_secs_f64() * 1e3);
            at += 1;
        }
        let t = Instant::now();
        p.mtp_drafts(&seq[..at], seq[at], 1, &mut |_| true)?;
        println!("a draft after {rest} passes without one: {:.2} ms (the slowest of the passes {slow:.2})", t.elapsed().as_secs_f64() * 1e3);
    }
    Ok(())
}

/// See `--drafts`. The wrong drafts start at every place of a pass in turn, so passes are taken back to every length, across the
/// borders of the indexer's blocks too.
fn drafts_check(dev: &mut lb_qwen4::pipe::Pipe<'_, '_>, a: &Args) -> Result<()> {
    let b = std::fs::read(&a.tokens).context("tokens")?;
    let mut prompt: Vec<u32> = b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    prompt.truncate(a.limit.unwrap_or(usize::MAX));
    let (vocab, kp) = (dev.stages[0].config().vocab, dev.stages[0].config().kpool.max(1));
    anyhow::ensure!(a.drafts < dev.check_most(), "a pass of {} tokens cannot be taken back here: at most {}", a.drafts + 1, dev.check_most());
    let prefill = |dev: &mut lb_qwen4::pipe::Pipe<'_, '_>| -> Result<Vec<f32>> {
        dev.reset();
        let (nb, mut s0, mut last) = (dev.batch_cap(), 0, Vec::new());
        while s0 < prompt.len() {
            let e = (s0 + nb).min(prompt.len());
            last = dev.forward_batch(&prompt[s0..e], s0, &prompt[..e], if e == prompt.len() { Want::Last } else { Want::None })?;
            s0 = e;
        }
        Ok(last)
    };
    let mut plain = vec![prefill(dev)?];
    let mut text = prompt.clone();
    let t = Instant::now();
    for _ in 0..a.gen {
        text.push(argmax(plain.last().unwrap()) as u32);
        let l = dev.forward(*text.last().unwrap(), text.len() - 1, &text)?;
        plain.push(l);
    }
    println!("prompt {} tokens, {} written one a pass, {:.1} ms each", prompt.len(), a.gen, t.elapsed().as_secs_f64() * 1e3 / a.gen.max(1) as f64);
    // the same text again: `wrong` = false checks only right drafts, true breaks one draft of every pass
    for wrong in [false, true] {
        prefill(dev)?;
        let mut seq = prompt.clone();
        let (mut same, mut n, mut worst, mut sum, mut passes, mut borders) = (0usize, 0usize, 0f32, 0f64, 0usize, 0usize);
        let mut first = None;
        let t = Instant::now();
        while seq.len() < text.len() {
            let p = seq.len();
            let mut d: Vec<u32> = text[p + 1..(p + 1 + a.drafts).min(text.len())].to_vec();
            let keep = if wrong && !d.is_empty() { passes % d.len() } else { d.len() };
            if keep < d.len() {
                d[keep] = (d[keep] + 1 + passes as u32) % vocab as u32;
            }
            let rows = dev.check(&mut seq, text[p], &d, false)?;
            for (i, r) in rows.chunks_exact(vocab).take(keep + 1).enumerate() {
                let q = &plain[p + i + 1 - prompt.len()];
                let m = r.iter().zip(q).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
                n += 1;
                if argmax(r) == argmax(q) { same += 1 } else if first.is_none() { first = Some(p + i - prompt.len()) }
                worst = worst.max(m);
                sum += m as f64;
            }
            let (all, kept) = (p + 1 + d.len(), p + 1 + keep);
            if kept < all {
                dev.take_back(kept);
                seq.truncate(kept);
                borders += (all / kp != kept / kp) as usize;
            }
            passes += 1;
        }
        println!("{} drafts, {}: {passes} passes, {:.1} ms each; {borders} taken back across a block border; most likely token as in one-token passes at {same} of {n} positions{}; largest logit difference {worst:.4}, mean of the largest {:.4}",
            a.drafts, if wrong { "one wrong in every pass" } else { "all right" }, t.elapsed().as_secs_f64() * 1e3 / passes.max(1) as f64, first.map(|f| format!(" (first other at written token {f})")).unwrap_or_default(), sum / n.max(1) as f64);
    }
    Ok(())
}

fn vram(tag: &str) {
    if let Ok(f) = std::env::var("LB_VRAM_FILE") {
        if let Ok(v) = std::fs::read_to_string(f) {
            eprintln!("vram after {tag}: {:.2} GB", v.trim().parse::<f64>().unwrap_or(0.0) / 1e9);
        }
    }
}

/// `LB_Q4_KV_SELFTEST=1`: the f32-cache attention against the q8_0-cache attention on random inputs (no model): relative error per position.
fn kv_selftest() -> Result<()> {
    let gpu = lb_q4_gpu::Gpu::open().map_err(|e| anyhow::anyhow!(e))?;
    let (nh, nkv, hd, half, cap) = (16usize, 2usize, 256usize, 32usize, 96usize);
    let mut st = 0x1234_5678_9abc_def0u64;
    let mut rnd = move || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        (st >> 40) as f32 / 16777216.0 * 2.0 - 1.0
    };
    let mk = |n: usize, r: &mut dyn FnMut() -> f32| -> Vec<f32> { (0..n).map(|_| r()).collect() };
    let qn = gpu.upload_f32(&vec![1.0f32; hd]);
    let kn = gpu.upload_f32(&vec![1.0f32; hd]);
    let kc = gpu.upload_f32(&vec![0.0f32; cap * nkv * hd]);
    let vc = gpu.upload_f32(&vec![0.0f32; cap * nkv * hd]);
    let kq = gpu.upload_u32(vec![0u32; cap * nkv * hd / 4]);
    let vq = gpu.upload_u32(vec![0u32; cap * nkv * hd / 4]);
    let ks = gpu.upload_f32(&vec![0.0f32; cap * nkv * hd / 32]);
    let vs = gpu.upload_f32(&vec![0.0f32; cap * nkv * hd / 32]);
    let pos = gpu.upload_u32(vec![0u32; 1]);
    let (mut worst, mut sum_rel, mut n_rel) = (0f64, 0f64, 0usize);
    for p in 0..cap {
        let qf = gpu.upload_f32(&mk(nh * 2 * hd, &mut rnd));
        let kraw = gpu.upload_f32(&mk(nkv * hd, &mut rnd));
        let vraw = gpu.upload_f32(&mk(nkv * hd, &mut rnd));
        gpu.qw_write_u32(&pos, &[p as u32]);
        let a = gpu.qw_attention(&qf, &kraw, &vraw, &qn, &kn, &kc, &vc, &pos, (nh, nkv, hd, half, cap), 1e-6, 0.8);
        let b = gpu.qw_attention_q8(&qf, &kraw, &vraw, &qn, &kn, (&kq, &ks, &vq, &vs), &pos, (nh, nkv, hd, half, cap), 1e-6, 0.8);
        let r = gpu.read_all(vec![(a, nh * hd), (b, nh * hd)]).map_err(|e| anyhow::anyhow!(e))?;
        let (mut num, mut den) = (0f64, 0f64);
        for (x, y) in r[0].iter().zip(&r[1]) {
            num += ((x - y) as f64).powi(2);
            den += (*x as f64).powi(2);
        }
        let rel = (num / den.max(1e-30)).sqrt();
        worst = worst.max(rel);
        sum_rel += rel;
        n_rel += 1;
        if p % 16 == 0 || p == cap - 1 {
            println!("pos {p}: relative L2 error of the attention output, q8_0 cache vs f32 cache: {rel:.3e}");
        }
    }
    println!("q8_0 KV self-test: mean {:.3e}, worst {:.3e} over {n_rel} positions", sum_rel / n_rel as f64, worst);
    Ok(())
}

/// `LB_Q4_LAUNCHES=N` (with `--gen`): what one decoded token launches on the card. N more tokens are decoded with the launches counted
/// (which kernel, how many rows, host time from the launch before it), then N with every launch between two device events (the time the
/// card took from the end of the launch before it to the end of this one; the host does not wait in between). Both are the launch trace
/// of `lb-q4-gpu` (`trace.rs`). `plain_ms` is the token time of the decode just measured, without any trace.
fn launches_report(dev: &mut DevModel, toks: &mut Vec<u32>, logits: &mut Vec<f32>, n: usize, plain_ms: f64) -> Result<()> {
    let mut sums: std::collections::BTreeMap<(&'static str, usize), (usize, f64, f64)> = Default::default();
    let mut wall = [0f64; 2];
    for (mode, device) in [false, true].into_iter().enumerate() {
        for _ in 0..n {
            let nx = argmax(logits) as u32;
            toks.push(nx);
            let t = Instant::now();
            dev.gpu().trace_start(device);
            *logits = dev.forward(nx, toks.len() - 1, toks)?;
            let rows = dev.gpu().trace_take();
            wall[mode] += t.elapsed().as_secs_f64();
            for r in rows {
                let e = sums.entry((r.name, r.tag)).or_default();
                if device {
                    e.2 += if r.dev_us.is_nan() { 0.0 } else { r.dev_us };
                } else {
                    e.0 += 1;
                    e.1 += r.us;
                }
            }
        }
    }
    let nf = n as f64;
    let (count, host, devt) = sums.values().fold((0usize, 0f64, 0f64), |a, e| (a.0 + e.0, a.1 + e.1, a.2 + e.2));
    println!("launches of one decoded token (over {n} tokens each way): {:.0} launches; host time between launches {:.1} ms a token; card time between launch ends {:.1} ms a token", count as f64 / nf, host / nf / 1e3, devt / nf / 1e3);
    println!("token time: {plain_ms:.1} ms plain, {:.1} ms while counting, {:.1} ms with device events", wall[0] * 1e3 / nf, wall[1] * 1e3 / nf);
    let mut rows: Vec<_> = sums.into_iter().collect();
    rows.sort_by(|a, b| b.1 .2.total_cmp(&a.1 .2));
    println!("  {:<26} {:>7} {:>9} {:>12} {:>12} {:>12}", "kernel", "rows", "a token", "host us each", "card us each", "card ms/token");
    for ((name, tag), (c, h, d)) in rows {
        let cf = c.max(1) as f64;
        println!("  {:<26} {:>7} {:>9.1} {:>12.1} {:>12.1} {:>12.2}", name, tag, c as f64 / nf, h / cf, d / cf, d / nf / 1e3);
    }
    Ok(())
}

/// See `--spec`.
fn spec_check(dev: &mut lb_qwen4::pipe::Pipe<'_, '_>, a: &Args) -> Result<()> {
    anyhow::ensure!(dev.has_mtp(), "--spec: the model's draft layer is not loaded (LB_Q4_MTP=1)");
    let mut cold = true;
    for path in a.tokens.to_string_lossy().split(',') {
    println!("prompt {path}");
    let b = std::fs::read(path).context("tokens")?;
    let prompt: Vec<u32> = b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let nb = dev.batch_cap();
    let prefill = |dev: &mut lb_qwen4::pipe::Pipe<'_, '_>| -> Result<Vec<f32>> {
        let mut s0 = 0usize;
        let mut last = Vec::new();
        while s0 < prompt.len() {
            let e = (s0 + nb).min(prompt.len());
            let w = if e == prompt.len() { Want::Last } else { Want::None };
            last = dev.forward_batch(&prompt[s0..e], s0, &prompt[..e], w)?;
            s0 = e;
        }
        Ok(last)
    };
    vram("load");
    if std::mem::take(&mut cold) {
        // kernel compiles: every batch width and path once, not measured
        let l = prefill(dev)?;
        let mut seq = prompt.clone();
        for &k in &a.spec {
            for kk in 1..=k {
                dev.spec_decode(&mut seq, &l, 8, kk, 0.0, &mut Default::default())?;
                seq.truncate(prompt.len());
                prefill(dev)?;
            }
        }
        dev.forward(prompt[0], 0, &prompt[..1])?;
    }
    // spec OFF
    let t = Instant::now();
    let mut logits = prefill(dev)?;
    let t_pre = t.elapsed().as_secs_f64();
    vram("prefill (batched)");
    let mut base = prompt.clone();
    let t = Instant::now();
    for _ in 0..a.gen {
        let nx = argmax(&logits) as u32;
        base.push(nx);
        logits = dev.forward(nx, base.len() - 1, &base)?;
    }
    let t_base = t.elapsed().as_secs_f64();
    vram("baseline decode");
    println!("spec OFF: prompt {} tokens {:.2}s ({:.1} tok/s); {} greedy tokens in {:.2}s = {:.2} tok/s", prompt.len(), t_pre, prompt.len() as f64 / t_pre, a.gen, t_base, a.gen as f64 / t_base);
    for (k, fl) in a.spec.iter().flat_map(|&k| a.floor.iter().map(move |&f| (k, f))) {
        let t = Instant::now();
        let logits = prefill(dev)?;
        let t_pre2 = t.elapsed().as_secs_f64();
        vram("prefill + MTP catch-up");
        let mut seq = prompt.clone();
        let mut st = lb_qwen4::dev::SpecStats::default();
        let t = Instant::now();
        let pending = dev.spec_decode(&mut seq, &logits, a.gen, k, fl, &mut st)?;
        let t_spec = t.elapsed().as_secs_f64();
        vram("speculative decode");
        seq.push(pending);
        let got = seq.len() - prompt.len();
        seq.truncate(prompt.len() + a.gen);
        let same = seq == base;
        let first_diff = seq.iter().zip(&base).position(|(x, y)| x != y);
        println!("spec ON k={} floor {fl}: prompt+MTP catch-up {:.2}s; {} greedy tokens in {:.2}s = {:.2} tok/s ({} generated, trimmed to {}); output identical to spec OFF: {} {}", k, t_pre2, a.gen, t_spec, a.gen as f64 / t_spec, got, a.gen, same, first_diff.map(|d| format!("(first difference at generated token {})", d - prompt.len())).unwrap_or_default());
        let pp: Vec<String> = st.per_pos.iter().map(|(x, y)| format!("{:.2} ({x}/{y})", *x as f64 / (*y).max(1) as f64)).collect();
        println!("  cycles {}, drafted {}, accepted {} ({:.1}%), tokens per verify step {:.2}, replays {}, dropped unchecked {}; draft j accepted given j-1: {}", st.cycles, st.drafted, st.accepted, 100.0 * st.accepted as f64 / st.drafted.max(1) as f64, (st.accepted + st.cycles) as f64 / st.cycles.max(1) as f64, st.replays, st.dropped, pp.join(" "));
        println!("  time: draft {:.2}s, verify {:.2}s, take back {:.2}s", st.t_draft, st.t_verify, st.t_replay);
    }
    }
    Ok(())
}

fn main() -> Result<()> {
    if std::env::var_os("LB_Q4_KV_SELFTEST").is_some() {
        return kv_selftest();
    }
    let a = Args::parse();
    let g = GgufSet::open(&a.model).map_err(|e| anyhow::anyhow!("{e}"))?;
    let m = Model::load(&g)?;
    if !a.plan.is_empty() {
        return plan(&m, &a);
    }
    // several cards (LB_Q4_CARDS / LB_Q4_SPLIT): the same teacher-forced pass and greedy decode through lb_qwen4::pipe
    let t0 = Instant::now();
    if let Some(mut p) = lb_qwen4::pipe::Pipe::from_env(&m, a.cap, a.budget_mb)? {
        eprintln!("pipe ready in {:.1}s ({} cards)", t0.elapsed().as_secs_f64(), p.stages.len());
        if a.drafts > 0 {
            return drafts_check(&mut p, &a);
        }
        if a.passes > 0 {
            return passes(&mut p, &a);
        }
        if !a.spec.is_empty() {
            return spec_check(&mut p, &a);
        }
        return run_pipe(&mut p, &a);
    }
    let gpu = lb_qwen4::dev::open_gpu()?;
    let t0 = Instant::now();
    let mut dev = DevModel::new(&m, gpu, a.cap, a.budget_mb)?;
    eprintln!("device model ready in {:.1}s", t0.elapsed().as_secs_f64());
    if a.drafts > 0 {
        return drafts_check(&mut lb_qwen4::pipe::Pipe::single(dev), &a);
    }
    if std::env::var_os("LB_Q4_BENCHB").is_some() {
        dev.bench_batch();
        return Ok(());
    }
    if std::env::var_os("LB_Q4_BENCH_STREAM").is_some() {
        dev.bench_stream();
        return Ok(());
    }
    if std::env::var_os("LB_Q4_BENCH").is_some() {
        dev.bench_launch();
        return Ok(());
    }
    if !a.spec.is_empty() {
        return spec_check(&mut lb_qwen4::pipe::Pipe::single(dev), &a);
    }
    let tfs: Vec<String> = a.tokens.to_string_lossy().split(',').map(|x| x.to_string()).collect();
    let refs: Vec<String> = a.refs.as_deref().map(|r| r.split(',').map(|x| x.to_string()).collect()).unwrap_or_default();
    let mut tot = (0usize, 0usize, 0f64, 0f64);
    for (fi, tf) in tfs.iter().enumerate() {
    let outp = if tfs.len() > 1 { PathBuf::from(format!("{}.{}", a.out.display(), fi)) } else { a.out.clone() };
    if tfs.len() > 1 {
        println!("== {tf}");
    }
    let b = std::fs::read(tf).context("tokens")?;
    let mut seq: Vec<u32> = b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    if let Some(l) = a.limit {
        seq.truncate(l);
    }
    let mut f = std::io::BufWriter::new(std::fs::File::create(&outp)?);
    let t1 = Instant::now();
    let prefill_only = std::env::var_os("LB_Q4_PREFILL_ONLY").is_some();
    let decode_only = std::env::var("LB_Q4_PROF_DECODE").is_ok();
    if a.batch > 0 {
        let nb = a.batch.min(dev.batch_cap());
        let mut s0 = 0usize;
        let mut t_first = None;
        while s0 < seq.len() {
            let e = (s0 + nb).min(seq.len());
            let l = dev.forward_batch(&seq[s0..e], s0, &seq[..e], if prefill_only { if e == seq.len() { Want::Last } else { Want::None } } else { Want::All })?;
            for x in &l {
                f.write_all(&x.to_le_bytes())?;
            }
            s0 = e;
            if t_first.is_none() {
                t_first = Some((t1.elapsed().as_secs_f64(), s0));
                // the phase clocks start after the first batch (kernel compiles, cold experts)
                dev.bprof.iter().for_each(|b| b.set(0.0));
                dev.wait_s.set(0.0);
            }
            eprint!("\r{}/{} {:.2} tok/s", s0, seq.len(), s0 as f64 / t1.elapsed().as_secs_f64());
        }
        eprintln!();
        if let Some((tf, nf)) = t_first {
            println!("host seconds per phase: ple {:.2}, hc blocks {:.2}, mixers {:.2}, route+shared {:.2}, resident experts {:.2}, slot layers {:.2}, waits {:.2}, attention {:.2}", dev.bprof[0].get(), dev.bprof[1].get(), dev.bprof[2].get(), dev.bprof[3].get(), dev.bprof[4].get(), dev.bprof[5].get(), dev.bprof[6].get(), dev.bprof[7].get());
            println!("time inside pipeline waits {:.2}s of {:.2}s", dev.wait_s.get(), t1.elapsed().as_secs_f64());
            if seq.len() > nf {
                println!("first batch of {nf}: {tf:.2}s (includes shader compile); the other {} tokens: {:.2} tok/s", seq.len() - nf, (seq.len() - nf) as f64 / (t1.elapsed().as_secs_f64() - tf));
            }
        }
    }
    let mut t_one = None;
    for (i, &t) in seq.iter().enumerate() {
        if a.batch > 0 {
            break;
        }
        if i == 1 {
            t_one = Some(t1.elapsed().as_secs_f64());
        }
        let l = dev.forward_opt(t, i, &seq[..=i], !prefill_only || i + 1 == seq.len())?;
        if std::env::var_os("LB_Q4_SPANS").is_some() {
            eprintln!("pos {i}: longest span {:.0} ms", dev.job_max.get() * 1e3);
            dev.job_max.set(0.0);
        }
        for x in &l {
            f.write_all(&x.to_le_bytes())?;
        }
        if i % 8 == 7 {
            eprint!("\r{}/{} {:.2} tok/s", i + 1, seq.len(), (i + 1) as f64 / t1.elapsed().as_secs_f64());
        }
    }
    eprintln!();
    let dt = t1.elapsed().as_secs_f64();
    if let Some(t) = t_one {
        if seq.len() > 1 && a.batch == 0 {
            println!("first token {t:.2}s (includes shader compile); the other {} tokens: {:.2} tok/s", seq.len() - 1, (seq.len() - 1) as f64 / (dt - t));
        }
    }
    let (h, mi) = dev.expert_stats();
    println!("teacher-forced {} positions in {:.1}s = {:.2} tok/s (expert slots: {h} hits, {mi} misses)", seq.len(), dt, seq.len() as f64 / dt);
    println!("longest wait-to-wait span so far: {:.0} ms (amdgpu kills a gfx job at 10000 ms)", dev.job_max.get() * 1e3);
    if a.gen > 0 && std::env::var_os("LB_Q4_PREFILL_ONLY").is_none() {
        let mut toks = seq.clone();
        let mut logits = dev.forward(*toks.last().unwrap(), toks.len() - 1, &toks)?;
        dev.prof.reset();
        dev.wait_s.set(0.0);
        dev.layer_s.iter().for_each(|s| s.set(0.0));
        let t2 = Instant::now();
        for _ in 0..a.gen {
            let nx = argmax(&logits) as u32;
            toks.push(nx);
            logits = dev.forward(nx, toks.len() - 1, &toks)?;
        }
        let dt = t2.elapsed().as_secs_f64();
        println!("greedy decode {} tokens in {:.1}s = {:.2} tok/s", a.gen, dt, a.gen as f64 / dt);
        println!("longest wait-to-wait span: {:.0} ms; time inside the resident-layer waits {:.1} ms/token of {:.1}; before the layers {:.2}, resident layers {:.1}, slot layers {:.1}, after them {:.2} ms/token", dev.job_max.get() * 1e3, dev.wait_s.get() * 1e3 / a.gen as f64, dt * 1e3 / a.gen as f64, dev.layer_s[2].get() * 1e3 / a.gen as f64, dev.layer_s[0].get() * 1e3 / a.gen as f64, dev.layer_s[1].get() * 1e3 / a.gen as f64, dev.layer_s[3].get() * 1e3 / a.gen as f64);
        if dev.prof.on {
            print!("{}", dev.prof.report(a.gen + 1));
            print!("{}", dev.prof.gpu_report(a.gen + 1));
        }
        if let Ok(v) = std::env::var("LB_Q4_LAUNCHES") {
            launches_report(&mut dev, &mut toks, &mut logits, v.parse().unwrap_or(8).max(1), dt * 1e3 / a.gen as f64)?;
        }
    }
    drop(f);
    if let Some(r) = refs.get(fi) {
        let (x, y) = (std::fs::read(&outp)?, std::fs::read(r)?);
        let vocab = m.cfg.vocab;
        let n = (x.len() / 4 / vocab).min(y.len() / 4 / vocab);
        let fl = |b: &[u8], i: usize| f32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]]);
        let (mut agree, mut sum, mut mx) = (0usize, 0f64, 0f64);
        for p in 0..n {
            let (mut ai, mut bi) = (0usize, 0usize);
            for v in 0..vocab {
                let (xv, yv) = (fl(&x, p * vocab + v), fl(&y, p * vocab + v));
                if xv > fl(&x, p * vocab + ai) { ai = v; }
                if yv > fl(&y, p * vocab + bi) { bi = v; }
                let d = (xv - yv).abs() as f64;
                sum += d;
                if d > mx { mx = d; }
            }
            if ai == bi { agree += 1; }
        }
        println!("top-1 vs {r}: {agree}/{n}, mean |dlogit| {:.2e}, max |dlogit| {:.2e}", sum / (n * vocab) as f64, mx);
        tot = (tot.0 + agree, tot.1 + n, tot.2 + sum, tot.3.max(mx));
    }
    }
    if tot.1 > 0 {
        println!("TOTAL top-1 {}/{} , mean |dlogit| {:.2e}, max |dlogit| {:.2e}", tot.0, tot.1, tot.2 / (tot.1 * m.cfg.vocab) as f64, tot.3);
    }
    if let Some(r) = dev.lane_report() {
        println!("{r}");
    }
    let (ph, pb, pf) = dev.stream_stats();
    let (h, mi) = dev.expert_stats();
    println!("expert stream totals: {h} hits ({ph} on pinned slots), {mi} misses, {:.1} MB copied to the card, {:.2}s host time packing and queueing copies", pb as f64 / 1e6, pf);
    eprintln!("QSA: {} attention steps (token x layer) gathered a selection instead of reading the whole cache", dev.qsa_tokens.get());
    Ok(())
}

/// The teacher-forced pass (logits of every position to `--out`, one token at a time or `--batch`) and `--gen` greedy tokens on a pipe.
fn run_pipe(p: &mut lb_qwen4::pipe::Pipe<'_, '_>, a: &Args) -> Result<()> {
    let b = std::fs::read(&a.tokens).context("tokens")?;
    let mut seq: Vec<u32> = b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    if let Some(l) = a.limit {
        seq.truncate(l);
    }
    let mut f = std::io::BufWriter::new(std::fs::File::create(&a.out)?);
    let t1 = Instant::now();
    let mut t_one = None;
    if a.batch > 0 && std::env::var_os("LB_Q4_PREFILL_ONLY").is_some() {
        // the prompt as a server reads it, in batches of each length of LB_Q4_READ_BY (default: the capacity); a first pass compiles
        let by: Vec<usize> = std::env::var("LB_Q4_READ_BY").map_or(vec![p.batch_cap()], |v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect());
        let warm = seq.len().min(4 * p.batch_cap());
        p.read_prompt(&seq[..warm], 0, &seq[..warm], Want::Last)?;
        println!("first {warm} tokens in {:.2}s (includes shader compile)", t1.elapsed().as_secs_f64());
        let mut again = Vec::new();
        let mut before: Option<Vec<f64>> = None;
        for nb in by {
            for s in &p.stages {
                s.bprof.iter().for_each(|b| b.set(0.0));
            }
            let t = Instant::now();
            again = p.read_prompt_by(nb.min(p.batch_cap()), &seq, 0, &seq, Want::Last)?;
            let dt = t.elapsed().as_secs_f64();
            println!("read {} tokens by {nb} in {dt:.2}s = {:.1} tok/s; cards busy {:.2?} s; next word {}", seq.len(), seq.len() as f64 / dt, p.busy, argmax(&again));
            // how near the best words are, and how far this pass is from the one before (other batch cuts must give nearly the same)
            let logp = |v: &[f32]| -> Vec<f64> {
                let m = v.iter().cloned().fold(f32::MIN, f32::max) as f64;
                let z = v.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln();
                v.iter().map(|&x| x as f64 - m - z).collect()
            };
            let lp = logp(&again);
            let mut ix: Vec<usize> = (0..lp.len()).collect();
            ix.select_nth_unstable_by(4, |&a, &b| lp[b].total_cmp(&lp[a]));
            ix.truncate(5);
            ix.sort_by(|&a, &b| lp[b].total_cmp(&lp[a]));
            println!("read: best next words: {}", ix.iter().map(|&i| format!("{i} {:.1} %", 100.0 * lp[i].exp())).collect::<Vec<_>>().join(", "));
            if let Some(q) = &before {
                println!("read: KL against the pass before: {:.2e}", q.iter().zip(&lp).map(|(a, b)| a.exp() * (a - b)).sum::<f64>());
            }
            before = Some(lp);
            if a.gen > 0 {
                // writing on from this reading: the same words whatever the batches were
                let mut toks = seq.clone();
                let mut nx = argmax(&again) as u32;
                let t = Instant::now();
                for _ in 0..a.gen {
                    toks.push(nx);
                    nx = argmax(&p.forward(nx, toks.len() - 1, &toks)?) as u32;
                }
                println!("read: then wrote at {:.1} tok/s: {:?}", a.gen as f64 / t.elapsed().as_secs_f64(), &toks[seq.len()..]);
            }
            if std::env::var_os("LB_Q4_BPROF").is_some() {
                for (i, s) in p.stages.iter().enumerate() {
                    println!("  card {i}, seconds: ple {:.2}, hc {:.2}, delta-net {:.2}, route+shared {:.2}, experts {:.2}, grouping {:.2}, attention {:.2}, host input {:.2}, streams out {:.2}", s.bprof[0].get(), s.bprof[1].get(), s.bprof[2].get(), s.bprof[3].get(), s.bprof[4].get(), s.bprof[6].get(), s.bprof[7].get(), s.bprof[8].get(), s.bprof[9].get());
                }
            }
        }
        for x in &again {
            f.write_all(&x.to_le_bytes())?;
        }
    } else if a.batch > 0 {
        let nb = a.batch.min(p.batch_cap());
        let mut s0 = 0usize;
        while s0 < seq.len() {
            let e = (s0 + nb).min(seq.len());
            let l = p.forward_batch(&seq[s0..e], s0, &seq[..e], Want::All)?;
            for x in &l {
                f.write_all(&x.to_le_bytes())?;
            }
            if s0 == 0 {
                t_one = Some((t1.elapsed().as_secs_f64(), e));
            }
            s0 = e;
            eprint!("\r{}/{} {:.2} tok/s", s0, seq.len(), s0 as f64 / t1.elapsed().as_secs_f64());
        }
    } else {
        for (i, &t) in seq.iter().enumerate() {
            if i == 1 {
                t_one = Some((t1.elapsed().as_secs_f64(), 1));
            }
            let l = p.forward(t, i, &seq[..=i])?;
            for x in &l {
                f.write_all(&x.to_le_bytes())?;
            }
            if i % 8 == 7 {
                eprint!("\r{}/{} {:.2} tok/s", i + 1, seq.len(), (i + 1) as f64 / t1.elapsed().as_secs_f64());
            }
        }
    }
    eprintln!();
    f.flush()?;
    let dt = t1.elapsed().as_secs_f64();
    if let Some((t, n)) = t_one {
        if seq.len() > n {
            println!("first {n} token(s) {t:.2}s (includes shader compile); the other {} tokens: {:.2} tok/s", seq.len() - n, (seq.len() - n) as f64 / (dt - t));
        }
    }
    println!("teacher-forced {} positions in {:.1}s = {:.2} tok/s ({} cards)", seq.len(), dt, seq.len() as f64 / dt, p.stages.len());
    for (i, s) in p.stages.iter().enumerate() {
        let (h, mi) = s.expert_stats();
        println!("  stage {i}: layers {:?}, expert slots {h} hits {mi} misses, longest wait-to-wait span {:.0} ms", s.layer_range(), s.job_max.get() * 1e3);
    }
    if a.gen > 0 {
        let mut toks = seq.clone();
        let mut logits = p.forward(*toks.last().unwrap(), toks.len() - 1, &toks)?;
        let t2 = Instant::now();
        for _ in 0..a.gen {
            let nx = argmax(&logits) as u32;
            toks.push(nx);
            logits = p.forward(nx, toks.len() - 1, &toks)?;
        }
        let dt = t2.elapsed().as_secs_f64();
        println!("greedy decode {} tokens in {:.1}s = {:.2} tok/s", a.gen, dt, a.gen as f64 / dt);
        let gen: Vec<String> = toks[seq.len()..].iter().map(|t| t.to_string()).collect();
        println!("greedy tokens: {}", gen.join(" "));
    }
    Ok(())
}

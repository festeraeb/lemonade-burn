//! Runs Inkling-2-Mini on a card and checks it against the CPU reference in this crate.
//!   inkling2-gpu check --model F --ids ids.txt --line 1          per-slot and logits difference, token by token
//!   inkling2-gpu force --model F --ids ids.txt --line 1 --expect greedy.txt   feed the reference's own tokens, count equal top tokens
//!   inkling2-gpu long  --model F --ids ids.txt --line 5          whole prompt on both, CPU in one batch; compares the last logits
//!   inkling2-gpu run   --model F --ids ids.txt --line 1 -n 64    greedy tokens and their speed (`--expect FILE` = the tokens to match)
//!                                                                (tokens are replayed from a recording; `LB_INK_GRAPH=0` or `--trace`: launched one by one)
//!   inkling2-gpu replay --model F --ids ids.txt --line 5 -n 40   the last n prompt tokens one by one, launched and then replayed: the logits must be the same bits
//!   inkling2-gpu read  --model F --ids ids.txt --line 5 --reps 3 the prompt again and again (the first time compiles the kernels); `--times N` = N copies of
//!                                                                it in a row; `--trace`: where the time goes, on both cards
//!   inkling2-gpu agree --model F --text FILE --batch 64          the same text read in full and in half precision: after every batch the difference of the
//!                                                                two predictions (`--text` works in every mode, in place of `--ids`)
use anyhow::{anyhow, bail, Result};
use clap::Parser;
use lb_gguf::GgufSet;
use lb_inkling2::dev::{bank_bytes, plan, trunk_bytes, DevModel, Place};
use lb_inkling2::{tokenizer, Cache, Model, Taps};
use lb_q4_gpu::Gpu;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser)]
struct Args {
    /// check | long | force | run | replay | read | agree
    mode: String,
    #[arg(long)]
    model: PathBuf,
    /// One prompt per line, token ids separated by blanks.
    #[arg(long, required_unless_present = "text")]
    ids: Option<PathBuf>,
    /// A text file as the prompt.
    #[arg(long)]
    text: Option<PathBuf>,
    #[arg(long, default_value_t = 1)]
    line: usize,
    /// Use only the first N prompt tokens.
    #[arg(long)]
    first: Option<usize>,
    #[arg(short, default_value_t = 32)]
    n: usize,
    #[arg(long, default_value_t = 4096)]
    ctx: usize,
    /// Main card, and the card for the expert layers that do not fit (CUDA numbers).
    #[arg(long, default_value_t = 0)]
    card: usize,
    #[arg(long)]
    far: Option<usize>,
    /// Memory the main card may use, in MB.
    #[arg(long, default_value_t = 15000)]
    budget_mb: usize,
    #[arg(long)]
    expect: Option<PathBuf>,
    /// Largest relative difference (L2) `check` accepts in any slot output.
    #[arg(long, default_value_t = 1e-3)]
    tol: f64,
    /// Tokens `check` sends through together.
    #[arg(long, default_value_t = 1)]
    batch: usize,
    /// Print where the card's time goes, for the last token (`run`) or the last time (`read`).
    #[arg(long)]
    trace: bool,
    /// Times `read` reads the prompt.
    #[arg(long, default_value_t = 3)]
    reps: usize,
    /// Copies of the prompt in a row, for a longer one.
    #[arg(long, default_value_t = 1)]
    times: usize,
}

/// Device time by kernel.
fn print_trace(gpu: &Gpu) {
    let mut by: std::collections::BTreeMap<&str, (usize, f64)> = Default::default();
    for r in gpu.trace_take() {
        let e = by.entry(r.name).or_default();
        e.0 += 1;
        e.1 += r.dev_us;
    }
    for (n, (c, s)) in &by {
        println!("  {n:<16} {c:>5} launches {:>9.2} ms", s / 1e3);
    }
    println!("  together {:>28.2} ms", by.values().map(|v| v.1).sum::<f64>() / 1e3);
}

fn open(i: usize) -> Result<Gpu> {
    #[cfg(feature = "cuda")]
    return Gpu::open_cuda(i).map_err(|e| anyhow!(e));
    #[cfg(not(feature = "cuda"))]
    return Gpu::open_wgpu(&format!("discrete:{i}")).map_err(|e| anyhow!(e));
}

fn ids(p: &PathBuf) -> Result<Vec<Vec<u32>>> {
    std::fs::read_to_string(p)?.lines().map(|l| l.split_whitespace().map(|t| Ok(t.parse()?)).collect()).collect()
}

/// The generated ids of line `line` of a `prompt ids | generated ids` file.
fn expected(p: &PathBuf, line: usize) -> Result<Vec<u32>> {
    let text = std::fs::read_to_string(p)?;
    let l = text.lines().nth(line - 1).ok_or_else(|| anyhow!("no line {line}"))?;
    Ok(l.rsplit('|').next().unwrap_or(l).split_whitespace().map(str::parse).collect::<Result<_, _>>()?)
}

fn argmax(v: &[f32]) -> u32 {
    v.iter().enumerate().fold((0, f32::NEG_INFINITY), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0 as u32
}

fn rel(a: &[f32], b: &[f32]) -> f64 {
    let (mut d, mut s) = (0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        d += ((x - y) as f64).powi(2);
        s += (*y as f64).powi(2);
    }
    (d / s.max(1e-30)).sqrt()
}

fn main() -> Result<()> {
    let a = Args::parse();
    let g = GgufSet::open(&a.model).map_err(|e| anyhow!("{e}"))?;
    let m = Model::load(&g)?;
    let mut prompt = match (&a.text, &a.ids) {
        (Some(t), _) => tokenizer::encode(&tokenizer::from_gguf(&g)?, &std::fs::read_to_string(t)?)?,
        (None, Some(p)) => ids(p)?.get(a.line - 1).cloned().ok_or_else(|| anyhow!("no line {}", a.line))?,
        (None, None) => bail!("--ids or --text"),
    };
    prompt = prompt.repeat(a.times.max(1));
    if let Some(n) = a.first {
        prompt.truncate(n);
    }
    let room = (a.budget_mb << 20).checked_sub(trunk_bytes(&m, a.ctx)).ok_or_else(|| anyhow!("the trunk alone needs {} MB", trunk_bytes(&m, a.ctx) >> 20))?;
    let places = plan(&m, room, if a.far.is_some() { Place::Far } else { Place::Host });
    let away: Vec<usize> = (0..places.len()).filter(|&i| places[i] != Place::Home).collect();
    eprintln!("trunk and caches {} MB, experts {} MB, layers with experts off the main card: {away:?}", trunk_bytes(&m, a.ctx) >> 20, bank_bytes(&m).iter().sum::<usize>() >> 20);
    let t = Instant::now();
    let dm = DevModel::new(&m, open(a.card)?, a.far.map(open).transpose()?, a.ctx, &|i| places[i]).map_err(|e| anyhow!(e))?;
    let mut cache = dm.cache();
    dm.sync().map_err(|e| anyhow!(e))?;
    eprintln!("on the card after {:.1} s", t.elapsed().as_secs_f64());
    match a.mode.as_str() {
        "check" => {
            let mut cpu = Cache::new(&m.cfg);
            let (mut bad, mut same) = (0usize, 0usize);
            let mut worst = (0f64, 0usize, 0usize);
            for (p, part) in prompt.chunks(a.batch).enumerate() {
                let mut taps = Taps::new();
                let want = m.forward(part, &mut cpu, Some(&mut taps))?;
                let mut first: Option<(usize, f64)> = None;
                let mut w = (0f64, 0usize);
                let mut f = |slot: usize, v: &[f32]| {
                    let r = rel(v, &taps[&format!("l_out-{slot}")]);
                    if !(r <= w.0) {
                        w = (r, slot);
                    }
                    if !(r <= a.tol) && first.is_none() {
                        first = Some((slot, r));
                    }
                };
                let got = dm.batch(part, &mut cache, true, Some(&mut f)).map_err(|e| anyhow!(e))?.ok_or_else(|| anyhow!("no logits"))?;
                let lr = rel(&got, &want);
                let ok = argmax(&got) == argmax(&want);
                same += ok as usize;
                bad += first.is_some() as usize;
                if !(w.0 <= worst.0) {
                    worst = (w.0, w.1, p);
                }
                println!("batch {p} of {} tokens: worst slot {} rel {:.2e}, logits rel {lr:.2e}, top token {}{}", part.len(), w.1, w.0, if ok { "same" } else { "DIFFERENT" }, first.map_or(String::new(), |(s, r)| format!(", first over the limit: slot {s} at {r:.2e}")));
            }
            println!("RESULT: {} batches, top token the same on {same}, {bad} over {:.0e}; worst {:.2e} (slot {}, batch {})", prompt.len().div_ceil(a.batch), a.tol, worst.0, worst.1, worst.2);
            if bad > 0 || same < prompt.len().div_ceil(a.batch) {
                bail!("the card and the CPU reference differ");
            }
        }
        "force" => {
            let want = expected(a.expect.as_ref().ok_or_else(|| anyhow!("--expect is required"))?, a.line)?;
            let (mut same, mut gaps) = (0usize, Vec::new());
            let all: Vec<u32> = prompt.iter().chain(&want).copied().collect();
            for (i, &id) in all[..all.len() - 1].iter().enumerate() {
                let ask = i + 1 >= prompt.len();
                if let Some(lg) = dm.forward(&[id], &mut cache, ask).map_err(|e| anyhow!(e))? {
                    let (t, w) = (argmax(&lg), all[i + 1]);
                    if t == w {
                        same += 1;
                    } else {
                        gaps.push(format!("{}: {:.3}", i + 1 - prompt.len(), lg[t as usize] - lg[w as usize]));
                    }
                }
            }
            println!("RESULT: top token equals the reference on {same} of {} (where not: position, and how far the reference's token is behind in logit: {})", want.len(), gaps.join(", "));
        }
        "long" => {
            let mut cpu = Cache::new(&m.cfg);
            let t = Instant::now();
            let want = m.forward(&prompt, &mut cpu, None)?;
            eprintln!("CPU reference: {:.1} s", t.elapsed().as_secs_f64());
            let t = Instant::now();
            let got = dm.forward(&prompt, &mut cache, true).map_err(|e| anyhow!(e))?.ok_or_else(|| anyhow!("no logits"))?;
            let r = rel(&got, &want);
            println!("RESULT: {} tokens in {:.1} s, last logits rel {r:.2e}, top token {}", prompt.len(), t.elapsed().as_secs_f64(), if argmax(&got) == argmax(&want) { "same" } else { "DIFFERENT" });
            if !(r <= a.tol) {
                bail!("over the limit {:.0e}", a.tol);
            }
        }
        "without" => {
            let all = dm.without(&mut cache, "", 40).map_err(|e| anyhow!(e))?;
            println!("a token: {all:.2} ms on the main card");
            for n in ["mix", "control", "norm", "proj", "sink+taps", "kv", "q", "attend", "out", "conv", "router", "route", "experts", "head", ""] {
                let ms = dm.without(&mut cache, n, 40).map_err(|e| anyhow!(e))?;
                println!("  {:<10} {:6.2} ms", if n.is_empty() { "(again)" } else { n }, all - ms);
            }
        }
        "replay" => {
            let (head, tail) = prompt.split_at(prompt.len().checked_sub(a.n).ok_or_else(|| anyhow!("fewer than {} prompt tokens", a.n))?);
            let mut said: Vec<Vec<Vec<f32>>> = Vec::new();
            for replayed in [false, true] {
                dm.reset(&mut cache);
                if replayed {
                    let t = Instant::now();
                    if !dm.record(&mut cache).map_err(|e| anyhow!(e))? {
                        bail!("this card cannot record");
                    }
                    println!("recorded in {:.2} s", t.elapsed().as_secs_f64());
                }
                if !head.is_empty() {
                    dm.forward(head, &mut cache, false).map_err(|e| anyhow!(e))?;
                }
                let one = |id: &u32, cache: &mut _| dm.forward(&[*id], cache, true).map_err(|e| anyhow!(e))?.ok_or_else(|| anyhow!("no logits"));
                // the first token compiles kernels
                let mut all = vec![one(&tail[0], &mut cache)?];
                let t = Instant::now();
                for id in &tail[1..] {
                    all.push(one(id, &mut cache)?);
                }
                println!("{}: {} tokens at {:.1} tok/s", if replayed { "replayed" } else { "launched" }, all.len() - 1, (all.len() - 1) as f64 / t.elapsed().as_secs_f64());
                said.push(all);
            }
            let same = said[0].iter().zip(&said[1]).filter(|(x, y)| x == y).count();
            let worst = said[0].iter().zip(&said[1]).map(|(x, y)| rel(y, x)).fold(0f64, f64::max);
            println!("RESULT: {} tokens after {} read, logits the same bit for bit on {same}, largest relative difference {worst:.1e}", a.n, head.len());
            if !(worst <= 1e-5) {
                bail!("a replayed token differs from a launched one");
            }
        }
        "run" => {
            if !a.trace && std::env::var("LB_INK_GRAPH").map_or(true, |v| v.trim() != "0") {
                dm.record(&mut cache).map_err(|e| anyhow!(e))?;
            }
            let t = Instant::now();
            let mut lg = dm.forward(&prompt, &mut cache, true).map_err(|e| anyhow!(e))?.ok_or_else(|| anyhow!("no logits"))?;
            let tp = t.elapsed().as_secs_f64();
            let mut out = vec![argmax(&lg)];
            dm.clock.iter().for_each(|c| c.set(0.0));
            let t = Instant::now();
            while out.len() < a.n {
                if a.trace && out.len() + 1 == a.n {
                    dm.gpu().trace_start(true);
                }
                lg = dm.forward(&[out[out.len() - 1]], &mut cache, true).map_err(|e| anyhow!(e))?.ok_or_else(|| anyhow!("no logits"))?;
                out.push(argmax(&lg));
            }
            let td = t.elapsed().as_secs_f64();
            let n1 = (out.len() - 1) as f64;
            println!("ms a token: {:.2} in all, waiting for the main card before the trips {:.2}, on the second card {:.2}, waiting for the logits {:.2}, softcap {:.2}", 1e3 * td / n1, 1e3 * dm.clock[0].get() / n1, 1e3 * dm.clock[1].get() / n1, 1e3 * dm.clock[2].get() / n1, 1e3 * dm.clock[3].get() / n1);
            if a.trace {
                print_trace(dm.gpu());
            }
            println!("{}", out.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(" "));
            println!("prompt {} tokens at {:.1} tok/s, {} new tokens at {:.1} tok/s", prompt.len(), prompt.len() as f64 / tp, out.len() - 1, (out.len() - 1) as f64 / td);
            if let Some(p) = &a.expect {
                let want = expected(p, a.line)?;
                let n = want.len().min(out.len());
                let same = want.iter().zip(&out).take_while(|(x, y)| x == y).count();
                println!("first {same} of {n} compared tokens match the reference");
            }
        }
        "read" => {
            for r in 0..a.reps {
                let last = a.trace && r + 1 == a.reps;
                dm.reset(&mut cache);
                dm.sync().map_err(|e| anyhow!(e))?;
                if last {
                    dm.cards().iter().for_each(|g| g.trace_start(true));
                }
                let t = Instant::now();
                let lg = dm.forward(&prompt, &mut cache, true).map_err(|e| anyhow!(e))?.ok_or_else(|| anyhow!("no logits"))?;
                let s = t.elapsed().as_secs_f64();
                println!("time {}: {} tokens in {s:.2} s, {:.1} tok/s, next token {}", r + 1, prompt.len(), prompt.len() as f64 / s, argmax(&lg));
                if last {
                    for (i, g) in dm.cards().iter().enumerate() {
                        println!("card {i}:");
                        print_trace(g);
                    }
                }
            }
        }
        "agree" => {
            let one = |part: &[u32], cache: &mut _| dm.forward(part, cache, true).map_err(|e| anyhow!(e))?.ok_or_else(|| anyhow!("no logits"));
            let mut read = |attention: bool, experts: bool| -> Result<Vec<Vec<f32>>> {
                if !dm.read_in_half(attention, experts) {
                    bail!("a card here has no fast half precision");
                }
                dm.reset(&mut cache);
                prompt.chunks(a.batch).map(|p| one(p, &mut cache)).collect()
            };
            let logp = |v: &[f32]| -> Vec<f64> {
                let m = v.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
                let z = v.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln();
                v.iter().map(|&x| x as f64 - m - z).collect()
            };
            let full = read(false, false)?;
            for (name, attention, experts) in [("attention and experts", true, true), ("attention", true, false), ("experts", false, true)] {
                let half = read(attention, experts)?;
                let (mut same, mut kls, mut rels) = (0usize, Vec::new(), Vec::new());
                for (i, (f, h)) in full.iter().zip(&half).enumerate() {
                    let (p, q) = (logp(f), logp(h));
                    let (x, y) = (argmax(f) as usize, argmax(h) as usize);
                    kls.push((p.iter().zip(&q).map(|(a, b)| a.exp() * (a - b)).sum::<f64>(), i));
                    rels.push(rel(h, f));
                    same += (x == y) as usize;
                    if a.trace || x != y {
                        println!("  after {:>5} tokens: KL {:.1e}, logits rel {:.1e}; full takes {x} ({:.3}, the other's {:.3}), half takes {y} ({:.3}, {:.3})", ((i + 1) * a.batch).min(prompt.len()), kls[i].0, rels[i], p[x].exp(), p[y].exp(), q[y].exp(), q[x].exp());
                    }
                }
                kls.sort_by(|a, b| a.0.total_cmp(&b.0));
                rels.sort_by(f64::total_cmp);
                let n = kls.len();
                let mean = kls.iter().map(|k| k.0).sum::<f64>() / n as f64;
                println!("RESULT, {name} in half: {n} places in {} tokens, same top token at {same}; KL divergence mean {mean:.1e}, median {:.1e}, largest {:.1e} (after {}); logits rel median {:.1e}, largest {:.1e}", prompt.len(), kls[n / 2].0, kls[n - 1].0, (kls[n - 1].1 + 1) * a.batch, rels[n / 2], rels[n - 1]);
            }
        }
        o => bail!("mode {o}: check, long, force, run, replay, read or agree"),
    }
    Ok(())
}

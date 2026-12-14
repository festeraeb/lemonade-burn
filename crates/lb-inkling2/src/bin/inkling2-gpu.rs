//! Runs Inkling-2-Mini on a card and checks it against the CPU reference in this crate.
//!   inkling2-gpu check --model F --ids ids.txt --line 1          per-slot and logits difference, token by token
//!   inkling2-gpu force --model F --ids ids.txt --line 1 --expect greedy.txt   feed the reference's own tokens, count equal top tokens
//!   inkling2-gpu long  --model F --ids ids.txt --line 5          whole prompt on both, CPU in one batch; compares the last logits
//!   inkling2-gpu run   --model F --ids ids.txt --line 1 -n 64    greedy tokens and their speed (`--expect FILE` = the tokens to match)
use anyhow::{anyhow, bail, Result};
use clap::Parser;
use lb_gguf::GgufSet;
use lb_inkling2::dev::{bank_bytes, plan, trunk_bytes, DevModel, Place};
use lb_inkling2::{Cache, Model, Taps};
use lb_q4_gpu::Gpu;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser)]
struct Args {
    /// check | long | force | run
    mode: String,
    #[arg(long)]
    model: PathBuf,
    /// One prompt per line, token ids separated by blanks.
    #[arg(long)]
    ids: PathBuf,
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
    /// Print where the card's time goes for the last token.
    #[arg(long)]
    trace: bool,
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
    let mut prompt = ids(&a.ids)?.get(a.line - 1).cloned().ok_or_else(|| anyhow!("no line {}", a.line))?;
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
            for (p, &id) in prompt.iter().enumerate() {
                let mut taps = Taps::new();
                let want = m.forward(&[id], &mut cpu, Some(&mut taps))?;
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
                let got = dm.step_taps(id, &mut cache, true, Some(&mut f)).map_err(|e| anyhow!(e))?.ok_or_else(|| anyhow!("no logits"))?;
                let lr = rel(&got, &want);
                let ok = argmax(&got) == argmax(&want);
                same += ok as usize;
                bad += first.is_some() as usize;
                if !(w.0 <= worst.0) {
                    worst = (w.0, w.1, p);
                }
                println!("token {p}: worst slot {} rel {:.2e}, logits rel {lr:.2e}, top token {}{}", w.1, w.0, if ok { "same" } else { "DIFFERENT" }, first.map_or(String::new(), |(s, r)| format!(", first over the limit: slot {s} at {r:.2e}")));
            }
            println!("RESULT: {} tokens, top token the same on {same}, {bad} over {:.0e}; worst {:.2e} (slot {}, token {})", prompt.len(), a.tol, worst.0, worst.1, worst.2);
            if bad > 0 || same < prompt.len() {
                bail!("the card and the CPU reference differ");
            }
        }
        "force" => {
            let want = expected(a.expect.as_ref().ok_or_else(|| anyhow!("--expect is required"))?, a.line)?;
            let (mut same, mut gaps) = (0usize, Vec::new());
            let all: Vec<u32> = prompt.iter().chain(&want).copied().collect();
            for (i, &id) in all[..all.len() - 1].iter().enumerate() {
                let ask = i + 1 >= prompt.len();
                if let Some(lg) = dm.step(id, &mut cache, ask).map_err(|e| anyhow!(e))? {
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
            let mut got = Vec::new();
            for (i, &id) in prompt.iter().enumerate() {
                if let Some(v) = dm.step(id, &mut cache, i + 1 == prompt.len()).map_err(|e| anyhow!(e))? {
                    got = v;
                }
            }
            let r = rel(&got, &want);
            println!("RESULT: {} tokens in {:.1} s, last logits rel {r:.2e}, top token {}", prompt.len(), t.elapsed().as_secs_f64(), if argmax(&got) == argmax(&want) { "same" } else { "DIFFERENT" });
            if !(r <= a.tol) {
                bail!("over the limit {:.0e}", a.tol);
            }
        }
        "run" => {
            let t = Instant::now();
            let mut lg = Vec::new();
            for (i, &id) in prompt.iter().enumerate() {
                if let Some(v) = dm.step(id, &mut cache, i + 1 == prompt.len()).map_err(|e| anyhow!(e))? {
                    lg = v;
                }
            }
            let tp = t.elapsed().as_secs_f64();
            let mut out = vec![argmax(&lg)];
            let t = Instant::now();
            while out.len() < a.n {
                if a.trace && out.len() + 1 == a.n {
                    dm.gpu().trace_start(true);
                }
                lg = dm.step(out[out.len() - 1], &mut cache, true).map_err(|e| anyhow!(e))?.ok_or_else(|| anyhow!("no logits"))?;
                out.push(argmax(&lg));
            }
            let td = t.elapsed().as_secs_f64();
            if a.trace {
                let mut by: std::collections::BTreeMap<&str, (usize, f64)> = Default::default();
                for r in dm.gpu().trace_take() {
                    let e = by.entry(r.name).or_default();
                    e.0 += 1;
                    e.1 += r.dev_us;
                }
                for (n, (c, s)) in by {
                    println!("  {n:<14} {c:>5} launches {:>8.2} ms", s / 1e3);
                }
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
        o => bail!("mode {o}: check, long, force or run"),
    }
    Ok(())
}

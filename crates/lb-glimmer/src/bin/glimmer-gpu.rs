//! glimmer-gpu: the card path (`dev.rs`) against the CPU crate and llama.cpp's tokens, and its speed.
//!
//! - `steps`: every layer on a card by itself, fed the CPU crate's own input: every step's output compared (relative L2 over the whole
//!   prompt), the worst layer printed. Gate `--max`.
//! - `greedy`: tokens written from the prompts of `--ref-dir` (`ids.txt`, `greedy.jsonl`) against llama.cpp's. A different token counts as a
//!   near tie only where our top two are closer than `--margin`.
//! - `cpu-ref`: the CPU crate's whole pass over a prompt, kept in `--out`: every layer's rows and the logits of the last `--keep` tokens (slow).
//! - `vs-ref`: the cards against that.
//! - `flash`: the draft model's steps on the card against `flash.rs`, how many of its words are what the model writes, and what they cost.
//! - `passes`: the same text with its last tokens given one at a time and several at a time, as a reply is written without and with drafts: the
//!   scores after each token compared, and every place where the best token is another one, with how close the two best stand there. The layers
//!   take turns on one card, so a card that holds a part of the model is enough.
//! - `bench`: reading and writing speed at `--tokens`, memory of each card; `--trace`: time a kind of kernel.
//!
//! The CPU side runs without ggml's activation rounding (`LB_INK_ACT_EMU=0` is set here) and with f16 keys and values, as the cards have.

use anyhow::{anyhow, bail, Context, Result};
use clap::{Args as ClapArgs, Parser, Subcommand};
use lb_gguf::GgufSet;
use lb_glimmer::dev::{self, Pipe, Plan, Stage, Want};
use lb_glimmer::flash::{self, Flash};
use lb_glimmer::math::{sigmoid, silu};
use lb_glimmer::model::argmax;
use lb_glimmer::{tap, text, Cache, Model, Taps};
use lb_q4_gpu::Gpu;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser)]
#[command(about = "Muse Glimmer on CUDA cards: proof and speed")]
struct Cli {
    #[arg(long, global = true, default_value = "")]
    model: String,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(ClapArgs, Clone)]
struct Cards {
    /// CUDA cards in stage order, numbers inside CUDA_VISIBLE_DEVICES
    #[arg(long, value_delimiter = ',', default_value = "0,1")]
    cards: Vec<usize>,
    /// layers a card; default: by the memory free and `--speed`
    #[arg(long, value_delimiter = ',')]
    split: Vec<usize>,
    /// how fast each card is, for the default split
    #[arg(long, value_delimiter = ',')]
    speed: Vec<f64>,
    #[arg(long, default_value_t = 16384)]
    ctx: usize,
    #[arg(long, default_value_t = dev::BATCH)]
    batch: usize,
    /// read prompts with half-precision products
    #[arg(long)]
    half: bool,
    /// the same for one to four tokens at a time
    #[arg(long)]
    half_write: bool,
}

#[derive(ClapArgs, Clone)]
struct Prompt {
    /// token ids, a prompt a line
    #[arg(long)]
    ids: Option<PathBuf>,
    /// which line (from 1)
    #[arg(long, default_value_t = 1)]
    prompt: usize,
    /// a text file instead: its first `--take` tokens
    #[arg(long)]
    text: Option<PathBuf>,
    #[arg(long, default_value_t = 2304)]
    take: usize,
}

#[derive(Subcommand)]
enum Cmd {
    Steps {
        #[command(flatten)]
        p: Prompt,
        #[arg(long, default_value_t = 0)]
        card: usize,
        /// first and last layer
        #[arg(long, value_delimiter = ',', default_values_t = [0, 51])]
        layers: Vec<usize>,
        #[arg(long, default_value_t = 1e-4)]
        max: f64,
        #[arg(long)]
        half: bool,
        /// the products for one to four tokens (`--take 4`) in half precision
        #[arg(long)]
        half_write: bool,
        #[arg(long, default_value_t = dev::BATCH)]
        batch: usize,
    },
    Greedy {
        #[command(flatten)]
        c: Cards,
        #[arg(long)]
        ref_dir: PathBuf,
        #[arg(long, default_value_t = 24)]
        n: usize,
        #[arg(long, default_value_t = 1e-2)]
        margin: f32,
    },
    CpuRef {
        #[command(flatten)]
        p: Prompt,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value_t = 32)]
        keep: usize,
        /// greedy tokens to write after the prompt
        #[arg(long, default_value_t = 4)]
        n: usize,
        /// only the first layers (no logits then)
        #[arg(long)]
        layers: Option<usize>,
    },
    VsRef {
        #[command(flatten)]
        c: Cards,
        #[arg(long)]
        out: PathBuf,
    },
    Flash {
        #[command(flatten)]
        c: Cards,
        #[command(flatten)]
        p: Prompt,
        /// the draft model's file
        #[arg(long)]
        draft: PathBuf,
        /// prompts and what the model writes after them (`greedy.jsonl`)
        #[arg(long)]
        ref_dir: PathBuf,
        /// words a block
        #[arg(long, default_value_t = 3)]
        n: usize,
        #[arg(long, default_value_t = 2e-2)]
        max: f64,
        /// leave out the steps against the processor
        #[arg(long)]
        quick: bool,
    },
    Passes {
        #[command(flatten)]
        p: Prompt,
        #[arg(long, default_value_t = 0)]
        card: usize,
        /// so many tokens are the prompt
        #[arg(long)]
        first: usize,
        /// tokens a pass after it; `4+1+2` takes turns, `512/4` reads the prompt in pieces of 512 instead of 64. The others are compared with
        /// the first of these
        #[arg(long, value_delimiter = ',', default_value = "1,4")]
        sizes: Vec<String>,
        /// show the places where the two best are closer than this (and those where the text goes on with another token than the best)
        #[arg(long, default_value_t = 0.03)]
        near: f32,
        /// layers on the card at a time
        #[arg(long, default_value_t = 26)]
        layers: usize,
        /// the CPU crate's scores for the same text (`cpu-ref`, with `--keep` one more than the tokens after the prompt)
        #[arg(long)]
        out: Option<PathBuf>,
        /// largest relative distance of the scores after a token
        #[arg(long, default_value_t = 1e-2)]
        max: f64,
    },
    Bench {
        #[command(flatten)]
        c: Cards,
        #[command(flatten)]
        p: Prompt,
        #[arg(long, default_value_t = 64)]
        write: usize,
        #[arg(long)]
        trace: bool,
    },
}

fn e<T>(r: std::result::Result<T, String>) -> Result<T> {
    r.map_err(|e| anyhow!(e))
}

fn rel(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (mut n, mut d) = (0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        n += ((*x - *y) as f64).powi(2);
        d += (*y as f64).powi(2);
    }
    (n / d.max(1e-300)).sqrt()
}

fn ids_of(g: &GgufSet, p: &Prompt) -> Result<Vec<u32>> {
    if let Some(t) = &p.text {
        let tok = text::tokenizer(g)?;
        let mut v = text::encode(&tok, &std::fs::read_to_string(t)?)?;
        if v.len() < p.take {
            bail!("{} has {} tokens, {} wanted", t.display(), v.len(), p.take);
        }
        v.truncate(p.take);
        return Ok(v);
    }
    let f = p.ids.as_ref().context("--ids or --text")?;
    let s = std::fs::read_to_string(f)?;
    let l = s.lines().nth(p.prompt.saturating_sub(1)).context("no such line")?;
    l.split_whitespace().map(|v| v.parse().map_err(|e| anyhow!("{v}: {e}"))).collect()
}

fn pipe<'m, 'a>(m: &'m Model<'a>, c: &Cards) -> Result<Pipe<'m, 'a>> {
    pipe_with(m, c, None)
}

fn pipe_with<'m, 'a>(m: &'m Model<'a>, c: &Cards, flash: Option<&'m Flash<'m>>) -> Result<Pipe<'m, 'a>> {
    let gpus = c.cards.iter().map(|&i| e(Gpu::open_cuda(i))).collect::<Result<Vec<_>>>()?;
    let free: Vec<usize> = gpus.iter().map(|g| g.free_memory().map_or(0, |f| f.0)).collect();
    let speed = if c.speed.len() == gpus.len() { c.speed.clone() } else { vec![1.0; gpus.len()] };
    let split = if c.split.is_empty() { dev::split_by(m, &free, &speed, c.ctx, c.batch, flash).ok_or_else(|| anyhow!("the model does not fit: {free:?} bytes free"))? } else { c.split.clone() };
    let t = Instant::now();
    let p = e(Pipe::new(m, gpus, Plan { n_ctx: c.ctx, batch: c.batch, split: split.clone(), half: c.half, half_write: c.half_write }, flash))?;
    println!("loaded: layers {split:?}, context {}, batch {}, half read {} write {} in {:.1} s", c.ctx, c.batch, c.half, c.half_write, t.elapsed().as_secs_f64());
    for (i, s) in p.stages.iter().enumerate() {
        let (f, all) = s.gpu().free_memory().unwrap_or((0, 0));
        println!("  card {i}: layers {:?}, {} MiB of {} used, {} MiB counted", s.range, (free[i].max(f) - f) >> 20, all >> 20, dev::stage_bytes(m, s.range.clone(), i + 1 == p.stages.len(), c.batch, c.ctx, flash) >> 20);
    }
    Ok(p)
}

fn f32s(p: &std::path::Path) -> Result<Vec<f32>> {
    Ok(std::fs::read(p).with_context(|| p.display().to_string())?.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
}

fn put(p: PathBuf, v: &[f32]) -> Result<()> {
    std::fs::write(&p, v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).with_context(|| p.display().to_string())
}

/// `gated` and `swiglu` have no tap of their own size on both sides; everything the card shows is looked up by llama.cpp's name.
fn steps(m: &Model<'_>, ids: &[u32], card: usize, (first, last): (usize, usize), max: f64, half: bool, half_write: bool, batch: usize) -> Result<bool> {
    let gpu = e(Gpu::open_cuda(card))?;
    let half = gpu.set_half_read(half);
    let mut gpu = Some(gpu);
    let n = ids.len();
    let ep = m.cfg.n_embd;
    let mut x = m.embd_norm(&m.embed(ids));
    let mut cache = Cache::new(m.cfg.n_layer);
    let pos: Vec<usize> = (0..n).collect();
    cache.pos = pos.clone();
    let mut worst: BTreeMap<&'static str, (f64, usize)> = BTreeMap::new();
    let mut peak = 0f32;
    println!("{n} tokens in batches of {batch}, layers {first}..={last}, half {half}");
    for il in 0..=last {
        let mut taps = Taps::new();
        let t = Instant::now();
        let y = m.layer(il, &x, &pos, &mut cache, &mut Some(&mut taps));
        let cpu = t.elapsed().as_secs_f64();
        if il >= first {
            let s = e(Stage::new(m, gpu.take().expect("card"), il..il + 1, false, n.max(512), batch, half_write, None))?;
            let t = Instant::now();
            let mut got: BTreeMap<&'static str, Vec<f32>> = BTreeMap::new();
            for a in (0..n).step_by(batch) {
                let b = (a + batch).min(n);
                let mut f = |name: &'static str, _: usize, v: Vec<f32>| got.entry(name).or_default().extend(v);
                e(s.run((x[a * ep..b * ep].to_vec(), Vec::new()), a, Want::Nothing, &mut Some(&mut f)))?;
            }
            let dt = t.elapsed().as_secs_f64();
            let mut line = String::new();
            for (name, v) in &got {
                let want = taps.get(&tap::key(name, il)).ok_or_else(|| anyhow!("the CPU crate has no tap {name}"))?;
                let d = rel(v, want);
                let w = worst.entry(name).or_insert((0.0, il));
                if !(d <= w.0) {
                    *w = (d, il);
                }
                if *name == tap::L_OUT || !(d <= max) {
                    line += &format!(" {name} {d:.1e}");
                }
            }
            let sw = &taps[&tap::key(tap::FFN_SWIGLU, il)];
            let p = sw.iter().fold(0f32, |a, v| a.max(v.abs()));
            peak = peak.max(p);
            println!("layer {il}: cpu {cpu:.1} s, card {dt:.2} s with every step read back; largest |silu(gate) * up| {p:.0};{line}");
            gpu = Some(s.into_gpu());
        }
        x = y;
    }
    let mut ok = true;
    for (name, (d, il)) in &worst {
        println!("{} {name:<16} worst {d:.2e} at layer {il}", if d <= &max { "ok  " } else { ok = false; "FAIL" });
    }
    println!("largest |silu(gate) * up| of all layers: {peak:.0} (f16 ends at 65504)");
    // the two steps the card does inside other kernels
    let _ = (sigmoid(0.0), silu(0.0));
    Ok(ok)
}

fn list(v: &serde_json::Value) -> Vec<u32> {
    v.as_array().map(|a| a.iter().filter_map(|x| x.as_u64()).map(|x| x as u32).collect()).unwrap_or_default()
}

fn written(dir: &std::path::Path) -> Result<Vec<serde_json::Value>> {
    Ok(std::fs::read_to_string(dir.join("greedy.jsonl"))?.lines().map(serde_json::from_str).collect::<std::result::Result<_, _>>()?)
}

/// `long`: the text the steps are compared after, its last token the known one of the block.
fn drafts(m: &Model<'_>, c: &Cards, draft: &std::path::Path, dir: &std::path::Path, long: Option<&[u32]>, n: usize, max: f64) -> Result<bool> {
    let g = GgufSet::open(draft).map_err(|e| anyhow!("{}: {e}", draft.display()))?;
    let f = Flash::load(&g, &m.cfg)?;
    let mut p = pipe_with(m, c, Some(&f))?;
    let ep = m.cfg.n_embd;
    let mut ok = true;
    if let Some((known, before)) = long.and_then(|l| l.split_last()) {
        let mut cache = flash::Cache::new(&f.cfg);
        let mut worst = 0f64;
        let t = Instant::now();
        for b in before.chunks(c.batch) {
            e(p.read_by(c.batch, b, Want::Nothing))?;
            // both sides go on from what the cards' layers had as input
            let (feats, got) = e(p.draft_input(b.len()))?;
            let ctx = f.context(&feats, b.len());
            worst = worst.max(rel(&got, &ctx));
            f.inject(&ctx, &mut cache);
        }
        println!("the context's rows, {} tokens: {worst:.1e} apart ({:.0} s with the processor's side)", before.len(), t.elapsed().as_secs_f64());
        ok &= worst <= max;
        // the same a few tokens at a time, as a reply is written; then back
        for n in [1, 2, 3, 4, 5, 16] {
            e(p.read_by(c.batch, &before[..n], Want::Each))?;
            let (feats, got) = e(p.draft_input(n))?;
            let d = rel(&got, &f.context(&feats, n));
            let peak = feats.iter().fold(0f32, |a, v| a.max(v.abs()));
            println!("the context's rows of a pass of {n}: {d:.1e} apart, the largest number a layer had as input {peak:.0}");
            ok &= d <= max;
            p.truncate(before.len());
        }
        for n in [1, 3, 7, f.cfg.block.min(dev::LONG) - 1] {
            let mut steps: Vec<(&'static str, usize, Vec<f32>)> = Vec::new();
            let got = e(p.draft_seen(*known, n, Some(&mut |name, il, v| steps.push((name, il, v)))))?;
            let mut i = 0;
            let mut line = String::new();
            let mut worst = 0f64;
            let rows = f.block(f.block_rows(m, *known, n), &cache, &mut |name, il, v| {
                let d = if (steps[i].0, steps[i].1) == (name, il) { rel(&steps[i].2, v) } else { f64::INFINITY };
                worst = worst.max(d);
                line += &format!(" {il}.{name} {d:.1e}");
                i += 1;
            });
            let want = f.select(*known, &rows[ep..], &lb_inkling2::mm(m.output, &rows[ep..], n));
            let words = |v: &[(u32, f32)]| v.iter().map(|w| format!("{} {:.3}", w.0, w.1)).collect::<Vec<_>>().join(", ");
            let same = got.iter().zip(&want).filter(|(a, b)| a.0 == b.0).count();
            println!("block of 1 + {n}: worst step {worst:.1e}, {same} of {n} words the same\n  card {}\n  CPU  {}\n  {line}", words(&got), words(&want));
            ok &= worst <= max && same == n;
        }
    }
    // the kernels are built at first use
    p.truncate(0);
    let want = written(dir)?;
    let (mut all, mut places, mut said) = (0usize, 0usize, 0f64);
    let mut by = vec![0usize; n + 1];
    for w in &want {
        let (ids, gen) = (list(&w["ids"]), list(&w["gen"]));
        // the prompt in one piece and in the pieces two cards share, and the processor's side on what the layers had as input
        p.truncate(0);
        e(p.read_by(c.batch, &ids, Want::Nothing))?;
        let (feats, got) = e(p.draft_input(ids.len().min(c.batch)))?;
        let one = e(p.draft(gen[0], 7))?;
        if ids.len() <= c.batch {
            let mut cache = flash::Cache::new(&f.cfg);
            let ctx = f.context(&feats, ids.len());
            f.inject(&ctx, &mut cache);
            let rows = f.block(f.block_rows(m, gen[0], 7), &cache, &mut |_, _, _| {});
            let cpu = f.select(gen[0], &rows[ep..], &lb_inkling2::mm(m.output, &rows[ep..], 7));
            let peak = feats.iter().fold(0f32, |a, v| a.max(v.abs()));
            println!("prompt {} of {} tokens: context rows {:.1e} apart, largest input {peak:.0}\n  written  {:?}\n  CPU      {:?}", w["prompt"], ids.len(), rel(&got, &ctx), &gen[..8], cpu.iter().map(|x| x.0).collect::<Vec<_>>());
        }
        p.truncate(0);
        e(p.read(&ids, Want::Nothing))?;
        let two = e(p.draft(gen[0], 7))?;
        println!("  1 piece  {:?}\n  {} pieces {:?}", one.iter().map(|x| x.0).collect::<Vec<_>>(), ids.len().div_ceil(64), two.iter().map(|x| x.0).collect::<Vec<_>>());
        let mut line = Vec::new();
        for i in 0..gen.len().saturating_sub(n) {
            let d = e(p.draft(gen[i], n))?;
            let right = d.iter().zip(&gen[i + 1..]).take_while(|(a, b)| a.0 == **b).count();
            by[right] += 1;
            (all, places, said) = (all + right, places + 1, said + d.iter().scan(1f64, |a, w| { *a *= w.1 as f64; Some(*a) }).sum::<f64>());
            line.push(right.to_string());
            e(p.read(&gen[i..i + 1], Want::Nothing))?;
        }
        println!("prompt {}: right in a row at each place: {}", w["prompt"], line.join(" "));
    }
    println!("{all} words right at {places} places, {n} drafted each: {:.2} tokens a pass; the model said {:.2}; places by words right {by:?}", 1.0 + all as f64 / places as f64, 1.0 + said / places as f64);
    // what they cost, after a text of some length
    let ids = vec![m.cfg.bos; 1000];
    p.truncate(0);
    e(p.read(&ids, Want::Nothing))?;
    for n in [1usize, 2, 3, 4, 5, 7, 15] {
        let mut ms = [0f64; 2];
        for i in 0..12 {
            let t = Instant::now();
            e(p.draft(ids[0], n))?;
            let d = t.elapsed().as_secs_f64();
            let t = Instant::now();
            e(p.read(&ids[..n + 1], Want::Each))?;
            let r = t.elapsed().as_secs_f64();
            p.truncate(ids.len());
            if i >= 2 {
                ms[0] += d * 100.0;
                ms[1] += r * 100.0;
            }
        }
        println!("{n} words drafted in {:.1} ms, checked in {:.1} ms", ms[0], ms[1]);
    }
    // which kernels that is: a draft by itself, then a pass over its words with what the draft model takes down of it
    for (what, pass) in [("draft of n words", false), ("pass over n + 1 tokens", true)] {
        p.stages.iter().for_each(|s| s.gpu().trace_start(true));
        for _ in 0..8 {
            if pass {
                e(p.read(&ids[..n + 1], Want::Each))?;
                p.truncate(ids.len());
            } else {
                e(p.draft(ids[0], n))?;
            }
        }
        show_trace(&p, 8, what);
    }
    Ok(ok)
}

fn greedy(m: &Model<'_>, c: &Cards, dir: &std::path::Path, n: usize, margin: f32) -> Result<bool> {
    let want = written(dir)?;
    let mut p = pipe(m, c)?;
    let (mut same, mut all, mut ties, mut other) = (0, 0, 0, 0);
    for w in &want {
        let (ids, gen) = (list(&w["ids"]), list(&w["gen"]));
        p.truncate(0);
        let mut l = e(p.read(&ids, Want::Last))?;
        let mut line = Vec::new();
        for (i, &g) in gen.iter().take(n).enumerate() {
            let a = argmax(&l) as u32;
            all += 1;
            if a == g {
                same += 1;
            } else {
                let gap = l[a as usize] - l[g as usize];
                ties += usize::from(gap < margin);
                line.push(format!("token {i}: ours {a}, llama.cpp {g}, {gap:.4} apart"));
            }
            // go on with llama.cpp's token, so that every place is compared with the same text before it
            l = e(p.read(&[g], Want::Last))?;
            // the same place once more, with the card picking the token itself: what the server asks for
            p.truncate(p.len() - 1);
            let b = e(p.read(&[g], Want::Best))?[0] as u32;
            if b != argmax(&l) as u32 {
                other += 1;
                line.push(format!("after token {i}: the card itself picks {b}, its logits say {}", argmax(&l)));
            }
        }
        println!("prompt {} ({} tokens): {}", w["prompt"], ids.len(), if line.is_empty() { "all the same".into() } else { line.join("; ") });
    }
    println!("greedy: {same} of {all} tokens as llama.cpp, {ties} of the others are near ties (closer than {margin}); the card's own pick differs from its logits at {other} places");
    Ok(same + ties == all && other == 0)
}

fn cpu_ref(m: &Model<'_>, ids: &[u32], out: &std::path::Path, keep: usize, n: usize, layers: Option<usize>) -> Result<()> {
    std::fs::create_dir_all(out)?;
    let ep = m.cfg.n_embd;
    let nl = layers.unwrap_or(m.cfg.n_layer);
    std::fs::write(out.join("ids.txt"), ids.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(" "))?;
    let mut cache = Cache::new(m.cfg.n_layer);
    let pos: Vec<usize> = (0..ids.len()).collect();
    cache.pos = pos.clone();
    let mut x = m.embd_norm(&m.embed(ids));
    let from = (ids.len() - keep.min(ids.len())) * ep;
    let t = Instant::now();
    for il in 0..nl {
        x = m.layer(il, &x, &pos, &mut cache, &mut None);
        put(out.join(format!("l_out-{il}.f32")), &x[from..])?;
        println!("layer {il}: {:.0} s", t.elapsed().as_secs_f64());
    }
    if layers.is_none() {
        let (_, mut l) = m.head(&x[from..]);
        put(out.join("logits.f32"), &l)?;
        let mut gen = Vec::new();
        for _ in 0..n {
            let a = argmax(&l[l.len() - m.cfg.n_vocab..]) as u32;
            gen.push(a.to_string());
            std::fs::write(out.join("greedy.txt"), gen.join(" "))?;
            println!("greedy token {a} after {:.0} s", t.elapsed().as_secs_f64());
            l = m.forward(&[a], &mut cache, None, false);
        }
    }
    std::fs::write(out.join("done"), "")?;
    Ok(())
}

fn vs_ref(m: &Model<'_>, c: &Cards, out: &std::path::Path) -> Result<bool> {
    let ids: Vec<u32> = std::fs::read_to_string(out.join("ids.txt"))?.split_whitespace().map(|v| v.parse()).collect::<std::result::Result<_, _>>()?;
    let (ep, nv, n) = (m.cfg.n_embd, m.cfg.n_vocab, ids.len());
    let mut p = pipe(m, c)?;
    let keep = f32s(&out.join("l_out-0.f32"))?.len() / ep;
    // all but the last rows as a prompt is read, then those with every step shown
    e(p.read(&ids[..n - keep], Want::Nothing))?;
    let mut rows: BTreeMap<usize, Vec<f32>> = BTreeMap::new();
    let mut f = |name: &'static str, il: usize, v: Vec<f32>| {
        if name == tap::L_OUT {
            rows.insert(il, v);
        }
    };
    let l = e(p.read_tapped(&ids[n - keep..], &mut Some(&mut f)))?;
    let mut line = String::new();
    let mut worst = 0f64;
    for (il, v) in &rows {
        if let Ok(w) = f32s(&out.join(format!("l_out-{il}.f32"))) {
            let d = rel(v, &w);
            worst = worst.max(d);
            line += &format!(" {il}:{d:.1e}");
        }
    }
    println!("{n} tokens, the last {keep} compared; l_out by layer:{line}");
    println!("worst layer {worst:.2e}");
    let mut ok = true;
    if let Ok(w) = f32s(&out.join("logits.f32")) {
        if l.len() != w.len() {
            bail!("{} logits against {}", l.len(), w.len());
        }
        let top = l.chunks_exact(nv).zip(w.chunks_exact(nv)).filter(|(a, b)| argmax(a) == argmax(b)).count();
        println!("logits: relative L2 {:.2e}, largest difference {:.4}, the same top token at {top} of {keep} positions", rel(&l, &w), l.iter().zip(&w).fold(0f32, |a, (x, y)| a.max((x - y).abs())));
        ok &= top == keep;
        let gen: Vec<u32> = std::fs::read_to_string(out.join("greedy.txt")).unwrap_or_default().split_whitespace().filter_map(|v| v.parse().ok()).collect();
        let mut ours = vec![argmax(&l[l.len() - nv..]) as u32];
        for &g in gen.iter().take(gen.len().saturating_sub(1)) {
            ours.push(e(p.step(g))?);
        }
        println!("greedy after it: cards {ours:?}, CPU {gen:?}");
        ok &= ours[..gen.len().min(ours.len())] == gen[..];
        // the same from a prompt read as the server reads it, all of it in batches
        p.truncate(0);
        let one = e(p.read(&ids, Want::Last))?;
        println!("the whole prompt in batches: last position's logits differ from the CPU's by {:.2e}, top token {}", rel(&one, &w[w.len() - nv..]), argmax(&one));
        ok &= argmax(&one) == argmax(&w[w.len() - nv..]);
        // and cut back to an earlier token, then the rest again
        p.truncate(n / 3);
        let two = e(p.read(&ids[n / 3..], Want::Last))?;
        println!("cut back to token {} and read on: {:.2e} from the run without the cut", n / 3, rel(&two, &one));
        ok &= argmax(&two) == argmax(&one);
    }
    Ok(ok)
}

/// Where the time of the last `times` of something went, a kind of kernel a line.
fn show_trace(p: &Pipe<'_, '_>, times: usize, what: &str) {
    for (i, s) in p.stages.iter().enumerate() {
        let mut by: BTreeMap<(&'static str, usize), (usize, f64)> = BTreeMap::new();
        for r in s.gpu().trace_take() {
            let k = by.entry((r.name, if r.name.starts_with("gl_") { 0 } else { r.tag })).or_default();
            k.0 += 1;
            k.1 += r.dev_us;
        }
        let all: f64 = by.values().map(|v| v.1).sum();
        println!("card {i}, time on the card a {what} (each launch waited for), {:.2} ms in all:", all / 1000.0 / times as f64);
        for ((name, tag), (n, us)) in by {
            println!("  {name:<12} {tag:>6} x {:>5.1}: {:>8.1} us each, {:>8.2} ms", n as f64 / times as f64, us / n as f64, us / 1000.0 / times as f64);
        }
    }
}

/// The two best tokens of a row of scores, and how far the second is behind.
fn best_two(l: &[f32]) -> (usize, usize, f32) {
    let a = argmax(l);
    let b = l.iter().enumerate().filter(|x| x.0 != a).fold((0, f32::NEG_INFINITY), |m, (i, &v)| if v > m.1 { (i, v) } else { m });
    (a, b.0, l[a] - b.1)
}

/// The batches of `n` tokens with a prompt of `first`, by the word of `--sizes`.
fn cuts(how: &str, first: usize, n: usize) -> Result<Vec<std::ops::Range<usize>>> {
    let (piece, turns) = how.split_once('/').unwrap_or(("64", how));
    let piece: usize = piece.parse().with_context(|| how.to_string())?;
    let turns = turns.split('+').map(|t| t.parse()).collect::<std::result::Result<Vec<usize>, _>>().with_context(|| how.to_string())?;
    if first == 0 || first >= n || piece == 0 || turns.contains(&0) {
        bail!("{n} tokens with a prompt of {first}, passes {how:?}");
    }
    let mut v: Vec<_> = (0..first).step_by(piece).map(|t| t..(t + piece).min(first)).collect();
    let (mut at, mut turn) = (first, turns.iter().cycle());
    while at < n {
        let to = n.min(at + turn.next().copied().unwrap_or(1));
        v.push(at..to);
        at = to;
    }
    Ok(v)
}

#[allow(clippy::too_many_arguments)]
fn passes(m: &Model<'_>, tok: &tokenizers::Tokenizer, ids: &[u32], card: usize, first: usize, sizes: &[String], layers: usize, near: f32, out: Option<&std::path::Path>, max: f64) -> Result<bool> {
    let (ep, nv, nl, n) = (m.cfg.n_embd, m.cfg.n_vocab, m.cfg.n_layer, ids.len());
    let all = sizes.iter().map(|s| cuts(s, first, n)).collect::<Result<Vec<_>>>()?;
    let gpu = e(Gpu::open_cuda(card))?;
    gpu.set_half_read(true);
    let mut gpu = Some(gpu);
    let mut rows = vec![m.embd_norm(&m.embed(ids)); sizes.len()];
    // after the prompt and after each token behind it, a list a size
    let mut scores: Vec<Vec<f32>> = vec![Vec::new(); sizes.len()];
    let mut wrong = 0;
    for a in (0..nl).step_by(layers.max(1)) {
        let (b, t) = ((a + layers.max(1)).min(nl), Instant::now());
        let s = e(Stage::new(m, gpu.take().expect("card"), a..b, b == nl, n.max(512), dev::BATCH, true, None))?;
        for (i, cuts) in all.iter().enumerate() {
            let mut y = Vec::with_capacity(n * ep);
            for r in cuts {
                let x = || (rows[i][r.start * ep..r.end * ep].to_vec(), Vec::new());
                if b < nl || r.end < first {
                    y.extend(e(s.run(x(), r.start, Want::Nothing, &mut None))?.0);
                } else if r.start < first {
                    scores[i].extend(e(s.run(x(), r.start, Want::Last, &mut None))?.0);
                } else {
                    let l = e(s.run(x(), r.start, Want::All, &mut None))?.0;
                    // the server asks for the best tokens only
                    let top = e(s.run(x(), r.start, Want::Each, &mut None))?.0;
                    wrong += l.chunks_exact(nv).zip(&top).filter(|(l, t)| argmax(l) != **t as usize).count();
                    scores[i].extend(l);
                }
            }
            rows[i] = y;
        }
        println!("layers {a}..{b}: {:.1} s with the upload", t.elapsed().as_secs_f64());
        gpu = Some(s.into_gpu());
    }
    if let Some(d) = out {
        scores.push(f32s(&d.join("logits.f32"))?);
    }
    let names: Vec<String> = sizes.iter().map(|s| format!("passes of {s}")).chain(out.map(|_| "the processor".into())).collect();
    println!("{wrong} tokens where the card's own pick is not the best of its scores");
    let some: Vec<usize> = [0.01, 0.02, 0.05, 0.1].iter().map(|d| scores[0].chunks_exact(nv).filter(|l| best_two(l).2 < *d).count()).collect();
    println!("{} places; the two best closer than 0.01, 0.02, 0.05, 0.1 at {some:?} of them", scores[0].len() / nv);
    let word = |t: usize| tok.decode(&[t as u32], false).unwrap_or_default();
    println!("the first word minus the second with {}", names.join(", "));
    for (k, l) in scores[0].chunks_exact(nv).enumerate() {
        let (p, q, d) = best_two(l);
        if d < near || ids.get(first + k).is_some_and(|&t| t as usize != p) {
            let each: Vec<String> = scores.iter().filter(|s| s.len() == scores[0].len()).map(|s| format!("{:+.4}", s[k * nv + p] - s[k * nv + q])).collect();
            println!("  place {k}: {p} {:?} / {q} {:?}: {}; the text goes on with {:?}", word(p), word(q), each.join(" "), ids.get(first + k).map(|&t| word(t as usize)).unwrap_or_default());
        }
    }
    let mut ok = wrong == 0;
    for (name, l) in names.iter().zip(&scores).skip(1) {
        if l.len() != scores[0].len() {
            bail!("{name}: {} scores, {} expected", l.len(), scores[0].len());
        }
        let (mut worst, mut most, mut other) = ((0f64, 0), 0f32, 0);
        for (k, (x, y)) in scores[0].chunks_exact(nv).zip(l.chunks_exact(nv)).enumerate() {
            let d = rel(y, x);
            if d > worst.0 {
                worst = (d, k);
            }
            let (p, q) = (best_two(x), best_two(y));
            // what decides between the two best: how far their distance moves
            let moved = ((y[p.0] - y[p.1]) - p.2).abs();
            most = most.max(moved);
            if p.0 != q.0 {
                other += 1;
                println!("  place {k}: {} says {} (by {:.4}), {name} say {} (by {:.4}); the distance of the first two moved by {moved:.4}", names[0], p.0, p.2, q.0, q.2);
            }
        }
        println!("{} against {name}: scores at most {:.1e} apart (place {}), the distance of the two best moves by at most {most:.4}, another best token at {other} places", names[0], worst.0, worst.1);
        ok &= worst.0 <= max;
    }
    Ok(ok)
}

fn bench(m: &Model<'_>, c: &Cards, ids: &[u32], write: usize, trace: bool) -> Result<()> {
    let mut p = pipe(m, c)?;
    let mem = |p: &Pipe<'_, '_>| p.stages.iter().map(|s| s.gpu().free_memory().map_or(0, |(f, a)| (a - f) >> 20)).collect::<Vec<_>>();
    // the kernels are built at first use: once through with a full batch, a short one and single tokens
    let t = Instant::now();
    let warm = ids.len().min(c.batch + 40);
    e(p.read(&ids[..warm], Want::Best))?;
    for m in [2, 3, 4, 1, 1] {
        e(p.read(&ids[..m], Want::Best))?;
    }
    println!("first run {:.1} s; memory in use {:?} MiB", t.elapsed().as_secs_f64(), mem(&p));
    for round in 0..2 {
        p.truncate(0);
        let t = Instant::now();
        let mut x = e(p.read(ids, Want::Best))?[0] as u32;
        let s = t.elapsed().as_secs_f64();
        println!("read {} tokens in {s:.2} s = {:.0} tokens/s; cards busy {:?} s", ids.len(), ids.len() as f64 / s, p.busy.iter().map(|b| (b * 100.0).round() / 100.0).collect::<Vec<_>>());
        if trace && round == 1 {
            p.stages.iter().for_each(|s| s.gpu().trace_start(true));
        }
        let t = Instant::now();
        let mut busy = vec![0.0; p.stages.len()];
        for _ in 0..write {
            x = e(p.step(x))?;
            busy.iter_mut().zip(&p.busy).for_each(|(a, b)| *a += b);
        }
        let s = t.elapsed().as_secs_f64();
        println!("wrote {write} tokens in {s:.2} s = {:.1} tokens/s; cards busy {:?} ms a token; memory {:?} MiB", write as f64 / s, busy.iter().map(|b| (b / write as f64 * 1e5).round() / 100.0).collect::<Vec<_>>(), mem(&p));
    }
    if trace {
        show_trace(&p, write, "token written");
    }
    Ok(())
}

fn main() -> Result<()> {
    std::env::set_var("LB_INK_ACT_EMU", "0");
    std::env::set_var("LB_GLIMMER_KV_F16", "1");
    let a = Cli::parse();
    let g = GgufSet::open(std::path::Path::new(&a.model)).map_err(|e| anyhow!("{}: {e}", a.model))?;
    let m = Model::load(&g)?;
    let ok = match &a.cmd {
        Cmd::Steps { p, card, layers, max, half, half_write, batch } => steps(&m, &ids_of(&g, p)?, *card, (layers[0], layers[1].min(m.cfg.n_layer - 1)), *max, *half, *half_write, *batch)?,
        Cmd::Greedy { c, ref_dir, n, margin } => greedy(&m, c, ref_dir, *n, *margin)?,
        Cmd::CpuRef { p, out, keep, n, layers } => {
            cpu_ref(&m, &ids_of(&g, p)?, out, *keep, *n, *layers)?;
            true
        }
        Cmd::VsRef { c, out } => vs_ref(&m, c, out)?,
        Cmd::Flash { c, p, draft, ref_dir, n, max, quick } => {
            let long = if *quick { None } else { Some(ids_of(&g, p)?) };
            drafts(&m, c, draft, ref_dir, long.as_deref(), *n, *max)?
        }
        Cmd::Passes { p, card, first, sizes, layers, near, out, max } => passes(&m, &text::tokenizer(&g)?, &ids_of(&g, p)?, *card, *first, sizes, *layers, *near, out.as_deref(), *max)?,
        Cmd::Bench { c, p, write, trace } => {
            bench(&m, c, &ids_of(&g, p)?, *write, *trace)?;
            true
        }
    };
    println!("{}", if ok { "PASS" } else { "FAIL" });
    std::process::exit(if ok { 0 } else { 1 })
}

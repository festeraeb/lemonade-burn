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
    #[arg(long)]
    tokens: PathBuf,
    #[arg(long)]
    out: PathBuf,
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
    #[arg(long, default_value_t = 0)]
    spec: usize,
}

fn vram(tag: &str) {
    if let Ok(f) = std::env::var("LB_VRAM_FILE") {
        if let Ok(v) = std::fs::read_to_string(f) {
            eprintln!("vram after {tag}: {:.2} GB", v.trim().parse::<f64>().unwrap_or(0.0) / 1e9);
        }
    }
}

fn main() -> Result<()> {
    let a = Args::parse();
    let g = GgufSet::open(&a.model).map_err(|e| anyhow::anyhow!("{e}"))?;
    let m = Model::load(&g)?;
    // several cards (LB_Q4_CARDS / LB_Q4_SPLIT): the same teacher-forced pass and greedy decode through lb_qwen4::pipe
    let t0 = Instant::now();
    if let Some(mut p) = lb_qwen4::pipe::Pipe::from_env(&m, a.cap, a.budget_mb)? {
        eprintln!("pipe ready in {:.1}s ({} cards)", t0.elapsed().as_secs_f64(), p.stages.len());
        return run_pipe(&mut p, &a);
    }
    let gpu = lb_q4_gpu::Gpu::open().map_err(|e| anyhow::anyhow!(e))?;
    let t0 = Instant::now();
    let mut dev = DevModel::new(&m, gpu, a.cap, a.budget_mb)?;
    eprintln!("device model ready in {:.1}s", t0.elapsed().as_secs_f64());
    if std::env::var_os("LB_Q4_BENCHB").is_some() {
        dev.bench_batch();
        return Ok(());
    }
    if std::env::var_os("LB_Q4_BENCH").is_some() {
        dev.bench_launch();
        return Ok(());
    }
    if a.spec > 0 || std::env::var_os("LB_Q4_SPECBASE").is_some() {
        let b = std::fs::read(&a.tokens).context("tokens")?;
        let prompt: Vec<u32> = b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let nb = dev.batch_cap();
        let prefill = |dev: &mut DevModel, mtp: bool| -> Result<Vec<f32>> {
            let mut s0 = 0usize;
            let mut last = Vec::new();
            while s0 < prompt.len() {
                let e = (s0 + nb).min(prompt.len());
                let w = if e == prompt.len() { Want::Last } else { Want::None };
                last = dev.forward_batch(&prompt[s0..e], s0, &prompt[..e], w)?;
                if mtp {
                    dev.mtp_catchup(&prompt[s0..e], s0)?;
                }
                s0 = e;
            }
            Ok(last)
        };
        vram("load");
        // spec OFF
        let t = Instant::now();
        let mut logits = prefill(&mut dev, false)?;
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
        if a.spec > 0 {
            let t = Instant::now();
            let logits = prefill(&mut dev, true)?;
            let t_pre2 = t.elapsed().as_secs_f64();
            vram("prefill + MTP catch-up");
            let mut seq = prompt.clone();
            let mut st = lb_qwen4::dev::SpecStats::default();
            let t = Instant::now();
            let pending = dev.spec_decode(&mut seq, &logits, a.gen, a.spec, &mut st)?;
            let t_spec = t.elapsed().as_secs_f64();
            vram("speculative decode");
            seq.push(pending);
            let got = seq.len() - prompt.len();
            seq.truncate(prompt.len() + a.gen);
            let same = seq == base;
            let first_diff = seq.iter().zip(&base).position(|(x, y)| x != y);
            println!("spec ON k={}: prompt+MTP catch-up {:.2}s; {} greedy tokens in {:.2}s = {:.2} tok/s ({} generated, trimmed to {}); output identical to spec OFF: {} {}", a.spec, t_pre2, a.gen, t_spec, a.gen as f64 / t_spec, got, a.gen, same, first_diff.map(|d| format!("(first difference at generated token {})", d - prompt.len())).unwrap_or_default());
            let pp: Vec<String> = st.per_pos.iter().map(|(x, y)| format!("{:.2} ({x}/{y})", *x as f64 / (*y).max(1) as f64)).collect();
            println!("  cycles {}, drafted {}, accepted {} ({:.1}%), tokens per verify step {:.2}, replays {}; draft j accepted given j-1: {}", st.cycles, st.drafted, st.accepted, 100.0 * st.accepted as f64 / st.drafted.max(1) as f64, (st.accepted + st.cycles) as f64 / st.cycles.max(1) as f64, st.replays, pp.join(" "));
            println!("  time: draft {:.2}s, snapshot {:.2}s, verify {:.2}s, MTP catch-up {:.2}s, replay {:.2}s", st.t_draft, st.t_snap, st.t_verify, st.t_catchup, st.t_replay);
        }
        return Ok(());
    }
    let b = std::fs::read(&a.tokens).context("tokens")?;
    let mut seq: Vec<u32> = b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    if let Some(l) = a.limit {
        seq.truncate(l);
    }
    let mut f = std::io::BufWriter::new(std::fs::File::create(&a.out)?);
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
            }
            eprint!("\r{}/{} {:.2} tok/s", s0, seq.len(), s0 as f64 / t1.elapsed().as_secs_f64());
        }
        eprintln!();
        if let Some((tf, nf)) = t_first {
            println!("host seconds per phase: ple {:.2}, hc blocks {:.2}, mixers {:.2}, route+shared {:.2}, resident experts {:.2}, slot layers {:.2}, waits {:.2}", dev.bprof[0].get(), dev.bprof[1].get(), dev.bprof[2].get(), dev.bprof[3].get(), dev.bprof[4].get(), dev.bprof[5].get(), dev.bprof[6].get());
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
    if a.gen > 0 {
        let mut toks = seq.clone();
        let mut logits = dev.forward(*toks.last().unwrap(), toks.len() - 1, &toks)?;
        dev.prof.reset();
        dev.wait_s.set(0.0);
        dev.layer_s[0].set(0.0);
        dev.layer_s[1].set(0.0);
        let t2 = Instant::now();
        for _ in 0..a.gen {
            let nx = argmax(&logits) as u32;
            toks.push(nx);
            logits = dev.forward(nx, toks.len() - 1, &toks)?;
        }
        let dt = t2.elapsed().as_secs_f64();
        println!("greedy decode {} tokens in {:.1}s = {:.2} tok/s", a.gen, dt, a.gen as f64 / dt);
        println!("longest wait-to-wait span: {:.0} ms; time inside the resident-layer waits {:.1} ms/token of {:.1}; resident layers {:.1} ms/token, slot layers {:.1} ms/token", dev.job_max.get() * 1e3, dev.wait_s.get() * 1e3 / a.gen as f64, dt * 1e3 / a.gen as f64, dev.layer_s[0].get() * 1e3 / a.gen as f64, dev.layer_s[1].get() * 1e3 / a.gen as f64);
        if dev.prof.on {
            print!("{}", dev.prof.report(a.gen + 1));
            print!("{}", dev.prof.gpu_report(a.gen + 1));
        }
    }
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
    if a.batch > 0 {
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

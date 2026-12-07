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
}

fn main() -> Result<()> {
    let a = Args::parse();
    let g = GgufSet::open(&a.model).map_err(|e| anyhow::anyhow!("{e}"))?;
    let m = Model::load(&g)?;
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

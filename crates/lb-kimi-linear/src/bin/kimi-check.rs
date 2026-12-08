//! `kimi-check`: CPU reference decoder checks for kimi-linear (same flow as qwen4-check; the reference side is
//! tools/kimi-linear-ref/kimi_ref, llama.cpp b12973 on its CPU backend).
//! * `info`                           config + quant types
//! * `gen --tokens IDS --n N --out SEQ`   greedy decode N tokens after the prompt ids; SEQ = prompt + generated ids
//! * `logits --tokens SEQ --out F`    teacher-forced logits for every position, f32 `[n][vocab]`
//! * `compare --a F --b F --n N --vocab V`  top-1 agreement, max / mean |logit diff| of two logits files
//! * `taps --tokens SEQ --ref DIR --pos P,..`  per-layer relative L2 against kimi_ref tap files
use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use lb_gguf::GgufSet;
use lb_kimi_linear::{argmax, types_used, Model};
use std::io::{Read, Write};
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser)]
struct Args {
    #[arg(long)]
    model: Option<PathBuf>,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    Info,
    Gen { #[arg(long)] tokens: PathBuf, #[arg(long, default_value_t = 64)] n: usize, #[arg(long)] out: PathBuf },
    Logits { #[arg(long)] tokens: PathBuf, #[arg(long)] out: PathBuf, #[arg(long)] limit: Option<usize> },
    Compare { #[arg(long)] a: PathBuf, #[arg(long)] b: PathBuf, #[arg(long)] n: usize, #[arg(long, default_value_t = 163840)] vocab: usize },
    Taps { #[arg(long)] tokens: PathBuf, #[arg(long = "ref")] refdir: PathBuf, #[arg(long, value_delimiter = ',')] pos: Vec<usize> },
}

fn read_u32(p: &PathBuf) -> Result<Vec<u32>> {
    let b = std::fs::read(p).with_context(|| format!("{}", p.display()))?;
    Ok(b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

fn read_f32(p: &std::path::Path) -> Result<Vec<f32>> {
    let b = std::fs::read(p).with_context(|| format!("{}", p.display()))?;
    Ok(b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

fn main() -> Result<()> {
    let a = Args::parse();
    if let Cmd::Compare { a: fa, b: fb, n, vocab } = &a.cmd {
        let (mut fa, mut fb) = (std::fs::File::open(fa)?, std::fs::File::open(fb)?);
        let (mut agree, mut maxd, mut sumd, mut cnt) = (0usize, 0f32, 0f64, 0usize);
        let mut bad: Vec<usize> = Vec::new();
        for i in 0..*n {
            let (mut ba, mut bb) = (vec![0u8; vocab * 4], vec![0u8; vocab * 4]);
            fa.read_exact(&mut ba)?;
            fb.read_exact(&mut bb)?;
            let la: Vec<f32> = ba.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let lb: Vec<f32> = bb.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            if argmax(&la) == argmax(&lb) {
                agree += 1;
            } else {
                bad.push(i);
            }
            for (x, y) in la.iter().zip(&lb) {
                let d = (x - y).abs();
                maxd = maxd.max(d);
                sumd += d as f64;
                cnt += 1;
            }
        }
        println!("positions {n}: top-1 agree {agree}/{n} ({:.2}%), max |dlogit| {maxd:.4}, mean |dlogit| {:.5}", 100.0 * agree as f64 / *n as f64, sumd / cnt as f64);
        if !bad.is_empty() {
            println!("top-1 disagreements at positions {bad:?}");
        }
        return Ok(());
    }
    let path = a.model.clone().context("--model is required")?;
    let g = GgufSet::open(&path).map_err(|e| anyhow::anyhow!("{e}"))?;
    match a.cmd {
        Cmd::Info => {
            let m = Model::load(&g)?;
            println!("{:#?}", m.cfg);
            for (t, n) in types_used(&g) {
                println!("{:?}: {n} elements", t);
            }
        }
        Cmd::Gen { tokens, n, out } => {
            let mut seq = read_u32(&tokens)?;
            let m = Model::load(&g)?;
            let mut st = m.new_state();
            let t0 = Instant::now();
            let np = seq.len();
            let mut logits = None;
            for (i, &t) in seq.clone().iter().enumerate() {
                logits = m.forward(&mut st, t, i + 1 == np, None);
            }
            let tp = t0.elapsed().as_secs_f64();
            let t1 = Instant::now();
            for _ in 0..n {
                let nx = argmax(logits.as_ref().unwrap()) as u32;
                seq.push(nx);
                logits = m.forward(&mut st, nx, true, None);
            }
            let td = t1.elapsed().as_secs_f64();
            eprintln!("prompt {np} tok in {tp:.1}s ({:.2} tok/s), decode {n} tok in {td:.1}s ({:.2} tok/s)", np as f64 / tp, n as f64 / td);
            let mut f = std::fs::File::create(&out)?;
            for x in &seq {
                f.write_all(&x.to_le_bytes())?;
            }
        }
        Cmd::Logits { tokens, out, limit } => {
            let mut seq = read_u32(&tokens)?;
            if let Some(l) = limit {
                seq.truncate(l);
            }
            let m = Model::load(&g)?;
            let mut st = m.new_state();
            let mut f = std::io::BufWriter::new(std::fs::File::create(&out)?);
            let t0 = Instant::now();
            for (i, &t) in seq.iter().enumerate() {
                let l = m.forward(&mut st, t, true, None).unwrap();
                for x in &l {
                    f.write_all(&x.to_le_bytes())?;
                }
                eprint!("\r{}/{}", i + 1, seq.len());
            }
            eprintln!("\n{:.1}s", t0.elapsed().as_secs_f64());
        }
        Cmd::Taps { tokens, refdir, pos } => {
            let seq = read_u32(&tokens)?;
            let m = Model::load(&g)?;
            let mut st = m.new_state();
            for (i, &t) in seq.iter().enumerate() {
                if !pos.contains(&i) {
                    m.forward(&mut st, t, false, None);
                    continue;
                }
                let mut rows: Vec<(String, f64)> = Vec::new();
                let rd = refdir.clone();
                let mut cb = |name: &str, il: usize, v: &[f32]| {
                    let fname = if name == "model.embed_tokens" || name == "result_norm" { name.to_string() } else { format!("{name}-{il}") };
                    if let Ok(r) = read_f32(&rd.join(format!("{fname}.p{i}.f32"))) {
                        if r.len() == v.len() {
                            let (mut num, mut den) = (0f64, 0f64);
                            for (x, y) in v.iter().zip(&r) {
                                num += ((x - y) as f64).powi(2);
                                den += (*y as f64).powi(2);
                            }
                            rows.push((fname, (num / den.max(1e-30)).sqrt()));
                        }
                    }
                };
                m.forward(&mut st, t, true, Some(&mut cb));
                println!("== position {i}");
                for (n, e) in rows {
                    println!("{n:24} rel L2 {e:.3e}");
                }
            }
        }
        Cmd::Compare { .. } => unreachable!(),
    }
    Ok(())
}

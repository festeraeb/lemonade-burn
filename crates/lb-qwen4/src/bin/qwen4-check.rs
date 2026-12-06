//! `qwen4-check`: CPU reference decoder checks for qwen4exp.
//!
//! * `info`                          config + quant types the file uses
//! * `tokenize --text F --out IDS`   token ids of a text file (parse_special, no BOS), as little-endian u32
//! * `gen --tokens IDS --n N --out SEQ`  greedy decode N tokens after the prompt ids; SEQ = prompt + generated ids
//! * `logits --tokens SEQ --out F`   teacher-forced logits for every position, f32 `[n][vocab]`
//! * `compare --a F --b F --n N --vocab V`  top-1 agreement, max / mean |logit diff| of two logits files
//! * `taps --tokens SEQ --ref DIR --pos P,..`  layer-by-layer relative L2 against llama.cpp tap files (see tools/qwen4-ref)
use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use lb_gguf::GgufSet;
use lb_qwen4::{argmax, tokenizer, types_used, Model, Taps};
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
    Tokenize { #[arg(long)] text: PathBuf, #[arg(long)] out: PathBuf },
    Gen { #[arg(long)] tokens: PathBuf, #[arg(long, default_value_t = 64)] n: usize, #[arg(long)] out: PathBuf, #[arg(long)] logits_out: Option<PathBuf> },
    Logits { #[arg(long)] tokens: PathBuf, #[arg(long)] out: PathBuf, #[arg(long)] limit: Option<usize> },
    Compare { #[arg(long)] a: PathBuf, #[arg(long)] b: PathBuf, #[arg(long)] n: usize, #[arg(long, default_value_t = 248320)] vocab: usize },
    Taps { #[arg(long)] tokens: PathBuf, #[arg(long, name = "ref")] refdir: PathBuf, #[arg(long, value_delimiter = ',')] pos: Vec<usize> },
}

fn read_u32(p: &PathBuf) -> Result<Vec<u32>> {
    let b = std::fs::read(p).with_context(|| format!("{}", p.display()))?;
    Ok(b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

fn write_u32(p: &PathBuf, v: &[u32]) -> Result<()> {
    let mut f = std::fs::File::create(p)?;
    for x in v {
        f.write_all(&x.to_le_bytes())?;
    }
    Ok(())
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
        let mut worst_top1: Vec<usize> = Vec::new();
        for i in 0..*n {
            let (mut ba, mut bb) = (vec![0u8; vocab * 4], vec![0u8; vocab * 4]);
            fa.read_exact(&mut ba)?;
            fb.read_exact(&mut bb)?;
            let la: Vec<f32> = ba.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let lb: Vec<f32> = bb.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            if argmax(&la) == argmax(&lb) {
                agree += 1;
            } else {
                worst_top1.push(i);
            }
            for (x, y) in la.iter().zip(&lb) {
                let d = (x - y).abs();
                maxd = maxd.max(d);
                sumd += d as f64;
                cnt += 1;
            }
        }
        println!("positions {n}: top-1 agree {agree}/{n} ({:.2}%), max |dlogit| {maxd:.4}, mean |dlogit| {:.5}", 100.0 * agree as f64 / *n as f64, sumd / cnt as f64);
        if !worst_top1.is_empty() {
            println!("top-1 disagreements at positions {worst_top1:?}");
        }
        return Ok(());
    }
    let path = a.model.clone().context("--model is required")?;
    let g = GgufSet::open(&path).map_err(|e| anyhow::anyhow!("{e}"))?;
    match a.cmd {
        Cmd::Info => {
            let cfg = lb_qwen4::Config::from_gguf(&g)?;
            println!("{cfg:#?}");
            for (t, n) in types_used(&g) {
                println!("{:>8}  {:>14} elements", t.name(), n);
            }
        }
        Cmd::Tokenize { text, out } => {
            let tk = tokenizer::from_gguf(g.first())?;
            let s = std::fs::read_to_string(&text)?;
            let ids = tokenizer::encode(&tk, &s)?;
            write_u32(&out, &ids)?;
            println!("{} tokens: {:?}", ids.len(), &ids[..ids.len().min(64)]);
        }
        Cmd::Gen { tokens, n, out, logits_out } => {
            let m = Model::load(&g)?;
            let mut seq = read_u32(&tokens)?;
            let mut st = m.new_state();
            let t0 = Instant::now();
            let np = seq.len();
            let mut logits = None;
            let mut lf = match &logits_out { Some(p) => Some(std::io::BufWriter::new(std::fs::File::create(p)?)), None => None };
            let mut dump = |l: &[f32], lf: &mut Option<std::io::BufWriter<std::fs::File>>| -> Result<()> {
                if let Some(f) = lf { for x in l { f.write_all(&x.to_le_bytes())?; } }
                Ok(())
            };
            for (i, &t) in seq.iter().enumerate() {
                logits = m.forward(&mut st, t, lf.is_some() || i + 1 == np, None);
                if let Some(l) = &logits { dump(l, &mut lf)?; }
                if i + 1 < np { logits = None; }
            }
            let tp = t0.elapsed().as_secs_f64();
            println!("prefill {np} tokens in {tp:.1}s ({:.2} tok/s)", np as f64 / tp);
            let t1 = Instant::now();
            for _ in 0..n {
                let nx = argmax(&logits.take().unwrap()) as u32;
                seq.push(nx);
                logits = m.forward(&mut st, nx, true, None);
                dump(logits.as_ref().unwrap(), &mut lf)?;
            }
            let td = t1.elapsed().as_secs_f64();
            println!("decode {n} tokens in {td:.1}s ({:.2} tok/s)", n as f64 / td);
            write_u32(&out, &seq)?;
            if let Ok(tk) = tokenizer::from_gguf(g.first()) {
                println!("---\n{}", tokenizer::decode(&tk, &seq)?);
            }
        }
        Cmd::Logits { tokens, out, limit } => {
            let m = Model::load(&g)?;
            let mut seq = read_u32(&tokens)?;
            if let Some(l) = limit {
                seq.truncate(l);
            }
            let mut st = m.new_state();
            let mut f = std::io::BufWriter::new(std::fs::File::create(&out)?);
            let t0 = Instant::now();
            for (i, &t) in seq.iter().enumerate() {
                let l = m.forward(&mut st, t, true, None).unwrap();
                for x in &l {
                    f.write_all(&x.to_le_bytes())?;
                }
                if i % 16 == 15 {
                    eprint!("\r{}/{} {:.2} tok/s", i + 1, seq.len(), (i + 1) as f64 / t0.elapsed().as_secs_f64());
                }
            }
            eprintln!();
            println!("{} positions in {:.1}s", seq.len(), t0.elapsed().as_secs_f64());
        }
        Cmd::Taps { tokens, refdir, pos } => {
            let m = Model::load(&g)?;
            let seq = read_u32(&tokens)?;
            let mut st = m.new_state();
            let maxp = pos.iter().copied().max().unwrap_or(0).min(seq.len() - 1);
            for (i, &t) in seq.iter().enumerate().take(maxp + 1) {
                let mut taps = Taps::new();
                m.forward(&mut st, t, true, Some(&mut taps));
                if !pos.contains(&i) {
                    continue;
                }
                let mut names: Vec<&String> = taps.keys().collect();
                names.sort_by_key(|k| {
                    let il: i32 = k.rsplit('-').next().and_then(|s| s.parse().ok()).unwrap_or(-1);
                    (il, k.to_string())
                });
                println!("== position {i}");
                for k in names {
                    // our key is "<name>-<il>" ("-1" for no layer); llama.cpp's name has no suffix for il = -1
                    let refname = if k.ends_with("--1") { k[..k.len() - 3].to_string() } else { k.clone() };
                    let p = refdir.join(format!("{refname}.p{i}.f32"));
                    if !p.exists() {
                        continue;
                    }
                    let r = read_f32(&p)?;
                    let v = &taps[k];
                    if r.len() != v.len() {
                        println!("{k:28} length {} vs ref {}", v.len(), r.len());
                        continue;
                    }
                    let (mut num, mut den, mut maxd) = (0f64, 0f64, 0f32);
                    for (x, y) in v.iter().zip(&r) {
                        num += ((x - y) as f64).powi(2);
                        den += (*y as f64).powi(2);
                        maxd = maxd.max((x - y).abs());
                    }
                    println!("{k:28} rel L2 {:.3e}  max|d| {maxd:.3e}  ref rms {:.3e}", (num / den.max(1e-30)).sqrt(), (den / r.len() as f64).sqrt());
                }
            }
        }
        Cmd::Compare { .. } => unreachable!(),
    }
    Ok(())
}

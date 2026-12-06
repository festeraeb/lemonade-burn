//! `qwen4-check`: CPU reference decoder checks for qwen4exp.
//!
//! * `info`                          config + quant types the file uses
//! * `tokenize --text F --out IDS`   token ids of a text file (parse_special, no BOS), as little-endian u32
//! * `gen --tokens IDS --n N --out SEQ`  greedy decode N tokens after the prompt ids; SEQ = prompt + generated ids
//! * `logits --tokens SEQ --out F`   teacher-forced logits for every position, f32 `[n][vocab]`
//! * `compare --a F --b F --n N --vocab V`  top-1 agreement, max / mean |logit diff| of two logits files
//! * `capture --tokens SEQ --limit N --ref DIR --pos P,..`  arm a capture, compare logits armed vs unarmed (bitwise) and the file against llama.cpp tap files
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
    Capture { #[arg(long)] tokens: PathBuf, #[arg(long)] limit: usize, #[arg(long = "ref")] refdir: PathBuf, #[arg(long, value_delimiter = ',')] pos: Vec<usize>, #[arg(long)] dir: PathBuf },
    Taps { #[arg(long)] tokens: PathBuf, #[arg(long = "ref")] refdir: PathBuf, #[arg(long, value_delimiter = ',')] pos: Vec<usize> },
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
        Cmd::Capture { tokens, limit, refdir, pos, dir } => {
            use lb_capture::{st, Hub, Positions, Scope, Spec, Tap};
            let m = Model::load(&g)?;
            let c = &m.cfg;
            let mut seq = read_u32(&tokens)?;
            seq.truncate(limit);
            let n = seq.len();
            // 1. unarmed
            let mut st0 = m.new_state();
            let plain: Vec<Vec<f32>> = seq.iter().map(|&t| m.forward(&mut st0, t, true, None).unwrap()).collect();
            // 2. armed: every layer, every position, all taps
            std::fs::create_dir_all(&dir)?;
            let hub = Hub::new(Some(dir.clone()), u64::MAX, "qwen4-35b-a3b", "qwen4exp");
            hub.set_model("qwen4-35b-a3b", "qwen4exp", lb_capture::Shape { n_layer: c.n_layer as u32, n_embd: c.hc_dim() as u32, n_expert: c.n_expert as u32, top_k: c.n_used as u32 }, None);
            let spec = Spec { layers: vec![], taps: vec![Tap::LOut, Tap::FfnInp, Tap::AttnOut, Tap::FfnOut, Tap::MoeTopk, Tap::MoeWeights], positions: Positions::All, scope: Scope::All, tag: None };
            hub.arm_request(spec, n as u32, 0).map_err(|e| anyhow::anyhow!(e))?;
            let mut st1 = m.new_state();
            let armed: Vec<Vec<f32>> = seq.iter().map(|&t| m.forward_hub(&mut st1, t, true, Some(&hub), None).unwrap()).collect();
            let identical = plain.iter().zip(&armed).filter(|(a, b)| a.iter().zip(b.iter()).all(|(x, y)| x.to_bits() == y.to_bits())).count();
            println!("arming a capture changes no logit: {identical}/{n} positions bit-identical to the unarmed run");
            let w = hub.finish(&seq, &[]).map_err(|e| anyhow::anyhow!(e))?.context("no capture written")?;
            println!("capture file {} ({} tensors, {} bytes)", w.path.display(), w.tensors.len(), w.bytes);
            let (tensors, _meta) = st::read(&w.path).map_err(|e| anyhow::anyhow!(e))?;
            let get = |name: &str| tensors.iter().find(|t| t.name == name);
            let positions: Vec<u32> = match get("positions").map(|t| &t.data) { Some(st::Data::U32(v)) => v.clone(), _ => (0..n as u32).collect() };
            let row = |name: &str, p: usize| -> Option<Vec<f32>> {
                let t = get(name)?;
                let i = positions.iter().position(|&q| q as usize == p)?;
                let d = t.shape[1];
                match &t.data { st::Data::F32(v) => Some(v[i * d..(i + 1) * d].to_vec()), st::Data::U32(v) => Some(v[i * d..(i + 1) * d].iter().map(|&x| x as f32).collect()) }
            };
            let rd = |name: &str, p: usize| -> Option<Vec<f32>> { read_f32(&refdir.join(format!("{name}.p{p}.f32"))).ok() };
            let rel = |a: &[f32], b: &[f32]| -> f64 {
                let (mut num, mut den) = (0f64, 0f64);
                for (x, y) in a.iter().zip(b) { num += ((x - y) as f64).powi(2); den += (*y as f64).powi(2); }
                (num / den.max(1e-30)).sqrt()
            };
            // per tap: (max rel L2, where, count)
            let mut worst: std::collections::BTreeMap<&str, (f64, String, usize)> = Default::default();
            let mut note = |k: &'static str, v: f64, at: String| {
                let e = worst.entry(k).or_insert((0.0, String::new(), 0));
                e.2 += 1;
                if v >= e.0 { e.0 = v; e.1 = at; }
            };
            let (mut route_ok, mut route_n, mut wmax) = (0usize, 0usize, 0f32);
            for &p in &pos {
                let ne = c.n_embd;
                let emb = rd("model.input_embed", p);
                for il in 0..c.n_layer {
                    let at = format!("layer {il} pos {p}");
                    let (Some(rl), Some(rc1)) = (rd(&format!("l_last-{il}"), p), rd(&format!("hc_combine-{il}"), p)) else { continue };
                    if let Some(v) = row(&format!("l_out-{il}"), p) { note("l_out vs l_last", rel(&v, &rl), at.clone()); }
                    if let Some(v) = row(&format!("ffn_inp-{il}"), p) { note("ffn_inp vs hc_combine", rel(&v, &rc1), at.clone()); }
                    // FfnOut = state after the layer - state after the mixer
                    if let Some(v) = row(&format!("ffn_out-{il}"), p) {
                        let r: Vec<f32> = rl.iter().zip(&rc1).map(|(a, b)| a - b).collect();
                        note("ffn_out vs l_last - hc_combine", rel(&v, &r), at.clone());
                    }
                    // AttnOut = state after the mixer - the layer's input state; layer 1's input has the PLE term added inside the
                    // graph (not dumped), so layer 1 is not compared here
                    if il != 1 {
                        let prev: Option<Vec<f32>> = if il == 0 { emb.as_ref().map(|e| (0..c.hc).flat_map(|_| e.iter().copied()).collect()) } else { rd(&format!("l_last-{}", il - 1), p) };
                        if let (Some(v), Some(pv)) = (row(&format!("attn_out-{il}"), p), prev) {
                            let r: Vec<f32> = rc1.iter().zip(&pv).map(|(a, b)| a - b).collect();
                            note("attn_out vs hc_combine - layer input", rel(&v, &r), at.clone());
                        }
                    }
                    let _ = ne;
                    if let (Some(ids), Some(ws), Some(rids), Some(rws)) = (row(&format!("ffn_moe_topk-{il}"), p), row(&format!("ffn_moe_weights-{il}"), p), rd(&format!("ffn_moe_topk-{il}"), p), rd(&format!("ffn_moe_weights_norm-{il}"), p)) {
                        let mut a: Vec<(u32, f32)> = ids.iter().map(|&x| x as u32).zip(ws.iter().copied()).collect();
                        let mut b: Vec<(u32, f32)> = rids.iter().map(|&x| x as u32).zip(rws.iter().copied()).collect();
                        a.sort_by_key(|x| x.0);
                        b.sort_by_key(|x| x.0);
                        route_n += 1;
                        if a.iter().map(|x| x.0).eq(b.iter().map(|x| x.0)) {
                            route_ok += 1;
                            for (x, y) in a.iter().zip(&b) { wmax = wmax.max((x.1 - y.1).abs()); }
                        }
                    }
                }
            }
            for (k, (v, at, cnt)) in &worst {
                println!("{k:42} max rel L2 {v:.3e} at {at} ({cnt} rows)");
            }
            println!("expert ids identical (as sets) in {route_ok}/{route_n} (layer, position) pairs; max |expert weight diff| where identical {wmax:.3e}");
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
                    let il: i32 = k.split('#').next().unwrap_or("").rsplit('-').next().and_then(|s| s.parse().ok()).unwrap_or(-1);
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

//! `qwen4-check`: CPU reference decoder checks for qwen4exp.
//!
//! * `info`                          config + quant types the file uses
//! * `tokenize --text F --out IDS`   token ids of a text file (parse_special, no BOS), as little-endian u32
//! * `gen --tokens IDS --n N --out SEQ`  greedy decode N tokens after the prompt ids; SEQ = prompt + generated ids
//! * `logits --tokens SEQ --out F`   teacher-forced logits for every position, f32 `[n][vocab]`
//! * `compare --a F --b F --n N --vocab V`  top-1 agreement, max / mean |logit diff| of two logits files
//! * `capture --tokens SEQ --limit N --ref DIR --pos P,..`  arm a capture, compare logits armed vs unarmed (bitwise) and the file against llama.cpp tap files
//! * `picture --reference PREFIX --grid 5x3`  a prompt with a picture against llama.cpp's `mm-dump` (docs/QWEN4-PICTURES.md)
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
    /// config and quant types; `--tensors`: also every tensor as `TYPE name ne0 rows` (the line format of tools/qwen4-ref/dequant_targets.txt, file column left out)
    Info { #[arg(long)] tensors: bool },
    Tokenize { #[arg(long)] text: PathBuf, #[arg(long)] out: PathBuf },
    Gen { #[arg(long)] tokens: PathBuf, #[arg(long, default_value_t = 64)] n: usize, #[arg(long)] out: PathBuf, #[arg(long)] logits_out: Option<PathBuf> },
    Logits { #[arg(long)] tokens: PathBuf, #[arg(long)] out: PathBuf, #[arg(long)] limit: Option<usize> },
    Compare { #[arg(long)] a: PathBuf, #[arg(long)] b: PathBuf, #[arg(long)] n: usize, #[arg(long, default_value_t = 248320)] vocab: usize },
    Capture { #[arg(long)] tokens: PathBuf, #[arg(long)] limit: usize, #[arg(long = "ref")] refdir: PathBuf, #[arg(long)] ref2: Option<PathBuf>, #[arg(long, value_delimiter = ',')] pos: Vec<usize>, #[arg(long)] dir: PathBuf },
    /// llama.cpp against llama.cpp: relative L2 of every tap file of two reference dirs (the reference's own numerical noise floor)
    Refcmp { #[arg(long)] a: PathBuf, #[arg(long)] b: PathBuf, #[arg(long, value_delimiter = ',')] pos: Vec<usize> },
    /// lb-gguf dequantisation of tensor rows against ggml's `to_float` dumps (tools/qwen4-ref/ggml_dequant)
    DequantCmp { #[arg(long)] tensor: String, #[arg(long = "ref")] refdir: PathBuf, #[arg(long, value_delimiter = ',')] rows: Vec<usize> },
    /// teacher-forced MTP block logits: for every position k the MTP step (token k, trunk state of k-1), f32 `[n][vocab]`
    Mtp { #[arg(long)] tokens: PathBuf, #[arg(long)] out: PathBuf, #[arg(long)] limit: Option<usize>, /// with --kmax: first generated position (= prompt length); acceptance of k-token draft chains is simulated from there
        #[arg(long, default_value_t = 0)] prompt_len: usize, #[arg(long, default_value_t = 0)] kmax: usize },
    /// how well a later layer's own router names its experts when asked early, and what loading those guesses would change (`--profile`)
    Ahead { #[arg(long, value_delimiter = ',')] tokens: Vec<PathBuf>, #[arg(long)] profile: PathBuf, #[arg(long, value_delimiter = ',', default_value = "0.3,0.5,0.75")] share: Vec<f64>, #[arg(long, value_delimiter = ',', default_value = "2,4")] margin: Vec<f32>,
        /// share of the experts in card and RAM together, the rest on a disk
        #[arg(long, value_delimiter = ',', default_value = "0.4,0.6,0.8")] held: Vec<f64> },
    /// PREFIX.tok (ids, -1 = a cell of the picture), .emb (the tower's vectors), .gen (what llama.cpp wrote next), .logits (its logits there):
    /// feeds the prompt and then the reference's own tokens, and compares the logits of every step
    Picture { #[arg(long)] reference: PathBuf,
        /// the picture's token grid, WIDTHxHEIGHT. A wrong one with the right number of cells is a control: it moves the positions only
        #[arg(long)] grid: Option<String>,
        /// also compare the values inside the model, layer by layer, with PREFIX.lm.<name> (`mm-dump` with MM_LM_STEPS=1): relative rms before,
        /// in and after the picture
        #[arg(long)]
        layers: bool,
        /// on the card (LB_CUDA_DEVICE / LB_WGPU_DEVICE, feature `gpu`) with so many MB of experts, instead of the processors
        #[arg(long)]
        card_mb: Option<usize>,
        /// with --card-mb: pass the prompt in batches of so many tokens (0: as many as the card takes; 1: token by token)
        #[arg(long, default_value_t = 0)]
        batch: usize,
        /// another token for the picture's cells in the n-gram hash: a control
        #[arg(long)] hash_id: Option<u32> },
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

/// `picture --layers`: relative rms difference of each value in the cells before, in and after the picture, and the worst cell.
fn compare_layers(m: &Model, taps: &Taps, reference: &std::path::Path, first: usize, cells: usize, n: usize) {
    let c = &m.cfg;
    let mut names = vec!["model.input_embed".to_string(), "ple_embd".into()];
    for il in 0..c.n_layer {
        names.extend([format!("{}-{il}", if c.recurrent[il] { "linear_attn_out" } else { "attn_output" }), format!("ffn_out-{il}"), format!("l_last-{il}")]);
    }
    for name in names {
        let (Some(a), Ok(r)) = (taps.get(&name), read_f32(&PathBuf::from(format!("{}.lm.{name}", reference.display())))) else {
            println!("{name}: not on both sides");
            continue;
        };
        // behind the prompt's cells come those of what was generated; the last layer has only the cells whose logits were asked for
        if a.len() > r.len() {
            println!("{name}: {} values against {}", a.len(), r.len());
            continue;
        }
        let w = a.len() / n;
        let cell: Vec<(f64, f64)> = (0..n).map(|i| a[i * w..(i + 1) * w].iter().zip(&r[i * w..(i + 1) * w]).fold((0.0, 0.0), |(d, s), (a, b)| (d + ((a - b) as f64).powi(2), s + (*b as f64).powi(2)))).collect();
        let part = |x: std::ops::Range<usize>| {
            let (d, s) = cell[x].iter().fold((0.0, 0.0), |(a, b), (d, s)| (a + d, b + s));
            (d / s.max(1e-300)).sqrt()
        };
        let worst = (0..n).max_by(|&i, &j| (cell[i].0 / cell[i].1).total_cmp(&(cell[j].0 / cell[j].1))).unwrap_or(0);
        // a cell where the two sides chose differently (an expert, a block of the sparse attention) stands out from the rounding
        let far: Vec<usize> = (0..n).filter(|&i| cell[i].0 > cell[i].1 * 1e-8).collect();
        let off = far.first().map_or(String::new(), |f| format!("; {} cells off by more than 1e-4, the first {f}", far.len()));
        println!("{name}: before {:.2e}, picture {:.2e}, after {:.2e}; worst cell {worst} {:.2e}{off}", part(0..first), part(first..first + cells), part(first + cells..n), (cell[worst].0 / cell[worst].1).sqrt());
    }
}

fn main() -> Result<()> {
    let a = Args::parse();
    if let Cmd::Compare { a: fa, b: fb, n, vocab } = &a.cmd {
        let (mut fa, mut fb) = (std::fs::File::open(fa)?, std::fs::File::open(fb)?);
        let (mut agree, mut maxd, mut sumd, mut cnt) = (0usize, 0f32, 0f64, 0usize);
        let mut worst_top1: Vec<(usize, f32)> = Vec::new();
        // the lead of b's top-1 over its top-2 (b = the reference): a disagreement where b itself has no clear winner is a near tie
        let (mut n1, mut a1, mut n2, mut a2) = (0usize, 0usize, 0usize, 0usize);
        for i in 0..*n {
            let (mut ba, mut bb) = (vec![0u8; vocab * 4], vec![0u8; vocab * 4]);
            fa.read_exact(&mut ba)?;
            fb.read_exact(&mut bb)?;
            let la: Vec<f32> = ba.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let lb: Vec<f32> = bb.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let tb = argmax(&lb);
            let second = lb.iter().enumerate().filter(|(j, _)| *j != tb).map(|(_, v)| *v).fold(f32::NEG_INFINITY, f32::max);
            let lead = lb[tb] - second;
            let same = argmax(&la) == tb;
            if same {
                agree += 1;
            } else {
                worst_top1.push((i, lead));
            }
            if lead > 1.0 {
                n1 += 1;
                a1 += same as usize;
            }
            if lead > 2.0 {
                n2 += 1;
                a2 += same as usize;
            }
            for (x, y) in la.iter().zip(&lb) {
                let d = (x - y).abs();
                maxd = maxd.max(d);
                sumd += d as f64;
                cnt += 1;
            }
        }
        println!("positions {n}: top-1 agree {agree}/{n} ({:.2}%), max |dlogit| {maxd:.4}, mean |dlogit| {:.5}", 100.0 * agree as f64 / *n as f64, sumd / cnt as f64);
        println!("where b's top-1 leads its top-2 by > 1 logit: {a1}/{n1} agree; by > 2 logits: {a2}/{n2}");
        if !worst_top1.is_empty() {
            let v: Vec<String> = worst_top1.iter().map(|(i, l)| format!("{i} (b lead {l:.2})")).collect();
            println!("top-1 disagreements at positions {}", v.join(", "));
        }
        return Ok(());
    }
    if let Cmd::Refcmp { a: da, b: db, pos } = &a.cmd {
        let mut names: Vec<String> = std::fs::read_dir(da)?.filter_map(|e| e.ok()).filter_map(|e| e.file_name().into_string().ok()).filter_map(|n| n.strip_suffix(".p0.f32").map(|s| s.to_string())).collect();
        names.sort_by_key(|k| (k.split('#').next().unwrap_or("").rsplit('-').next().and_then(|s| s.parse::<i32>().ok()).unwrap_or(-1), k.clone()));
        for &p in pos {
            println!("== position {p}");
            for n in &names {
                let (x, y) = (read_f32(&da.join(format!("{n}.p{p}.f32"))), read_f32(&db.join(format!("{n}.p{p}.f32"))));
                let (Ok(x), Ok(y)) = (x, y) else { continue };
                if x.len() != y.len() { continue; }
                let (mut num, mut den) = (0f64, 0f64);
                for (u, v) in x.iter().zip(&y) { num += ((u - v) as f64).powi(2); den += (*v as f64).powi(2); }
                println!("{n:28} rel L2 {:.3e}", (num / den.max(1e-30)).sqrt());
            }
        }
        return Ok(());
    }
    let path = a.model.clone().context("--model is required")?;
    let g = GgufSet::open(&path).map_err(|e| anyhow::anyhow!("{e}"))?;
    match a.cmd {
        Cmd::Mtp { tokens, out, limit, prompt_len, kmax } => {
            let mut seq = read_u32(&tokens)?;
            if let Some(l) = limit {
                seq.truncate(l);
            }
            let m = Model::load(&g)?;
            let mut st = m.new_state();
            let mut ms = lb_qwen4::MtpState::default();
            let mut f = std::io::BufWriter::new(std::fs::File::create(&out)?);
            let mut prev_h: Vec<f32> = Vec::new();
            let mut hs: Vec<Vec<f32>> = Vec::new();
            let mut agree = 0usize;
            let t0 = Instant::now();
            for (k, &t) in seq.iter().enumerate() {
                let (l, _) = m.mtp_step(&mut ms, t, &prev_h, k);
                if k + 1 < seq.len() && argmax(&l) as u32 == seq[k + 1] {
                    agree += 1;
                }
                for x in &l {
                    f.write_all(&x.to_le_bytes())?;
                }
                m.forward(&mut st, t, false, None);
                prev_h = st.last_h.clone();
                if kmax > 0 {
                    hs.push(prev_h.clone());
                }
                if k % 16 == 15 {
                    eprint!("\r{}/{}", k + 1, seq.len());
                }
            }
            if kmax > 0 {
                // drafts[p][j-1] = j-th token of the chain started at p: (x_{p+1}, h_p) -> d_1, then (d_1, h of the MTP step) -> d_2, ...
                let n = seq.len();
                let mut drafts: Vec<Vec<u32>> = vec![Vec::new(); n];
                for p in prompt_len.saturating_sub(1)..n.saturating_sub(1) {
                    let mut m2 = ms.clone();
                    let (mut tok, mut h) = (seq[p + 1], hs[p].clone());
                    for j in 1..=kmax {
                        if p + 1 + j >= n {
                            break;
                        }
                        let (l, hn) = m.mtp_step(&mut m2, tok, &h, p + j);
                        let d = argmax(&l) as u32;
                        drafts[p].push(d);
                        tok = d;
                        h = hn;
                    }
                }
                println!("positions {}..{} generated; draft chains up to {kmax}", prompt_len, n);
                for k in 1..=kmax {
                    let (mut cycles, mut drafted, mut accepted, mut produced) = (0usize, 0usize, 0usize, 0usize);
                    let mut per = vec![(0usize, 0usize); k];
                    let mut p = prompt_len - 1;
                    while p + 2 < n {
                        let kk = k.min(n - 2 - p).min(drafts[p].len());
                        let mut a = 0;
                        while a < kk && drafts[p][a] == seq[p + 2 + a] {
                            a += 1;
                        }
                        for j in 0..kk {
                            per[j].1 += 1;
                            if j < a {
                                per[j].0 += 1;
                            }
                        }
                        cycles += 1;
                        drafted += kk;
                        accepted += a;
                        produced += a + 1;
                        p += a + 1;
                    }
                    let pj: Vec<String> = per.iter().map(|(a, t)| format!("{:.2}", *a as f64 / (*t).max(1) as f64)).collect();
                    println!("k={k}: {cycles} cycles, drafted {drafted}, accepted {accepted} ({:.1}%), tokens per verify step {:.2}; P(draft j accepted | j-1 ok) = {}", 100.0 * accepted as f64 / drafted.max(1) as f64, produced as f64 / cycles as f64, pj.join(" "));
                }
            }
            println!("MTP teacher-forced {} positions in {:.1}s; MTP top-1 equals the actual next token at {}/{} positions", seq.len(), t0.elapsed().as_secs_f64(), agree, seq.len() - 1);
        }
        Cmd::Info { tensors } => {
            let cfg = lb_qwen4::Config::from_gguf(&g)?;
            println!("{cfg:#?}");
            for (t, n) in types_used(&g) {
                println!("{:>8}  {:>14} elements", t.name(), n);
            }
            if tensors {
                for (_, t) in g.tensors() {
                    let ne0 = t.dims.first().copied().unwrap_or(1);
                    println!("{} {} {} {}", t.ty.name(), t.name, ne0, t.n_elems() / ne0.max(1));
                }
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
        Cmd::Picture { reference, grid, layers, card_mb, batch, hash_id } => {
            let mut m = Model::load(&g)?;
            if let (Some(h), Some(p)) = (hash_id, &mut m.cfg.ple) {
                p.image = h;
            }
            let file = |e: &str| PathBuf::from(format!("{}.{e}", reference.display()));
            let ids: Vec<i64> = std::fs::read_to_string(file("tok"))?.lines().map(|l| Ok(l.trim().parse()?)).collect::<Result<_>>()?;
            let gen: Vec<u32> = std::fs::read_to_string(file("gen"))?.lines().map(|l| Ok(l.trim().parse()?)).collect::<Result<_>>()?;
            let want = read_f32(&file("logits"))?;
            let cells = ids.iter().filter(|&&t| t < 0).count();
            let mut pic = Vec::new();
            if cells > 0 {
                let g = grid.context("--grid is needed for a prompt with a picture")?;
                let (a, b) = g.split_once('x').context("--grid WIDTHxHEIGHT")?;
                let (nx, ny): (usize, usize) = (a.parse()?, b.parse()?);
                anyhow::ensure!(nx * ny == cells, "the reference has {cells} cells of a picture");
                let p = m.pics.add(&[1; 32], nx, ny).map_err(|e| anyhow::anyhow!(e))?;
                p.set_emb(read_f32(&file("emb"))?);
                pic = p.ids().collect();
            }
            let mut pi = pic.into_iter();
            let prompt: Vec<u32> = ids.iter().map(|&t| if t < 0 { pi.next().unwrap() } else { t as u32 }).collect();
            let v = m.cfg.vocab;
            let mut st = m.new_state();
            let t0 = Instant::now();
            let (mut agree, mut near, mut worst, mut sum) = (0usize, 0usize, 0f32, 0f64);
            let mut taps = Taps::new();
            let seq: Vec<u32> = prompt.iter().chain(&gen[..gen.len() - 1]).copied().collect();
            #[cfg(feature = "gpu")]
            let mut card = card_mb.map(|mb| lb_qwen4::dev::DevModel::new(&m, lb_qwen4::dev::open_gpu()?, (seq.len() + 64).next_multiple_of(1024), mb)).transpose()?;
            #[cfg(not(feature = "gpu"))]
            anyhow::ensure!(card_mb.is_none() && batch == 0, "--card-mb: built without the feature gpu");
            for (i, &t) in seq.iter().enumerate() {
                let k = (i + 1).checked_sub(prompt.len());
                #[cfg(feature = "gpu")]
                let on_card = match &mut card {
                    // the prompt as one read, when its last token is due
                    Some(_) if k.is_none() => continue,
                    Some(d) if k == Some(0) => {
                        let nb = if batch == 0 { d.batch_cap() } else { batch };
                        let (mut at, mut l) = (0, Vec::new());
                        while at < prompt.len() {
                            let e = (at + nb).min(prompt.len());
                            let last = e == prompt.len();
                            l = if e - at == 1 { d.forward_opt(prompt[at], at, &prompt[..e], last)? } else { d.forward_batch(&prompt[at..e], at, &prompt[..e], if last { lb_qwen4::dev::Want::Last } else { lb_qwen4::dev::Want::None })? };
                            at = e;
                        }
                        println!("the card read the prompt in batches of {nb}, {:.1} s", t0.elapsed().as_secs_f64());
                        Some(l)
                    }
                    Some(d) => Some(d.forward_opt(t, i, &seq[..=i], true)?),
                    None => None,
                };
                #[cfg(not(feature = "gpu"))]
                let on_card = None;
                let l = if on_card.is_some() { on_card } else { m.forward(&mut st, t, k.is_some(), (layers && i < prompt.len()).then_some(&mut taps)) };
                if layers && i + 1 == prompt.len() {
                    compare_layers(&m, &taps, &reference, ids.iter().position(|&t| t < 0).unwrap_or(0), cells, prompt.len());
                }
                let (Some(k), Some(l)) = (k, l) else { continue };
                let r = &want[k * v..(k + 1) * v];
                let (a, b) = (argmax(&l), argmax(r));
                let lead = r[b] - r.iter().enumerate().filter(|(j, _)| *j != b).map(|(_, v)| *v).fold(f32::NEG_INFINITY, f32::max);
                let (mx, mean) = l.iter().zip(r).fold((0f32, 0f64), |(m, s), (a, b)| (m.max((a - b).abs()), s + (a - b).abs() as f64));
                (agree, worst, sum) = (agree + (a == b) as usize, worst.max(mx), sum + mean / v as f64);
                near += (a != b && lead < 1.0) as usize;
                println!("step {k}: top token {a} against {b}{} (its lead {lead:.2}), its logit {:.4} against {:.4}, difference largest {mx:.2e} mean {:.2e}", if a == b { "" } else { " DIFFERENT" }, l[b], r[b], mean / v as f64);
            }
            println!("{} prompt tokens ({cells} of a picture), {} steps: top token equal {agree}, else a near tie of the reference {near}; difference largest {worst:.2e}, mean {:.2e}; {:.0} s", prompt.len(), gen.len(), sum / gen.len() as f64, t0.elapsed().as_secs_f64());
        }
        Cmd::Capture { tokens, limit, refdir, ref2, pos, dir } => {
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
            // canonical rows: (kind, layer, position) -> values, from the capture file and from reference tap directories
            type Rows = std::collections::HashMap<(&'static str, usize, usize), Vec<f32>>;
            let mut mine = Rows::new();
            for &p in &pos {
                for il in 0..c.n_layer {
                    for (kind, name) in [("state", "l_out"), ("mid", "ffn_inp"), ("ffn_delta", "ffn_out"), ("attn_delta", "attn_out")] {
                        if let Some(v) = row(&format!("{name}-{il}"), p) { mine.insert((kind, il, p), v); }
                    }
                    if let (Some(ids), Some(ws)) = (row(&format!("ffn_moe_topk-{il}"), p), row(&format!("ffn_moe_weights-{il}"), p)) {
                        // sorted by expert id so the two sides compare as sets
                        let mut a: Vec<(u32, f32)> = ids.iter().map(|&x| x as u32).zip(ws.iter().copied()).collect();
                        a.sort_by_key(|x| x.0);
                        mine.insert(("route", il, p), a.iter().flat_map(|x| [x.0 as f32, x.1]).collect());
                    }
                }
            }
            let ref_rows = |dir: &std::path::Path| -> Rows {
                let mut r = Rows::new();
                for &p in &pos {
                    let rd = |name: &str| read_f32(&dir.join(format!("{name}.p{p}.f32"))).ok();
                    let emb = rd("model.input_embed");
                    for il in 0..c.n_layer {
                        let (Some(st), Some(mid)) = (rd(&format!("l_last-{il}")), rd(&format!("hc_combine-{il}"))) else { continue };
                        r.insert(("ffn_delta", il, p), st.iter().zip(&mid).map(|(a, b)| a - b).collect());
                        // layer 1's input state has the PLE term added inside the graph (not dumped): no attn_delta there
                        let prev: Option<Vec<f32>> = if il == 0 { emb.as_ref().map(|e| (0..c.hc).flat_map(|_| e.iter().copied()).collect()) } else if il == 1 { None } else { rd(&format!("l_last-{}", il - 1)) };
                        if let Some(pv) = prev { r.insert(("attn_delta", il, p), mid.iter().zip(&pv).map(|(a, b)| a - b).collect()); }
                        r.insert(("state", il, p), st);
                        r.insert(("mid", il, p), mid);
                        if let (Some(ids), Some(ws)) = (rd(&format!("ffn_moe_topk-{il}")), rd(&format!("ffn_moe_weights_norm-{il}"))) {
                            let mut a: Vec<(u32, f32)> = ids.iter().map(|&x| x as u32).zip(ws.iter().copied()).collect();
                            a.sort_by_key(|x| x.0);
                            r.insert(("route", il, p), a.iter().flat_map(|x| [x.0 as f32, x.1]).collect());
                        }
                    }
                }
                r
            };
            let primary = ref_rows(&refdir);
            let summarize = |label: &str, a: &Rows, b: &Rows, layers: std::ops::Range<usize>| {
                println!("-- {label}");
                for kind in ["state", "mid", "attn_delta", "ffn_delta"] {
                    let mut v: Vec<f64> = a.iter().filter(|(k, _)| k.0 == kind && layers.contains(&k.1)).filter_map(|(k, x)| b.get(k).map(|y| rel(x, y))).collect();
                    if v.is_empty() { continue; }
                    v.sort_by(|x, y| x.total_cmp(y));
                    println!("   {kind:11} rows {:4}  rel L2 median {:.2e}  p90 {:.2e}  max {:.2e}", v.len(), v[v.len() / 2], v[v.len() * 9 / 10], v[v.len() - 1]);
                }
                let (mut same, mut n, mut wmax) = (0usize, 0usize, 0f32);
                for (k, x) in a.iter().filter(|(k, _)| k.0 == "route" && layers.contains(&k.1)) {
                    if let Some(y) = b.get(k) {
                        n += 1;
                        if x.iter().step_by(2).eq(y.iter().step_by(2)) {
                            same += 1;
                            for (u, v) in x.iter().skip(1).step_by(2).zip(y.iter().skip(1).step_by(2)) { wmax = wmax.max((u - v).abs()); }
                        }
                    }
                }
                println!("   expert sets identical {same}/{n} (layer, position) pairs; max |expert weight diff| where identical {wmax:.2e}");
            };
            let r2 = ref2.as_ref().map(|d| ref_rows(d));
            for (lo, hi) in [(0, c.n_layer), (0, 2)] {
                println!("== layers {lo}..{hi}");
                summarize("capture file vs llama.cpp (ubatch 32)", &mine, &primary, lo..hi);
                if let Some(r2) = &r2 {
                    summarize("llama.cpp (ubatch 1) vs llama.cpp (ubatch 32): the reference's own noise", r2, &primary, lo..hi);
                }
            }
            // the file against the in-memory taps of the same pass: layer 0 rows, every kind
            let _ = (&mine, ());
        }
        Cmd::Ahead { tokens, profile, share, margin, held } => {
            use lb_qwen4::ahead::{disk_tier, recall, replay, Seen, WAYS};
            let m = Model::load(&g)?;
            let c = &m.cfg;
            let b = std::fs::read(&profile)?;
            anyhow::ensure!(&b[..8] == b"LBQ4PRF1" && b.len() == 16 + 4 * c.n_layer * c.n_expert, "not a profile of this model");
            let prof: Vec<u32> = b[16..].chunks_exact(4).map(|x| u32::from_le_bytes([x[0], x[1], x[2], x[3]])).collect();
            let mut seen: Vec<Seen> = Vec::new();
            for f in &tokens {
                let seq = read_u32(f)?;
                let mut st = m.new_state();
                let t0 = Instant::now();
                for &t in &seq {
                    let mut taps = Taps::new();
                    m.forward(&mut st, t, false, Some(&mut taps));
                    let mut take = |n: &str| -> Vec<Vec<f32>> { (0..c.n_layer).map(|il| taps.remove(&format!("{n}-{il}")).expect("tap")).collect() };
                    let (mid, end, cur) = (take("ffn_inp_streams"), take("l_last"), (0..c.n_layer).map(|il| taps.remove(&format!("hc_mixed-{il}#1")).expect("tap")).collect::<Vec<_>>());
                    let used = m.used(&cur);
                    seen.push(Seen { used, guess: m.guesses(&mid, &end) });
                }
                eprintln!("{}: {} tokens in {:.0} s", f.display(), seq.len(), t0.elapsed().as_secs_f64());
            }
            println!("{} tokens; share of the {} used experts among the best m guesses", seen.len(), c.n_used);
            let name = |w: usize| format!("{} layer L, {} ahead", if WAYS[w].0 { "after " } else { "before the experts of" }, WAYS[w].1);
            for w in 0..WAYS.len() {
                println!("  {:44} {}", name(w), [8usize, 12, 16, 24, 32, 48, 64].iter().map(|&k| format!("m={k} {:.3}", recall(&seen, w, k, 0))).collect::<Vec<_>>().join("  "));
            }
            let mut cand: Vec<(u32, usize, usize)> = (0..c.n_layer).flat_map(|il| (0..c.n_expert).map(move |e| (il, e))).map(|(il, e)| (prof[il * c.n_expert + e], il, e)).collect();
            cand.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
            let start: Vec<(usize, usize)> = cand.iter().map(|x| (x.1, x.2)).collect();
            for &h in &held {
                let skip = seen.len() / 4;
                let r = disk_tier(&seen, &start, c.n_expert, h, None, skip);
                println!("card and RAM hold {:.0} %: {:.1} of {} experts a token wait for the disk", h * 100.0, r.0, c.n_layer * c.n_used);
                for w in 1..4 {
                    for k in [8usize, 16, 32, 64] {
                        let r = disk_tier(&seen, &start, c.n_expert, h, Some((w, k)), skip);
                        println!("  {:44} best {k:2}: wait {:5.2}  read early {:6.2}, used {:5.2}", name(w), r.0, r.1, r.2);
                    }
                }
            }
            for &sh in &share {
                let mut on = vec![Vec::new(); c.n_layer];
                cand.iter().take((cand.len() as f64 * sh) as usize).for_each(|&(_, il, e)| on[il].push(e));
                for &mg in &margin {
                    let r = replay(&seen, &prof, c.n_expert, &on, 0, mg, 4, None);
                    println!("card holds {:.0} % of the experts, a swap must gain {mg} uses: misses a token {:.1}, swaps {:.1}", sh * 100.0, r.miss, r.swap);
                    for w in 0..WAYS.len() {
                        for k in [2usize, 4, 6, 8, 12] {
                            let r = replay(&seen, &prof, c.n_expert, &on, 0, mg, 4, Some((w, k)));
                            println!("  {:44} best {k:2}: misses {:6.1}  loaded early {:6.1}, used {:6.1} ({:.0} %)  swaps {:.1}", name(w), r.miss, r.early, r.right, 100.0 * r.right / r.early.max(1e-9), r.swap);
                        }
                    }
                }
            }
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
        Cmd::DequantCmp { tensor, refdir, rows } => {
            let (f, t) = g.find(&tensor).context("no such tensor")?;
            let cols = t.dims[0];
            let nrows = t.n_elems() / cols;
            let m = lb_gguf::QuantMat::new(t.ty, nrows, cols, f.tensor_bytes(t));
            let want = read_f32(&refdir)?;
            if want.len() != rows.len() * cols { anyhow::bail!("reference holds {} values, expected {}", want.len(), rows.len() * cols); }
            let (mut diff_bits, mut maxd) = (0usize, 0f32);
            let mut buf = vec![0f32; cols];
            for (i, &r) in rows.iter().enumerate() {
                m.dequant_row(r, &mut buf);
                for (a, b) in buf.iter().zip(&want[i * cols..(i + 1) * cols]) {
                    if a.to_bits() != b.to_bits() { diff_bits += 1; maxd = maxd.max((a - b).abs()); }
                }
            }
            println!("{tensor} ({}): {} rows x {cols}: {diff_bits} of {} values differ in bits, max |diff| {maxd:.3e}", t.ty.name(), rows.len(), rows.len() * cols);
        }
        Cmd::Compare { .. } | Cmd::Refcmp { .. } => unreachable!(),
    }
    Ok(())
}

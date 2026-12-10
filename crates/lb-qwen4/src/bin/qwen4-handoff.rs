//! `qwen4-handoff`: read a prompt on one card, save the sequence state to a file, continue on another card (or another machine).
//!
//!   qwen4-handoff --mode prefill --model M --tokens P.u32 --state S.ckp [--kv f32|f16|q8]
//!   qwen4-handoff --mode resume  --model M --state S.ckp --gen 64 --out-ids R.ids --out-logits R.f32
//!   qwen4-handoff --mode local   --model M --tokens P.u32 --gen 64 --out-ids L.ids --out-logits L.f32
//!
//! `prefill` runs the first N-1 prompt tokens (batched), takes a device checkpoint and writes "LBQ4HND1", the N token ids and the
//! checkpoint (`DevCheckpoint::write_to`). `resume` restores it, runs the last prompt token for its logits and greedy-decodes. `local`
//! does the same on one card with no checkpoint in between: the reference. The logits of every generated position go to `--out-logits`
//! (f32 `[pos][vocab]`, the format `qwen4-check compare` reads), the generated ids to `--out-ids` (u32).
//! Every phase prints its wall time; nothing here is a stand-in: the times are of this run on this card.
use anyhow::{bail, Context, Result};
use clap::Parser;
use lb_gguf::GgufSet;
use lb_qwen4::dev::{DevCheckpoint, DevModel, KvEnc, Want};
use lb_qwen4::{argmax, Model};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser)]
struct Args {
    /// prefill | resume | local
    #[arg(long)]
    mode: String,
    #[arg(long)]
    model: PathBuf,
    /// prompt token ids (u32 LE): prefill and local
    #[arg(long)]
    tokens: Option<PathBuf>,
    /// use only the first N prompt tokens
    #[arg(long)]
    limit: Option<usize>,
    /// hand-off file: written by prefill, read by resume
    #[arg(long)]
    state: Option<PathBuf>,
    /// K/V encoding in the hand-off file: f32 (as on the card), f16, q8 (q8_0). Several, comma separated, write one file each from the
    /// same prefill: `<state>.<encoding>`
    #[arg(long, default_value = "f32", value_delimiter = ',')]
    kv: Vec<String>,
    #[arg(long, default_value_t = 32)]
    gen: usize,
    #[arg(long)]
    out_ids: Option<PathBuf>,
    #[arg(long)]
    out_logits: Option<PathBuf>,
    #[arg(long, default_value_t = 9000)]
    budget_mb: usize,
    #[arg(long, default_value_t = 2048)]
    cap: usize,
}

fn rd_tokens(p: &PathBuf, limit: Option<usize>) -> Result<Vec<u32>> {
    let mut t: Vec<u32> = std::fs::read(p).with_context(|| format!("tokens {}", p.display()))?.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    if let Some(n) = limit {
        t.truncate(n);
    }
    Ok(t)
}

/// Batched prompt pass over `toks[from..to]` with no logits.
fn prompt(dev: &mut DevModel, toks: &[u32], from: usize, to: usize) -> Result<()> {
    let nb = dev.batch_cap();
    let mut s = from;
    while s < to {
        let e = (s + nb).min(to);
        dev.forward_batch(&toks[s..e], s, &toks[..e], Want::None)?;
        s = e;
    }
    Ok(())
}

/// The last prompt token for its logits, then `gen` greedy tokens. Returns (ids, seconds to the first logits, decode seconds).
fn decode(dev: &mut DevModel, seq: &mut Vec<u32>, gen: usize, logits_out: &Option<PathBuf>) -> Result<(Vec<u32>, f64, f64)> {
    let mut lf = match logits_out {
        Some(p) => Some(BufWriter::new(std::fs::File::create(p)?)),
        None => None,
    };
    let t = Instant::now();
    let n = seq.len();
    let mut logits = dev.forward(seq[n - 1], n - 1, seq)?;
    let t_first = t.elapsed().as_secs_f64();
    let mut ids = Vec::with_capacity(gen);
    let t = Instant::now();
    for _ in 0..gen {
        if let Some(f) = lf.as_mut() {
            for v in &logits {
                f.write_all(&v.to_le_bytes())?;
            }
        }
        let nx = argmax(&logits) as u32;
        ids.push(nx);
        seq.push(nx);
        logits = dev.forward(nx, seq.len() - 1, seq)?;
    }
    let t_dec = t.elapsed().as_secs_f64();
    if let Some(mut f) = lf {
        // sync and report: on a network share a failed write only shows at sync / close, and a dropped File swallows it
        // (a logits file written from another node came out 13 rows short on 2026-12-10 with no error printed)
        f.flush()?;
        f.get_ref().sync_all().context("logits file: sync")?;
    }
    Ok((ids, t_first, t_dec))
}

fn wr_ids(p: &Option<PathBuf>, ids: &[u32]) -> Result<()> {
    if let Some(p) = p {
        let mut f = std::fs::File::create(p)?;
        f.write_all(&ids.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
        f.sync_all().context("ids file: sync")?;
    }
    Ok(())
}

fn main() -> Result<()> {
    let a = Args::parse();
    let encs = a.kv.iter().map(|s| KvEnc::parse(s)).collect::<Result<Vec<_>>>()?;
    let g = GgufSet::open(&a.model).map_err(|e| anyhow::anyhow!("{e}"))?;
    let m = Model::load(&g)?;
    let gpu = lb_qwen4::dev::open_gpu()?;
    let t0 = Instant::now();
    let mut dev = DevModel::new(&m, gpu, a.cap, a.budget_mb)?;
    println!("device model ready in {:.1}s (context {}, expert budget {} MB)", t0.elapsed().as_secs_f64(), a.cap, a.budget_mb);
    match a.mode.as_str() {
        "prefill" | "local" => {
            let toks = rd_tokens(a.tokens.as_ref().context("--tokens")?, a.limit)?;
            let n = toks.len();
            if n < 2 || n + if a.mode == "local" { a.gen } else { 0 } > a.cap {
                bail!("{n} prompt tokens (+ {} to generate) do not fit the context of {}", a.gen, a.cap);
            }
            // warm-up on a throwaway sequence: the first batched call compiles the kernels
            let t = Instant::now();
            prompt(&mut dev, &toks, 0, n.min(40) - 1)?;
            dev.reset();
            println!("warm-up (kernel compile): {:.2}s", t.elapsed().as_secs_f64());
            let t = Instant::now();
            prompt(&mut dev, &toks, 0, n - 1)?;
            let t_p = t.elapsed().as_secs_f64();
            println!("prefill: {} tokens in {:.2}s ({:.1} tok/s)", n - 1, t_p, (n - 1) as f64 / t_p);
            if a.mode == "prefill" {
                let t = Instant::now();
                let cp = dev.checkpoint(n - 1)?;
                let t_cp = t.elapsed().as_secs_f64();
                let (fixed, kvb) = cp.bytes_split();
                let base = a.state.as_ref().context("--state")?;
                println!("checkpoint of {} tokens: read back from the card in {:.3}s; on the card {:.2} MB fixed (delta-net + PLE) + {:.2} MB K/V f32 ({} B/token)", cp.len, t_cp, fixed as f64 / 1e6, kvb as f64 / 1e6, kvb / cp.len.max(1));
                for (enc, name) in encs.iter().zip(&a.kv) {
                    let path = if encs.len() == 1 { base.clone() } else { PathBuf::from(format!("{}.{}", base.display(), name)) };
                    let t = Instant::now();
                    let mut w = BufWriter::with_capacity(1 << 22, std::fs::File::create(&path)?);
                    w.write_all(b"LBQ4HND1")?;
                    w.write_all(&(n as u32).to_le_bytes())?;
                    for v in &toks {
                        w.write_all(&v.to_le_bytes())?;
                    }
                    let nb = cp.write_to(&mut w, *enc)?;
                    w.flush()?;
                    w.get_ref().sync_all()?;
                    let t_w = t.elapsed().as_secs_f64();
                    let total = 12 + 4 * n as u64 + nb;
                    println!("hand-off file: {} bytes ({:.2} MB) with K/V as {:?}, encoded + written + synced in {:.3}s -> {}", total, total as f64 / 1e6, enc, t_w, path.display());
                }
            } else {
                let mut seq = toks.clone();
                let (ids, t_first, t_dec) = decode(&mut dev, &mut seq, a.gen, &a.out_logits)?;
                println!("last prompt token (first logits): {:.3}s; decode: {} tokens in {:.2}s ({:.1} tok/s)", t_first, a.gen, t_dec, a.gen as f64 / t_dec);
                wr_ids(&a.out_ids, &ids)?;
            }
        }
        "resume" => {
            let path = a.state.as_ref().context("--state")?;
            let t = Instant::now();
            let mut r = BufReader::with_capacity(1 << 22, std::fs::File::open(path).with_context(|| format!("state {}", path.display()))?);
            let mut hd = [0u8; 12];
            r.read_exact(&mut hd)?;
            if &hd[..8] != b"LBQ4HND1" {
                bail!("{} is not a qwen4 hand-off file", path.display());
            }
            let n = u32::from_le_bytes([hd[8], hd[9], hd[10], hd[11]]) as usize;
            let mut tb = vec![0u8; 4 * n];
            r.read_exact(&mut tb)?;
            let mut seq: Vec<u32> = tb.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let (cp, fenc) = DevCheckpoint::read_from(&mut r)?;
            let t_r = t.elapsed().as_secs_f64();
            if cp.len + 1 != n {
                bail!("hand-off file: {} tokens but a checkpoint of {}", n, cp.len);
            }
            if n + a.gen > a.cap {
                bail!("{n} prompt tokens + {} to generate do not fit the context of {}", a.gen, a.cap);
            }
            dev.check_fits(&cp)?;
            let t = Instant::now();
            dev.restore(&cp);
            let t_rs = t.elapsed().as_secs_f64();
            println!("hand-off file read + decoded (K/V {:?}) in {:.3}s; restored to the card in {:.3}s ({} tokens of state)", fenc, t_r, t_rs, cp.len);
            let (ids, t_first, t_dec) = decode(&mut dev, &mut seq, a.gen, &a.out_logits)?;
            println!("last prompt token (first logits, includes kernel compile on a fresh process): {:.3}s; decode: {} tokens in {:.2}s ({:.1} tok/s)", t_first, a.gen, t_dec, a.gen as f64 / t_dec);
            wr_ids(&a.out_ids, &ids)?;
        }
        other => bail!("--mode {other}: prefill, resume or local"),
    }
    let (hits, misses) = dev.expert_stats();
    println!("experts: {hits} hits, {misses} misses");
    if dev.qsa_tokens.get() > 0 {
        println!("QSA: {} attention steps (token x layer) gathered a selection instead of reading the whole cache", dev.qsa_tokens.get());
    }
    Ok(())
}

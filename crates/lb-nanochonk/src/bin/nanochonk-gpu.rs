//! nanochonk-gpu: NemoChonk Nano with its big products on cards and its routed experts in tiers (cards, RAM, the weight file).
//!
//!   nanochonk-gpu --model F --ids ids.txt --line 1 -n 16 --cards 1,2 --card-mb 15000,11000 --ram-mb 20000 [--counts USE.txt]
//!       Read the prompt (token ids, one prompt a line), write `n` tokens greedily; prints tokens a second, which tier served
//!       the expert look-ups, and the trips to the cards.
//!   ... --cpu                      the same on the processor alone (exact products, no engine): the yardstick
//!   ... --save P / --expect P      write, or compare with, `P.gen.txt` (the written tokens) and `P.logits.f32` (the logits
//!                                  after the prompt)
//!   ... --count-out USE.txt        write how often each expert was picked, in lb-pack's `layer expert count` form
//!   ... --self-check               the card kernels against the processor's row kernels on real rows of this file
//!   ... --no-dense                 only the experts on cards;  --disk-dir D  read the file tier from the same file names in D;
//!   ... --direct                   read the file tier past the page cache
//!
//! `--cards`: CUDA device numbers when built with `cuda`, else wgpu specs such as `discrete:1` (see `LB_WGPU_DEVICE`).

use anyhow::{anyhow, bail, Result};
use clap::Parser;
use lb_gguf::GgufSet;
use lb_nanochonk::dev::{dense_list, expert_layers, DevEngine, Knobs, Stats};
use lb_nanochonk::engine::Engine;
use lb_nanochonk::tiers::{self, Counts};
use lb_nanochonk::weights::{sub, FfnW};
use lb_nanochonk::{math, Model};
use lb_q4_gpu::Gpu;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Instant;

#[derive(Parser)]
#[command(about = "NemoChonk Nano on cards, experts in tiers")]
struct Args {
    #[arg(long)]
    model: PathBuf,
    /// One prompt a line, token ids separated by blanks.
    #[arg(long)]
    ids: Option<PathBuf>,
    #[arg(long, default_value_t = 1)]
    line: usize,
    #[arg(short, default_value_t = 16)]
    n: usize,
    #[arg(long, default_value = "0")]
    cards: String,
    /// What each card may hold in all, MB, one number a card.
    #[arg(long, default_value = "14000")]
    card_mb: String,
    #[arg(long, default_value_t = 16000)]
    ram_mb: usize,
    #[arg(long)]
    no_dense: bool,
    #[arg(long)]
    disk_dir: Option<PathBuf>,
    #[arg(long)]
    direct: bool,
    #[arg(long)]
    counts: Option<PathBuf>,
    #[arg(long)]
    count_out: Option<PathBuf>,
    #[arg(long)]
    cpu: bool,
    #[arg(long)]
    save: Option<String>,
    #[arg(long)]
    expect: Option<String>,
    #[arg(long)]
    self_check: bool,
    /// Product by product (about 145 trips a token) instead of a layer in one trip.
    #[arg(long)]
    trips: bool,
    /// The first layer of the second and every further card (default: by the cards' budgets).
    #[arg(long)]
    split: Option<String>,
    /// What each card may hold of routed experts, MB, one number a card (the dense matrices come on top); default: what
    /// --card-mb leaves after the dense matrices.
    #[arg(long)]
    expert_mb: Option<String>,
    /// Threads that compute the experts no card holds, on all sockets together (0: half the cores).
    #[arg(long, default_value_t = 0)]
    cold_threads: usize,
    /// The delta-net layers' step and state on the processor instead of on the cards.
    #[arg(long)]
    delta_host: bool,
    /// Most tokens of the prompt on their way through the layers at once (1: one after the other).
    #[arg(long, default_value_t = 64)]
    pipe: usize,
    /// No warm-up before the prompt: the times then hold the building of the kernels.
    #[arg(long)]
    cold_start: bool,
    /// Tokens of the prompt that go through a layer together (0: each with launches of its own).
    #[arg(long, default_value_t = 64)]
    block: usize,
    /// Another machine's expert host (`rdma://10.0.0.1:7412`) for the experts of the file tier.
    #[arg(long)]
    far: Option<String>,
    /// Write the experts of the file tier to this file, a `layer expert` line each: what the far machine is to hold
    /// (`lb-expert-host --hold @FILE`).
    #[arg(long)]
    file_list: Option<PathBuf>,
    /// How long a step waits for it before the file is used, milliseconds.
    #[arg(long, default_value_t = 50)]
    far_ms: u64,
    /// After the prompt: keep a copy of the state, write the tokens, go back to the copy and write them again. They must be the
    /// same (a kept state must hold everything, also what lives on the cards).
    #[arg(long)]
    check_state: bool,
}


fn rel(ours: &[f32], want: &[f32]) -> f64 {
    if ours.len() != want.len() {
        return f64::INFINITY;
    }
    let (mut num, mut den) = (0f64, 0f64);
    for (a, b) in ours.iter().zip(want) {
        num += ((*a - *b) as f64).powi(2);
        den += (*b as f64).powi(2);
    }
    (num / den.max(1e-300)).sqrt()
}

/// A fixed input that is not flat: values between -1 and 1 from a bit mix of the index.
fn probe(n: usize, seed: u64) -> Vec<f32> {
    (0..n as u64).map(|i| (((i + seed).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) as f32 / 8_388_608.0) - 1.0).collect()
}

fn main() -> Result<()> {
    let a = Args::parse();
    let g = GgufSet::open(&a.model).map_err(|e| anyhow!("{e}"))?;
    let mut m = Model::load(&g)?;
    m.round = false;
    m.picks = Some(Mutex::new(Counts::new()));
    let c = m.cfg.clone();
    let (layers, expert_bytes) = expert_layers(&m);
    println!("model: {} layers ({} with experts), {} experts a layer ({:.2} MB each), dense matrices {:.2} GB", c.n_layer, layers.len(), c.n_expert, expert_bytes as f64 / 1e6, dense_list(&m).iter().map(|w| w.bytes.len()).sum::<usize>() as f64 / 1e9);

    let mut stats: Option<Arc<Mutex<Stats>>> = None;
    let mut eng: Option<DevEngine> = None;
    if !a.cpu {
        let counts = match &a.counts {
            Some(f) => tiers::parse_counts(&std::fs::read_to_string(f)?).map_err(|e| anyhow!("{}: {e}", f.display()))?,
            None => Counts::new(),
        };
        let gpus: Vec<Gpu> = lb_nanochonk::dev::open_cards(&a.cards).map_err(|e| anyhow!(e))?;
        let card_mb: Vec<usize> = a.card_mb.split(',').map(|s| s.trim().parse().map_err(|_| anyhow!("--card-mb {s:?}"))).collect::<Result<_>>()?;
        let split: Vec<usize> = match &a.split {
            Some(t) => t.split(',').map(|s| s.trim().parse().map_err(|_| anyhow!("--split {s:?}"))).collect::<Result<_>>()?,
            None => Vec::new(),
        };
        let expert_mb: Vec<usize> = match &a.expert_mb {
            Some(t) => t.split(',').map(|s| s.trim().parse().map_err(|_| anyhow!("--expert-mb {s:?}"))).collect::<Result<_>>()?,
            None => Vec::new(),
        };
        let k = Knobs { cold_threads: a.cold_threads, expert_mb, card_mb, ram_mb: a.ram_mb, dense: !a.no_dense, disk_dir: a.disk_dir.clone(), direct: a.direct, chain: !a.trips && !a.self_check, split, delta_on_card: !a.delta_host, pipe: a.pipe, block: a.block, far: a.far.as_deref().map(|f| lb_nanochonk::far::FarKnobs { deadline: std::time::Duration::from_millis(a.far_ms), ..lb_nanochonk::far::FarKnobs::new(f) }) };
        let (e, l, s) = DevEngine::load(&m, &g, gpus, &k, &counts).map_err(|e| anyhow!(e))?;
        println!("loaded in {:.1} s; counts from {}", l.load_s, a.counts.as_ref().map_or("nowhere (layer order)".to_string(), |f| format!("{} ({} experts counted)", f.display(), counts.len())));
        for ci in 0..l.dense_bytes.len() {
            let last = l.first_layer.get(ci + 1).copied().unwrap_or(c.n_layer) - 1;
            println!("  card {ci} ({}): layers {} to {last}, dense {:.2} GB, {} experts {:.2} GB, trips {}", a.cards.split(',').nth(ci).unwrap_or("?"), l.first_layer[ci], l.dense_bytes[ci] as f64 / 1e9, l.experts_on_card[ci], l.expert_bytes[ci] as f64 / 1e9, if l.quick[ci] { "straight into its memory and out of RAM" } else { "through the queue" });
        }
        println!("  pass: {}{}", if l.chain { "a layer in one trip to its card" } else { "product by product" }, if l.delta_on_card { ", the delta-net layers' step and state on the cards" } else { "" });
        println!("  RAM tier: {} experts {:.2} GB; file tier: {} experts{}", l.experts_in_ram, l.ram_bytes as f64 / 1e9, l.experts_on_disk, if a.direct { " (read past the page cache)" } else { "" });
        if let Some(f) = &a.file_list {
            std::fs::write(f, l.file_tier.iter().map(|(il, e)| format!("{il} {e}\n")).collect::<String>())?;
        }
        if !l.far.is_empty() {
            println!("  far RAM: {}", l.far);
        }
        stats = Some(s);
        eng = Some(e);
    }

    if a.self_check {
        let mut e = eng.take().ok_or_else(|| anyhow!("--self-check needs cards"))?;
        let mut worst = 0f64;
        // one dense matrix of every shape, through the same call the model uses
        let mut seen = std::collections::HashSet::new();
        for w in dense_list(&m) {
            if !seen.insert((w.rows, w.cols, w.ty.name())) {
                continue;
            }
            let x = probe(w.cols, w.rows as u64);
            let ours = e.group(&[w], &x, &|_, _| Vec::new()).map_err(|e| anyhow!(e))?.pop().unwrap();
            if ours.is_empty() {
                println!("  dense {} {} x {}: not on a card", w.ty.name(), w.rows, w.cols);
                continue;
            }
            let want: Vec<f32> = (0..w.rows).map(|r| w.dot(r, &x)).collect();
            let d = rel(&ours, &want);
            worst = worst.max(d);
            println!("  dense {} {} x {}: card against processor {d:.2e}", w.ty.name(), w.rows, w.cols);
        }
        // the experts of the first and the last expert layer: ten picked ones each, wherever their tier is
        for &il in [layers[0], *layers.last().unwrap()].iter() {
            let FfnW::Moe { moe, .. } = &m.w.layers[il].ffn else { unreachable!() };
            let ids: Vec<usize> = (0..10).map(|k| (k * 53 + il * 7) % c.n_expert).collect();
            let (x, narrow) = (probe(c.n_embd, 11), probe(c.latent, 13));
            let (ys, shared) = e.moe(il, moe, &x, &narrow, &ids, c.relu_clamp).map_err(|e| anyhow!(e))?;
            let mut dmax = 0f64;
            for (y, &ex) in ys.iter().zip(&ids) {
                dmax = dmax.max(rel(y, &m.expert(moe, ex, &narrow)));
            }
            let mut h: Vec<f32> = (0..moe.ff).map(|r| moe.up_shexp.dot(r, &x)).collect();
            math::relu_sqr(&mut h, c.relu_clamp);
            let want: Vec<f32> = (0..c.n_embd).map(|r| moe.down_shexp.dot(r, &h)).collect();
            let ds = rel(&shared, &want);
            worst = worst.max(dmax).max(ds);
            println!("  layer {il}: ten experts (up, activation, down) worst {dmax:.2e}; shared expert {ds:.2e}");
            let _ = sub(&moe.up_exps, 0, moe.ff);
        }
        if let Some(s) = &stats {
            println!("  look-ups in this check: {}", s.lock().unwrap().served.line());
        }
        println!("SELF-CHECK worst {worst:.2e} ({})", if worst < 1e-4 { "within 1e-4" } else { "NOT within 1e-4" });
        if worst >= 1e-4 {
            std::process::exit(1);
        }
        return Ok(());
    }

    if let Some(e) = eng.take() {
        m.engine = Some(Mutex::new(Box::new(e)));
        if !a.cold_start {
            let t = Instant::now();
            m.warm_up()?;
            println!("  warm-up {:.1} s", t.elapsed().as_secs_f64());
            if let Some(s) = &stats {
                *s.lock().unwrap() = Stats::default();
            }
            lb_nanochonk::prof::reset();
        }
    }
    let ids_file = a.ids.as_ref().ok_or_else(|| anyhow!("--ids FILE (one prompt a line)"))?;
    let text = std::fs::read_to_string(ids_file)?;
    let line = text.lines().nth(a.line - 1).ok_or_else(|| anyhow!("{} has no line {}", ids_file.display(), a.line))?;
    let ids: Vec<u32> = line.split_whitespace().map(|x| x.parse().map_err(|_| anyhow!("{x:?} is not a token id"))).collect::<Result<_>>()?;
    if ids.is_empty() {
        bail!("an empty prompt");
    }
    let mut st = m.new_state();
    let t0 = Instant::now();
    let mut logits = m.forward_all(&mut st, &ids, true)?.ok_or_else(|| anyhow!("no logits after the prompt"))?;
    let read_s = t0.elapsed().as_secs_f64();
    let after_prompt = logits.clone();
    let kept = if a.check_state {
        m.sync_state(&mut st)?;
        Some(st.clone())
    } else {
        None
    };
    // the times by part are given for the prompt and for the written tokens apart: the prompt's first token also builds every kernel
    if lb_nanochonk::prof::on() {
        print!("where the time went (prompt, a token):\n{}", lb_nanochonk::prof::report(ids.len()));
    }
    lb_nanochonk::prof::reset();
    let trips_prompt = stats.as_ref().map(|s| *s.lock().unwrap());
    let t1 = Instant::now();
    let mut gen: Vec<u32> = Vec::new();
    for _ in 0..a.n {
        let top = math::argmax(&logits) as u32;
        gen.push(top);
        logits = m.forward(&mut st, top, true, None)?.unwrap();
    }
    let write_s = t1.elapsed().as_secs_f64();
    if let Some(mut st2) = kept {
        let (mut again, mut lg) = (Vec::new(), after_prompt.clone());
        for _ in 0..a.n {
            let top = math::argmax(&lg) as u32;
            again.push(top);
            lg = m.forward(&mut st2, top, true, None)?.unwrap();
        }
        let d = rel(&lg, &logits);
        println!("kept state: went back to the end of the prompt and wrote again: {} of {} tokens the same, last logits differ by {d:.2e}", again.iter().zip(&gen).take_while(|(x, y)| x == y).count(), gen.len());
        if again != gen || d > 1e-6 {
            println!("THE KEPT STATE DID NOT HOLD EVERYTHING");
            std::process::exit(1);
        }
    }
    println!("read {} tokens in {read_s:.2} s ({:.2} a second); wrote {} tokens in {write_s:.2} s ({:.2} a second)", ids.len(), ids.len() as f64 / read_s, gen.len(), gen.len() as f64 / write_s.max(1e-9));
    println!("written: {}", gen.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(" "));
    if lb_nanochonk::prof::on() {
        print!("where the time went (written tokens):\n{}", lb_nanochonk::prof::report(gen.len()));
    }
    if let Some(s) = &stats {
        let s = *s.lock().unwrap();
        let tokens = (ids.len() + gen.len()) as f64;
        println!("expert look-ups: {}", s.served.line());
        println!("trips to cards: {} ({:.0} a token), in them {:.2} s; processor on RAM and file experts {:.2} s", s.trips, s.trips as f64 / tokens, s.trip_s, s.cpu_expert_s);
        if let (Some(p), true) = (trips_prompt, !gen.is_empty()) {
            println!("written tokens alone: {:.1} ms a token in trips, {:.1} ms a token on RAM and file experts", 1e3 * (s.trip_s - p.trip_s) / gen.len() as f64, 1e3 * (s.cpu_expert_s - p.cpu_expert_s) / gen.len() as f64);
        }
        if s.served.disk > 0 && s.served.disk_s > 0.0 {
            println!("file tier: {:.1} MB read in {:.2} s ({:.0} MB/s, the readers' time added up)", s.served.disk_bytes as f64 / 1e6, s.served.disk_s, s.served.disk_bytes as f64 / 1e6 / s.served.disk_s.max(1e-9));
        } else if s.served.disk > 0 {
            println!("file tier: {:.1} MB used straight from the mapped file", s.served.disk_bytes as f64 / 1e6);
        }
    }
    if let Some(f) = &a.count_out {
        let picks = m.picks.as_ref().unwrap().lock().unwrap();
        std::fs::write(f, tiers::format_counts(&picks))?;
        println!("counts of {} experts written to {}", picks.len(), f.display());
    }
    if let Some(p) = &a.save {
        std::fs::write(format!("{p}.gen.txt"), gen.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(" "))?;
        std::fs::write(format!("{p}.logits.f32"), after_prompt.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
        println!("saved {p}.gen.txt and {p}.logits.f32");
    }
    if let Some(p) = &a.expect {
        let want: Vec<u32> = std::fs::read_to_string(format!("{p}.gen.txt"))?.split_whitespace().map(|x| x.parse().unwrap()).collect();
        let lw: Vec<f32> = std::fs::read(format!("{p}.logits.f32"))?.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        let n = gen.len().min(want.len());
        let same = gen.iter().zip(&want).take_while(|(a, b)| a == b).count();
        let d = rel(&after_prompt, &lw);
        let top = (math::argmax(&after_prompt), math::argmax(&lw));
        println!("against {p}: logits after the prompt differ by {d:.2e}, top token {} / {}; written tokens equal: {same} of {n}", top.0, top.1);
        if same < n || top.0 != top.1 {
            println!("NOT THE SAME as the yardstick");
            std::process::exit(1);
        }
        println!("THE SAME as the yardstick");
    }
    Ok(())
}

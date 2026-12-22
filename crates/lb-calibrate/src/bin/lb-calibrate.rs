//! `lb-calibrate topology` — what cards this box has (driver counters).
//! `lb-calibrate tune --bench a.json [--bench b.json ...] --scrapes DIR [--budget-mb N ...] --out staging.json`
//!     fit the staged sets on the train split, simulate every candidate on the held-out split, write the best.
//! `lb-calibrate sweep --bench a.json --scrapes DIR --k 24 [--cards 2]` — bandwidth / k sensitivity tables.
use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use lb_calibrate::sim::{simulate, MissPolicy, SimConfig};
use lb_calibrate::timings::{load_bench, CardTimings, HostTimings, EXPERT_BYTES};
use lb_calibrate::trace::{coverage, top_k, Trace};
use lb_calibrate::tune::{best_config, bw_sweep, slots_for, TuneInput};
use std::path::PathBuf;

#[derive(Parser)]
struct Args {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    Topology,
    Tune {
        #[arg(long = "bench", required = true)]
        benches: Vec<PathBuf>,
        #[arg(long)]
        scrapes: PathBuf,
        /// Expert-pool budget per card (MB), same order as --bench; default: that card's free VRAM minus 1024 reserve, only when the card has a free-VRAM figure (lb-gpu-bench does not record one, so pass this).
        #[arg(long = "budget-mb")]
        budgets: Vec<f64>,
        #[arg(long, default_value_t = 40)]
        n_layer: usize,
        #[arg(long, default_value_t = 64)]
        n_expert: usize,
        /// Every k-th request is held out.
        #[arg(long, default_value_t = 4)]
        holdout_every: usize,
        #[arg(long, default_value = "LFM2.5-24B-A2B-QAD-Q4_0")]
        model: String,
        #[arg(long)]
        out: Option<PathBuf>,
        /// Add a hypothetical card: NAME:COMPUTE_SCALE:H2D_MB_S:VRAM_MB (compute relative to the first bench card).
        #[arg(long = "hypothetical")]
        hypothetical: Vec<String>,
        #[arg(long, default_value_t = 12)]
        top: usize,
    },
    Sweep {
        #[arg(long = "bench", required = true)]
        benches: Vec<PathBuf>,
        #[arg(long)]
        scrapes: PathBuf,
        #[arg(long = "budget-mb")]
        budgets: Vec<f64>,
        #[arg(long, default_value_t = 24)]
        k: usize,
        #[arg(long, default_value_t = 1)]
        cards: usize,
        #[arg(long, default_value_t = 40)]
        n_layer: usize,
        #[arg(long, default_value_t = 64)]
        n_expert: usize,
        #[arg(long, default_value_t = 4)]
        holdout_every: usize,
        #[arg(long = "hypothetical")]
        hypothetical: Vec<String>,
        /// Where the dense part runs: gpu (default) or cpu (activations visit the host every layer).
        #[arg(long, default_value = "gpu")]
        dense: String,
        /// Use only this card index from the --bench/--hypothetical list as the single card.
        #[arg(long)]
        card: Option<usize>,
    },
    /// Replay a seat's scrapes under the engine's measured-miss rule (lb-qwen4 `LB_Q4_LANE`) and under other ways of bringing
    /// experts onto the card with the same room: milliseconds a token that the misses make, by the costs the engine measured.
    Lane {
        /// Folder of the seat's scrape files.
        #[arg(long)]
        scrapes: PathBuf,
        /// The routing profile the engine starts from (`LB_Q4_PROFILE`); without one the layers start as the engine does without.
        #[arg(long)]
        profile: Option<PathBuf>,
        #[arg(long, default_value_t = 40)]
        n_layer: usize,
        #[arg(long, default_value_t = 256)]
        n_expert: usize,
        #[arg(long, default_value_t = 8)]
        k: usize,
        /// Layers whose experts are all on the card (`LB_Q4_RES`).
        #[arg(long, default_value_t = 6)]
        resident: usize,
        /// Experts on the card in the other layers, in all: the engine's log line "pinned N hot experts".
        #[arg(long)]
        pinned: usize,
        /// CPU milliseconds for 1, 2, 4 and k experts: the engine's log line "measured: ... CPU 1/2/4/8 = ...".
        #[arg(long, value_delimiter = ',', required = true)]
        cpu_ms: Vec<f64>,
        /// Milliseconds to copy 1, 2, 4 and k experts to the card, from the same line.
        #[arg(long, value_delimiter = ',', required = true)]
        copy_ms: Vec<f64>,
        /// Tokens in which a use loses half its weight (`LB_Q4_HEAT_HALF`).
        #[arg(long, default_value_t = 128)]
        half: usize,
        /// Swaps allowed a token (`LB_Q4_SWAPS`).
        #[arg(long, default_value_t = 4)]
        swaps: usize,
        /// Tokens of a prompt batch (`LB_Q4_BATCH`).
        #[arg(long, default_value_t = 256)]
        batch: usize,
        /// Milliseconds a token the seat answers at as built: turns the miss work of the other ways into tokens a second.
        #[arg(long)]
        token_ms: Option<f64>,
        #[arg(long)]
        model: Option<String>,
        #[arg(long)]
        seat: Option<String>,
        /// Also replay "as built" with these numbers of swaps a token.
        #[arg(long, value_delimiter = ',')]
        try_swaps: Vec<usize>,
        /// Also replay "as built" with these half-lives of use.
        #[arg(long, value_delimiter = ',')]
        try_half: Vec<usize>,
        #[arg(long)]
        out: Option<PathBuf>,
    },
}

/// A routing profile as the engine writes it (`lb_qwen4::dev::save_profile`): "LBQ4PRF1", layers, experts, then one count each.
fn read_profile(path: &std::path::Path, n_layer: usize, n_expert: usize) -> Result<Vec<u32>> {
    let b = std::fs::read(path).with_context(|| path.display().to_string())?;
    anyhow::ensure!(b.len() >= 16 && &b[..8] == b"LBQ4PRF1", "{} is not a routing profile", path.display());
    let (nl, ne) = (u32::from_le_bytes(b[8..12].try_into()?) as usize, u32::from_le_bytes(b[12..16].try_into()?) as usize);
    anyhow::ensure!(nl == n_layer && ne == n_expert && b.len() == 16 + 4 * nl * ne, "the profile is {nl} layers x {ne} experts, asked for {n_layer} x {n_expert}");
    Ok(b[16..].chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

fn load_all(benches: &[PathBuf], hyps: &[String]) -> Result<(Vec<CardTimings>, HostTimings)> {
    let mut cards = Vec::new();
    let mut host = None;
    for b in benches {
        let (c, h) = load_bench(b)?;
        cards.push(c);
        host.get_or_insert(h);
    }
    for h in hyps {
        let f: Vec<&str> = h.split(':').collect();
        anyhow::ensure!(f.len() == 4, "--hypothetical NAME:COMPUTE_SCALE:H2D_MB_S:VRAM_MB");
        cards.push(CardTimings::hypothetical(f[0], &cards[0], f[1].parse()?, f[2].parse()?, f[3].parse()?));
    }
    Ok((cards, host.context("at least one --bench")?))
}

fn main() -> Result<()> {
    match Args::parse().cmd {
        Cmd::Topology => {
            for c in lb_calibrate::topology::probe() {
                println!("{}", serde_json::to_string(&c)?);
            }
        }
        Cmd::Tune { benches, scrapes, budgets, n_layer, n_expert, holdout_every, model, out, hypothetical, top } => {
            let (cards, host) = load_all(&benches, &hypothetical)?;
            let budgets_mb = lb_calibrate::timings::budgets_for(&cards, &budgets)?;
            let trace = Trace::load_dir(&scrapes, n_layer, n_expert)?;
            let (train, test) = trace.split(holdout_every);
            eprintln!("trace: {} requests / {} tokens; train {} tokens, held out {} tokens", trace.requests.len(), trace.n_tokens(), train.n_tokens(), test.n_tokens());
            for (c, b) in cards.iter().zip(&budgets_mb) {
                eprintln!("card {}: expert {:.3} ms, h2d {:.0} MB/s, budget {b:.0} MB = {} slots{}", c.name, c.expert_ms, c.h2d_mb_s, slots_for(*b), if c.measured { "" } else { " (hypothetical)" });
            }
            eprintln!("host: cpu expert {:.3} ms, head {:.1} ms", host.cpu_expert_ms, host.cpu_head_ms);
            let inp = TuneInput { cards, budgets_mb, host, train: &train, test: &test, ks: vec![8, 12, 16, 24, 32, 48, 64], lookaheads: vec![1, 2], dense_options: vec![true, false] };
            let (best, cands) = best_config(&inp, &model).context("no feasible configuration")?;
            println!("{:>5} {:>3} {:>3} {:>8} {:>5} {:>5} {:>8} {:>7} {:>7} {:>8} {:>8}", "cards", "k", "la", "miss", "dyn", "dense", "tok/s", "hit%", "stall%", "cpu ms", "stage MB");
            for c in cands.iter().take(top) {
                println!(
                    "{:>5} {:>3} {:>3} {:>8} {:>5} {:>5} {:>8.2} {:>7.1} {:>7.1} {:>8.1} {:>8.1}",
                    c.n_cards, c.k, c.lookahead, format!("{:?}", c.miss_policy), c.dynamic_admit, if c.dense_on_gpu { "gpu" } else { "cpu" },
                    c.result.tok_s, 100.0 * c.result.hit_rate, c.result.stall_pct, c.result.cpu_ms_per_token, c.result.staged_mb_per_token
                );
            }
            println!("\nbest: {} card(s), k={} per layer, lookahead {}, {:?} misses, dynamic admit {}, dense on {} -> {:.2} tok/s predicted ({:.1}% hits, {:.1}% stall); held-out coverage of the staged sets {:.1}%",
                best.cards.len(), best.k_per_layer, best.lookahead, best.miss_policy, best.dynamic_admit, if best.dense_on_gpu { "gpu" } else { "cpu" },
                best.predicted.tok_s, 100.0 * best.predicted.hit_rate, best.predicted.stall_pct, 100.0 * best.held_out_coverage);
            if let Some(p) = out {
                std::fs::write(&p, serde_json::to_string_pretty(&best)?)?;
                eprintln!("wrote {}", p.display());
            }
        }
        Cmd::Lane { scrapes, profile, n_layer, n_expert, k, resident, pinned, cpu_ms, copy_ms, half, swaps, batch, token_ms, model, seat, try_swaps, try_half, out } => {
            anyhow::ensure!(cpu_ms.len() == 4 && copy_ms.len() == 4, "--cpu-ms and --copy-ms take four numbers each: for 1, 2, 4 and k experts");
            let four = |v: &[f64]| -> [f64; 4] { [v[0], v[1], v[2], v[3]] };
            let costs = lb_calibrate::lane::costs_from_line(k, four(&cpu_ms), four(&copy_ms));
            let profile = match &profile {
                Some(p) => read_profile(p, n_layer, n_expert)?,
                None => Vec::new(),
            };
            let routes = lb_calibrate::lane::Routes::load(&scrapes, n_layer, n_expert, k, model.as_deref(), seat.as_deref())?;
            lane_report(&routes, lb_calibrate::lane::Setup { resident, pinned, profile, costs, half, swaps, batch }, token_ms, &try_swaps, &try_half, out)?;
        }
        Cmd::Sweep { benches, scrapes, budgets, k, cards: n, n_layer, n_expert, holdout_every, hypothetical, dense, card } => {
            let (mut cards, host) = load_all(&benches, &hypothetical)?;
            let mut budgets_mb = lb_calibrate::timings::budgets_for(&cards, &budgets)?;
            if let Some(ci) = card {
                cards = vec![cards[ci].clone()];
                budgets_mb = vec![budgets_mb[ci]];
            }
            let trace = Trace::load_dir(&scrapes, n_layer, n_expert)?;
            let (train, test) = trace.split(holdout_every);
            let hist = train.histogram();
            println!("held-out coverage by k (top-k of the train histogram):");
            for kk in [8, 12, 16, 24, 32, 48, 64] {
                println!("  k={kk:>2}: {:.1}%  ({:.0} MB per layer, {:.1} GB for 38 layers)", 100.0 * coverage(&test, &top_k(&hist, kk)), kk as f64 * EXPERT_BYTES as f64 / 1e6, 38.0 * kk as f64 * EXPERT_BYTES as f64 / 1e9);
            }
            let n = n.min(cards.len()).max(1);
            let mut cfg = SimConfig::single_card(cards[0].clone(), host, slots_for(budgets_mb[0]), k);
            cfg.cards = cards[..n].to_vec();
            cfg.slots = budgets_mb[..n].iter().map(|&b| slots_for(b)).collect();
            cfg.dense_on_gpu = dense != "cpu";
            let staged = top_k(&hist, k);
            for mp in [MissPolicy::Cpu, MissPolicy::Best] {
                cfg.miss_policy = mp;
                println!("\n{n} card(s), k={k}, misses {mp:?}: bandwidth sensitivity (x measured h2d)");
                println!("{:>6} {:>8} {:>7} {:>7} {:>9} {:>9}", "bw x", "tok/s", "hit%", "stall%", "stage MB", "od MB");
                for (s, r) in bw_sweep(&cfg, &test, &staged, &[0.25, 0.5, 1.0, 2.0, 4.0, 8.0]) {
                    println!("{s:>6.2} {:>8.2} {:>7.1} {:>7.1} {:>9.1} {:>9.1}", r.tok_s, 100.0 * r.hit_rate, r.stall_pct, r.staged_mb_per_token, r.ondemand_mb_per_token);
                }
            }
            cfg.miss_policy = MissPolicy::Cpu;
            let r = simulate(&cfg, &test, &staged);
            println!("\nbreakdown per token at bw x1 (Cpu misses): dense {:.1} ms, gpu experts {:.1} ms, cpu experts {:.1} ms, handoff {:.2} ms, stall {:.1} ms, total {:.1} ms; static cards {:?}", r.dense_ms_per_token, r.gpu_ms_per_token, r.cpu_ms_per_token, r.handoff_ms_per_token, r.stall_ms_per_token, r.ms_per_token, r.static_cards);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn lane_report(routes: &lb_calibrate::lane::Routes, setup: lb_calibrate::lane::Setup, token_ms: Option<f64>, try_swaps: &[usize], try_half: &[usize], out: Option<PathBuf>) -> Result<()> {
    use lb_calibrate::lane::{replay, Outcome, Setup, Way};
    let (answers, prompts): (Vec<_>, Vec<_>) = routes.requests.iter().partition(|r| r.answer);
    println!("{} answers ({} tokens) and {} prompts ({} tokens), oldest first", answers.len(), answers.iter().map(|r| r.tokens.len()).sum::<usize>(), prompts.len(), prompts.iter().map(|r| r.tokens.len()).sum::<usize>());
    let c = &setup.costs;
    println!("costs: one expert {:.2} ms on the CPU, {:.2} ms to copy; of 1..{} misses the CPU takes {:?}; a swap must gain {:.1} uses; a prompt copies an expert from {} uses in a batch", c.cpu_ms[1], c.copy_ms[1], routes.k, &c.to_cpu[1..], c.margin(), c.copy_from());
    let mut rows: Vec<(String, Outcome)> = Way::ALL.iter().map(|&w| (w.name().to_string(), replay(routes, &setup, w))).collect();
    for &swaps in try_swaps {
        let s = Setup { swaps, costs: setup.costs.clone(), profile: setup.profile.clone(), ..setup_copy(&setup) };
        rows.push((format!("as built, {swaps} swaps a token"), replay(routes, &s, Way::AsBuilt)));
    }
    for &half in try_half {
        let s = Setup { half, costs: setup.costs.clone(), profile: setup.profile.clone(), ..setup_copy(&setup) };
        rows.push((format!("as built, use fades in {half} tokens"), replay(routes, &s, Way::AsBuilt)));
    }
    let built = rows[0].1.answers.miss_ms();
    println!("\nanswers, a token: {:<48} {:>8} {:>8} {:>8} {:>9} {:>8}", "", "on CPU", "copies", "miss ms", "of picks", "tok/s");
    for (name, o) in &rows {
        let a = &o.answers;
        let copies = a.per_token((a.copied_now + a.swapped + a.ahead) as f64);
        let speed = token_ms.map_or("-".to_string(), |t| format!("{:.1}", 1000.0 / (t - built + a.miss_ms())));
        let ahead = if a.ahead > 0 { format!("  ({:.0} % of the copies ahead were used by their token)", 100.0 * a.ahead_used as f64 / a.ahead as f64) } else { String::new() };
        println!("  {:<64} {:>8.2} {:>8.2} {:>8.2} {:>8.1}% {:>8}{ahead}", name, a.per_token(a.on_cpu as f64), copies, a.miss_ms(), 100.0 * a.on_cpu as f64 / a.picks.max(1) as f64, speed);
    }
    println!("\nprompts, a token: {:<48} {:>8} {:>8} {:>8}", "", "on CPU", "copies", "miss ms");
    for (name, o) in &rows {
        let p = &o.prompts;
        println!("  {:<64} {:>8.2} {:>8.2} {:>8.2}", name, p.per_token(p.on_cpu as f64), p.per_token((p.copied_now + p.swapped + p.ahead) as f64), p.miss_ms());
    }
    if token_ms.is_some() {
        println!("\ntok/s: the seat's measured time a token, with the miss work of each way in place of the miss work as built. In the engine the CPU's part overlaps the card's own experts, so a gain here is the most it can be.");
    }
    if let Some(out) = out {
        let json: Vec<_> = rows.iter().map(|(name, o)| serde_json::json!({"way": name, "answers": o.answers, "prompts": o.prompts})).collect();
        std::fs::write(&out, serde_json::to_string_pretty(&serde_json::json!({"token_ms_as_built": token_ms, "rows": json}))?)?;
        println!("written: {}", out.display());
    }
    Ok(())
}

fn setup_copy(s: &lb_calibrate::lane::Setup) -> lb_calibrate::lane::Setup {
    lb_calibrate::lane::Setup { resident: s.resident, pinned: s.pinned, profile: Vec::new(), costs: s.costs.clone(), half: s.half, swaps: s.swaps, batch: s.batch }
}

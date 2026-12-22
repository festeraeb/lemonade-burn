//! `lb-pack`: which experts belong on the card, from our own recorded routing.
//!
//!   zstd -dc DAY.tar.zst | lb-pack fold --tar --tag DAY --out DIR [--model ID]... [--topics T.tsv]
//!   lb-pack replay --model FILE.gguf --data DIR/ID [--card-gib 8,12,16] [--topics T.tsv] [--json OUT]
//!   lb-pack plan --model FILE.gguf --data DIR/ID (--live [--card N] | --card-kind K --free-mib M) [--write DIR]
//!   lb-pack show DIR/ID--KIND.json

use anyhow::{bail, Context, Result};
use clap::{Args, Parser, Subcommand};
use lb_calibrate::fleet::model;
use lb_calibrate::pack::{fold, load, replay};
use std::path::PathBuf;

#[derive(Parser)]
#[command(name = "lb-pack", about = "Expert packing from recorded routing: fold recordings, replay layouts, plan a load")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Turn routing scrapes into one compact file per model
    Fold(FoldArgs),
    /// Build layouts on the earlier recordings and score them on the later ones (no speed measurement)
    Replay(ReplayArgs),
    /// What of a model goes on the card, into RAM and stays on disk, with bytes per line
    Plan(PlanArgs),
    /// Print a saved packing profile
    Show { file: PathBuf },
}

#[derive(Args)]
struct PlanArgs {
    #[arg(long)]
    model: PathBuf,
    /// Folder of .lbr files, or a `layer expert count` file; without it the plan has no expert choice
    #[arg(long)]
    data: Option<PathBuf>,
    /// Model id for the profile name (default: the data folder's name, else the file's name)
    #[arg(long)]
    id: Option<String>,
    /// Read the free memory of this machine's cards now (all-smi)
    #[arg(long, conflicts_with = "free_mib")]
    live: bool,
    /// Same, from a saved `all-smi snapshot --format json` (another machine)
    #[arg(long, conflicts_with_all = ["live", "free_mib"])]
    snapshot: Option<PathBuf>,
    /// Which card of the snapshot
    #[arg(long, default_value_t = 0)]
    card: usize,
    /// Card kind as in card-speeds.json (t10, p100, mi25, rtx2060, ...)
    #[arg(long)]
    card_kind: Option<String>,
    /// Free card memory, when it is not read
    #[arg(long)]
    free_mib: Option<u64>,
    /// Free host RAM (default: this machine's now)
    #[arg(long)]
    ram_mib: Option<u64>,
    /// Room on a fast disk (Optane, or an SSD beside a file on spinning disks) for experts the RAM does not hold
    #[arg(long, default_value_t = 0)]
    optane_mib: u64,
    #[arg(long, default_value_t = 16384)]
    ctx: usize,
    #[arg(long, value_enum, default_value = "f16")]
    kv: load::Kv,
    #[arg(long, default_value_t = 1024)]
    reserve_mib: u64,
    #[arg(long, value_enum, default_value = "auto")]
    layout: load::Layout,
    /// Recorded tokens the split between whole layers and ring is tried on
    #[arg(long, default_value_t = 3000)]
    sample_tokens: usize,
    #[arg(long, default_value = "/codebase/repos/cesaropsserver/var/card-speeds.json")]
    speeds: PathBuf,
    #[arg(long, default_value = "/codebase/repos/cesaropsserver/var/outside-recipes.json")]
    outside: PathBuf,
    /// Save the profile and the use counts here
    #[arg(long, env = "LB_PACK_DIR")]
    write: Option<PathBuf>,
}

#[derive(Args)]
struct FoldArgs {
    /// Read a tar stream from stdin
    #[arg(long)]
    tar: bool,
    /// Folders with scrape files
    dirs: Vec<PathBuf>,
    #[arg(long)]
    out: PathBuf,
    /// Name of the output file inside each model's folder
    #[arg(long)]
    tag: String,
    /// Only these model ids (default: all)
    #[arg(long = "model")]
    models: Vec<String>,
    /// request_id<TAB>prompt kind
    #[arg(long)]
    topics: Option<PathBuf>,
}

#[derive(Args)]
struct ReplayArgs {
    #[arg(long)]
    model: PathBuf,
    /// Folder of .lbr files (one model)
    #[arg(long)]
    data: PathBuf,
    /// Card sizes; expert budget = size minus the non-expert weights, the context and the reserve
    #[arg(long, value_delimiter = ',', default_value = "8,12,16")]
    card_gib: Vec<f64>,
    /// Also score a budget of this share of the expert bytes (repeatable list, e.g. 0.14)
    #[arg(long, value_delimiter = ',')]
    fraction: Vec<f64>,
    #[arg(long, default_value_t = 16384)]
    ctx: usize,
    /// Card memory for work buffers, the runtime and the display
    #[arg(long, default_value_t = 1024)]
    reserve_mib: u64,
    /// Score prompt tokens instead of generated ones
    #[arg(long)]
    prefill: bool,
    #[arg(long, default_value_t = 0.7)]
    share: f64,
    /// Score at most this many tokens (0 = all)
    #[arg(long, default_value_t = 0)]
    test_tokens: usize,
    /// Tokens the splits between whole layers and ring are tried on
    #[arg(long, default_value_t = 3000)]
    split_tokens: usize,
    #[arg(long, default_value_t = 3)]
    swap_every: usize,
    #[arg(long, default_value_t = 32)]
    swap_max: usize,
    #[arg(long, default_value_t = 0.98)]
    swap_decay: f64,
    #[arg(long)]
    topics: Option<PathBuf>,
    #[arg(long)]
    json: Option<PathBuf>,
}

fn topics(p: &Option<PathBuf>) -> Result<fold::TopicTable> {
    p.as_ref().map_or(Ok(Default::default()), |p| fold::TopicTable::read(p))
}

fn run_fold(a: FoldArgs) -> Result<()> {
    let mut f = fold::Folder::new(&a.out, &a.tag, a.models, topics(&a.topics)?);
    if a.tar {
        fold::tar_files(std::io::BufReader::with_capacity(1 << 20, std::io::stdin().lock()), |b| f.push(b))?;
    }
    let mut dirs = a.dirs;
    while let Some(d) = dirs.pop() {
        let mut names: Vec<PathBuf> = std::fs::read_dir(&d).with_context(|| d.display().to_string())?.filter_map(|e| Some(e.ok()?.path())).collect();
        names.sort();
        for p in names {
            if p.is_dir() {
                dirs.push(p);
            } else if p.extension().is_some_and(|x| x == "json" || x == "jsonl") {
                f.push(std::fs::read(&p)?)?;
            }
        }
    }
    let t = f.finish()?;
    for (m, (r, n)) in &t.records {
        println!("{}\t{m}\t{r} records\t{n} tokens", a.tag);
    }
    println!("{}\tunreadable {}\tother models {}", a.tag, t.unreadable, t.other_models);
    Ok(())
}

fn run_replay(a: ReplayArgs) -> Result<()> {
    let m = model::from_gguf(&a.model)?;
    let recs = fold::read_dir(&a.data)?;
    let name = a.data.file_name().and_then(|x| x.to_str()).unwrap_or("model").to_string();
    let s = replay::Shape::of(&m);
    if s.expert_bytes_total() == 0 {
        bail!("{}: no stacked expert tensors (*_exps) in this file", a.model.display());
    }
    let need = m.dense_card_bytes() + m.kv_bytes(a.ctx) + (a.reserve_mib << 20);
    let mut budgets: Vec<(String, usize)> = Vec::new();
    println!("experts {:.2} GB in the file, other weights on the card {:.2} GB, context {} at f16 {:.2} GB, reserve {} MiB", s.expert_bytes_total() as f64 / 1e9, m.dense_card_bytes() as f64 / 1e9, a.ctx, m.kv_bytes(a.ctx) as f64 / 1e9, a.reserve_mib);
    for g in &a.card_gib {
        match ((g * (1u64 << 30) as f64) as u64).checked_sub(need) {
            Some(b) if b > 0 => budgets.push((format!("{g} GiB"), b as usize)),
            _ => println!("{g} GiB card: the other weights and the context alone do not fit"),
        }
    }
    budgets.extend(a.fraction.iter().map(|f| (format!("{:.0}% held", f * 100.0), (f * s.expert_bytes_total() as f64) as usize)));
    let k = replay::Knobs { share: a.share, decode: !a.prefill, test_tokens: a.test_tokens, split_tokens: a.split_tokens, swap_every: a.swap_every, swap_max: a.swap_max, swap_decay: a.swap_decay };
    let r = replay::run(&name, &m, &recs, &budgets, &topics(&a.topics)?.names, &k);
    print!("{}", r.text());
    if let Some(p) = a.json {
        std::fs::write(&p, serde_json::to_string_pretty(&r)?).with_context(|| p.display().to_string())?;
    }
    Ok(())
}

fn run_plan(a: PlanArgs) -> Result<()> {
    let m = model::from_gguf(&a.model)?;
    let s = replay::Shape::of(&m);
    let snap = match (&a.snapshot, a.live) {
        (Some(p), _) => Some((std::fs::read_to_string(p)?, p.display().to_string())),
        (None, true) => {
            let o = std::process::Command::new("all-smi").args(["snapshot", "--format", "json"]).output().context("all-smi")?;
            if !o.status.success() {
                bail!("all-smi snapshot failed: {}", String::from_utf8_lossy(&o.stderr).trim());
            }
            Some((String::from_utf8(o.stdout)?, "all-smi now".to_string()))
        }
        _ => None,
    };
    let (kind, free, source) = match (snap, a.free_mib) {
        (Some((text, from)), _) => {
            let cards = load::cards_of_snapshot(&text)?;
            let (name, free) = cards.get(a.card).with_context(|| format!("card {} of {}", a.card, cards.len()))?.clone();
            let kind = a.card_kind.or_else(|| load::card_kind(&a.speeds, &name)).with_context(|| format!("no kind known for {name}: give --card-kind"))?;
            (kind, free, format!("card {} {name}, {from}", a.card))
        }
        (None, Some(f)) => (a.card_kind.context("--free-mib needs --card-kind")?, f << 20, "free memory as given".to_string()),
        _ => bail!("give --live, --snapshot FILE or --free-mib N with --card-kind K"),
    };
    let stem = |p: &std::path::Path| p.file_name().and_then(|x| x.to_str()).map(|x| x.trim_end_matches(".use.txt").trim_end_matches(".gguf").to_string());
    let id = a.id.or_else(|| a.data.as_deref().and_then(stem)).or_else(|| stem(&a.model)).context("--id")?;
    let (mut recs, mut hist) = (Vec::new(), None);
    if let Some(d) = &a.data {
        if d.is_dir() {
            recs = fold::read_dir(d)?;
            // generated tokens say what a card needs while it answers; prompt batches only stand in when there are few
            let dec: u64 = recs.iter().filter(|r| r.decode).map(|r| r.n_tok as u64).sum();
            let only = dec >= 10_000;
            let used = || recs.iter().filter(move |r| r.decode || !only);
            let days: Vec<u64> = used().map(|r| r.epoch).filter(|e| *e > 0).collect();
            let day = |e: Option<&u64>| e.map_or("unknown".into(), |e| replay::date(*e));
            let ev = load::Evidence { tokens: used().map(|r| r.n_tok as u64).sum(), first_day: day(days.iter().min()), last_day: day(days.iter().max()), source: if only { "generated tokens" } else { "prompt and generated tokens (fewer than 10,000 generated ones)" }.into() };
            hist = Some((replay::histogram(&id, &s, used()), ev));
        } else {
            let h = lb_lfm2::moe::Histogram::from_path(&id, s.n_layer, s.n_expert, d)?;
            let ev = load::Evidence { tokens: 0, first_day: "?".into(), last_day: "?".into(), source: d.display().to_string() };
            hist = Some((h, ev));
        }
    }
    let ram = a.ram_mib.map(|x| x << 20).or_else(load::ram_free).context("--ram-mib")?;
    let ask = load::Ask { model_id: id, card_kind: kind, card_source: source, card_free_bytes: free, ram_free_bytes: ram, optane_free_bytes: a.optane_mib << 20, ctx: a.ctx, kv: a.kv, reserve_bytes: a.reserve_mib << 20, layout: a.layout };
    let mut p = load::plan(&m, ask, hist.as_ref().map(|(h, e)| (h, e.clone())), &recs, a.sample_tokens);
    p.speeds = load::speeds(&a.speeds, &a.outside, &p.ask.model_id, &p.file, &p.ask.card_kind)?;
    print!("{}", p.text());
    if let Some(d) = a.write {
        for f in load::save(&d, &p, hist.as_ref().map(|x| &x.0))? {
            println!("  wrote {}", f.display());
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    match Cli::parse().cmd {
        Cmd::Fold(a) => run_fold(a),
        Cmd::Replay(a) => run_replay(a),
        Cmd::Plan(a) => run_plan(a),
        Cmd::Show { file } => {
            print!("{}", load::load(&file)?.text());
            Ok(())
        }
    }
}

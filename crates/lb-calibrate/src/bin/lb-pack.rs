//! `lb-pack`: which experts belong on the card, from our own recorded routing.
//!
//!   zstd -dc DAY.tar.zst | lb-pack fold --tar --tag DAY --out DIR [--model ID]... [--topics T.tsv]
//!   lb-pack replay --model FILE.gguf --data DIR/ID [--card-gib 8,12,16] [--topics T.tsv] [--json OUT]
//!   lb-pack plan --model FILE.gguf --data DIR/ID (--live [--card N] | --card-kind K --free-mib M) [--write DIR]
//!   lb-pack show DIR/ID--KIND.json

use anyhow::{bail, Context, Result};
use clap::{Args, Parser, Subcommand};
use lb_calibrate::fleet::model;
use lb_calibrate::pack::{ahead, copied, duty, fold, load, pick, replay, turns};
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
    /// Which recipe to run a model file with on this machine, by kind of work, from measured speeds
    Pick(PickArgs),
    /// Base layout against layouts per duty, over recorded requests in the order they were served (no speed measurement)
    Duties(DutiesArgs),
    /// Drafts copied from the context: tokens a pass over recorded answers (no speed measurement)
    Copied(CopiedArgs),
    /// RAM as a cache over a disk: how many of the experts RAM lacks can be named some layers early (no speed measurement)
    Ahead(AheadArgs),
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
struct PickArgs {
    #[arg(long)]
    model: PathBuf,
    /// chat, code, edit, agent, long-read, many; without it all of them, the best recipe each
    #[arg(long)]
    work: Option<String>,
    /// Prompt tokens of a job, instead of the preset's
    #[arg(long, requires = "work")]
    read: Option<u32>,
    /// Answer tokens of a job
    #[arg(long, requires = "work")]
    write: Option<u32>,
    /// How many jobs come at the same moment
    #[arg(long, requires = "work")]
    callers: Option<u32>,
    /// So many agents at the same time: ranks for that many callers, and says how they share one copy of the experts in RAM
    #[arg(long)]
    agents: Option<u32>,
    /// A saved `all-smi snapshot --format json` of another machine (default: this machine now)
    #[arg(long, requires = "ram_mib")]
    snapshot: Option<PathBuf>,
    /// Free host RAM (default: this machine's now)
    #[arg(long)]
    ram_mib: Option<u64>,
    /// Count every card as empty: what the machine could do once its seats are stopped
    #[arg(long)]
    empty: bool,
    /// Context the untried ways are sized for
    #[arg(long, default_value_t = 36864)]
    ctx: usize,
    #[arg(long, default_value_t = 1500)]
    reserve_mib: u64,
    /// Measured recipes; more files may be given
    #[arg(long, default_value = concat!(env!("CARGO_MANIFEST_DIR"), "/../../packing/measured-recipes.json"))]
    recipes: Vec<PathBuf>,
    /// What the engines wrote down about themselves (`cesarops-fleet recipe gather`)
    #[arg(long, default_value = "/codebase/repos/cesaropsserver/var/engine-learned.json")]
    learned: PathBuf,
    #[arg(long, default_value = "/codebase/repos/cesaropsserver/var/card-speeds.json")]
    speeds: PathBuf,
    #[arg(long)]
    json: bool,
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

#[derive(Args)]
struct Recordings {
    /// Folders with scrape files
    #[arg(required = true)]
    dirs: Vec<PathBuf>,
    #[arg(long)]
    model: String,
    /// Seat (class id) the recordings come from
    #[arg(long)]
    seat: Option<String>,
    #[arg(long, default_value_t = 256)]
    experts: usize,
    #[arg(long)]
    json: Option<PathBuf>,
}

#[derive(Args)]
struct DutiesArgs {
    #[command(flatten)]
    rec: Recordings,
    /// `text to look for<TAB>duty`, first match decides
    #[arg(long)]
    rules: PathBuf,
    /// Shares of the experts the card has room for
    #[arg(long, value_delimiter = ',', default_value = "0.125,0.25,0.5,0.75")]
    room: Vec<f64>,
    /// Answer tokens of a duty before its own layout is used
    #[arg(long, default_value_t = 300)]
    least: u64,
    /// Answers that are learned from and not scored
    #[arg(long, default_value_t = 30)]
    warm: usize,
    /// Swaps allowed after a token in the engine's way
    #[arg(long, default_value_t = 4)]
    swaps: usize,
    /// Exchanges allowed when reading ends and writing starts
    #[arg(long, default_value_t = 512)]
    at_start: usize,
    /// Save `request id<TAB>duty` here (the table `fold --topics` reads)
    #[arg(long)]
    write_topics: Option<PathBuf>,
}

#[derive(Args)]
struct CopiedArgs {
    #[command(flatten)]
    rec: Recordings,
    #[arg(long)]
    rules: PathBuf,
    /// Tokens in a draft
    #[arg(long, value_delimiter = ',', default_value = "1,3,5,7")]
    most: Vec<usize>,
    /// ASSUMED price of one more token in a pass, in passes of one token
    #[arg(long, value_delimiter = ',', default_value = "0.15,0.35,0.6")]
    row: Vec<f64>,
}

#[derive(Args)]
struct AheadArgs {
    #[command(flatten)]
    rec: Recordings,
    /// Layers of warning; 0 = before the token starts
    #[arg(long, value_delimiter = ',', default_value = "0,1,2,4,8")]
    ahead: Vec<usize>,
    /// Shares of the experts RAM holds
    #[arg(long, value_delimiter = ',', default_value = "0.25,0.5,0.75")]
    ram: Vec<f64>,
    #[arg(long, default_value_t = 20000)]
    warm_tokens: u64,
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

fn all_smi() -> Result<String> {
    let o = std::process::Command::new("all-smi").args(["snapshot", "--format", "json"]).output().context("all-smi")?;
    if !o.status.success() {
        bail!("all-smi snapshot failed: {}", String::from_utf8_lossy(&o.stderr).trim());
    }
    Ok(String::from_utf8(o.stdout)?)
}

fn run_plan(a: PlanArgs) -> Result<()> {
    let m = model::from_gguf(&a.model)?;
    let s = replay::Shape::of(&m);
    let snap = match (&a.snapshot, a.live) {
        (Some(p), _) => Some((std::fs::read_to_string(p)?, p.display().to_string())),
        (None, true) => {
            Some((all_smi()?, "all-smi now".to_string()))
        }
        _ => None,
    };
    let (kind, free, source) = match (snap, a.free_mib) {
        (Some((text, from)), _) => {
            let cards = load::cards_of_snapshot(&text, false)?;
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

fn run_pick(a: PickArgs) -> Result<()> {
    let m = model::from_gguf(&a.model)?;
    let text = match &a.snapshot {
        Some(p) => std::fs::read_to_string(p).with_context(|| p.display().to_string())?,
        None => all_smi()?,
    };
    let cards = load::cards_of_snapshot(&text, a.empty)?.into_iter().map(|(name, free)| pick::Card { kind: load::card_kind(&a.speeds, &name).unwrap_or_else(|| name.clone()), name, free_bytes: free }).collect();
    let s = pick::System { cards, ram_free_bytes: a.ram_mib.map(|x| x << 20).or_else(load::ram_free).context("--ram-mib")? };
    let mut rows = Vec::new();
    for f in &a.recipes {
        rows.extend(pick::read_rows(f)?);
    }
    if a.learned.exists() {
        rows.extend(pick::read_rows(&a.learned)?);
    }
    if a.speeds.exists() {
        rows.extend(pick::rows_of_card_speeds(&std::fs::read_to_string(&a.speeds)?)?);
    }
    let works: Vec<pick::Work> = match &a.work {
        Some(n) => {
            let mut w = pick::work(n).with_context(|| format!("no work named {n}: {}", pick::WORKS.map(|w| w.0).join(", ")))?;
            (w.read, w.write, w.callers) = (a.read.unwrap_or(w.read), a.write.unwrap_or(w.write), a.callers.unwrap_or(w.callers));
            vec![w]
        }
        None => pick::WORKS.iter().filter_map(|w| pick::work(w.0)).collect(),
    };
    let works: Vec<pick::Work> = works.into_iter().map(|w| pick::Work { callers: a.agents.unwrap_or(w.callers), ..w }).collect();
    let file = a.model.display().to_string();
    let picked: Vec<pick::Picked> = works.iter().map(|w| pick::rank(&rows, &file, &s, w)).collect();
    let ways = pick::options(&m, &s, a.ctx, a.reserve_mib << 20);
    // measured ways are not untried
    let known = |o: &pick::Untried| {
        let kinds = |c: &[usize]| { let mut v: Vec<String> = c.iter().map(|i| s.cards[*i].kind.clone()).collect(); v.sort(); v };
        rows.iter().filter(|r| pick::same_file(r, &file)).any(|r| { let mut v = r.cards.clone(); v.sort(); r.recipe == o.recipe && r.engine == o.engine && v == kinds(&o.cards) })
    };
    let ways: Vec<pick::Untried> = ways.into_iter().filter(|o| !known(o)).collect();
    let shared = a.agents.map(|n| pick::agents(&m, &s, n as usize, a.ctx, a.reserve_mib << 20));
    if a.json {
        let work: Vec<_> = works.iter().zip(&picked).map(|(w, p)| serde_json::json!({ "work": w, "picked": p })).collect();
        println!("{}", serde_json::json!({ "file": file, "arch": m.arch, "system": s, "work": work, "untried": ways, "agents": shared.map(|x| match x { Ok(a) => serde_json::json!(a), Err(why) => serde_json::json!({ "no": why }) }) }));
        return Ok(());
    }
    println!("{file}: {}, {:.1} GB", m.arch, m.total_bytes as f64 / 1e9);
    println!("  {:.1} GB of RAM free", s.ram_free_bytes as f64 / 1e9);
    match &shared {
        Some(Ok(x)) => print!("{}", x.text(&m, &s, a.ctx)),
        Some(Err(why)) => println!("not possible: {why}"),
        None => {}
    }
    for (i, c) in s.cards.iter().enumerate() {
        let k = pick::kernels(&c.name).map_or("no kernel profile, the engine's defaults".into(), |(id, set)| format!("our engine's kernels: {id} ({set})"));
        println!("  card {i} {}: {:.1} GB {}; {k}", c.name, c.free_bytes as f64 / 1e9, if a.empty { "in all" } else { "free" });
    }
    for (w, p) in works.iter().zip(&picked) {
        if a.work.is_some() {
            print!("{}", p.text(&s, w));
        } else {
            let mut one = p.clone();
            one.ranked.truncate(1);
            one.blocked.clear();
            print!("{}", one.text(&s, w));
        }
    }
    let mut best: Vec<&pick::Row> = Vec::new();
    for r in picked.iter().filter_map(|p| p.ranked.first()).map(|r| &r.row) {
        if !best.iter().any(|b| b.engine == r.engine && b.recipe == r.recipe && b.cards == r.cards) {
            best.push(r);
        }
    }
    for r in best {
        println!("\n{} {} on {}: {}", r.engine, r.recipe, r.cards.join(" + "), r.note);
        r.settings.iter().for_each(|x| println!("    {x}"));
        println!("    measured {}: {}", r.date, r.source);
    }
    if !ways.is_empty() {
        println!("\nuntried here (they fit by size; no speed known, test before use):");
        ways.iter().for_each(|o| println!("  {} {}: {}{}", o.engine, o.recipe, o.what, if o.settings.is_empty() { String::new() } else { format!("  [{}]", o.settings.join("; ")) }));
    }
    Ok(())
}

fn recordings(r: &Recordings) -> Result<Vec<turns::Piece>> {
    let v = turns::read(&r.dirs, &r.model, r.seat.as_deref())?;
    if v.is_empty() {
        bail!("no recordings of {} in the folders given", r.model);
    }
    let n = |a: bool| v.iter().filter(|p| p.answer == a).map(|p| p.tokens.len()).sum::<usize>();
    println!("{}: {} recordings, {} prompt tokens, {} answer tokens, {} layers, {} experts a token", r.model, v.len(), n(false), n(true), v[0].n_layer, v[0].k);
    Ok(v)
}

fn run_duties(a: DutiesArgs) -> Result<()> {
    let v = recordings(&a.rec)?;
    let t = turns::turns(&v, &turns::Rules::read(&a.rules)?);
    if let Some(p) = &a.write_topics {
        let s: String = t.iter().flat_map(|t| t.prompt.iter().chain([&t.answer]).map(|&i| format!("{}\t{}\n", v[i].id, t.duty))).collect();
        std::fs::write(p, s).with_context(|| p.display().to_string())?;
    }
    let r = duty::table(&v, &t, a.rec.experts, &a.room, a.least, a.warm, a.swaps, a.at_start);
    println!("share of the expert lookups of answers the card would have served (%), and experts brought in an answer; {} answers, the first {} and {} exact repeats only learned from", t.len(), a.warm, t.iter().filter(|x| x.repeat).count());
    for (share, room, by) in &r {
        println!("\nroom for {:.1} % ({room} experts)", share * 100.0);
        println!("  {:<14} {:>7} {:>8} {:>7} | {}", "duty", "answers", "tokens", "guess%", duty::WAYS.map(|w| format!("{w:>18}")).join(""));
        for (d, l) in by {
            let c: String = (0..duty::N).map(|w| format!("{:>10.1}{:>8.0}", 100.0 * l.served[w] as f64 / l.lookups.max(1) as f64, l.loads[w] as f64 / l.answers.max(1) as f64)).collect();
            println!("  {d:<14} {:>7} {:>8} {:>7.0} | {c}", l.answers, l.tokens, 100.0 * l.guessed_right as f64 / l.answers.max(1) as f64);
        }
    }
    if let Some(p) = &a.rec.json {
        std::fs::write(p, serde_json::to_string_pretty(&serde_json::json!({"note": replay::NOTE, "ways": duty::WAYS, "rooms": r}))?)?;
    }
    Ok(())
}

fn run_copied(a: CopiedArgs) -> Result<()> {
    let v = recordings(&a.rec)?;
    let t = turns::turns(&v, &turns::Rules::read(&a.rules)?);
    let mut rows = Vec::new();
    println!("time = passes of one token, a further token at the ASSUMED price `row`; not a speed");
    println!("{:>5} {:>5}  {:<14} {:>7} {:>8} {:>12} {:>14} {:>9} {:>12}", "draft", "row", "duty", "answers", "tokens", "tokens/pass", "passes drafted", "right %", "tokens/time");
    for &m in &a.most {
        for &row in &a.row {
            let by = copied::run(&v, &t, m, row);
            for (d, g) in &by {
                println!("{m:>5} {row:>5}  {d:<14} {:>7} {:>8} {:>12.2} {:>13.0}% {:>9.0} {:>12.2}", g.answers, g.tokens, g.tokens as f64 / g.passes.max(1) as f64, 100.0 * g.drafted_passes as f64 / g.passes.max(1) as f64, 100.0 * g.right as f64 / g.drafted.max(1) as f64, g.tokens as f64 / g.time.max(1.0));
            }
            if let Some(g) = by.get("all") {
                let c: Vec<String> = g.by_match.iter().map(|(c, n)| format!("class {c}: {:.0}% of {}", 100.0 * n[0] as f64 / n[1].max(1) as f64, n[1])).collect();
                println!("{:>13}right by match length: {}", "", c.join(", "));
            }
            rows.push(serde_json::json!({"most": m, "row": row, "duties": by}));
        }
    }
    if let Some(p) = &a.rec.json {
        std::fs::write(p, serde_json::to_string_pretty(&rows)?)?;
    }
    Ok(())
}

fn run_ahead(a: AheadArgs) -> Result<()> {
    use rayon::prelude::*;
    let v = recordings(&a.rec)?;
    let all = v[0].n_layer * a.rec.experts;
    let asks: Vec<(f64, ahead::Ask)> = a.ram.iter().flat_map(|&s| a.ahead.iter().map(move |&d| (s, ahead::Ask { ahead: d, ram: (all as f64 * s) as usize }))).collect();
    let r: Vec<_> = asks.par_iter().map(|&(s, k)| (s, k, ahead::run(&v, a.rec.experts, k, a.warm_tokens))).collect();
    println!("experts RAM lacks: share named in time (%) / reads a token, by reads allowed a layer {:?}, then by least sureness {:?}", ahead::READS, ahead::SURE);
    for (s, k, g) in &r {
        let t = g.tokens.max(1) as f64;
        let f = |n: &[u64; 5], m: &[u64; 5]| (0..5).map(|i| format!("{:>5.1}/{:<6.1}", 100.0 * n[i] as f64 / g.misses.max(1) as f64, m[i] as f64 / t)).collect::<String>();
        println!("RAM {:>4.0} %  ahead {:>2}  tokens {}  misses a token {:>6.2} ({:.1} % of picks) | {} | {}", s * 100.0, k.ahead, g.tokens, g.misses as f64 / t, 100.0 * g.misses as f64 / g.picks.max(1) as f64, f(&g.named, &g.reads), f(&g.sure_named, &g.sure_reads));
    }
    if let Some(p) = &a.rec.json {
        std::fs::write(p, serde_json::to_string_pretty(&serde_json::json!({"note": "counts from recorded routing, not a speed", "reads": ahead::READS, "sure": ahead::SURE, "rows": r}))?)?;
    }
    Ok(())
}

fn main() -> Result<()> {
    match Cli::parse().cmd {
        Cmd::Fold(a) => run_fold(a),
        Cmd::Replay(a) => run_replay(a),
        Cmd::Plan(a) => run_plan(a),
        Cmd::Pick(a) => run_pick(a),
        Cmd::Duties(a) => run_duties(a),
        Cmd::Copied(a) => run_copied(a),
        Cmd::Ahead(a) => run_ahead(a),
        Cmd::Show { file } => {
            print!("{}", load::load(&file)?.text());
            Ok(())
        }
    }
}

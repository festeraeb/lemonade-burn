//! The recipe picker: give it a model file, it looks at the cards and the RAM and says how to run that file for a kind of work.
//!
//! Two lists. RANKED: ways somebody ran on these kinds of cards, ordered by the seconds one job takes, from the measured
//! reading and writing speeds. UNTRIED: ways the sizes allow and nobody measured here; they carry no speed, test them first.
//! A row of another engine counts the same: when Nauti-Strata or llama.cpp is faster for a job, that is what it says.

use crate::fleet::model::ModelDesc;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::Path;

/// One engine of a recipe: how fast it reads prompts of some lengths and writes some kinds of text.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Lane {
    /// (prompt tokens, tokens a second)
    pub read: Vec<(u32, f64)>,
    /// "text", "code", "copy" -> tokens a second
    pub write: BTreeMap<String, f64>,
}

/// One measured way to run one model file.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Row {
    pub model: String,
    pub quant: String,
    pub engine: String,
    /// "all-on-cards", "hot-experts", "engine-per-card", ...
    pub recipe: String,
    /// Card kinds as in card-speeds.json, and the memory taken on each.
    pub cards: Vec<String>,
    pub card_bytes: Vec<u64>,
    pub ram_bytes: u64,
    pub ctx: u32,
    /// One entry per engine that runs at the same time, measured while all of them worked.
    pub lanes: Vec<Lane>,
    pub settings: Vec<String>,
    /// Right answers of the check questions, "6/6"
    pub right: String,
    pub date: String,
    pub source: String,
    pub note: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct Card {
    pub kind: String,
    pub name: String,
    pub free_bytes: u64,
}

#[derive(Clone, Debug, Serialize)]
pub struct System {
    pub cards: Vec<Card>,
    pub ram_free_bytes: u64,
}

/// One job, and how many people send one at the same moment.
#[derive(Clone, Debug, Serialize)]
pub struct Work {
    pub name: String,
    pub read: u32,
    pub write: u32,
    pub kind: String,
    pub callers: u32,
}

/// `outside`: a length or a kind of writing the row has no number for; the nearest one was used.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct Time {
    pub s: f64,
    pub outside: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct Ranked {
    pub row: Row,
    /// Places in [`System::cards`]
    pub cards: Vec<usize>,
    pub time: Time,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct Picked {
    pub ranked: Vec<Ranked>,
    /// Measured here, not possible now, and why.
    pub blocked: Vec<(Row, String)>,
}

/// A way to load that the sizes allow and nobody measured.
#[derive(Clone, Debug, Serialize)]
pub struct Untried {
    pub recipe: String,
    pub engine: String,
    pub cards: Vec<usize>,
    pub settings: Vec<String>,
    pub what: String,
}

fn slug(s: &str) -> String {
    s.to_lowercase().chars().filter(|c| c.is_ascii_alphanumeric()).collect()
}

/// The whole name must be the row's model and file type, so that a fine-tune or another file size never borrows a speed.
pub fn same_file(r: &Row, file: &str) -> bool {
    let stem = Path::new(file).file_stem().and_then(|x| x.to_str()).unwrap_or("");
    // "-00001-of-00002"
    let stem = match stem.rsplit_once("-of-") {
        Some((a, n)) if n.bytes().all(|b| b.is_ascii_digit()) => a.rsplit_once('-').map_or(a, |x| x.0),
        _ => stem,
    };
    let (name, model, quant) = (slug(stem), slug(&r.model), slug(&r.quant));
    match name.strip_prefix(&model) {
        Some(rest) if !model.is_empty() && !quant.is_empty() => rest == quant || rest.strip_prefix("ud") == Some(quant.as_str()),
        _ => false,
    }
}

/// Seconds one job takes on one engine. Between two measured prompt lengths the TIME is interpolated.
pub fn seconds(l: &Lane, read: u32, write: u32, kind: &str) -> Option<Time> {
    let mut at: Vec<(f64, f64)> = l.read.iter().filter(|p| p.1 > 0.0).map(|p| (p.0 as f64, p.0 as f64 / p.1)).collect();
    at.sort_by(|a, b| a.0.total_cmp(&b.0));
    let n = read as f64;
    let (first, last) = (*at.first()?, *at.last()?);
    let (reading, mut outside) = if n <= first.0 {
        (first.1 * n / first.0, n < first.0)
    } else if n >= last.0 {
        (last.1 * n / last.0, n > last.0)
    } else {
        let i = at.iter().position(|p| p.0 >= n)?;
        let (a, b) = (at[i - 1], at[i]);
        (a.1 + (b.1 - a.1) * (n - a.0) / (b.0 - a.0), false)
    };
    let rate = l.write.get(kind).or_else(|| {
        outside = true;
        l.write.get("text")
    });
    let rate = rate.copied().filter(|r| *r > 0.0)?;
    Some(Time { s: reading + write as f64 / rate, outside })
}

/// Seconds until every caller has the answer, when all of them ask at the same moment: an engine takes one job after the other,
/// and each job goes to the engine that is done with it first.
pub fn all_done(r: &Row, w: &Work) -> Option<Time> {
    let lanes: Vec<Time> = r.lanes.iter().map(|l| seconds(l, w.read, w.write, &w.kind)).collect::<Option<_>>()?;
    let mut busy = vec![0.0f64; lanes.len()];
    let mut outside = false;
    for _ in 0..w.callers.max(1) {
        let (i, end) = busy.iter().zip(&lanes).map(|(b, t)| b + t.s).enumerate().min_by(|a, b| a.1.total_cmp(&b.1))?;
        busy[i] = end;
        outside |= lanes[i].outside;
    }
    Some(Time { s: busy.into_iter().fold(0.0, f64::max), outside })
}

fn wrong_answers(r: &Row) -> bool {
    r.right.split_once('/').is_some_and(|(a, b)| a != b)
}

enum Seat {
    Cards(Vec<usize>),
    /// Not this kind of machine
    Elsewhere,
    Full(String),
}

/// A card of the wanted kind for each place, the emptiest first.
fn seat(r: &Row, s: &System) -> Seat {
    let mut got: Vec<usize> = Vec::new();
    let mut full = None;
    for (i, kind) in r.cards.iter().enumerate() {
        let best = (0..s.cards.len()).filter(|c| s.cards[*c].kind == *kind && !got.contains(c)).max_by_key(|c| (s.cards[*c].free_bytes, std::cmp::Reverse(*c)));
        let Some(c) = best else { return Seat::Elsewhere };
        let need = r.card_bytes.get(i).copied().unwrap_or(0);
        if s.cards[c].free_bytes < need {
            full = Some(format!("{kind} has {:.1} GB free, this took {:.1} GB", s.cards[c].free_bytes as f64 / 1e9, need as f64 / 1e9));
        }
        got.push(c);
    }
    full.map_or(Seat::Cards(got), Seat::Full)
}

pub fn rank(rows: &[Row], file: &str, s: &System, w: &Work) -> Picked {
    let mut p = Picked::default();
    for r in rows.iter().filter(|r| same_file(r, file)) {
        let cards = match seat(r, s) {
            Seat::Elsewhere => continue,
            Seat::Full(why) => {
                p.blocked.push((r.clone(), why));
                continue;
            }
            Seat::Cards(c) => c,
        };
        let long = w.read + w.write;
        if r.ctx > 0 && long > r.ctx {
            p.blocked.push((r.clone(), format!("the job is {long} tokens, it ran with a context of {}", r.ctx)));
        } else if r.ram_bytes > s.ram_free_bytes {
            p.blocked.push((r.clone(), format!("{:.1} GB of RAM free, this took {:.1} GB", s.ram_free_bytes as f64 / 1e9, r.ram_bytes as f64 / 1e9)));
        } else if let Some(time) = all_done(r, w) {
            p.ranked.push(Ranked { row: r.clone(), cards, time });
        } else {
            p.blocked.push((r.clone(), "its reading or its writing speed was not measured".into()));
        }
    }
    p.ranked.sort_by(|a, b| wrong_answers(&a.row).cmp(&wrong_answers(&b.row)).then(a.time.s.total_cmp(&b.time.s)));
    p
}

fn is_amd(kind: &str) -> bool {
    super::load::is_amd(kind) || kind.starts_with("wx")
}

/// Ways to load the sizes allow, by bytes only: whole layers cannot be cut, so a tight fit can still fail. `reserve` is kept free on every card.
pub fn options(m: &ModelDesc, s: &System, ctx: usize, reserve: u64) -> Vec<Untried> {
    let experts: u64 = if m.n_expert == 0 { 0 } else { super::replay::Shape::of(m).expert_bytes_total() as u64 };
    let base = m.dense_card_bytes() + m.kv_bytes(ctx);
    let engine = match m.arch.as_str() {
        "qwen4exp" | "lfm2moe" | "inkling2_loop" => "lemonade-burn",
        _ if experts > 0 => "nauti-strata",
        _ => "llama.cpp",
    };
    let ours_split = m.arch == "qwen4exp";
    let free = |c: usize| s.cards[c].free_bytes.saturating_sub(reserve);
    let names = |c: &[usize]| c.iter().map(|i| s.cards[*i].kind.as_str()).collect::<Vec<_>>().join(" + ");
    let n = s.cards.len();
    // sets of one to three cards of one maker, small sets first
    let mut sets: Vec<Vec<usize>> = (1u32..1 << n.min(12)).map(|b| (0..n).filter(|i| b >> i & 1 == 1).collect::<Vec<_>>()).filter(|v| v.len() <= 3).collect();
    sets.retain(|v| v.iter().all(|c| is_amd(&s.cards[*c].kind) == is_amd(&s.cards[v[0]].kind)));
    sets.sort_by_key(|v| (v.len(), v.clone()));
    let mut out: Vec<Untried> = Vec::new();
    let split = |v: &[usize]| if ours_split && v.len() > 1 { vec![format!("LB_Q4_CARDS=<{}>", names(v).replace(" + ", ">,<"))] } else { Vec::new() };
    for v in &sets {
        let room: u64 = v.iter().map(|c| free(*c)).sum();
        // a set that holds a smaller set that already fits only adds a hop between cards
        let smaller = out.iter().any(|o| o.recipe == "all-on-cards" && o.cards.iter().all(|c| v.contains(c)));
        if room >= base + experts && !smaller {
            let mut settings = split(v);
            if engine == "lemonade-burn" {
                settings.push("--gpu".into());
            }
            out.push(Untried { recipe: "all-on-cards".into(), engine: engine.into(), cards: v.clone(), settings, what: format!("everything on {}, {:.1} GB left over", names(v), (room - base - experts) as f64 / 1e9) });
        }
    }
    if experts == 0 || s.ram_free_bytes < experts {
        return out;
    }
    let fits_one = |c: usize| free(c) >= base + experts;
    let hot = |c: usize| free(c).saturating_sub(base);
    let budget = |c: &[usize]| c.iter().map(|c| hot(*c)).min().unwrap_or(0).min(experts);
    for c in (0..n).filter(|c| !fits_one(*c) && hot(*c) > experts / 10) {
        let mut settings = Vec::new();
        if engine == "lemonade-burn" {
            settings.push(format!("--gpu --gpu-budget-mb {}", budget(&[c]) / 1_000_000));
        }
        if ours_split {
            settings.push("LB_Q4_RES=0 LB_Q4_PROFILE=<routing profile>".into());
        }
        out.push(Untried { recipe: "hot-experts".into(), engine: engine.into(), cards: vec![c], settings, what: format!("the most used {:.0} % of the expert bytes on {}, the rest in RAM", 100.0 * budget(&[c]) as f64 / experts as f64, names(&[c])) });
    }
    for v in sets.iter().filter(|v| v.len() == 2 && v.iter().all(|c| hot(*c) > experts / 10)) {
        out.push(Untried { recipe: "engine-per-card".into(), engine: engine.into(), cards: v.clone(), settings: v.iter().map(|c| format!("{}: --gpu-budget-mb {}", s.cards[*c].kind, budget(&[*c]) / 1_000_000)).collect(), what: format!("two engines on one copy in RAM, one on {}", names(v).replace(" + ", " and one on ")) });
    }
    out
}

/// Several agents at once out of one copy of the weights: every agent has an engine, a context and hot experts of its own on a card;
/// the experts lie in RAM once, for all of them. Cards are filled one agent after the other, the emptiest first. By bytes only.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Agents {
    /// The card of each agent, places in [`System::cards`]
    pub cards: Vec<usize>,
    /// Bytes of each agent on its card: weights outside the experts with the reserve, its context, its hot experts
    pub fixed: u64,
    pub context: u64,
    pub hot: Vec<u64>,
    /// Bytes in RAM, once for all
    pub ram: u64,
    /// The largest context that still leaves every agent a tenth of the experts on its card
    pub most_ctx: usize,
}

/// `None` and why, when it does not fit. `reserve` is the working memory of ONE engine: two on a card need it twice.
pub fn agents(m: &ModelDesc, s: &System, n: usize, ctx: usize, reserve: u64) -> std::result::Result<Agents, String> {
    if m.n_expert == 0 {
        return Err("this model has no experts: the whole of it has to be on the card for each agent".into());
    }
    let experts = super::replay::Shape::of(m).expert_bytes_total() as u64;
    if s.ram_free_bytes < experts {
        return Err(format!("the experts need {:.1} GB of RAM once, {:.1} GB are free", experts as f64 / 1e9, s.ram_free_bytes as f64 / 1e9));
    }
    let fixed = m.dense_card_bytes() + reserve;
    let place = |ctx: usize| -> Option<(Vec<usize>, Vec<u64>)> {
        let each = fixed + m.kv_bytes(ctx);
        let mut on = vec![0u64; s.cards.len()];
        let mut at = Vec::new();
        for _ in 0..n.max(1) {
            // where an agent more leaves the most for the hot experts of each one there
            let left = |c: usize| (s.cards[c].free_bytes / (on[c] + 1)).saturating_sub(each);
            let c = (0..s.cards.len()).max_by_key(|c| (left(*c), std::cmp::Reverse(*c)))?;
            on[c] += 1;
            at.push(c);
        }
        at.sort_unstable();
        let hot: Vec<u64> = at.iter().map(|c| (s.cards[*c].free_bytes / on[*c]).saturating_sub(each).min(experts)).collect();
        hot.iter().all(|h| *h >= experts / 10).then_some((at, hot))
    };
    let Some((cards, hot)) = place(ctx) else {
        return Err(format!("{n} agents with a context of {ctx} each: beside {:.1} GB of fixed weights and work and {:.1} GB of context for each one, no card has room for a tenth of the experts", fixed as f64 / 1e9, m.kv_bytes(ctx) as f64 / 1e9));
    };
    // in steps of 4,096 tokens
    let (mut lo, mut hi) = (ctx, 1usize << 20);
    while hi - lo > 4096 {
        let mid = (lo + (hi - lo) / 2).next_multiple_of(4096).min(hi - 1);
        if mid <= lo { break; }
        if place(mid).is_some() { lo = mid } else { hi = mid }
    }
    Ok(Agents { cards, fixed, context: m.kv_bytes(ctx), hot, ram: experts, most_ctx: lo })
}

impl Agents {
    pub fn text(&self, m: &ModelDesc, s: &System, ctx: usize) -> String {
        let gb = |b: u64| b as f64 / 1e9;
        let mut o = format!("{} agents, one copy of the experts in RAM ({:.1} GB, not {:.1})\n", self.cards.len(), gb(self.ram), gb(self.ram * self.cards.len() as u64));
        for (i, (c, hot)) in self.cards.iter().zip(&self.hot).enumerate() {
            o += &format!("  agent {}: card {c} {}: {:.1} GB fixed weights and work, {:.1} GB context ({ctx} tokens), {:.1} GB hot experts ({:.0} % of them)\n", i + 1, s.cards[*c].kind, gb(self.fixed), gb(self.context), gb(*hot), 100.0 * *hot as f64 / self.ram as f64);
        }
        if self.most_ctx > ctx {
            o += &format!("  the context can grow to {} tokens each, with fewer hot experts\n", if self.most_ctx + 4096 >= 1 << 20 { "a million".to_string() } else { self.most_ctx.to_string() });
        }
        o += &match m.arch.as_str() {
            "qwen4exp" => format!("  each engine: --gpu --ctx {ctx} --gpu-budget-mb <its hot experts in MB>, LB_Q4_RES=0; all of them read the same model file, so its pages are in RAM once\n"),
            "nemochonk" => "  each engine: LB_NC_SHARE=<one file name for all of them>, LB_NC_CARDS=<its card>\n".to_string(),
            _ => String::new(),
        };
        o + "  sizes only: nothing here was measured. Test it, then the engine writes down what it really took.\n"
    }
}

/// `packing/measured-recipes.json`
pub fn read_rows(p: &Path) -> Result<Vec<Row>> {
    let v: Value = serde_json::from_str(&std::fs::read_to_string(p).with_context(|| p.display().to_string())?).with_context(|| p.display().to_string())?;
    serde_json::from_value(v.get("rows").cloned().context("no rows list")?).with_context(|| p.display().to_string())
}

/// The single-card runs of card-speeds.json: the newest day of each model, file type, card kind and engine.
pub fn rows_of_card_speeds(text: &str) -> Result<Vec<Row>> {
    let v: Value = serde_json::from_str(text).context("card-speeds.json")?;
    let mut by: BTreeMap<[String; 4], Row> = BTreeMap::new();
    for r in v.get("runs").and_then(|x| x.as_array()).into_iter().flatten().filter(|r| r.get("exclude").is_none()) {
        let st = |k: &str| r.get(k).and_then(|x| x.as_str()).unwrap_or("").to_string();
        let num = |k: &str| r.get(k).and_then(|x| x.as_f64());
        let (Some(n), Some(read), Some(write)) = (num("prompt_tokens"), num("read_tps"), num("answer_tps")) else { continue };
        let key = [st("model"), st("quant"), st("kind"), st("engine")];
        let date = st("date");
        if by.get(&key).is_some_and(|o| o.date > date) {
            continue;
        }
        let mut lane = by.get(&key).filter(|o| o.date == date).map_or_else(Lane::default, |o| o.lanes[0].clone());
        lane.read.retain(|p| p.0 != n as u32);
        lane.read.push((n as u32, read));
        lane.write.insert("text".into(), write);
        by.insert(key, Row { model: st("model"), quant: st("quant"), engine: st("engine"), recipe: "one-card".into(), cards: vec![st("kind")], lanes: vec![lane], date, source: st("source"), note: "from card-speeds.json: memory, context and right answers not recorded".into(), ..Row::default() });
    }
    Ok(by.into_values().collect())
}

/// The kinds of work, as (name, prompt tokens, answer tokens, what is written, callers at the same moment).
pub const WORKS: [(&str, u32, u32, &str, u32); 6] = [("chat", 500, 300, "text", 1), ("code", 4000, 800, "code", 1), ("edit", 4000, 900, "copy", 1), ("agent", 8000, 200, "text", 1), ("long-read", 29_000, 300, "text", 1), ("many", 2000, 300, "text", 4)];

pub fn work(name: &str) -> Option<Work> {
    WORKS.iter().find(|w| w.0 == name).map(|w| Work { name: w.0.into(), read: w.1, write: w.2, kind: w.3.into(), callers: w.4 })
}

/// The kernel settings the engine takes by itself on a card (lb-card-profile), by the name all-smi gives: (profile, settings).
pub fn kernels(card_name: &str) -> Option<(String, String)> {
    let low = card_name.to_lowercase();
    // AMD cards show up by their PCI device id
    let device = low.find("0x").and_then(|i| low.get(i + 2..i + 6)).and_then(|h| u16::from_str_radix(h, 16).ok());
    let key = lb_card_profile::CardKey { name: card_name.into(), pci: device.map(|d| (0x1002, d)), ..Default::default() };
    let p = lb_card_profile::ProfileSet::builtin();
    let r = lb_card_profile::Resolved::from_profile(&key, p.matching(&key));
    let set = r.report_with(&|_| None).iter().filter(|k| k.source == lb_card_profile::Source::Profile).map(|k| format!("{}={}", k.name, k.value)).collect::<Vec<_>>().join(" ");
    Some((r.profile_id?, set))
}

impl Picked {
    pub fn text(&self, s: &System, w: &Work) -> String {
        let people = if w.callers > 1 { format!(", {} callers at once", w.callers) } else { String::new() };
        let mut o = format!("{}: read {}, write {} tokens ({}){people}\n", w.name, w.read, w.write, w.kind);
        for (i, r) in self.ranked.iter().enumerate() {
            let near = if r.time.outside { ", nearest measured size used" } else { "" };
            let cards = r.cards.iter().map(|c| format!("card {c} {}", s.cards[*c].kind)).collect::<Vec<_>>().join(" + ");
            let right = if r.row.right.is_empty() { "answers not checked".into() } else { format!("{} right", r.row.right) };
            o += &format!("  {}. {:>6.1} s  {} {}, {cards} [{right}{near}, {}]\n", i + 1, r.time.s, r.row.engine, r.row.recipe, r.row.date);
        }
        if self.ranked.is_empty() {
            o += "  nothing measured for this file on these cards: see the untried ways and test them first\n";
        }
        for (r, why) in &self.blocked {
            o += &format!("  not now: {} {}: {why}\n", r.engine, r.recipe);
        }
        o
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GB: u64 = 1_000_000_000;
    const FILE: &str = "/m/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf";

    fn lane(read: &[(u32, f64)], text: f64, copy: f64) -> Lane {
        Lane { read: read.to_vec(), write: [("text".to_string(), text), ("copy".to_string(), copy)].into() }
    }
    fn row(engine: &str, recipe: &str, cards: &[&str], lanes: Vec<Lane>) -> Row {
        Row { model: "Qwen4-35B-A3B".into(), quant: "Q4_K_XL".into(), engine: engine.into(), recipe: recipe.into(), cards: cards.iter().map(|c| c.to_string()).collect(), card_bytes: vec![14 * GB; cards.len()], ctx: 36_864, lanes, right: "6/6".into(), ..Row::default() }
    }
    fn card(kind: &str, free: u64) -> Card {
        Card { kind: kind.into(), name: kind.into(), free_bytes: free }
    }
    fn c1() -> System {
        System { cards: vec![card("rtx2060", 5 * GB), card("p100", 17 * GB), card("t10", 16 * GB)], ram_free_bytes: 60 * GB }
    }
    fn job(read: u32, write: u32, kind: &str, callers: u32) -> Work {
        Work { name: "x".into(), read, write, kind: kind.into(), callers }
    }

    #[test]
    fn a_long_read_goes_to_the_fast_reader_and_writing_to_the_fast_writer() {
        let rows = [row("burn", "all-on-cards", &["t10", "p100"], vec![lane(&[(4000, 400.0), (29_000, 1750.0)], 40.0, 59.0)]), row("strata", "all-on-cards", &["t10", "p100"], vec![lane(&[(4000, 560.0), (29_000, 690.0)], 80.0, 170.0)])];
        let first = |w: Work| rank(&rows, FILE, &c1(), &w).ranked[0].row.engine.clone();
        assert_eq!(first(job(29_000, 100, "text", 1)), "burn");
        assert_eq!(first(job(4000, 800, "text", 1)), "strata");
    }

    #[test]
    fn seconds_are_reading_plus_writing_and_the_length_is_interpolated_in_time() {
        let l = lane(&[(1000, 1000.0), (3000, 1000.0)], 50.0, 100.0);
        assert!((seconds(&l, 2000, 100, "text").unwrap().s - 4.0).abs() < 1e-9);
        assert!((seconds(&l, 2000, 100, "copy").unwrap().s - 3.0).abs() < 1e-9);
        assert!(!seconds(&l, 2000, 100, "text").unwrap().outside);
        // outside the measured lengths: the nearest rate, and it says so
        let short = seconds(&l, 500, 0, "text").unwrap();
        assert!(short.outside && (short.s - 0.5).abs() < 1e-9);
        let long = seconds(&l, 6000, 0, "text").unwrap();
        assert!(long.outside && (long.s - 6.0).abs() < 1e-9);
        // a kind of writing nobody measured falls back to plain text, and says so
        assert!(seconds(&l, 2000, 100, "code").unwrap().outside);
    }

    #[test]
    fn a_lane_without_numbers_gives_no_time() {
        assert!(seconds(&lane(&[], 50.0, 50.0), 100, 10, "text").is_none());
        assert!(seconds(&Lane { read: vec![(10, 5.0)], write: Default::default() }, 100, 10, "text").is_none());
    }

    #[test]
    fn callers_wait_for_each_other_on_one_engine_and_share_two() {
        let one = row("burn", "all-on-cards", &["t10", "p100"], vec![lane(&[(1000, 1000.0)], 100.0, 1.0)]);
        let two = row("burn", "engine-per-card", &["t10", "p100"], vec![lane(&[(1000, 1000.0)], 100.0, 1.0), lane(&[(1000, 500.0)], 50.0, 1.0)]);
        // a job of 1000 in, 100 out: 2 s on the first lane, 4 s on the second
        let t = |r: &Row, callers| all_done(r, &job(1000, 100, "text", callers)).unwrap().s;
        assert!((t(&one, 1) - 2.0).abs() < 1e-9);
        assert!((t(&one, 3) - 6.0).abs() < 1e-9);
        assert!((t(&two, 1) - 2.0).abs() < 1e-9);
        assert!((t(&two, 3) - 4.0).abs() < 1e-9);
    }

    #[test]
    fn a_recipe_whose_cards_are_missing_or_full_is_named_with_the_reason() {
        let rows = [row("burn", "all-on-cards", &["mi25"], vec![lane(&[(1000, 100.0)], 40.0, 1.0)]), row("burn", "all-on-cards", &["t10", "p100"], vec![lane(&[(1000, 100.0)], 40.0, 1.0)])];
        let mut s = c1();
        s.cards[1].free_bytes = 9 * GB;
        let p = rank(&rows, FILE, &s, &job(1000, 100, "text", 1));
        assert!(p.ranked.is_empty());
        // another kind of card is another machine, not a reason worth a line
        assert_eq!(p.blocked.len(), 1);
        assert!(p.blocked[0].1.contains("p100") && p.blocked[0].1.contains("9.0 GB free"), "{}", p.blocked[0].1);
    }

    #[test]
    fn two_cards_of_one_kind_need_two_such_cards() {
        let rows = [row("burn", "all-on-cards", &["p100", "p100"], vec![lane(&[(1000, 100.0)], 40.0, 1.0)])];
        assert!(rank(&rows, FILE, &c1(), &job(1000, 100, "text", 1)).ranked.is_empty());
        let mut s = c1();
        s.cards.push(card("p100", 17 * GB));
        let p = rank(&rows, FILE, &s, &job(1000, 100, "text", 1));
        assert_eq!(p.ranked[0].cards, vec![1, 3]);
    }

    #[test]
    fn a_job_longer_than_the_context_and_too_little_ram_are_reasons() {
        let mut r = row("burn", "hot-experts", &["t10", "p100"], vec![lane(&[(1000, 100.0)], 40.0, 1.0)]);
        let p = rank(std::slice::from_ref(&r), FILE, &c1(), &job(36_000, 2000, "text", 1));
        assert!(p.ranked.is_empty() && p.blocked[0].1.contains("36864"));
        r.ram_bytes = 70 * GB;
        let p = rank(&[r], FILE, &c1(), &job(1000, 100, "text", 1));
        assert!(p.ranked.is_empty() && p.blocked[0].1.contains("RAM"));
    }

    #[test]
    fn only_rows_of_this_model_and_this_file_type_count() {
        let mut other = row("burn", "all-on-cards", &["t10"], vec![lane(&[(1000, 100.0)], 40.0, 1.0)]);
        other.quant = "K_XL".into();
        assert!(!same_file(&other, FILE));
        other.quant = "IQ2_M".into();
        assert!(!same_file(&other, FILE));
        other.quant = "Q4_K_XL".into();
        assert!(same_file(&other, FILE));
        other.model = "Qwen4".into();
        assert!(!same_file(&other, FILE));
        other.model = "Qwen4-35B-A3B".into();
        assert!(!same_file(&other, "/m/Qwen4-35B-A3B-abliterated-UD-Q4_K_XL.gguf"));
    }

    #[test]
    fn wrong_answers_rank_behind_right_ones_however_fast() {
        let mut fast = row("burn", "all-on-cards", &["t10"], vec![lane(&[(1000, 9000.0)], 400.0, 1.0)]);
        fast.right = "4/6".into();
        let rows = [fast, row("strata", "all-on-cards", &["t10"], vec![lane(&[(1000, 100.0)], 40.0, 1.0)])];
        let p = rank(&rows, FILE, &c1(), &job(1000, 100, "text", 1));
        assert_eq!(p.ranked[0].row.engine, "strata");
        assert_eq!(p.ranked.len(), 2);
    }

    fn qwen() -> ModelDesc {
        // the sizes of the Q4_K_XL file, rounded: 2 GB outside the experts, 34 layers of experts of 0.5 GB
        ModelDesc { arch: "qwen4exp".into(), n_layer: 34, n_expert: 100, top_k: 8, expert_bytes: 5_000_000, layer_expert_bytes: vec![5_000_000; 34], dense_layer_bytes: 50_000_000, layer_dense_bytes: vec![50_000_000; 34], head_bytes: 600_000_000, token_embd_bytes: 300_000_000, total_bytes: 19_300_000_000, kv_bytes_per_token: Some(10_000), files: vec![FILE.into()], ..ModelDesc::default() }
    }

    #[test]
    fn two_agents_share_the_experts_in_ram_and_have_their_own_context_and_hot_experts() {
        // qwen(): experts 17 GB, the rest of the weights 2.0 GB, 10 kB of context a token
        let one = System { cards: vec![card("p100", 17 * GB)], ram_free_bytes: 30 * GB };
        let a = agents(&qwen(), &one, 2, 65_536, GB).unwrap();
        assert_eq!((a.cards.clone(), a.ram), (vec![0, 0], 17 * GB));
        // both together never take more than the card has
        assert!(a.hot.iter().map(|h| h + a.fixed + a.context).sum::<u64>() <= 17 * GB);
        assert!(a.hot[0] >= 17 * GB / 10 && a.hot[0] == a.hot[1]);
        // at the largest context it still fits, a step further it does not
        assert!(a.most_ctx > 65_536 && agents(&qwen(), &one, 2, a.most_ctx, GB).is_ok() && agents(&qwen(), &one, 2, a.most_ctx + 8192, GB).is_err());
        // a second card takes the second agent
        let two = System { cards: vec![card("p100", 17 * GB), card("t10", 16 * GB)], ram_free_bytes: 30 * GB };
        assert_eq!(agents(&qwen(), &two, 2, 65_536, GB).unwrap().cards, vec![0, 1]);
        assert!(agents(&qwen(), &System { ram_free_bytes: 10 * GB, ..one.clone() }, 2, 65_536, GB).unwrap_err().contains("RAM"));
        assert!(agents(&qwen(), &one, 6, 65_536, GB).is_err());
        assert!(agents(&ModelDesc { n_expert: 0, ..qwen() }, &one, 2, 4096, GB).is_err());
    }

    #[test]
    fn untried_ways_to_load_are_offered_only_where_they_fit() {
        let w = options(&qwen(), &c1(), 36_864, 1 << 30);
        let has = |r: &str, c: &[usize]| w.iter().any(|o| o.recipe == r && o.cards == c);
        // 19 GB: too much for one 17 GB card, fine over two
        assert!(!has("all-on-cards", &[1]) && has("all-on-cards", &[1, 2]));
        assert!(has("hot-experts", &[1]) && has("engine-per-card", &[1, 2]));
        // no RAM for the experts: they must all lie on the cards
        let s = System { ram_free_bytes: GB, ..c1() };
        let w = options(&qwen(), &s, 36_864, 1 << 30);
        assert!(w.iter().all(|o| o.recipe == "all-on-cards"));
    }

    #[test]
    fn a_dense_model_has_no_expert_recipes_and_no_engine_of_ours() {
        let m = ModelDesc { arch: "muse-glimmer".into(), n_expert: 0, n_layer: 52, dense_layer_bytes: 272_000_000, layer_dense_bytes: vec![272_000_000; 52], head_bytes: 1_512_000_000, token_embd_bytes: 756_000_000, kv_bytes_per_token: Some(16_000), ..ModelDesc::default() };
        let w = options(&m, &c1(), 36_864, 1 << 30);
        assert!(!w.is_empty() && w.iter().all(|o| o.recipe == "all-on-cards" && o.engine == "llama.cpp"));
    }

    #[test]
    fn the_seed_file_reads_and_every_row_can_be_timed() {
        let rows = read_rows(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../packing/measured-recipes.json")).unwrap();
        assert!(rows.len() >= 6);
        for r in &rows {
            assert!(!r.source.is_empty() && !r.date.is_empty(), "{} {}: no source", r.engine, r.recipe);
            assert!(all_done(r, &job(4000, 300, "text", 1)).is_some(), "{} {}", r.engine, r.recipe);
        }
    }

    #[test]
    fn card_speed_runs_become_single_card_rows() {
        let t = r#"{"runs":[{"model":"Qwen4-35B-A3B","quant":"IQ2_M","kind":"t10","engine":"lemonade-burn","date":"2026-12-10","source":"a.log:1","prompt_tokens":1983,"read_tps":26.2,"answer_tps":13.3},
          {"model":"Qwen4-35B-A3B","quant":"IQ2_M","kind":"p100","engine":"lemonade-burn","date":"2026-12-10","source":"a.log:2","prompt_tokens":1983,"read_tps":26.2,"answer_tps":13.3,"exclude":"older"},
          {"model":"Qwen4-35B-A3B","quant":"IQ2_M","kind":"t10","engine":"lemonade-burn","date":"2026-12-10","source":"a.log:3","answer_tps":13.3}]}"#;
        let r = rows_of_card_speeds(t).unwrap();
        assert_eq!(r.len(), 1);
        assert_eq!((r[0].cards[0].as_str(), r[0].lanes[0].read[0].0), ("t10", 1983));
    }

    #[test]
    fn a_card_is_matched_to_its_kernel_settings_by_the_name_all_smi_gives() {
        let (id, set) = kernels("Tesla P100-PCIE-16GB").unwrap();
        assert!(id == "nvidia-p100" && set.contains("LB_Q4_ROWS=4"), "{id} {set}");
        assert_eq!(kernels("AMD 0x6860").unwrap().0, "amd-vega10");
        assert!(kernels("Some other card").is_none());
    }
}

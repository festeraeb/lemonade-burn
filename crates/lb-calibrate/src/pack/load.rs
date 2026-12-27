//! The load plan of one model on one card: what lies on the card, in host RAM and on disk, with bytes per line,
//! from the file's real tensor sizes, the card's free memory now and the model's recorded routing. Saved as a
//! packing profile per model and card kind.

use super::fold::Rec;
use super::replay::{self, Shape};
use crate::fleet::model::ModelDesc;
use anyhow::{bail, Context, Result};
use lb_lfm2::moe::{Histogram, Home, Placement};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "kebab-case")]
pub enum Kv {
    F32,
    F16,
    /// ggml q8_0: 32 values in 34 bytes
    Q8,
}

impl Kv {
    pub fn bytes(self, at_f16: u64) -> u64 {
        match self {
            Kv::F32 => at_f16 * 2,
            Kv::F16 => at_f16,
            Kv::Q8 => at_f16 * 17 / 32,
        }
    }
}

/// How the experts that do not all fit are kept.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "kebab-case")]
pub enum Layout {
    /// What this model's engine runs best with, see [`engine_layout`]
    Auto,
    /// Whole layers, the rest of the memory as a cache ring for the other layers
    WholeRing,
    /// Whole layers only
    Whole,
    /// Every layer through the cache, seeded with the most used experts
    Ring,
    /// The most used experts, one by one
    Experts,
}

/// The layout the engine of an architecture takes, and why.
pub fn engine_layout(arch: &str) -> (Layout, &'static str) {
    match arch {
        "qwen4exp" => (Layout::Ring, "measured in docs/QWEN4.md rounds 22 to 24 on an MI25, an RX 6700 XT and a GTX 1070: no whole layers, the most used experts of every layer on the card; a missed expert goes the way the engine measures as faster (CPU or copy)"),
        "inkling2_loop" => (Layout::Whole, "lb-inkling2 moves whole expert banks, the ones outside the loop first"),
        "lfm2moe" => (Layout::Ring, "measured in docs/ENGINE_E1_CACHE.md: the cache beat the fixed plan"),
        _ => (Layout::Experts, "our engine for this architecture takes no expert placement yet: the expert list and the use counts are for Nauti-Strata (--expert-profile)"),
    }
}

/// Cards the engine drives through Vulkan. Qwen 4 is faster there without whole layers even when all of them fit
/// (docs/QWEN4.md round 23).
pub fn is_amd(card_kind: &str) -> bool {
    card_kind.starts_with("mi") || card_kind.starts_with("rx")
}

/// What a layer that needs the host, and one expert copied to the card, cost. Used to RANK splits, never shown as a speed.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Cost {
    pub host_pass_ms: f64,
    pub copy_ms_per_mb: f64,
}

pub fn cost_of(card_kind: &str) -> (Cost, &'static str) {
    // docs/QWEN4.md round 7: "~2-3 ms more" per layer the host has to look at (MI25); one 1.25 MB expert packed and
    // copied: c1 MI25 0.28 + 1.01 ms, t440 P100 0.21 + 0.53 ms
    match card_kind {
        "mi25" => (Cost { host_pass_ms: 2.5, copy_ms_per_mb: 1.29 / 1.25 }, "measured on the MI25 of c1"),
        "p100" => (Cost { host_pass_ms: 2.5, copy_ms_per_mb: 0.74 / 1.25 }, "copy measured on the P100 of t440, host pass taken from the MI25"),
        _ => (Cost { host_pass_ms: 2.5, copy_ms_per_mb: 1.29 / 1.25 }, "not measured on this card kind: the MI25 numbers of c1 are used"),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Place {
    Card,
    Ram,
    /// A fast disk between RAM and the model file (Optane, or an SSD when the file is on spinning disks).
    Optane,
    Disk,
}

/// The experts that are not on the card, by use: how many one tier holds and how often they are picked.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Tier {
    pub place: Place,
    pub experts: usize,
    pub bytes: u64,
    /// Their share of all recorded picks, and picks a recorded token.
    pub picks_share: f64,
    pub picks_a_token: f64,
    pub never_picked: usize,
    /// Per physical layer, for the tiers below RAM (RAM holds the rest).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub list: Vec<Vec<u16>>,
}

/// How unevenly the experts are used: how many of them take a given share of the picks.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Heat {
    pub experts: usize,
    pub never_picked: usize,
    /// (share of the picks, experts that take it, most used first)
    pub need: Vec<(f64, usize)>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Line {
    pub place: Place,
    pub what: String,
    pub bytes: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Ask {
    pub model_id: String,
    pub card_kind: String,
    /// Where the free-memory number came from.
    pub card_source: String,
    pub card_free_bytes: u64,
    pub ram_free_bytes: u64,
    /// Room on a fast disk for experts the RAM does not hold (0: none).
    #[serde(default)]
    pub optane_free_bytes: u64,
    pub ctx: usize,
    pub kv: Kv,
    pub reserve_bytes: u64,
    pub layout: Layout,
}

/// Where the use counts came from.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Evidence {
    pub tokens: u64,
    pub first_day: String,
    pub last_day: String,
    pub source: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Speed {
    /// "measured" (card-speeds.json) or "outside-estimate" (outside-recipes.json)
    pub basis: String,
    pub answer_tps: Option<f64>,
    pub setting: String,
    pub source: String,
}

/// One candidate split of [`choose_split`].
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Pick {
    pub whole_layers: usize,
    pub ring_slots: usize,
    pub host_passes: f64,
    pub copies: f64,
    /// `host_passes` and `copies` priced with [`Cost`]; for ranking only.
    pub rank_ms: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Profile {
    pub version: u32,
    pub ask: Ask,
    pub file: String,
    pub arch: String,
    pub fits: bool,
    pub layout: Layout,
    pub layout_reason: String,
    pub evidence: Option<Evidence>,
    pub lines: Vec<Line>,
    pub expert_budget_bytes: u64,
    /// Physical layers held whole.
    pub whole_layers: Vec<usize>,
    pub ring_slots: usize,
    /// Chosen experts per physical layer that is not whole (ring: the seed).
    pub experts: Vec<Vec<u16>>,
    /// Splits looked at, best first, and where the ranking costs came from.
    pub splits: Vec<Pick>,
    pub split_basis: String,
    /// What the engine would take by itself with the same budget, replayed on the same tokens.
    pub engine_default: Option<Pick>,
    /// Settings to start the engine with.
    pub settings: Vec<String>,
    pub speeds: Vec<Speed>,
    /// The experts off the card, most used first, over RAM, the fast disk and the file (empty without use counts).
    #[serde(default)]
    pub host: Vec<Tier>,
    /// The least used half of the experts off the card: what a smaller RAM would send to disk first.
    #[serde(default)]
    pub cold_half: Option<Tier>,
    #[serde(default)]
    pub heat: Option<Heat>,
}

/// Engine's own rule (`DevModel::new_range`): the most leading layers whose experts, plus a ring of at least half
/// the experts of the rest, fit.
pub fn default_split(s: &Shape, budget: usize) -> (usize, usize) {
    let layer = |l: usize| s.sizes[l] * s.n_expert;
    let total: usize = (0..s.n_layer).map(layer).sum();
    let slot = s.sizes.iter().copied().max().unwrap_or(1).max(1);
    for r in (0..=s.n_layer).rev() {
        let pre: usize = (0..r).map(layer).sum();
        if pre <= budget && (r == s.n_layer || (budget - pre) * 2 >= total - pre) {
            return (r, if r == s.n_layer { 0 } else { (budget - pre) / slot });
        }
    }
    (0, budget / slot)
}

/// Every number of leading whole layers that fits, replayed over the last recorded tokens with a layout built on
/// the tokens before them, best first.
pub fn choose_split(m: &ModelDesc, s: &Shape, budget: usize, recs: &[Rec], sample_tokens: usize, c: Cost) -> Vec<Pick> {
    let (mut cut, mut left) = (recs.len(), sample_tokens as i64);
    let decode = |r: &Rec| r.decode;
    while cut > 0 && left > 0 {
        cut -= 1;
        left -= if decode(&recs[cut]) { recs[cut].n_tok as i64 } else { 0 };
    }
    let h = replay::histogram(&m.name, s, recs[..cut].iter().filter(|r| decode(r)));
    let late: Vec<&Rec> = recs[cut..].iter().filter(|r| decode(r)).collect();
    let toks = late.iter().map(|r| r.n_tok as u64).sum::<u64>();
    if toks == 0 {
        return Vec::new();
    }
    let slot = s.sizes.iter().copied().max().unwrap_or(1).max(1);
    let mut v: Vec<Pick> = (0..=s.n_layer)
        .into_par_iter()
        .filter_map(|n| {
            let whole: usize = s.sizes[..n].iter().sum::<usize>() * s.n_expert;
            let slots = budget.checked_sub(whole)? / slot;
            let res: Vec<bool> = (0..s.n_layer).map(|l| l < n || s.sizes[l] == 0).collect();
            let host = (0..s.n_layer).filter(|l| !res[*l]).map(|l| s.passes[l]).sum::<usize>() as f64;
            let copies = if host > 0.0 { replay::ring(s, &h, slots, &res, &late)?.1 as f64 / toks as f64 } else { 0.0 };
            let rank_ms = host * c.host_pass_ms + copies * slot as f64 / 1e6 * c.copy_ms_per_mb;
            Some(Pick { whole_layers: n, ring_slots: slots, host_passes: host, copies, rank_ms })
        })
        .collect();
    v.sort_by(|a, b| a.rank_ms.total_cmp(&b.rank_ms));
    v
}

/// Whole banks when they do not all fit: layers that run once a token leave first, the largest first
/// (`lb_inkling2::dev::plan`).
fn whole_banks(s: &Shape, budget: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..s.n_layer).filter(|l| s.sizes[*l] > 0).collect();
    order.sort_by_key(|&l| (s.passes[l], std::cmp::Reverse(s.sizes[l]), l));
    let mut keep: Vec<usize> = order.clone();
    let mut total: usize = keep.iter().map(|&l| s.sizes[l] * s.n_expert).sum();
    for l in order {
        if total <= budget {
            break;
        }
        total -= s.sizes[l] * s.n_expert;
        keep.retain(|x| *x != l);
    }
    keep.sort_unstable();
    keep
}

pub fn plan(m: &ModelDesc, ask: Ask, hist: Option<(&Histogram, Evidence)>, recs: &[Rec], sample_tokens: usize) -> Profile {
    let s = Shape::of(m);
    let kv = ask.kv.bytes(m.kv_bytes(ask.ctx));
    let dense = m.dense_card_bytes();
    let line = |place, what: String, bytes: u64| Line { place, what, bytes };
    let mut lines = vec![
        line(Place::Card, "weights outside the experts, with the output matrix".into(), dense),
        line(Place::Card, format!("context of {} tokens, K and V as {:?}", ask.ctx, ask.kv).to_lowercase(), kv),
        line(Place::Card, "kept free for work buffers and the runtime".into(), ask.reserve_bytes),
    ];
    let (auto, reason) = engine_layout(&m.arch);
    let total = s.expert_bytes_total() as u64;
    let fits = ask.card_free_bytes >= dense + kv + ask.reserve_bytes;
    let budget = ask.card_free_bytes.saturating_sub(dense + kv + ask.reserve_bytes);
    let b = budget.min(total) as usize;
    let mut layout = if ask.layout == Layout::Auto { auto } else { ask.layout };
    let mut why = if ask.layout == Layout::Auto { reason.to_string() } else { "asked for".into() };
    let all: Vec<usize> = (0..s.n_layer).filter(|l| s.sizes[*l] > 0).collect();
    let (mut whole, mut slots, mut splits, mut split_basis) = (Vec::new(), 0usize, Vec::<Pick>::new(), String::new());
    let mut engine_default = None;
    let mut placed = Placement::all_cpu(s.n_layer, s.n_expert);
    let empty = Histogram { model_id: ask.model_id.clone(), counts: vec![vec![0; s.n_expert]; s.n_layer] };
    let h = hist.as_ref().map_or(&empty, |x| x.0);
    let slot = s.sizes.iter().copied().max().unwrap_or(0).max(1);
    if total == 0 {
        why = "no routed experts in this file".into();
    } else if budget >= total && !(m.arch == "qwen4exp" && ask.layout == Layout::Auto && is_amd(&ask.card_kind)) {
        (layout, why, whole) = (Layout::Whole, "every expert fits".into(), all.clone());
    } else if fits {
        match layout {
            Layout::Whole => whole = whole_banks(&s, b),
            Layout::WholeRing => {
                let (c, from) = cost_of(&ask.card_kind);
                splits = choose_split(m, &s, b, recs, sample_tokens, c);
                engine_default = splits.iter().find(|p| p.whole_layers == default_split(&s, b).0).copied();
                let (n, sl) = match splits.first() {
                    Some(p) => {
                        split_basis = format!("copies replayed over recorded routing, priced per host pass and copy ({from}); a ranking, not a speed");
                        (p.whole_layers, p.ring_slots)
                    }
                    None => {
                        split_basis = "no recordings given: the engine's own rule".into();
                        default_split(&s, b)
                    }
                };
                whole = all.iter().copied().filter(|l| *l < n).collect();
                slots = sl;
            }
            Layout::Ring => slots = b / slot,
            Layout::Experts | Layout::Auto => placed = replay::top_global(&s, h, b),
        }
    }
    let is_whole = |l: usize| whole.contains(&l);
    if slots > 0 {
        let seed = h.heat_order().into_iter().filter(|(l, _)| s.sizes[*l] > 0 && !is_whole(*l)).take(slots);
        seed.for_each(|(l, e)| placed.homes[l][e] = Home::Gpu);
    }
    let whole_bytes: u64 = whole.iter().map(|&l| (s.sizes[l] * s.n_expert) as u64).sum();
    let ring_bytes = (slots * slot) as u64;
    let experts: Vec<Vec<u16>> = placed.homes.iter().map(|r| (0..s.n_expert).filter(|&e| r[e] == Home::Gpu).map(|e| e as u16).collect()).collect();
    if !whole.is_empty() {
        lines.push(line(Place::Card, format!("experts of {} whole layers of {}", whole.len(), all.len()), whole_bytes));
    }
    if slots > 0 {
        lines.push(line(Place::Card, format!("cache ring of {slots} experts for the other {} layers", all.len() - whole.len()), ring_bytes));
    }
    if placed.resident_bytes > 0 {
        lines.push(line(Place::Card, format!("{} single experts of {}, most used first", placed.n_resident(), all.len() * s.n_expert), placed.resident_bytes as u64));
    }
    let on_card: u64 = lines.iter().map(|l| l.bytes).sum();
    lines.push(line(Place::Card, "left over".into(), ask.card_free_bytes.saturating_sub(on_card)));
    // host side: a ring's experts are copies, so their originals stay in RAM
    let embd = if m.tied_head { 0 } else { m.token_embd_bytes };
    if embd > 0 {
        lines.push(line(Place::Ram, "token embedding (rows looked up by the host)".into(), embd));
    }
    let away = total - whole_bytes - placed.resident_bytes as u64;
    let ram = away.min(ask.ram_free_bytes.saturating_sub(embd));
    let optane = (away - ram).min(ask.optane_free_bytes);
    let disk = away - ram - optane;
    // Which of them go where: the most used stay in RAM, the next go to the fast disk, the least used stay in the file.
    let uses = |l: usize, e: usize| h.counts.get(l).and_then(|r| r.get(e)).copied().unwrap_or(0);
    let picks_all: u64 = (0..s.n_layer).map(|l| (0..s.n_expert).map(|e| uses(l, e)).sum::<u64>()).sum();
    // a counts file names no tokens: every token picks `top_k` experts in a layer each time the layer runs
    let tokens = match hist.as_ref().map_or(0, |x| x.1.tokens) {
        0 => (0..s.n_layer).map(|l| (0..s.n_expert).map(|e| uses(l, e)).sum::<u64>() / (s.passes[l].max(1) * m.top_k.max(1)) as u64).max().unwrap_or(0),
        n => n,
    };
    let (mut host, mut cold_half, mut heat) = (Vec::new(), None, None);
    if hist.is_some() && picks_all > 0 {
        let mut off: Vec<(usize, usize)> = Vec::new();
        for l in (0..s.n_layer).filter(|&l| s.sizes[l] > 0 && !is_whole(l)) {
            off.extend((0..s.n_expert).filter(|&e| slots > 0 || placed.homes[l][e] != Home::Gpu).map(|e| (l, e)));
        }
        // the planner's own order (`Placement::plan_with_passes`): share of the layer's picks, times the layer's runs a token, per byte
        let layer_picks: Vec<u64> = (0..s.n_layer).map(|l| (0..s.n_expert).map(|e| uses(l, e)).sum()).collect();
        let worth = |&(l, e): &(usize, usize)| uses(l, e) as f64 / layer_picks[l].max(1) as f64 * s.passes[l] as f64 / s.sizes[l] as f64;
        off.sort_by(|a, b| worth(b).total_cmp(&worth(a)).then(a.cmp(b)));
        let tier = |place: Place, part: &[(usize, usize)], listed: bool| {
            let picks: u64 = part.iter().map(|&(l, e)| uses(l, e)).sum();
            let mut list = vec![Vec::new(); if listed && !part.is_empty() { s.n_layer } else { 0 }];
            if listed {
                part.iter().for_each(|&(l, e)| list[l].push(e as u16));
                list.iter_mut().for_each(|v| v.sort_unstable());
            }
            Tier { place, experts: part.len(), bytes: part.iter().map(|&(l, _)| s.sizes[l] as u64).sum(), picks_share: picks as f64 / picks_all as f64, picks_a_token: if tokens > 0 { picks as f64 / tokens as f64 } else { 0.0 }, never_picked: part.iter().filter(|&&(l, e)| uses(l, e) == 0).count(), list }
        };
        let mut next = 0usize;
        for (place, room) in [(Place::Ram, ram), (Place::Optane, optane), (Place::Disk, disk)] {
            let (from, mut bytes) = (next, 0u64);
            // whole experts only; the file takes what is left
            while next < off.len() && (place == Place::Disk || bytes + s.sizes[off[next].0] as u64 <= room) {
                bytes += s.sizes[off[next].0] as u64;
                next += 1;
            }
            host.push(tier(place, &off[from..next], place != Place::Ram));
        }
        cold_half = Some(tier(Place::Ram, &off[off.len() / 2..], false));
        let mut every: Vec<u64> = (0..s.n_layer).filter(|&l| s.sizes[l] > 0).flat_map(|l| (0..s.n_expert).map(move |e| (l, e))).map(|(l, e)| uses(l, e)).collect();
        every.sort_unstable_by(|a, b| b.cmp(a));
        let need = [0.5, 0.8, 0.95, 0.99]
            .iter()
            .map(|&share| {
                let (mut sum, mut n) = (0u64, 0usize);
                while n < every.len() && (sum as f64) < share * picks_all as f64 {
                    sum += every[n];
                    n += 1;
                }
                (share, n)
            })
            .collect();
        heat = Some(Heat { experts: every.len(), never_picked: every.iter().filter(|&&c| c == 0).count(), need });
    }
    let said = |t: &Tier| format!("{:.1} % of the recorded picks, {:.1} a token", 100.0 * t.picks_share, t.picks_a_token);
    let by_place = |p: Place| host.iter().find(|t| t.place == p && t.experts > 0);
    if ram > 0 {
        let what = if slots > 0 { "experts of the layers that are not whole (the ring holds copies)" } else { "experts not on the card" };
        let more = match by_place(Place::Ram) {
            Some(t) if optane + disk == 0 => format!(": all {} of them, {}; {} were never picked", t.experts, said(t), t.never_picked),
            Some(t) => format!(": the {} most used of them, {}", t.experts, said(t)),
            None => String::new(),
        };
        lines.push(line(Place::Ram, format!("{what}{more}"), ram));
    }
    if optane > 0 {
        let more = by_place(Place::Optane).map_or(String::new(), |t| format!(": the next {} by use, {}", t.experts, said(t)));
        lines.push(line(Place::Optane, format!("experts the free RAM does not hold{more}"), optane));
    }
    if disk > 0 {
        let more = by_place(Place::Disk).map_or(String::new(), |t| format!(": the {} least used, {}; {} of them were never picked", t.experts, said(t), t.never_picked));
        lines.push(line(Place::Disk, format!("experts the free RAM does not hold, read from the file when picked{more}"), disk));
    }
    if m.table_bytes > 0 {
        lines.push(line(Place::Disk, "per-layer input table (a few rows a token, read through the file mapping)".into(), m.table_bytes));
    }
    let mut settings = Vec::new();
    match (m.arch.as_str(), layout) {
        // no LB_Q4_SLOTS unless a ring of that size was asked for: naming it turns the engine's measured path off
        ("qwen4exp", Layout::WholeRing) if fits => settings.extend([format!("LB_Q4_RES={}", whole.len()), format!("LB_Q4_SLOTS={}", slots.max(m.top_k)), format!("--gpu --gpu-budget-mb {}", b as u64 / 1_000_000)]),
        ("qwen4exp", _) if fits => settings.extend([format!("LB_Q4_RES={}", whole.len()), format!("--gpu --gpu-budget-mb {}", b as u64 / 1_000_000)]),
        ("inkling2_loop", _) if fits => settings.push(format!("--budget-mb {}", b as u64 / 1_000_000)),
        ("lfm2moe", _) if fits => settings.extend([format!("--gpu --gpu-budget-mb {}", b as u64 / 1_000_000), "--placement-from-scrapes <use counts file>".into()]),
        _ => {}
    }
    Profile {
        version: 1,
        file: m.files.first().cloned().unwrap_or_default(),
        arch: m.arch.clone(),
        fits,
        layout,
        layout_reason: why,
        evidence: hist.map(|x| x.1),
        lines,
        expert_budget_bytes: budget,
        whole_layers: whole,
        ring_slots: slots,
        experts,
        splits,
        split_basis,
        engine_default,
        settings,
        speeds: Vec::new(),
        host,
        cold_half,
        heat,
        ask,
    }
}

fn slug(s: &str) -> String {
    s.to_lowercase().chars().filter(|c| c.is_ascii_alphanumeric()).collect()
}

/// Speeds of this model on this card kind: measured rows first; outside estimates only when nothing was measured.
pub fn speeds(measured: &Path, outside: &Path, model_id: &str, file: &str, card_kind: &str) -> Result<Vec<Speed>> {
    let read = |p: &Path, key: &str| -> Result<Vec<Value>> {
        if !p.exists() {
            return Ok(Vec::new());
        }
        let v: Value = serde_json::from_str(&std::fs::read_to_string(p)?).with_context(|| p.display().to_string())?;
        Ok(v.get(key).and_then(|x| x.as_array()).cloned().unwrap_or_default())
    };
    let st = |v: &Value, k: &str| v.get(k).and_then(|x| x.as_str()).unwrap_or("").to_string();
    let num = |v: &Value, k: &str| v.get(k).and_then(|x| x.as_f64());
    let (id, name) = (slug(model_id), slug(Path::new(file).file_stem().and_then(|x| x.to_str()).unwrap_or("")));
    let same = |v: &Value| {
        let (m, q) = (slug(&st(v, "model")), slug(&st(v, "quant")));
        !m.is_empty() && !q.is_empty() && (m == id || name.starts_with(&m)) && name.contains(&q)
    };
    let mut out: Vec<Speed> = read(measured, "runs")?
        .iter()
        .filter(|v| same(v) && st(v, "kind") == card_kind && num(v, "answer_tps").is_some() && v.get("exclude").is_none())
        .map(|v| {
            let layers = num(v, "resident_layers").map_or(String::new(), |n| format!(", {n} whole layers"));
            Speed { basis: "measured".into(), answer_tps: num(v, "answer_tps"), setting: format!("{}{layers}, {}", st(v, "engine"), st(v, "date")), source: st(v, "source") }
        })
        .collect();
    if out.is_empty() {
        out = read(outside, "rows")?
            .iter()
            .filter(|v| same(v) && st(v, "card_kind") == card_kind)
            .map(|v| Speed { basis: "outside-estimate".into(), answer_tps: num(v, "est_tps"), setting: format!("{} {}", st(v, "placement"), st(v, "command")).trim().into(), source: format!("{} {}", st(v, "url"), st(v, "page_date")).trim().into() })
            .collect();
    }
    Ok(out)
}

/// Kind of a card by its name, from the `card_kinds` table of card-speeds.json.
pub fn card_kind(measured: &Path, name: &str) -> Option<String> {
    let v: Value = serde_json::from_str(&std::fs::read_to_string(measured).ok()?).ok()?;
    let has = |k: &Value| k.get("any").and_then(|a| a.as_array()).is_some_and(|a| a.iter().filter_map(|w| w.as_str()).any(|w| name.to_lowercase().contains(&w.to_lowercase())));
    v.get("card_kinds")?.as_array()?.iter().find(|k| has(k))?.get("kind")?.as_str().map(String::from)
}

/// `(name, free bytes)` of every card in an `all-smi snapshot --format json`; `empty`: its whole memory, whatever runs there now.
pub fn cards_of_snapshot(text: &str, empty: bool) -> Result<Vec<(String, u64)>> {
    let v: Value = serde_json::from_str(text).context("all-smi snapshot")?;
    let gpus = v.get("gpus").and_then(|g| g.as_array()).context("all-smi snapshot: no gpus list")?;
    gpus.iter()
        .map(|g| {
            let n = |k: &str| g.get(k).and_then(|x| x.as_u64()).with_context(|| format!("all-smi snapshot: no {k}"));
            Ok((g.get("name").and_then(|x| x.as_str()).unwrap_or("?").to_string(), n("total_memory")?.saturating_sub(if empty { 0 } else { n("used_memory")? })))
        })
        .collect()
}

/// MemAvailable of this machine.
pub fn ram_free() -> Option<u64> {
    let t = std::fs::read_to_string("/proc/meminfo").ok()?;
    let kb: u64 = t.lines().find(|l| l.starts_with("MemAvailable:"))?.split_whitespace().nth(1)?.parse().ok()?;
    Some(kb * 1024)
}

pub fn profile_path(dir: &Path, model_id: &str, card_kind: &str) -> PathBuf {
    dir.join(format!("{}--{card_kind}.json", model_id.replace(['/', ' '], "_")))
}

pub fn save(dir: &Path, p: &Profile, hist: Option<&Histogram>) -> Result<Vec<PathBuf>> {
    std::fs::create_dir_all(dir)?;
    let at = profile_path(dir, &p.ask.model_id, &p.ask.card_kind);
    let put = |path: &Path, b: &[u8]| -> Result<()> {
        // a reader never sees half a file
        let tmp = path.with_extension("tmp");
        std::fs::write(&tmp, b)?;
        std::fs::rename(&tmp, path).with_context(|| path.display().to_string())
    };
    put(&at, serde_json::to_string(p)?.as_bytes())?;
    let mut out = vec![at];
    if let Some(h) = hist {
        let base = p.ask.model_id.replace(['/', ' '], "_");
        let use_txt = dir.join(format!("{base}.use.txt"));
        put(&use_txt, h.to_lines().as_bytes())?;
        out.push(use_txt);
        if p.arch == "qwen4exp" {
            let q = dir.join(format!("{base}.lbq4prf"));
            put(&q, &q4_profile(h))?;
            out.push(q);
        }
    }
    Ok(out)
}

/// The routing profile `lb-qwen4` reads (`LB_Q4_PROFILE`): magic, layers, experts, u32 counts.
pub fn q4_profile(h: &Histogram) -> Vec<u8> {
    let mut b = b"LBQ4PRF1".to_vec();
    b.extend((h.counts.len() as u32).to_le_bytes());
    b.extend((h.counts.first().map_or(0, |r| r.len()) as u32).to_le_bytes());
    // raw counts; only halved when the largest would not fit 32 bits, which keeps the order
    let max = h.counts.iter().flatten().copied().max().unwrap_or(0);
    let shift = (64 - max.leading_zeros()).saturating_sub(32);
    h.counts.iter().flatten().for_each(|c| b.extend(((c >> shift) as u32).to_le_bytes()));
    b
}

pub fn load(p: &Path) -> Result<Profile> {
    let v: Profile = serde_json::from_str(&std::fs::read_to_string(p).with_context(|| p.display().to_string())?).with_context(|| p.display().to_string())?;
    if v.version != 1 {
        bail!("{}: profile version {}, this program reads 1", p.display(), v.version);
    }
    Ok(v)
}

impl Profile {
    pub fn text(&self) -> String {
        let gb = |b: u64| format!("{:>9.3} GB  {b:>13} B", b as f64 / 1e9);
        let a = &self.ask;
        let mut o = format!("{} on {} ({} free, {})\n  {}\n", a.model_id, a.card_kind, gb(a.card_free_bytes).trim(), a.card_source, self.file);
        if !self.fits {
            o += "  DOES NOT FIT: the weights outside the experts, the context and the reserve need more than the free memory\n";
        }
        o += &format!("  layout {:?}: {}\n", self.layout, self.layout_reason);
        for (p, n) in [(Place::Card, "card"), (Place::Ram, "RAM"), (Place::Optane, "fast"), (Place::Disk, "disk")] {
            for l in self.lines.iter().filter(|l| l.place == p) {
                o += &format!("  {n:<4} {}  {}\n", gb(l.bytes), l.what);
            }
        }
        if let Some(h) = &self.heat {
            let need: Vec<String> = h.need.iter().map(|(share, n)| format!("{:.0} % of the picks go to {n} ({:.0} % of them)", share * 100.0, 100.0 * *n as f64 / h.experts.max(1) as f64)).collect();
            o += &format!("  use of the {} experts: {}; never picked: {}\n", h.experts, need.join(", "), h.never_picked);
        }
        if let Some(t) = self.cold_half.as_ref().filter(|t| t.experts > 0) {
            o += &format!("  the least used half of the experts off the card ({} experts, {:.3} GB): {:.1} % of the recorded picks, {:.1} a token; {} never picked\n", t.experts, t.bytes as f64 / 1e9, 100.0 * t.picks_share, t.picks_a_token, t.never_picked);
        }
        match &self.evidence {
            Some(e) => o += &format!("  use counts: {} recorded tokens, {}..{}, {}\n", e.tokens, e.first_day, e.last_day, e.source),
            None => o += "  use counts: none; which experts to hold is not known for this model\n",
        }
        for (i, p) in self.splits.iter().take(3).enumerate() {
            o += &format!("  split {}: {} whole layers + {} ring slots: {} host passes and {:.1} copies a token\n", i + 1, p.whole_layers, p.ring_slots, p.host_passes, p.copies);
        }
        if let Some(p) = &self.engine_default {
            o += &format!("  engine's own rule: {} whole layers + {} ring slots: {} host passes and {:.1} copies a token\n", p.whole_layers, p.ring_slots, p.host_passes, p.copies);
        }
        if !self.split_basis.is_empty() {
            o += &format!("  split choice: {}\n", self.split_basis);
        }
        if !self.settings.is_empty() {
            o += &format!("  settings: {}\n", self.settings.join(" "));
        }
        if self.speeds.is_empty() {
            o += "  speed: not measured on this card kind, and no outside estimate\n";
        }
        for s in &self.speeds {
            o += &format!("  speed {}: {} tok/s, {} [{}]\n", s.basis, s.answer_tps.map_or("?".into(), |x| x.to_string()), s.setting, s.source);
        }
        o
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn moe(arch: &str) -> ModelDesc {
        ModelDesc {
            arch: arch.into(),
            n_layer: 4,
            n_expert: 8,
            top_k: 2,
            head_bytes: 300,
            token_embd_bytes: 100,
            table_bytes: 50,
            layer_expert_bytes: vec![10, 10, 10, 10],
            layer_dense_bytes: vec![5; 4],
            kv_layers: vec![(1, 0), (2, 4)],
            ..Default::default()
        }
    }
    fn ask(free: u64) -> Ask {
        Ask { model_id: "m".into(), card_kind: "mi25".into(), card_source: "test".into(), card_free_bytes: free, ram_free_bytes: 10_000, optane_free_bytes: 0, ctx: 16, kv: Kv::F16, reserve_bytes: 6, layout: Layout::Auto }
    }
    fn sum(p: &Profile, at: Place) -> u64 {
        p.lines.iter().filter(|l| l.place == at).map(|l| l.bytes).sum()
    }
    // fixed part of the card: 20 layers + (300 - 100 - 50) head + kv 16 + 2 * 4 + reserve 6 = 200

    #[test]
    fn lines_add_up_to_the_card_and_to_the_file() {
        for (arch, free) in [("qwen4exp", 400), ("inkling2_loop", 400), ("lfm2moe", 333), ("gemma4", 333), ("gemma4", 5000)] {
            let p = plan(&moe(arch), ask(free), None, &[], 0);
            assert!(p.fits);
            assert_eq!(sum(&p, Place::Card), free, "{arch}");
            let whole: u64 = p.whole_layers.len() as u64 * 80;
            let single: u64 = if p.layout == Layout::Experts { p.experts.iter().map(|e| e.len() as u64 * 10).sum() } else { 0 };
            assert_eq!(sum(&p, Place::Ram) - 100 + whole + single, 320, "{arch}");
            assert_eq!(sum(&p, Place::Disk), 50);
        }
    }

    #[test]
    fn qwen4_gets_the_settings_that_were_measured_fastest() {
        let set = |kind: &str, free| plan(&moe("qwen4exp"), Ask { card_kind: kind.into(), ..ask(free) }, None, &[], 0).settings.join(" ");
        for (kind, free, res) in [("mi25", 400, "0"), ("gtx1070", 400, "0"), ("mi25", 5000, "0"), ("rx6700xt", 5000, "0"), ("t10", 5000, "4")] {
            let s = set(kind, free);
            assert!(s.starts_with(&format!("LB_Q4_RES={res} --gpu --gpu-budget-mb")), "{kind} {free}: {s}");
        }
        let ring = plan(&moe("qwen4exp"), Ask { layout: Layout::WholeRing, ..ask(400) }, None, &[], 0);
        assert!(ring.settings[1].starts_with("LB_Q4_SLOTS="), "a ring that was asked for is still named");
    }

    #[test]
    fn too_small_a_card_is_said_and_short_ram_goes_to_disk() {
        let p = plan(&moe("gemma4"), ask(199), None, &[], 0);
        assert!(!p.fits && p.text().contains("DOES NOT FIT"));
        let mut a = ask(300);
        a.ram_free_bytes = 150;
        let p = plan(&moe("gemma4"), a, None, &[], 0);
        assert_eq!((sum(&p, Place::Ram), sum(&p, Place::Disk)), (150, 50 + 320 - 100 - 50));
    }

    #[test]
    fn experts_off_the_card_go_to_ram_the_fast_disk_and_the_file_by_use() {
        // 4 layers of 8 experts of 10 bytes; in every layer the picks over 10 tokens are 40, 30, 20, 10, 8, 6, 4 and none
        let h = Histogram { model_id: "m".into(), counts: vec![vec![40, 30, 20, 10, 8, 6, 4, 0]; 4] };
        let seen = Evidence { tokens: 10, first_day: "d".into(), last_day: "d".into(), source: "test".into() };
        // the card holds the 10 most used (expert 0 and 1 of every layer, expert 2 of layers 0 and 1);
        // RAM has room for 5 beside the embedding, the fast disk for 4
        let mut a = ask(300);
        (a.ram_free_bytes, a.optane_free_bytes) = (150, 40);
        let p = plan(&moe("gemma4"), a, Some((&h, seen)), &[], 0);
        assert_eq!(p.experts, vec![vec![0, 1, 2], vec![0, 1, 2], vec![0, 1], vec![0, 1]]);
        assert_eq!((sum(&p, Place::Ram), sum(&p, Place::Optane), sum(&p, Place::Disk)), (150, 40, 130 + 50));
        let tier = |at: Place| p.host.iter().find(|t| t.place == at).unwrap();
        let (ram, fast, file) = (tier(Place::Ram), tier(Place::Optane), tier(Place::Disk));
        assert_eq!((ram.experts, fast.experts, file.experts), (5, 4, 13));
        assert_eq!(ram.picks_a_token, 7.0, "20 + 20 + 10 + 10 + 10 picks over 10 tokens");
        assert_eq!(fast.list, vec![vec![4], vec![4], vec![4], vec![3]], "the next four by use");
        assert!((file.picks_share - 48.0 / 472.0).abs() < 1e-12);
        assert_eq!(file.never_picked, 4);
        assert!(ram.picks_a_token / 5.0 > fast.picks_a_token / 4.0 && fast.picks_a_token / 4.0 > file.picks_a_token / 13.0, "each tier is used less than the one above");
        let heat = p.heat.as_ref().unwrap();
        assert_eq!((heat.experts, heat.never_picked, heat.need[0]), (32, 4, (0.5, 7)));
        assert_eq!(p.cold_half.as_ref().unwrap().experts, 11);
        assert!(p.text().contains("fast") && p.text().contains("never picked"));
        // without use counts nothing is said about which experts go where
        let mut a = ask(300);
        a.ram_free_bytes = 150;
        assert!(plan(&moe("gemma4"), a, None, &[], 0).host.is_empty());
    }

    #[test]
    fn split_choice_weighs_host_passes_against_copies() {
        let m = moe("qwen4exp");
        let s = Shape::of(&m);
        // every token picks other experts of layer 3 only from a set of 4; the other layers always 0 and 1
        let recs: Vec<Rec> = (0..40u16)
            .map(|i| Rec { epoch: 1, seq: i as u32, decode: true, topic: 255, n_tok: 1, n_layer: 4, k: 2, rows: vec![0, 1, 0, 1, 0, 1, (i % 2) * 2, (i % 2) * 2 + 1] })
            .collect();
        let v = choose_split(&m, &s, 280, &recs, 20, Cost { host_pass_ms: 2.5, copy_ms_per_mb: 1.0 });
        assert_eq!((v[0].whole_layers, v[0].ring_slots, v[0].host_passes), (3, 4, 1.0));
        assert_eq!(v[0].copies, 0.0); // the four experts of layer 3 were seeded from the first 20 tokens
        assert_eq!(default_split(&s, 280), (3, 4));
        assert_eq!(default_split(&s, 200), (1, 12));
    }

    #[test]
    fn measured_speeds_win_over_outside_estimates() {
        let d = std::env::temp_dir().join(format!("lb-pack-speed-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let (a, b) = (d.join("a.json"), d.join("b.json"));
        std::fs::write(&a, r#"{"card_kinds":[{"kind":"p100","any":["P100"]}],"runs":[{"model":"Qwen4-35B-A3B","quant":"IQ2_M","kind":"p100","answer_tps":25.6}]}"#).unwrap();
        std::fs::write(&b, r#"{"rows":[{"model":"qwen4-35b-a3b","quant":"IQ2_M","card_kind":"p100","est_tps":99},{"model":"qwen4-35b-a3b","quant":"IQ2_M","card_kind":"gtx1070","est_tps":7}]}"#).unwrap();
        let f = "/x/Qwen4-35B-A3B-UD-IQ2_M-00001-of-00002.gguf";
        let m = speeds(&a, &b, "qwen4-35b-a3b", f, "p100").unwrap();
        let o = speeds(&a, &b, "qwen4-35b-a3b", f, "gtx1070").unwrap();
        let none = speeds(&a, &d.join("absent.json"), "qwen4-35b-a3b", f, "t10").unwrap();
        let kind = card_kind(&a, "Tesla P100-PCIE-16GB");
        std::fs::remove_dir_all(&d).ok();
        assert_eq!((m.len(), m[0].basis.as_str(), m[0].answer_tps), (1, "measured", Some(25.6)));
        assert_eq!((o.len(), o[0].basis.as_str(), o[0].answer_tps), (1, "outside-estimate", Some(7.0)));
        assert!(none.is_empty());
        assert_eq!(kind.as_deref(), Some("p100"));
    }

    #[test]
    fn a_saved_profile_reads_back() {
        let d = std::env::temp_dir().join(format!("lb-pack-prof-{}", std::process::id()));
        let h = Histogram { model_id: "m".into(), counts: vec![vec![0, 0, 0, 0, 0, 0, 9, 9]; 4] };
        let p = plan(&moe("qwen4exp"), ask(300), Some((&h, Evidence::default())), &[], 0);
        let files = save(&d, &p, Some(&h)).unwrap();
        let back = load(&profile_path(&d, "m", "mi25")).unwrap();
        let q4 = std::fs::read(d.join("m.lbq4prf")).unwrap();
        std::fs::remove_dir_all(&d).ok();
        assert_eq!(files.len(), 3);
        assert_eq!((back.whole_layers, back.ring_slots, back.experts), (p.whole_layers, p.ring_slots, p.experts));
        assert_eq!((q4.len(), &q4[..8], q4[16 + 6 * 4]), (16 + 4 * 8 * 4, &b"LBQ4PRF1"[..], 9));
    }

    #[test]
    fn snapshot_free_memory() {
        assert_eq!(cards_of_snapshot(r#"{"gpus":[{"name":"A","total_memory":1000,"used_memory":400}]}"#, true).unwrap()[0].1, 1000);
        let v = cards_of_snapshot(r#"{"gpus":[{"name":"Tesla P100-PCIE-16GB","total_memory":1000,"used_memory":400}]}"#, false).unwrap();
        assert_eq!(v, [("Tesla P100-PCIE-16GB".to_string(), 600)]);
        assert!(cards_of_snapshot("{}", false).is_err());
    }
}

//! Replay of recorded routing: build a layout on the earlier recordings, count on the later ones how many expert
//! lookups the card would have served. Raw counts, no smoothing. This says which experts would have been in place;
//! it does not measure a speed.

use super::fold::{Rec, NONE};
use crate::fleet::model::ModelDesc;
use lb_lfm2::cache::Slru;
use lb_lfm2::moe::{Histogram, Home, Placement};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::hash::{Hash, Hasher};

/// Shape the replay works on: physical layers and the slot -> layer map of a looped model.
#[derive(Clone, Debug)]
pub struct Shape {
    pub n_layer: usize,
    pub n_expert: usize,
    /// Bytes of one expert per physical layer.
    pub sizes: Vec<usize>,
    /// Physical layer of each routing slot.
    pub phys: Vec<usize>,
    /// How often each physical layer runs per token.
    pub passes: Vec<usize>,
}

impl Shape {
    pub fn of(m: &ModelDesc) -> Self {
        let n_layer = m.n_answer_layer();
        let phys: Vec<usize> = (0..m.n_slots()).map(|s| m.phys(s)).collect();
        let mut passes = vec![0; n_layer];
        phys.iter().for_each(|&l| passes[l] += 1);
        Self { n_layer, n_expert: m.n_expert, sizes: m.expert_sizes(), phys, passes }
    }
    pub fn expert_bytes_total(&self) -> usize {
        self.sizes.iter().sum::<usize>() * self.n_expert
    }
    fn n_moe(&self) -> usize {
        self.sizes.iter().filter(|b| **b > 0).count()
    }
    fn max_size(&self) -> usize {
        self.sizes.iter().copied().max().unwrap_or(0)
    }
}

/// Picks per physical layer and expert.
pub fn histogram<'a>(model: &str, s: &Shape, recs: impl IntoIterator<Item = &'a Rec>) -> Histogram {
    let mut counts = vec![vec![0u64; s.n_expert]; s.n_layer];
    for r in recs {
        for t in 0..r.n_tok as usize {
            for l in 0..(r.n_layer as usize).min(s.phys.len()) {
                for &e in r.row(t, l) {
                    if (e as usize) < s.n_expert {
                        counts[s.phys[l]][e as usize] += 1;
                    }
                }
            }
        }
    }
    Histogram { model_id: model.into(), counts }
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct Score {
    pub lookups: u64,
    pub served: u64,
    /// Layer passes (one token through one expert layer), and those with every pick on the card.
    pub passes: u64,
    pub clean: u64,
}

impl Score {
    pub fn share(&self) -> f64 {
        self.served as f64 / self.lookups.max(1) as f64
    }
    pub fn clean_share(&self) -> f64 {
        self.clean as f64 / self.passes.max(1) as f64
    }
    fn add(&mut self, picks: u64, served: u64) {
        if picks > 0 {
            self.lookups += picks;
            self.served += served;
            self.passes += 1;
            self.clean += (picks == served) as u64;
        }
    }
}

pub fn score<'a>(p: &Placement, s: &Shape, recs: impl IntoIterator<Item = &'a Rec>) -> Score {
    let mut out = Score::default();
    for r in recs {
        for t in 0..r.n_tok as usize {
            for l in 0..(r.n_layer as usize).min(s.phys.len()) {
                let homes = &p.homes[s.phys[l]];
                let (mut n, mut hit) = (0, 0);
                for &e in r.row(t, l).iter().filter(|e| **e != NONE) {
                    n += 1;
                    hit += (homes.get(e as usize) == Some(&Home::Gpu)) as u64;
                }
                out.add(n, hit);
            }
        }
    }
    out
}

fn put(p: &mut Placement, s: &Shape, l: usize, e: usize) {
    if p.homes[l][e] == Home::Cpu {
        p.homes[l][e] = Home::Gpu;
        p.resident_bytes += s.sizes[l];
    }
}

/// The same number of experts from every layer, in the order `order(layer)` gives; what is left over after the
/// even number goes to the first layers, one each.
fn per_layer(s: &Shape, budget: usize, order: impl Fn(usize) -> Vec<usize>) -> Placement {
    let mut p = Placement::all_cpu(s.n_layer, s.n_expert);
    let one: usize = s.sizes.iter().sum();
    let n = (budget / one.max(1)).min(s.n_expert);
    for l in (0..s.n_layer).filter(|l| s.sizes[*l] > 0) {
        for (i, e) in order(l).into_iter().take(n + 1).enumerate() {
            if i < n || p.resident_bytes + s.sizes[l] + rest_after(s, l, n) <= budget {
                put(&mut p, s, l, e);
            }
        }
    }
    p
}

/// Bytes the even part of the layers after `l` still needs.
fn rest_after(s: &Shape, l: usize, n: usize) -> usize {
    s.sizes[l + 1..].iter().sum::<usize>() * n
}

pub fn even(s: &Shape, budget: usize) -> Placement {
    per_layer(s, budget, |_| (0..s.n_expert).collect())
}

pub fn top_per_layer(s: &Shape, h: &Histogram, budget: usize) -> Placement {
    per_layer(s, budget, |l| {
        let mut o: Vec<usize> = (0..s.n_expert).collect();
        o.sort_by_key(|&e| (std::cmp::Reverse(h.counts[l][e]), e));
        o
    })
}

pub fn top_global(s: &Shape, h: &Histogram, budget: usize) -> Placement {
    Placement::plan_with_passes(h, &s.sizes, budget, Some(&s.passes))
}

fn needed(r: &Rec, t: usize, l: usize, buf: &mut Vec<usize>) {
    buf.clear();
    buf.extend(r.row(t, l).iter().filter(|e| **e != NONE).map(|&e| e as usize));
    buf.sort_unstable();
    buf.dedup();
}

/// The engine's own expert cache (`lb_lfm2::cache::Slru`) over the layers that are not `resident`, seeded with the
/// hottest experts of the build part. Fills = experts copied to the card.
pub fn ring(s: &Shape, h: &Histogram, n_slots: usize, resident: &[bool], recs: &[&Rec]) -> Option<(Score, u64)> {
    let mut c = Slru::new(s.n_layer, s.n_expert, n_slots);
    let seed: Vec<(usize, usize)> = h.heat_order().into_iter().filter(|(l, _)| s.sizes[*l] > 0 && !resident[*l]).take(n_slots).collect();
    seed.iter().rev().for_each(|&(l, e)| {
        c.seed(l, e);
    });
    let (mut sc, mut fills, mut buf) = (Score::default(), 0, Vec::new());
    for r in recs {
        for t in 0..r.n_tok as usize {
            for l in 0..(r.n_layer as usize).min(s.phys.len()) {
                needed(r, t, l, &mut buf);
                let (n, pl) = (buf.len() as u64, s.phys[l]);
                if resident[pl] {
                    sc.add(n, n);
                } else if n > 0 {
                    let p = c.plan(pl, &buf)?;
                    sc.add(n, p.hits.len() as u64);
                    fills += p.fills.len() as u64;
                }
            }
        }
    }
    Some((sc, fills))
}

/// Swap knobs as reported for Basalt: every `every` tokens, up to `swaps` exchanges, counts times `decay` a token.
#[derive(Clone, Copy, Debug)]
pub struct Swap {
    pub every: usize,
    pub swaps: usize,
    pub decay: f64,
}

/// A static layout that is corrected while answering: the hottest absent experts take the place of the coldest
/// present ones. A lookup of an absent expert is not served (it runs on the CPU). Returns the score and the swaps.
pub fn swapped(s: &Shape, h: &Histogram, budget: usize, k: Swap, recs: &[&Rec]) -> (Score, u64) {
    let start = top_global(s, h, budget);
    let ne = s.n_expert;
    let mut used = start.resident_bytes;
    let mut on: Vec<bool> = start.homes.iter().flatten().map(|x| *x == Home::Gpu).collect();
    let mut heat = vec![0f64; on.len()];
    // instead of multiplying every count down each token, new picks weigh more; rescaled before it overflows
    let (mut unit, mut tok, mut sc, mut n_swap) = (1f64, 0usize, Score::default(), 0u64);
    for r in recs {
        for t in 0..r.n_tok as usize {
            for l in 0..(r.n_layer as usize).min(s.phys.len()) {
                let (mut n, mut hit) = (0, 0);
                for &e in r.row(t, l).iter().filter(|e| **e != NONE) {
                    let i = s.phys[l] * ne + e as usize;
                    n += 1;
                    hit += on[i] as u64;
                    heat[i] += unit;
                }
                sc.add(n, hit);
            }
            unit /= k.decay;
            if unit > 1e200 {
                heat.iter_mut().for_each(|x| *x /= unit);
                unit = 1.0;
            }
            tok += 1;
            if tok % k.every == 0 {
                let mut hot: Vec<usize> = (0..on.len()).filter(|&i| !on[i] && heat[i] > 0.0).collect();
                let mut cold: Vec<usize> = (0..on.len()).filter(|&i| on[i]).collect();
                let m = k.swaps.min(hot.len()).min(cold.len());
                if m == 0 {
                    continue;
                }
                hot.select_nth_unstable_by(m - 1, |&a, &b| heat[b].total_cmp(&heat[a]));
                cold.select_nth_unstable_by(m - 1, |&a, &b| heat[a].total_cmp(&heat[b]));
                hot.truncate(m);
                cold.truncate(m);
                hot.sort_by(|&a, &b| heat[b].total_cmp(&heat[a]));
                cold.sort_by(|&a, &b| heat[a].total_cmp(&heat[b]));
                // layers of a mixed quant have different expert sizes: room is counted in bytes, and an expert only
                // goes out for a hotter one
                let mut out = cold.into_iter().peekable();
                for i in hot {
                    let mut gone = Vec::new();
                    let mut free = budget - used;
                    while free < s.sizes[i / ne] && out.peek().is_some_and(|&o| heat[o] < heat[i]) {
                        let o = out.next().unwrap();
                        free += s.sizes[o / ne];
                        gone.push(o);
                    }
                    if free < s.sizes[i / ne] {
                        break;
                    }
                    gone.iter().for_each(|&o| on[o] = false);
                    on[i] = true;
                    used = budget - free + s.sizes[i / ne];
                    n_swap += 1;
                }
            }
        }
    }
    (sc, n_swap)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Cut {
    Day,
    /// Same day, between two answers
    Answer,
    /// Inside one answer: the later part continues the same text, which flatters every layout
    Inside,
}

/// `recs` cut in two at a day change when one leaves 40 to 90 % of the tokens before it, else between two answers
/// (`starts`), else inside one, as near to `share` of the tokens as possible. Records of the second part whose picks are the exact
/// repeat of one in the first are taken out: scoring a layout on the same prompt again says nothing.
pub struct Split<'a> {
    pub build: Vec<&'a Rec>,
    pub test: Vec<&'a Rec>,
    pub cut: Cut,
    pub repeats: usize,
}

/// The records of one phase in time order, each with "an answer starts here": the first record after one of the
/// other phase (a prompt goes before every answer), or after a pause of a minute.
pub fn phase(recs: &[Rec], decode: bool) -> Vec<(&Rec, bool)> {
    let (mut out, mut last, mut other) = (Vec::new(), 0, true);
    for r in recs {
        if r.decode == decode {
            out.push((r, other || !decode || r.epoch > last + 60));
            (last, other) = (r.epoch, false);
        } else {
            other = true;
        }
    }
    out
}

pub fn split<'a>(recs: &[(&'a Rec, bool)], share: f64) -> Split<'a> {
    let starts: Vec<bool> = recs.iter().map(|r| r.1).collect();
    let recs: Vec<&'a Rec> = recs.iter().map(|r| r.0).collect();
    let total: u64 = recs.iter().map(|r| r.n_tok as u64).sum();
    let (mut seen, mut day, mut turn, mut any) = (0u64, None::<(f64, usize)>, None::<(f64, usize)>, None::<(f64, usize)>);
    for i in 1..recs.len() {
        seen += recs[i - 1].n_tok as u64;
        let f = seen as f64 / total.max(1) as f64;
        let d = (f - share).abs();
        let near = (0.4..=0.9).contains(&f);
        if recs[i].epoch / 86_400 != recs[i - 1].epoch / 86_400 && near && day.is_none_or(|b| d < b.0) {
            day = Some((d, i));
        }
        if starts[i] && near && turn.is_none_or(|b| d < b.0) {
            turn = Some((d, i));
        }
        if any.is_none_or(|b| d < b.0) {
            any = Some((d, i));
        }
    }
    let cut = day.or(turn).or(any).map_or(recs.len(), |x| x.1);
    let how = if day.is_some() { Cut::Day } else if turn.is_some() { Cut::Answer } else { Cut::Inside };
    let key = |r: &Rec| {
        let mut h = std::hash::DefaultHasher::new();
        (r.n_tok, &r.rows).hash(&mut h);
        h.finish()
    };
    let known: HashSet<u64> = recs[..cut].par_iter().map(|r| key(r)).collect();
    let test: Vec<&Rec> = recs[cut..].par_iter().filter(|r| !known.contains(&key(r))).copied().collect();
    let repeats = recs.len() - cut - test.len();
    Split { build: recs[..cut].to_vec(), test, cut: how, repeats }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Knobs {
    /// Share of the tokens the layout is built on.
    pub share: f64,
    /// Score generated tokens (`true`) or prompt tokens.
    pub decode: bool,
    /// Score only this many tokens from the start of the test part, all layouts on the same ones (0 = all).
    pub test_tokens: usize,
    /// Tokens the splits between whole layers and ring are tried on.
    pub split_tokens: usize,
    pub swap_every: usize,
    pub swap_max: usize,
    pub swap_decay: f64,
}

impl Default for Knobs {
    fn default() -> Self {
        Self { share: 0.7, decode: true, test_tokens: 0, split_tokens: 3000, swap_every: 3, swap_max: 32, swap_decay: 0.98 }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Mixed {
    /// Layers held whole; the remaining card memory is the cache ring of the other layers.
    pub whole_layers: usize,
    pub ring_slots: usize,
    /// Expert-layer passes a token that need the host to look at the picks.
    pub host_passes_per_token: f64,
    /// Experts copied to the card per token with the first layers whole, and with the flattest layers whole.
    pub copies_first: f64,
    pub copies_flattest: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Row {
    pub label: String,
    pub budget_bytes: usize,
    /// Share of the experts (by bytes) the budget holds.
    pub fraction: f64,
    /// The outside rule 1-(1-f)^3.
    pub rule: f64,
    pub even: Score,
    pub global: Score,
    pub per_layer: Score,
    /// Layout built on the test part itself: the most a fixed layout could reach.
    pub ceiling: Score,
    pub cache: Option<Score>,
    pub cache_copies_per_token: Option<f64>,
    pub swaps: Score,
    pub swaps_per_token: f64,
    pub mixed: Vec<Mixed>,
    /// Summed over the prompt kinds: the layout of the kind itself, and the pooled layout on the same tokens.
    pub topic_own: Option<Score>,
    pub topic_pooled: Option<Score>,
    /// `(kind, own share, pooled share)`.
    pub topics: Vec<(String, f64, f64)>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Report {
    pub note: String,
    pub model: String,
    pub file: String,
    pub knobs: Knobs,
    pub first_day: String,
    pub last_day: String,
    pub cut: Cut,
    /// Answers (or prompt batches) in the test part.
    pub test_answers: usize,
    pub build_tokens: u64,
    pub test_tokens: u64,
    pub repeats_dropped: usize,
    pub build_picks_per_expert: f64,
    pub never_seen_in_build: usize,
    pub experts: usize,
    /// Share of the build picks that go to the most used fifth of the experts.
    pub top_fifth_share: f64,
    /// Share of the experts, most used in the build part first, that serve 80 % of the build picks, and of the test picks.
    pub for_80_build: f64,
    pub for_80_test: f64,
    /// Prompt kinds scored, and how many of them had to be cut inside one answer.
    pub kinds: usize,
    pub kinds_cut_inside: usize,
    pub rows: Vec<Row>,
}

pub const NOTE: &str = "replay of recorded routing: share of expert lookups the card would have served; not a speed measurement";

pub fn date(epoch: u64) -> String {
    // civil date from days (Howard Hinnant's algorithm)
    let z = (epoch / 86_400) as i64 + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let (d, m) = (doy - (153 * mp + 2) / 5 + 1, if mp < 10 { mp + 3 } else { mp - 9 });
    format!("{:04}-{m:02}-{d:02}", yoe + era * 400 + (m <= 2) as i64)
}

fn tokens(v: &[&Rec]) -> u64 {
    v.iter().map(|r| r.n_tok as u64).sum()
}

/// Layers in the order they should be held whole: least concentrated first (share of picks on their most used
/// quarter), so the layers left to the ring are the ones a small ring covers best.
pub fn flattest_first(s: &Shape, h: &Histogram) -> Vec<usize> {
    let conc = |l: usize| {
        let mut r = h.counts[l].clone();
        r.sort_unstable_by(|a, b| b.cmp(a));
        r[..s.n_expert.div_ceil(4)].iter().sum::<u64>() as f64 / r.iter().sum::<u64>().max(1) as f64
    };
    let mut o: Vec<(f64, usize)> = (0..s.n_layer).filter(|l| s.sizes[*l] > 0).map(|l| (conc(l), l)).collect();
    o.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    o.into_iter().map(|x| x.1).collect()
}

fn mixed(s: &Shape, h: &Histogram, budget: usize, k: usize, recs: &[&Rec]) -> Vec<Mixed> {
    let first: Vec<usize> = (0..s.n_layer).filter(|l| s.sizes[*l] > 0).collect();
    let flat = flattest_first(s, h);
    let toks = tokens(recs).max(1) as f64;
    let run = |order: &[usize], n: usize| {
        let mut res: Vec<bool> = s.sizes.iter().map(|b| *b == 0).collect();
        order[..n].iter().for_each(|&l| res[l] = true);
        let bytes: usize = order[..n].iter().map(|&l| s.sizes[l] * s.n_expert).sum();
        let slots = budget.checked_sub(bytes)? / s.max_size();
        let host: usize = (0..s.n_layer).filter(|l| !res[*l]).map(|l| s.passes[l]).sum();
        let (_, fills) = ring(s, h, slots, &res, recs)?;
        Some((slots, host, fills as f64 / toks))
    };
    let most = (0..=first.len()).rev().find(|&n| first[..n].iter().map(|&l| s.sizes[l] * s.n_expert).sum::<usize>() + if n < first.len() { k * s.max_size() } else { 0 } <= budget).unwrap_or(0);
    let mut ns: Vec<usize> = (0..=4).map(|i| most * i / 4).collect();
    ns.extend([most.saturating_sub(1), most.saturating_sub(2), most.saturating_sub(4)]);
    ns.sort_unstable();
    ns.dedup();
    ns.into_par_iter()
        .filter_map(|n| {
            let (slots, host, a) = run(&first, n)?;
            let b = run(&flat, n).map_or(f64::NAN, |x| x.2);
            Some(Mixed { whole_layers: n, ring_slots: slots, host_passes_per_token: host as f64, copies_first: a, copies_flattest: b })
        })
        .collect()
}

pub fn run(model: &str, m: &ModelDesc, recs: &[Rec], budgets: &[(String, usize)], topics: &[String], k: &Knobs) -> Report {
    let s = Shape::of(m);
    let mine = phase(recs, k.decode);
    let mut sp = split(&mine, k.share);
    let first = |v: &[&'_ Rec], n: usize| {
        let mut left = if n == 0 { u64::MAX } else { n as u64 };
        v.iter().take_while(|r| left >= r.n_tok as u64 && { left -= r.n_tok as u64; true }).count()
    };
    sp.test.truncate(first(&sp.test, k.test_tokens));
    let short: Vec<&Rec> = sp.test[..first(&sp.test, k.split_tokens)].to_vec();
    let h = histogram(model, &s, sp.build.iter().copied());
    let own = histogram(model, &s, sp.test.iter().copied());
    // prompt kinds: each is cut in two by itself, the pooled layout sees the first parts of all of them
    let kinds: Vec<(String, Split<'_>)> = topics
        .iter()
        .enumerate()
        .map(|(t, n)| (n, mine.iter().filter(|r| r.0.topic == t as u8).copied().collect::<Vec<_>>()))
        .filter(|(_, v)| v.len() >= 50)
        .map(|(n, v)| (n.clone(), split(&v, k.share)))
        .collect();
    let pooled = histogram(model, &s, kinds.iter().flat_map(|(_, x)| x.build.iter().copied()));

    let sw = Swap { every: k.swap_every.max(1), swaps: k.swap_max, decay: k.swap_decay };
    let top_k = m.top_k.max(1);
    let rows = budgets
        .par_iter()
        .map(|(label, b)| {
            let fraction = (*b as f64 / s.expert_bytes_total().max(1) as f64).min(1.0);
            let test = || sp.test.iter().copied();
            let none: Vec<bool> = s.sizes.iter().map(|x| *x == 0).collect();
            let cache = ring(&s, &h, (b / s.max_size().max(1)).min(s.n_moe() * s.n_expert), &none, &sp.test);
            let toks = tokens(&sp.test).max(1) as f64;
            let (swaps, n_swap) = swapped(&s, &h, *b, sw, &sp.test);
            let pool_l = top_global(&s, &pooled, *b);
            let per_kind: Vec<(String, Score, Score)> = kinds
                .par_iter()
                .map(|(n, x)| {
                    let hk = histogram(model, &s, x.build.iter().copied());
                    (n.clone(), score(&top_global(&s, &hk, *b), &s, x.test.iter().copied()), score(&pool_l, &s, x.test.iter().copied()))
                })
                .collect();
            let sum = |f: fn(&(String, Score, Score)) -> Score| {
                (!per_kind.is_empty()).then(|| {
                    per_kind.iter().map(f).fold(Score::default(), |a, b| Score { lookups: a.lookups + b.lookups, served: a.served + b.served, passes: a.passes + b.passes, clean: a.clean + b.clean })
                })
            };
            Row {
                label: label.clone(),
                budget_bytes: *b,
                fraction,
                rule: 1.0 - (1.0 - fraction).powi(3),
                even: score(&even(&s, *b), &s, test()),
                global: score(&top_global(&s, &h, *b), &s, test()),
                per_layer: score(&top_per_layer(&s, &h, *b), &s, test()),
                ceiling: score(&top_global(&s, &own, *b), &s, test()),
                cache: cache.map(|c| c.0),
                cache_copies_per_token: cache.map(|c| c.1 as f64 / toks),
                swaps,
                swaps_per_token: n_swap as f64 / toks,
                mixed: if fraction < 1.0 { mixed(&s, &h, *b, top_k, &short) } else { Vec::new() },
                topic_own: sum(|x| x.1),
                topic_pooled: sum(|x| x.2),
                topics: per_kind.iter().map(|(n, a, b)| (n.clone(), a.share(), b.share())).collect(),
            }
        })
        .collect();
    let ranked = h.heat_order();
    let reach = |x: &Histogram| {
        let total: u64 = x.counts.iter().flatten().sum();
        let mut got = 0u64;
        let n = ranked.iter().take_while(|(l, e)| { let more = got * 5 < total * 4; got += x.counts[*l][*e]; more }).count();
        // the experts the build part never used come after the ranked ones: not reached
        if got * 5 >= total * 4 && total > 0 { n as f64 / (s.n_moe() * s.n_expert) as f64 } else { 1.0 }
    };
    let (for_80_build, for_80_test) = (reach(&h), reach(&own));
    let mut all: Vec<u64> = h.counts.iter().zip(&s.sizes).filter(|(_, b)| **b > 0).flat_map(|(r, _)| r.iter().copied()).collect();
    all.sort_unstable_by(|a, b| b.cmp(a));
    let picks: u64 = all.iter().sum();
    let days = |f: fn(u64, u64) -> u64| mine.iter().map(|r| r.0.epoch).filter(|e| *e > 0).reduce(f).map_or("unknown".into(), date);
    Report {
        note: NOTE.into(),
        model: model.into(),
        file: m.files.first().cloned().unwrap_or_default(),
        knobs: k.clone(),
        first_day: days(u64::min),
        last_day: days(u64::max),
        cut: sp.cut,
        test_answers: sp.test.iter().map(|r| (r.epoch, r.seq)).collect::<HashSet<_>>().intersection(&mine.iter().filter(|r| r.1).map(|r| (r.0.epoch, r.0.seq)).collect()).count(),
        for_80_build,
        for_80_test,
        kinds: kinds.len(),
        kinds_cut_inside: kinds.iter().filter(|x| x.1.cut == Cut::Inside).count(),
        build_tokens: tokens(&sp.build),
        test_tokens: tokens(&sp.test),
        repeats_dropped: sp.repeats,
        build_picks_per_expert: picks as f64 / all.len().max(1) as f64,
        never_seen_in_build: all.iter().filter(|c| **c == 0).count(),
        experts: all.len(),
        top_fifth_share: all[..all.len().div_ceil(5)].iter().sum::<u64>() as f64 / picks.max(1) as f64,
        rows,
    }
}

impl Report {
    pub fn text(&self) -> String {
        let pc = |x: f64| format!("{:5.1}", 100.0 * x);
        let mut o = format!(
            "{} [{}]\n  {} {}..{}; built on {} tokens, scored on {} later tokens in {} answers or batches ({}); {} exact repeats left out\n  {:.0} picks per expert in the build part, {} of {} experts never seen; the most used fifth of the experts gets {} % of the picks; 80 % of the build picks need {} % of them, 80 % of the later picks {} %\n  {}\n",
            self.model,
            std::path::Path::new(&self.file).file_name().and_then(|x| x.to_str()).unwrap_or(""),
            if self.knobs.decode { "generated tokens" } else { "prompt tokens" },
            self.first_day,
            self.last_day,
            self.build_tokens,
            self.test_tokens,
            self.test_answers,
            match self.cut { Cut::Day => "cut at a day change", Cut::Answer => "cut between two answers of one day", Cut::Inside => "CUT INSIDE ONE ANSWER: too kind to every layout" },
            self.repeats_dropped,
            self.build_picks_per_expert,
            self.never_seen_in_build,
            self.experts,
            pc(self.top_fifth_share).trim(),
            pc(self.for_80_build).trim(),
            pc(self.for_80_test).trim(),
            self.note,
        );
        o += "  card        experts  held% | even  top-glob top-layer ceiling | cache  (copies/tok)  swaps | rule  | kinds: own pooled | layers clean: even glob cache\n";
        if self.kinds > 0 {
            o += &format!("  {} prompt kinds, {} of them cut inside one answer\n", self.kinds, self.kinds_cut_inside);
        }
        for r in &self.rows {
            let opt = |x: Option<Score>| x.map_or("  -  ".into(), |s| pc(s.share()));
            o += &format!(
                "  {:<10} {:>6.2}GB  {} | {} {}    {}     {}   | {}  {:>6}        {} | {} | {}      {} | {} {} {}\n",
                r.label,
                r.budget_bytes as f64 / 1e9,
                pc(r.fraction),
                pc(r.even.share()),
                pc(r.global.share()),
                pc(r.per_layer.share()),
                pc(r.ceiling.share()),
                opt(r.cache),
                r.cache_copies_per_token.map_or("-".into(), |x| format!("{x:.1}")),
                pc(r.swaps.share()),
                pc(r.rule),
                opt(r.topic_own),
                opt(r.topic_pooled),
                pc(r.even.clean_share()),
                pc(r.global.clean_share()),
                r.cache.map_or("  -  ".into(), |s| pc(s.clean_share())),
            );
            for x in &r.mixed {
                o += &format!(
                    "      whole layers {:>3} + ring {:>5} slots: {:>3} host passes a token, copies a token {:>6.1} (first layers whole) {:>6.1} (flattest layers whole)\n",
                    x.whole_layers, x.ring_slots, x.host_passes_per_token, x.copies_first, x.copies_flattest
                );
            }
        }
        o
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pack::fold::NO_TOPIC;

    fn shape(n_layer: usize, n_expert: usize) -> Shape {
        Shape { n_layer, n_expert, sizes: vec![100; n_layer], phys: (0..n_layer).collect(), passes: vec![1; n_layer] }
    }
    fn rec(epoch: u64, seq: u32, rows: Vec<u16>, n_layer: u16, k: u8) -> Rec {
        Rec { epoch, seq, decode: true, topic: NO_TOPIC, n_tok: 1, n_layer, k, rows }
    }

    #[test]
    fn layouts_keep_the_budget_and_the_even_number() {
        let s = shape(3, 8);
        let mut h = Histogram { model_id: "m".into(), counts: vec![vec![0; 8]; 3] };
        h.counts[0] = vec![0, 0, 0, 0, 0, 0, 50, 50];
        h.counts[1] = vec![0, 0, 0, 0, 0, 100, 0, 0];
        h.counts[2] = vec![30, 30, 40, 0, 0, 0, 0, 0];
        let p = top_per_layer(&s, &h, 700); // 7 experts: 2 a layer, the left-over one goes to the first layer
        assert_eq!(p.resident_bytes, 700);
        assert_eq!(p.homes.iter().map(|r| r.iter().filter(|x| **x == Home::Gpu).count()).collect::<Vec<_>>(), [3, 2, 2]);
        assert!(p.homes[0][6] == Home::Gpu && p.homes[1][5] == Home::Gpu && p.homes[2][2] == Home::Gpu);
        let g = top_global(&s, &h, 300);
        assert!(g.homes[1][5] == Home::Gpu && g.homes[0][6] == Home::Gpu && g.homes[0][7] == Home::Gpu);
        assert_eq!(even(&s, 10_000).n_resident(), 24);
    }

    #[test]
    fn scores_count_lookups_and_clean_layers() {
        let s = shape(2, 4);
        let mut p = Placement::all_cpu(2, 4);
        put(&mut p, &s, 0, 1);
        put(&mut p, &s, 0, 2);
        put(&mut p, &s, 1, 0);
        let r = rec(1, 1, vec![1, 2, 0, 3], 2, 2);
        assert_eq!(score(&p, &s, [&r]), Score { lookups: 4, served: 3, passes: 2, clean: 1 });
        let gone = rec(1, 1, vec![1, 2, NONE, NONE], 2, 2); // a layer without a record is not a lookup
        assert_eq!(score(&p, &s, [&gone]).lookups, 2);
    }

    #[test]
    fn looped_layers_fold_onto_their_layer_and_weigh_by_their_runs() {
        // 3 layers, layer 1 runs three times: slots 0 1 2 | 1 1
        let s = Shape { n_layer: 3, n_expert: 4, sizes: vec![100; 3], phys: vec![0, 1, 2, 1, 1], passes: vec![1, 3, 1] };
        let r = rec(1, 1, vec![0, 1, 2, 1, 1], 5, 1);
        let h = histogram("m", &s, [&r]);
        assert_eq!((h.counts[1][1], h.counts[0][0], h.counts[2][2]), (3, 1, 1));
        let p = top_global(&s, &h, 100);
        assert_eq!(p.homes[1][1], Home::Gpu); // serves 3 of the 5 lookups, not one
        assert_eq!(score(&p, &s, [&r]).served, 3);
    }

    #[test]
    fn split_is_by_time_and_drops_repeats() {
        let day = 86_400;
        let v: Vec<Rec> = (0..10u32).map(|i| rec(day * (1 + (i >= 6) as u64), i, vec![if i == 9 { 0 } else { i as u16 }], 1, 1)).collect();
        let s = split(&phase(&v, true), 0.7);
        assert_eq!(s.cut, Cut::Day);
        assert_eq!((s.build.len(), s.test.len(), s.repeats), (6, 3, 1)); // record 9 repeats record 0
    }

    #[test]
    fn split_prefers_the_start_of_an_answer_and_says_when_there_is_none() {
        let mut v: Vec<Rec> = (0..20u32).map(|i| rec(100, i, vec![i as u16], 1, 1)).collect();
        assert_eq!(split(&phase(&v, true), 0.7).cut, Cut::Inside);
        v[11].decode = false; // a prompt between record 10 and 12
        let s = split(&phase(&v, true), 0.7);
        assert_eq!((s.cut, s.build.len(), s.test[0].seq), (Cut::Answer, 11, 12));
    }

    #[test]
    fn swaps_follow_a_change_of_use() {
        let s = shape(1, 8);
        let h = Histogram { model_id: "m".into(), counts: vec![vec![9, 9, 0, 0, 0, 0, 0, 0]] };
        let v: Vec<Rec> = (0..30).map(|i| rec(1, i, vec![4, 5], 1, 2)).collect();
        let r: Vec<&Rec> = v.iter().collect();
        assert_eq!(score(&top_global(&s, &h, 200), &s, r.iter().copied()).served, 0);
        let (sc, n) = swapped(&s, &h, 200, Swap { every: 3, swaps: 32, decay: 0.98 }, &r);
        assert_eq!((n, sc.lookups, sc.served), (2, 60, 54)); // three tokens miss, then both are in place
        let (c, fills) = ring(&s, &h, 2, &[false], &r).unwrap();
        assert_eq!((fills, c.served), (2, 58));
    }

    #[test]
    fn swaps_between_sizes_keep_the_budget_and_do_not_get_stuck() {
        // layer 0 has small experts, layer 1 large ones; use moves to layer 0 and back to layer 1
        let s = Shape { n_layer: 2, n_expert: 2, sizes: vec![50, 100], phys: vec![0, 1], passes: vec![1, 1] };
        let h = Histogram { model_id: "m".into(), counts: vec![vec![0, 0], vec![9, 0]] };
        let row = |i: u32| if (100..200).contains(&i) { vec![1, NONE] } else { vec![NONE, 0] };
        let v: Vec<Rec> = (0..600).map(|i| rec(1, i, row(i), 2, 1)).collect();
        let r: Vec<&Rec> = v.iter().collect();
        let (sc, n) = swapped(&s, &h, 100, Swap { every: 1, swaps: 4, decay: 0.9 }, &r);
        assert_eq!(n, 2, "out once, back once");
        assert!(sc.served > 560, "{sc:?}");
    }

    #[test]
    fn dates() {
        assert_eq!(date(1_797_812_339), "2026-12-21");
        assert_eq!(date(0), "1970-01-01");
    }
}

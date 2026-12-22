//! Replay of the engine's measured-miss rule over the routing of real requests, without a card.
//!
//! The rule is the engine's own (`lb_qwen4::lane`; `measured_moe` and the batch path in `lb-qwen4/src/dev.rs`): the costs it measured
//! at load say what an expert that is not on the card costs on the CPU and as a copy; the experts a layer starts with come from the
//! profile; an expert the CPU had to compute takes the slot of the one used least lately when its recent use pays for the copy.
//! Here that rule runs over a seat's scrapes in time order, and beside it other ways of bringing experts in with the same room
//! ([`Way`]), so they can be compared in milliseconds a token.
//!
//! It is a cost model. It counts the work the misses make by the table the engine measured and it does not run a card: in the
//! engine the CPU computes its part while the card computes its own experts, so a way that saves miss work here saves at most that
//! much there. The slots of a layer are counted in experts of one size (the file has three sizes within 20 %).

use anyhow::{Context, Result};
use lb_lfm2::moe::Scrape;
use lb_qwen4::lane::{Bank, Costs};
use serde::Serialize;
use std::collections::HashMap;
use std::path::Path;

const NONE: u16 = u16::MAX;
const NO_TOKEN: u32 = u32::MAX;

/// One request: for each token that was computed, its token id and its experts in every layer.
pub struct Req {
    pub id: String,
    pub answer: bool,
    pub tokens: Vec<u32>,
    /// tokens x layers x k expert ids, `NONE` where a layer has fewer.
    routes: Vec<u16>,
}

/// The requests of one seat, oldest first.
pub struct Routes {
    pub n_layer: usize,
    pub n_expert: usize,
    pub k: usize,
    pub requests: Vec<Req>,
}

/// The time and counter in a request id (`lb-lfm2-TIME-COUNT`): the order the engine served them in.
pub fn order_of(id: &str) -> (u64, u64) {
    let n: Vec<u64> = id.split(|c: char| !c.is_ascii_digit()).filter(|s| !s.is_empty()).filter_map(|s| s.parse().ok()).collect();
    match n.len() {
        0 => (0, 0),
        1 => (n[0], 0),
        l => (n[l - 2], n[l - 1]),
    }
}

impl Routes {
    pub fn from_scrapes(scrapes: impl IntoIterator<Item = Scrape>, n_layer: usize, n_expert: usize, k: usize) -> Self {
        let mut requests: Vec<Req> = Vec::new();
        for s in scrapes {
            let mut positions: Vec<u32> = s.activations.iter().map(|a| a.token_pos).collect();
            positions.sort_unstable();
            positions.dedup();
            if positions.is_empty() {
                continue;
            }
            let at: HashMap<u32, usize> = positions.iter().enumerate().map(|(i, &p)| (p, i)).collect();
            let mut routes = vec![NONE; positions.len() * n_layer * k];
            for a in &s.activations {
                let l = a.layer as usize;
                if l >= n_layer {
                    continue;
                }
                let base = (at[&a.token_pos] * n_layer + l) * k;
                for (j, &e) in a.expert_ids.iter().filter(|&&e| (e as usize) < n_expert).take(k).enumerate() {
                    routes[base + j] = e as u16;
                }
            }
            let tokens = positions.iter().map(|&p| s.token_ids.get(p as usize).copied().unwrap_or(NO_TOKEN)).collect();
            requests.push(Req { id: s.request_id, answer: s.phase != "prefill", tokens, routes });
        }
        requests.sort_by_key(|r| (order_of(&r.id), r.answer));
        Self { n_layer, n_expert, k, requests }
    }

    /// The scrape files of `dir` for one model and seat (`None`: any), one file in memory at a time.
    pub fn load(dir: &Path, n_layer: usize, n_expert: usize, k: usize, model: Option<&str>, seat: Option<&str>) -> Result<Self> {
        let mut paths: Vec<_> = std::fs::read_dir(dir).with_context(|| dir.display().to_string())?.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.extension().is_some_and(|x| x == "json")).collect();
        paths.sort();
        let mut all = Self { n_layer, n_expert, k, requests: Vec::new() };
        for p in paths {
            let Ok(s) = serde_json::from_str::<Scrape>(&std::fs::read_to_string(&p)?) else { continue };
            if model.is_some_and(|m| m != s.model_id) || seat.is_some_and(|c| c != s.class_id) {
                continue;
            }
            all.requests.extend(Self::from_scrapes([s], n_layer, n_expert, k).requests);
        }
        all.requests.sort_by_key(|r| (order_of(&r.id), r.answer));
        Ok(all)
    }

    fn route(&self, r: &Req, token: usize, layer: usize) -> impl Iterator<Item = usize> {
        let base = (token * self.n_layer + layer) * self.k;
        r.routes[base..base + self.k].to_vec().into_iter().filter(|&e| e != NONE).map(|e| e as usize)
    }
}

/// How the engine is set up on the seat.
pub struct Setup {
    /// Layers whose experts are all on the card (`LB_Q4_RES`).
    pub resident: usize,
    /// Experts on the card in the other layers, in all (the engine's "pinned N hot experts").
    pub pinned: usize,
    /// layers x experts: uses in the profile (`LB_Q4_PROFILE`); empty: none.
    pub profile: Vec<u32>,
    pub costs: Costs,
    /// Tokens in which a use loses half its weight (`LB_Q4_HEAT_HALF`).
    pub half: usize,
    /// Swaps allowed a token (`LB_Q4_SWAPS`).
    pub swaps: usize,
    /// Tokens of a prompt batch (`LB_Q4_BATCH`).
    pub batch: usize,
}

/// A way of bringing experts onto the card.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Way {
    /// The engine as built.
    AsBuilt,
    /// The starting experts stay: nothing is brought in.
    Fixed,
    /// Every missed expert is copied in over the one used longest ago.
    Recent,
    /// As built, and before a token runs the experts its token id used before are brought in when that one more use pays for the copy.
    TokenAhead,
    /// The same with every such expert brought in and copies ahead that cost nothing: what the token id is worth at most.
    TokenAheadFree,
    /// Every expert on the card: what any way of choosing is worth at most.
    AllOnCard,
}

impl Way {
    pub const ALL: [Way; 6] = [Way::AsBuilt, Way::Fixed, Way::Recent, Way::TokenAhead, Way::TokenAheadFree, Way::AllOnCard];
    pub fn name(self) -> &'static str {
        match self {
            Way::AsBuilt => "as built",
            Way::Fixed => "nothing brought in",
            Way::Recent => "every miss brought in",
            Way::TokenAhead => "as built + token id ahead, copies at their cost",
            Way::TokenAheadFree => "as built + token id ahead, copies free",
            Way::AllOnCard => "every expert on the card",
        }
    }
}

/// What the misses of one phase came to.
#[derive(Clone, Debug, Default, Serialize)]
pub struct Tally {
    pub tokens: u64,
    pub picks: u64,
    /// Experts computed on the CPU.
    pub on_cpu: u64,
    /// Experts copied and used at once.
    pub copied_now: u64,
    /// Experts copied in for coming tokens, after a miss.
    pub swapped: u64,
    /// Experts copied in before their token ran, and how many of them that token then used.
    pub ahead: u64,
    pub ahead_used: u64,
    pub cpu_ms: f64,
    pub copy_ms: f64,
}

impl Tally {
    pub fn per_token(&self, v: f64) -> f64 {
        v / self.tokens.max(1) as f64
    }
    /// Milliseconds a token that the misses make.
    pub fn miss_ms(&self) -> f64 {
        self.per_token(self.cpu_ms + self.copy_ms)
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Outcome {
    pub way: Way,
    pub answers: Tally,
    pub prompts: Tally,
}

/// The experts each layer starts with, as the engine picks them: the most used of the profile over all layers that are not resident.
pub fn start(n_layer: usize, n_expert: usize, k: usize, s: &Setup) -> Vec<Option<Bank>> {
    let prof = |l: usize, e: usize| s.profile.get(l * n_expert + e).copied().unwrap_or(0);
    let mut cand: Vec<(u32, usize, usize)> = Vec::new();
    for l in s.resident..n_layer {
        for e in 0..n_expert {
            cand.push((prof(l, e), l, e));
        }
    }
    cand.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
    let mut chosen = vec![Vec::new(); n_layer];
    for &(_, l, e) in cand.iter().take(s.pinned) {
        chosen[l].push(e);
    }
    (0..n_layer)
        .map(|l| {
            (l >= s.resident).then(|| {
                chosen[l].sort_unstable();
                let mut idx = vec![u32::MAX; n_expert];
                for (j, &e) in chosen[l].iter().enumerate() {
                    idx[e] = j as u32;
                }
                // the recorded use as if it had just happened (the engine's own start)
                let toks = (0..n_expert).map(|e| prof(l, e) as f64).sum::<f64>().max(1.0) / k as f64;
                let heat = (0..n_expert).map(|e| (prof(l, e) as f64 / toks * s.half as f64) as f32).collect();
                Bank::new(idx, chosen[l].len() + k, heat)
            })
        })
        .collect()
}

fn key(layer: usize, token: u32) -> u64 {
    ((layer as u64) << 32) | token as u64
}

fn bump(list: &mut Vec<(u16, u32)>, expert: u16) {
    let mut i = match list.iter().position(|x| x.0 == expert) {
        Some(i) => i,
        None => {
            list.push((expert, 0));
            list.len() - 1
        }
    };
    list[i].1 += 1;
    while i > 0 && list[i - 1].1 < list[i].1 {
        list.swap(i - 1, i);
        i -= 1;
    }
}

/// An empty slot, else the slot whose expert was used longest ago, never one of `keep`.
fn oldest(bank: &Bank, stamp: &[u64], keep: &[usize]) -> Option<usize> {
    (0..bank.owner.len())
        .filter(|&s| bank.owner[s] == u32::MAX || !keep.contains(&(bank.owner[s] as usize)))
        .min_by_key(|&s| if bank.owner[s] == u32::MAX { 0 } else { stamp[bank.owner[s] as usize] + 1 })
}

/// Replay every request of `routes` under one way of bringing experts in.
pub fn replay(routes: &Routes, s: &Setup, way: Way) -> Outcome {
    let (nl, ne, k) = (routes.n_layer, routes.n_expert, routes.k);
    let mut banks = start(nl, ne, k, s);
    let mut stamp = vec![vec![0u64; ne]; nl];
    let mut clock = 0u64;
    let mut table: HashMap<u64, Vec<(u16, u32)>> = HashMap::new();
    let (margin, costs) = (s.costs.margin(), &s.costs);
    let one_copy = costs.copy_ms[1];
    let mut seen = 0u64; // tokens so far, for the fading of use
    let (mut answers, mut prompts) = (Tally::default(), Tally::default());
    let half = s.half.max(1) as u64;
    for r in &routes.requests {
        if r.answer {
            for t in 0..r.tokens.len() {
                let tally = &mut answers;
                tally.tokens += 1;
                let fades = ((seen + 1) / half - seen / half).min(32) as u32;
                seen += 1;
                let mut swapped_now = 0usize;
                let token = r.tokens[t];
                for bank in banks.iter_mut().flatten() {
                    bank.fade(fades);
                }
                // before the token runs: what its token id used before
                let mut brought: Vec<(usize, usize)> = Vec::new();
                if matches!(way, Way::TokenAhead | Way::TokenAheadFree) && token != NO_TOKEN {
                    'ahead: for l in s.resident..nl {
                        let Some(list) = table.get(&key(l, token)) else { continue };
                        let said: Vec<usize> = list.iter().take(k).map(|x| x.0 as usize).collect();
                        let bank = banks[l].as_mut().expect("a bank");
                        for &e in &said {
                            if bank.idx[e] != u32::MAX {
                                continue;
                            }
                            let Some((slot, cold)) = bank.victim(&said) else { break };
                            if way == Way::TokenAhead {
                                if swapped_now >= s.swaps {
                                    break 'ahead;
                                }
                                if bank.heat[e] + 1.0 < cold + margin {
                                    continue;
                                }
                                swapped_now += 1;
                                tally.copy_ms += one_copy;
                            }
                            bank.put(e, slot);
                            tally.ahead += 1;
                            brought.push((l, e));
                        }
                    }
                }
                for l in 0..nl {
                    let ids: Vec<usize> = routes.route(r, t, l).collect();
                    tally.picks += ids.len() as u64;
                    clock += 1;
                    for &e in &ids {
                        stamp[l][e] = clock;
                    }
                    if token != NO_TOKEN {
                        let list = table.entry(key(l, token)).or_default();
                        for &e in &ids {
                            bump(list, e as u16);
                        }
                    }
                    let Some(bank) = banks[l].as_mut() else { continue };
                    if way == Way::AllOnCard {
                        continue;
                    }
                    let mut miss: Vec<usize> = Vec::new();
                    for &e in &ids {
                        bank.heat[e] += 1.0;
                        if bank.idx[e] == u32::MAX {
                            miss.push(e);
                        } else if brought.contains(&(l, e)) {
                            tally.ahead_used += 1;
                        }
                    }
                    // the experts used most lately are the ones worth a copy
                    miss.sort_by(|&a, &b| bank.heat[a].total_cmp(&bank.heat[b]));
                    let (cpu, copy) = miss.split_at(costs.to_cpu[miss.len().min(costs.to_cpu.len() - 1)]);
                    for &e in copy {
                        if let Some((slot, _)) = bank.victim(&ids) {
                            bank.put(e, slot);
                        }
                    }
                    tally.copied_now += copy.len() as u64;
                    tally.copy_ms += costs.copy_ms[copy.len()];
                    tally.on_cpu += cpu.len() as u64;
                    tally.cpu_ms += costs.cpu_ms[cpu.len()];
                    match way {
                        Way::Fixed | Way::AllOnCard => {}
                        Way::Recent => {
                            for &e in cpu {
                                let Some(slot) = oldest(bank, &stamp[l], &ids) else { break };
                                bank.put(e, slot);
                                tally.swapped += 1;
                                tally.copy_ms += one_copy;
                            }
                        }
                        Way::AsBuilt | Way::TokenAhead | Way::TokenAheadFree => {
                            for &e in cpu.iter().rev() {
                                if swapped_now >= s.swaps {
                                    break;
                                }
                                let Some((slot, cold)) = bank.victim(&ids) else { break };
                                if bank.heat[e] < cold + margin {
                                    break;
                                }
                                bank.put(e, slot);
                                swapped_now += 1;
                                tally.swapped += 1;
                                tally.copy_ms += one_copy;
                            }
                        }
                    }
                }
            }
        } else {
            let many = costs.cpu_ms[k] / k as f64; // CPU milliseconds an expert, many at a time
            for from in (0..r.tokens.len()).step_by(s.batch.max(1)) {
                let to = (from + s.batch.max(1)).min(r.tokens.len());
                let n = to - from;
                let tally = &mut prompts;
                tally.tokens += n as u64;
                let fades = ((seen + n as u64) / half - seen / half).min(32) as u32;
                seen += n as u64;
                let mut swapped_now = 0usize;
                for l in 0..nl {
                    let mut uses = vec![0usize; ne];
                    for t in from..to {
                        let token = r.tokens[t];
                        clock += 1;
                        for e in routes.route(r, t, l) {
                            uses[e] += 1;
                            stamp[l][e] = clock;
                            tally.picks += 1;
                            if token != NO_TOKEN {
                                bump(table.entry(key(l, token)).or_default(), e as u16);
                            }
                        }
                    }
                    let Some(bank) = banks[l].as_mut() else { continue };
                    if way == Way::AllOnCard {
                        continue;
                    }
                    bank.fade(fades);
                    let uniq: Vec<usize> = (0..ne).filter(|&e| uses[e] > 0).collect();
                    for &e in &uniq {
                        bank.heat[e] += uses[e] as f32;
                    }
                    let gone: Vec<usize> = uniq.iter().copied().filter(|&e| bank.idx[e] == u32::MAX).collect();
                    // few uses: the CPU computes them; many: the expert is copied, for good when it is used more than one that is here
                    let copy_from = match way {
                        Way::Fixed => usize::MAX,
                        Way::Recent => 1,
                        _ => costs.copy_from(),
                    };
                    let (copied, by_cpu): (Vec<usize>, Vec<usize>) = gone.into_iter().partition(|&e| uses[e] >= copy_from);
                    for &e in &copied {
                        let slot = if way == Way::Recent { oldest(bank, &stamp[l], &uniq) } else { bank.victim(&uniq).filter(|v| bank.heat[e] > v.1).map(|v| v.0) };
                        if let Some(slot) = slot {
                            bank.put(e, slot);
                        }
                        tally.copied_now += 1;
                        tally.copy_ms += one_copy;
                    }
                    let jobs: usize = by_cpu.iter().map(|&e| uses[e]).sum();
                    tally.on_cpu += jobs as u64;
                    tally.cpu_ms += jobs as f64 * many;
                    if matches!(way, Way::AsBuilt | Way::TokenAhead | Way::TokenAheadFree) {
                        let mut hot = by_cpu;
                        hot.sort_by(|&a, &b| bank.heat[b].total_cmp(&bank.heat[a]));
                        for e in hot {
                            if swapped_now >= s.swaps * n {
                                break;
                            }
                            let Some((slot, cold)) = bank.victim(&uniq) else { break };
                            if bank.heat[e] < cold + margin {
                                break;
                            }
                            bank.put(e, slot);
                            swapped_now += 1;
                            tally.swapped += 1;
                            tally.copy_ms += one_copy;
                        }
                    }
                }
            }
        }
    }
    Outcome { way, answers, prompts }
}

/// Costs for 0..=k experts from the engine's log line, which gives 1, 2, 4 and k (`CPU 1/2/4/8 = a/b/c/d ms`): straight lines between.
pub fn costs_from_line(k: usize, cpu: [f64; 4], copy: [f64; 4]) -> Costs {
    let fill = |v: [f64; 4]| -> Vec<f64> {
        let known = [(0usize, 0.0), (1, v[0]), (2.min(k), v[1]), (4.min(k), v[2]), (k, v[3])];
        (0..=k)
            .map(|j| {
                let hi = known.iter().position(|p| p.0 >= j).unwrap_or(known.len() - 1);
                let (b, a) = (known[hi], known[hi.saturating_sub(1)]);
                if b.0 == a.0 || b.0 == j { b.1 } else { a.1 + (b.1 - a.1) * (j - a.0) as f64 / (b.0 - a.0) as f64 }
            })
            .collect()
    };
    Costs::new(0, fill(cpu), fill(copy))
}

#[cfg(test)]
mod tests {
    use super::*;
    use lb_lfm2::moe::Activation;

    fn scrape(id: &str, phase: &str, tokens: &[u32], route: impl Fn(u32) -> Vec<u32>) -> Scrape {
        Scrape {
            schema_version: 1,
            model_id: "m".into(),
            request_id: id.into(),
            class_id: "seat".into(),
            source: "scrape".into(),
            phase: phase.into(),
            n_tokens: tokens.len() as u32,
            dtype: "gguf".into(),
            score_kind: None,
            gating: None,
            near_k: None,
            token_ids: tokens.to_vec(),
            activations: tokens.iter().enumerate().map(|(p, &t)| Activation { layer: 0, token_pos: p as u32, expert_ids: route(t), ..Default::default() }).collect(),
        }
    }

    /// One layer of 8 experts, 2 a token, room for 2 pinned + 2: a missed expert costs 1 ms on the CPU, a copy 2.5 ms.
    fn setup(profile: Vec<u32>) -> Setup {
        Setup { resident: 0, pinned: 2, profile, costs: Costs::new(0, vec![0.0, 1.0, 2.0], vec![0.0, 2.5, 5.0]), half: 1000, swaps: 4, batch: 4 }
    }

    fn answers(tokens: &[u32]) -> Routes {
        // token id t uses experts 2t and 2t+1
        Routes::from_scrapes([scrape("x-1-1", "decode", tokens, |t| vec![2 * t, 2 * t + 1])], 1, 8, 2)
    }

    #[test]
    fn the_layer_starts_with_the_most_used_experts_of_the_profile() {
        let banks = start(1, 8, 2, &setup(vec![0, 0, 9, 8, 0, 1, 0, 0]));
        let b = banks[0].as_ref().unwrap();
        assert_eq!(b.idx[2], 0);
        assert_eq!(b.idx[3], 1);
        assert_eq!(b.idx.iter().filter(|&&s| s != u32::MAX).count(), 2);
        assert_eq!(b.owner.len(), 4, "the pinned ones and k more");
        assert!(b.heat[2] > b.heat[3] && b.heat[3] > b.heat[5] && b.heat[0] == 0.0);
    }

    #[test]
    fn as_built_an_expert_comes_in_when_its_use_pays_for_the_copy() {
        // the profile is of token 1 (experts 2, 3); the requests use token 0 (experts 0, 1)
        let r = answers(&[0, 0, 0, 0, 0]);
        let s = setup(vec![0, 0, 1, 1, 0, 0, 0, 0]);
        let fixed = replay(&r, &s, Way::Fixed).answers;
        assert_eq!((fixed.on_cpu, fixed.swapped, fixed.cpu_ms), (10, 0, 10.0), "two experts on the CPU every token");
        let built = replay(&r, &s, Way::AsBuilt).answers;
        // a swap must gain 2.5 uses over the coldest slot (empty: always colder), so both come in after the first token
        assert_eq!((built.on_cpu, built.swapped), (2, 2));
        assert_eq!((built.cpu_ms, built.copy_ms), (2.0, 5.0));
        assert!(built.miss_ms() < fixed.miss_ms());
        assert_eq!(replay(&r, &s, Way::AllOnCard).answers.miss_ms(), 0.0);
    }

    #[test]
    fn a_full_layer_gives_a_slot_up_only_for_an_expert_used_more() {
        // experts 2, 3 are pinned; token 2's experts take the two spare slots; then one use of token 0 does not pay for a copy
        let r = answers(&[1, 2, 1, 2, 0, 1, 2]);
        let s = setup(vec![0, 0, 1, 1, 0, 0, 0, 0]);
        let built = replay(&r, &s, Way::AsBuilt).answers;
        assert_eq!((built.on_cpu, built.swapped), (4, 2), "token 2 once and token 0 once on the CPU; only token 2's experts move in");
        let recent = replay(&r, &s, Way::Recent).answers;
        assert_eq!((recent.on_cpu, recent.swapped), (8, 8), "every miss is copied in, and pushes out what the next token needs");
        assert!(recent.miss_ms() > built.miss_ms());
    }

    #[test]
    fn the_token_id_brings_its_experts_in_before_they_are_used() {
        // the prompt teaches which experts token ids 3 and 2 use; token 3's take the spare slots, token 2's do not get in
        let prompt = scrape("x-1-0", "prefill", &[3, 2, 2], |t| vec![2 * t, 2 * t + 1]);
        let answer = scrape("x-1-1", "decode", &[2, 2, 2, 3], |t| vec![2 * t, 2 * t + 1]);
        let r = Routes::from_scrapes([answer, prompt], 1, 8, 2);
        assert!(!r.requests[0].answer, "the prompt is replayed first");
        let s = Setup { batch: 1, ..setup(vec![0, 0, 5, 5, 0, 0, 0, 0]) };
        let free = replay(&r, &s, Way::TokenAheadFree).answers;
        assert_eq!((free.ahead, free.ahead_used, free.on_cpu), (4, 4, 0), "what was brought in ahead was used, and nothing was missed");
        let built = replay(&r, &s, Way::AsBuilt).answers;
        assert_eq!((built.on_cpu, built.swapped), (6, 2), "as built: two tokens of misses before the use pays, and token 3 misses again");
    }

    #[test]
    fn requests_run_in_the_order_they_were_served() {
        assert!(order_of("lb-lfm2-1797910204-9") < order_of("lb-lfm2-1797910204-10"));
        assert!(order_of("lb-lfm2-1797910204-10") < order_of("lb-lfm2-1797910306-2"));
    }

    #[test]
    fn the_costs_between_the_measured_ones_lie_on_straight_lines() {
        let c = costs_from_line(8, [0.43, 0.81, 1.66, 3.28], [1.10, 1.93, 3.63, 7.90]);
        assert_eq!(c.cpu_ms.len(), 9);
        assert!((c.cpu_ms[3] - (0.81 + 1.66) / 2.0).abs() < 1e-9 && (c.cpu_ms[6] - (1.66 + 3.28) / 2.0).abs() < 1e-9);
        assert_eq!(c.to_cpu, vec![0, 1, 2, 3, 4, 5, 6, 7, 8], "on this machine the CPU takes every miss");
        assert!((c.margin() - 1.10 / 0.43).abs() < 1e-4);
    }
}

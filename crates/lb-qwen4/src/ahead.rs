//! How well do a later layer's own router and mixer name its experts, asked early? (measuring only)
//!
//! At layer L the streams before L's experts run (`mid`) or after them (`end`) are given to the `hc_ffn` mixer and router of layer L+d.
//! The guesses are then replayed over the engine's own bank ([`crate::lane::Bank`]): what is on the card, what the use brings in, and
//! what loading the guesses before their layer would change.

use crate::lane::Bank;
use crate::{hc_mix, route_ranked, Model};
use rayon::prelude::*;

pub const KEEP: usize = 64;
/// (streams after the layer's experts?, layers ahead)
pub const WAYS: [(bool, usize); 6] = [(false, 1), (false, 2), (false, 3), (false, 4), (true, 1), (true, 2)];

/// One token: the experts every layer used, and for every way and target layer the best [`KEEP`] guesses, best first (empty: no source layer).
pub struct Seen {
    pub used: Vec<Vec<usize>>,
    pub guess: Vec<Vec<Vec<usize>>>,
}

impl Model<'_> {
    /// The experts of every layer, from the layers' mixed inputs.
    pub fn used(&self, cur: &[Vec<f32>]) -> Vec<Vec<usize>> {
        self.layers.iter().zip(cur).map(|(l, h)| crate::route(&self.cfg, &l.router, h).0).collect()
    }

    pub fn guesses(&self, mid: &[Vec<f32>], end: &[Vec<f32>]) -> Vec<Vec<Vec<usize>>> {
        let n = self.layers.len();
        let jobs: Vec<(usize, usize)> = (0..WAYS.len()).flat_map(|w| (0..n).map(move |t| (w, t))).collect();
        let flat: Vec<Vec<usize>> = jobs
            .par_iter()
            .map(|&(w, t)| {
                let (after, d) = WAYS[w];
                if t < d {
                    return Vec::new();
                }
                let src = if after { &end[t - d] } else { &mid[t - d] };
                let (cur, _) = hc_mix(&self.cfg, &self.layers[t].hc_ffn, src);
                route_ranked(&self.cfg, &self.layers[t].router, &cur, KEEP)
            })
            .collect();
        flat.chunks(n).map(|c| c.to_vec()).collect()
    }
}

/// Share of the used experts among the best `m` guesses, over the layers from `from` on.
pub fn recall(seen: &[Seen], way: usize, m: usize, from: usize) -> f64 {
    let (mut hit, mut all) = (0u64, 0u64);
    for s in seen {
        for (t, g) in s.guess[way].iter().enumerate().skip(from) {
            if !g.is_empty() {
                all += s.used[t].len() as u64;
                hit += s.used[t].iter().filter(|e| g[..m.min(g.len())].contains(e)).count() as u64;
            }
        }
    }
    hit as f64 / all.max(1) as f64
}

#[derive(Default, Clone, Copy, Debug)]
pub struct Replay {
    /// experts used that were not on the card, a token
    pub miss: f64,
    /// experts brought in after use, a token
    pub swap: f64,
    /// experts brought in on a guess, a token, and how many of them their layer then used
    pub early: f64,
    pub right: f64,
}

/// The engine's rule for one token at a time (`measured_moe`), and before it, when `guess` = (way, m), the best `m` guesses that are not on the card
/// are brought in. `per_layer[t]` = experts on the card at the start, `margin` = uses a swap must gain, `swaps` = swaps allowed a token.
pub fn replay(seen: &[Seen], prof: &[u32], n_expert: usize, on_card: &[Vec<usize>], res: usize, margin: f32, swaps: usize, guess: Option<(usize, usize)>) -> Replay {
    let half = 128u64;
    let kk = seen[0].used[0].len();
    let mut banks: Vec<Option<Bank>> = on_card
        .iter()
        .enumerate()
        .map(|(il, on)| {
            (il >= res).then(|| {
                let mut idx = vec![u32::MAX; n_expert];
                on.iter().enumerate().for_each(|(s, &e)| idx[e] = s as u32);
                let row = &prof[il * n_expert..(il + 1) * n_expert];
                let toks = row.iter().map(|&v| v as f64).sum::<f64>().max(1.0) / kk as f64;
                Bank::new(idx, on.len() + kk, row.iter().map(|&v| (v as f64 / toks * half as f64) as f32).collect())
            })
        })
        .collect();
    let (mut miss, mut swap, mut early, mut right) = (0u64, 0u64, 0u64, 0u64);
    for (i, s) in seen.iter().enumerate() {
        let fades = ((i as u64 + 1) / half - i as u64 / half) as u32;
        let mut swapped = 0;
        for (t, b) in banks.iter_mut().enumerate() {
            let Some(b) = b else { continue };
            b.fade(fades);
            if let Some((w, m)) = guess {
                let g = &s.guess[w][t];
                let g = &g[..m.min(g.len())];
                for &e in g {
                    if b.idx[e] == u32::MAX {
                        let (slot, _) = b.victim(g).expect("more slots than guesses");
                        b.put(e, slot);
                        early += 1;
                        right += s.used[t].contains(&e) as u64;
                    }
                }
            }
            let mut away = Vec::new();
            for &e in &s.used[t] {
                b.heat[e] += 1.0;
                if b.idx[e] == u32::MAX {
                    away.push(e)
                }
            }
            miss += away.len() as u64;
            away.sort_by(|&x, &y| b.heat[y].total_cmp(&b.heat[x]));
            for e in away {
                if swapped >= swaps { break }
                let Some((slot, cold)) = b.victim(&s.used[t]) else { break };
                if b.heat[e] < cold + margin { break }
                b.put(e, slot);
                swapped += 1;
                swap += 1;
            }
        }
    }
    let n = seen.len() as f64;
    Replay { miss: miss as f64 / n, swap: swap as f64 / n, early: early as f64 / n, right: right as f64 / n }
}

/// A tier below the card: `held` = share of all experts in card and RAM together, the rest on a disk. What was used longest ago goes first; `start` =
/// the experts by the profile, hottest first. Before layer t runs, the best `m` guesses of way `w` that are not held are read from the disk
/// (`guess` = None: nothing is read early). Counts only, no clock: a guess is taken as arrived. A token's (waits for the disk, early reads,
/// early reads their layer used), averaged over the tokens from `skip` on.
pub fn disk_tier(seen: &[Seen], start: &[(usize, usize)], n_expert: usize, held: f64, guess: Option<(usize, usize)>, skip: usize) -> (f64, f64, f64) {
    let n_layer = seen[0].used.len();
    let room = (start.len() as f64 * held) as usize;
    let mut last = vec![0u64; n_layer * n_expert]; // 0 = on the disk only
    let mut order: std::collections::BTreeMap<u64, usize> = Default::default();
    let mut clock = 0u64;
    let mut touch = |x: usize, last: &mut Vec<u64>, order: &mut std::collections::BTreeMap<u64, usize>| -> bool {
        clock += 1;
        let had = last[x] != 0;
        if had {
            order.remove(&last[x]);
        } else if order.len() >= room {
            let (_, old) = order.pop_first().expect("room for one");
            last[old] = 0;
        }
        last[x] = clock;
        order.insert(clock, x);
        had
    };
    for &(il, e) in start.iter().take(room).rev() {
        touch(il * n_expert + e, &mut last, &mut order);
    }
    let (mut wait, mut early, mut right) = (0u64, 0u64, 0u64);
    for (i, s) in seen.iter().enumerate() {
        let count = i >= skip;
        for t in 0..n_layer {
            if let Some((w, m)) = guess {
                let g = &s.guess[w][t];
                for &e in &g[..m.min(g.len())] {
                    // a guess that is held already is not touched: only use keeps an expert
                    if last[t * n_expert + e] == 0 {
                        touch(t * n_expert + e, &mut last, &mut order);
                        early += count as u64;
                        right += (count && s.used[t].contains(&e)) as u64;
                    }
                }
            }
            for &e in &s.used[t] {
                wait += (!touch(t * n_expert + e, &mut last, &mut order) && count) as u64;
            }
        }
    }
    let n = (seen.len() - skip).max(1) as f64;
    (wait as f64 / n, early as f64 / n, right as f64 / n)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two layers of four experts, room for two: the third expert waits for the disk, and does not when it was guessed.
    #[test]
    fn disk_tier_counts() {
        let start: Vec<(usize, usize)> = (0..2).flat_map(|l| (0..4).map(move |e| (l, e))).collect();
        let tok = || Seen { used: vec![vec![0], vec![2]], guess: (0..WAYS.len()).map(|_| vec![vec![], vec![2, 3]]).collect() };
        let seen = [tok()];
        assert_eq!(disk_tier(&seen, &start, 4, 0.25, None, 0), (1.0, 0.0, 0.0));
        assert_eq!(disk_tier(&seen, &start, 4, 0.25, Some((2, 1)), 0), (0.0, 1.0, 1.0));
        assert_eq!(disk_tier(&seen, &start, 4, 1.0, Some((2, 2)), 0), (0.0, 0.0, 0.0));
    }
}

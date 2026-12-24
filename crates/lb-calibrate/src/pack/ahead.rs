//! RAM as a cache over a slow disk: of the experts an answer needs that RAM does not hold, how many can be named some layers
//! early, and how many reads are wasted on it. RAM keeps the experts used most lately. A guess for layer L is made when the
//! experts of layer L - d of the same token are known, from three things the recordings carry: what this token id used before,
//! which experts follow the ones just seen, and what the token before used. Everything is learned from earlier tokens only.
//! Counts, not a speed.

use super::duty::Lru;
use super::turns::{Piece, NO_TOKEN};
use serde::Serialize;
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, Serialize)]
pub struct Ask {
    /// Layers of warning; 0 = known before the token starts (token id and the token before only).
    pub ahead: usize,
    /// Experts RAM holds.
    pub ram: usize,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct Got {
    pub tokens: u64,
    pub picks: u64,
    /// Picks RAM did not hold.
    pub misses: u64,
    /// By reads allowed a layer (`READS`): misses named in time, and reads made.
    pub named: [u64; 5],
    pub reads: [u64; 5],
    /// By least score (`SURE`): misses named, and reads made.
    pub sure_named: [u64; 5],
    pub sure_reads: [u64; 5],
}

pub const READS: [usize; 5] = [1, 2, 4, 8, 16];
pub const SURE: [f32; 5] = [0.5, 0.3, 0.2, 0.1, 0.05];

/// Online logistic fit over the log-odds of the signals: how sure a guess is, learned from guesses already checked.
struct Fit {
    w: [f32; 5],
}

impl Fit {
    fn p(&self, x: &[f32; 4]) -> f32 {
        let z = self.w[4] + x.iter().zip(&self.w).map(|(a, b)| a * b).sum::<f32>();
        1.0 / (1.0 + (-z).exp())
    }
    fn learn(&mut self, x: &[f32; 4], y: f32, rate: f32) {
        let g = (y - self.p(x)) * rate;
        (0..4).for_each(|i| self.w[i] += g * x[i]);
        self.w[4] += g;
    }
}

fn lo(p: f32) -> f32 {
    let p = p.clamp(0.002, 0.98);
    (p / (1.0 - p)).ln()
}

pub fn run(v: &[Piece], n_exp: usize, ask: Ask, warm_tokens: u64) -> Got {
    let n_layer = v.iter().map(|p| p.n_layer).max().unwrap_or(0);
    let (mut ram, mut got) = (Lru::new(n_layer * n_exp, ask.ram), Got::default());
    let mut follow = vec![0u32; if ask.ahead > 0 { n_layer * n_exp * n_exp } else { 0 }];
    let mut seen = vec![0u32; n_layer * n_exp];
    let mut by_token: HashMap<(u32, u16), (u32, Vec<(u16, u32)>)> = HashMap::new();
    let mut tokens = 0u64;
    let mut fit = Fit { w: [0.5, 0.5, 0.3, 0.3, 0.0] };
    let mut prev: Vec<Vec<usize>> = vec![Vec::new(); n_layer];
    let (mut ptok, mut pfol, mut cand) = (vec![0f32; n_exp], vec![0f32; n_exp], Vec::new());
    for p in v {
        for t in 0..p.tokens.len() {
            tokens += 1;
            let score = p.answer && tokens > warm_tokens;
            let tok = p.tokens[t];
            got.tokens += score as u64;
            for l in 0..p.n_layer {
                let now: Vec<usize> = p.picks(t, l).collect();
                let src: Vec<usize> = if ask.ahead > 0 && l >= ask.ahead { p.picks(t, l - ask.ahead).collect() } else { Vec::new() };
                // the fit learns and scores on experts RAM lacks: those are the only ones worth a read
                if p.answer {
                    ptok.fill(0.0);
                    pfol.fill(0.0);
                    if let Some((n, list)) = by_token.get(&(tok, l as u16)).filter(|_| tok != NO_TOKEN) {
                        list.iter().for_each(|&(e, c)| ptok[e as usize] = c as f32 / (*n as f32 + 1.0));
                    }
                    for &s in &src {
                        let n = seen[(l - ask.ahead) * n_exp + s].max(1) as f32;
                        let o = (l * n_exp + s) * n_exp;
                        (0..n_exp).for_each(|e| pfol[e] += follow[o + e] as f32 / n);
                    }
                    let k = src.len().max(1) as f32;
                    cand.clear();
                    for e in 0..n_exp {
                        if ram.has(l * n_exp + e) {
                            continue;
                        }
                        let x = [lo(ptok[e]), lo(pfol[e] / k), if prev[l].contains(&e) { 1.0 } else { 0.0 }, lo(seen[l * n_exp + e] as f32 / tokens as f32)];
                        let y = now.contains(&e);
                        cand.push((fit.p(&x), y, x));
                    }
                    if score {
                        got.picks += now.len() as u64;
                        got.misses += cand.iter().filter(|c| c.1).count() as u64;
                        cand.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
                        for (i, r) in READS.iter().enumerate() {
                            got.reads[i] += cand.len().min(*r) as u64;
                            got.named[i] += cand.iter().take(*r).filter(|c| c.1).count() as u64;
                        }
                        for (i, s) in SURE.iter().enumerate() {
                            let n = cand.iter().take_while(|c| c.0 >= *s).count();
                            got.sure_reads[i] += n as u64;
                            got.sure_named[i] += cand[..n].iter().filter(|c| c.1).count() as u64;
                        }
                    }
                    cand.iter().for_each(|c| fit.learn(&c.2, c.1 as u8 as f32, 0.002));
                }
                for &e in &now {
                    ram.touch(l * n_exp + e);
                    seen[l * n_exp + e] += 1;
                    src.iter().for_each(|&s| follow[(l * n_exp + s) * n_exp + e] += 1);
                }
                if tok != NO_TOKEN {
                    let u = by_token.entry((tok, l as u16)).or_default();
                    u.0 += 1;
                    for &e in &now {
                        match u.1.iter_mut().find(|x| x.0 as usize == e) {
                            Some(x) => x.1 += 1,
                            None => u.1.push((e as u16, 1)),
                        }
                    }
                }
                prev[l] = now;
            }
        }
    }
    got
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_layer_that_always_follows_is_named_before_it_is_needed() {
        // layer 1 uses expert (layer 0's + 1) % 8; RAM holds two experts, so nearly every pick is a miss
        let rows: Vec<u16> = (0..4000u64).flat_map(|i| { let e = (i * 2_654_435_761 >> 7) % 8; [e as u16, ((e + 1) % 8) as u16] }).collect();
        let p = Piece { id: String::new(), seat: String::new(), when: (0, 0), answer: true, text: String::new(), tokens: vec![NO_TOKEN; 4000], n_layer: 2, k: 1, rows };
        let g = run(&[p], 8, Ask { ahead: 1, ram: 2 }, 2000);
        assert_eq!((g.tokens, g.picks), (2000, 4000));
        // half of the picks (layer 1) can be known, layer 0 has nothing to go on
        assert!(g.named[0] as f64 > 0.5 * g.misses as f64, "{g:?}");
        assert!(g.named[0] < g.misses);
    }
}

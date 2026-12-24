//! Base layout against layouts per duty, replayed the way a seat would live it: before every answer each way may use only what
//! was recorded earlier (and the prompt of the request itself, which the engine has just read). Raw counts, no smoothing;
//! shares of expert lookups, not a speed.

use super::turns::{Piece, Turn};
use rayon::prelude::*;
use serde::Serialize;
use std::collections::BTreeMap;

pub const WAYS: [&str; N] = ["base", "duty", "duty from prompt", "own prompt", "recent use", "few swaps", "+duty at answer", "+guess at answer", "ceiling"];
pub const N: usize = 9;

#[derive(Clone, Debug, Default, Serialize)]
pub struct Line {
    pub answers: u64,
    pub tokens: u64,
    pub lookups: u64,
    pub served: [u64; N],
    /// Experts brought onto the card between answers (layouts), or while reading and answering (recent use).
    pub loads: [u64; N],
    /// Answers for which the guess named the duty the rules gave.
    pub guessed_right: u64,
}

struct Use {
    counts: Vec<u64>,
    tokens: u64,
}

fn count(v: &[Piece], ids: &[usize], n_exp: usize, into: &mut Use) {
    for &i in ids {
        let p = &v[i];
        for t in 0..p.tokens.len() {
            for l in 0..p.n_layer {
                p.picks(t, l).for_each(|e| into.counts[l * n_exp + e] += 1);
            }
        }
        into.tokens += p.tokens.len() as u64;
    }
}

/// The `room` most used experts: `first` decides, `then` breaks ties and fills up.
fn top(first: &[u64], then: &[u64], room: usize) -> Vec<bool> {
    let mut o: Vec<usize> = (0..first.len()).collect();
    o.sort_unstable_by_key(|&i| (std::cmp::Reverse((first[i], then[i])), i));
    let mut on = vec![false; first.len()];
    o[..room.min(first.len())].iter().for_each(|&i| on[i] = true);
    on
}

fn cosine(a: &[u64], b: &[u64]) -> f64 {
    let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        let (x, y) = (*x as f64, *y as f64);
        ab += x * y;
        aa += x * x;
        bb += y * y;
    }
    ab / (aa * bb).sqrt().max(1e-30)
}

/// The engine's own way, in short: experts stay where they are, use fades by half in `half` tokens, and after a token at most
/// `swaps` missed experts take the place of a less used one of their layer.
struct Few {
    on: Vec<bool>,
    heat: Vec<f32>,
    unit: f32,
    grow: f32,
    swaps: usize,
}

impl Few {
    fn new(all: usize, swaps: usize, half: f32) -> Self {
        Self { on: vec![false; all], heat: vec![0.0; all], unit: 1.0, grow: 2f32.powf(1.0 / half), swaps }
    }
    /// One token; returns (picks served, experts brought in).
    fn token(&mut self, p: &Piece, t: usize, n_exp: usize) -> (u64, u64) {
        let (mut hit, mut miss) = (0, Vec::new());
        for l in 0..p.n_layer {
            for e in p.picks(t, l) {
                let i = l * n_exp + e;
                self.heat[i] += self.unit;
                if self.on[i] { hit += 1 } else { miss.push(i) }
            }
        }
        miss.sort_unstable_by(|&a, &b| self.heat[b].total_cmp(&self.heat[a]));
        let mut n = 0;
        for i in miss {
            if n as usize == self.swaps {
                break;
            }
            let l = i / n_exp * n_exp;
            let cold = (l..l + n_exp).filter(|&j| self.on[j]).min_by(|&a, &b| self.heat[a].total_cmp(&self.heat[b]));
            // a copy costs about five uses on the CPU, so a small lead is not enough
            if let Some(c) = cold.filter(|&c| self.heat[i] > self.heat[c] + self.unit) {
                (self.on[c], self.on[i]) = (false, true);
                n += 1;
            }
        }
        self.unit *= self.grow;
        if self.unit > 1e30 {
            self.heat.iter_mut().for_each(|h| *h /= self.unit);
            self.unit = 1.0;
        }
        (hit, n)
    }
    /// Brings in a whole layout; returns the experts loaded.
    fn set(&mut self, s: &[bool]) -> u64 {
        let n = s.iter().zip(&self.on).filter(|x| *x.0 && !*x.1).count() as u64;
        self.on.copy_from_slice(s);
        n
    }
    /// When reading ends and writing starts: at most `most` exchanges, best first, by the use lately and the duty's use in
    /// earlier answers, each as a share of its own sum. Experts stay in their layer's number of places.
    fn shift(&mut self, duty: &[u64], n_exp: usize, most: usize) -> u64 {
        let (h, d) = (self.heat.iter().sum::<f32>().max(1e-30), duty.iter().sum::<u64>().max(1) as f32);
        let worth: Vec<f32> = self.heat.iter().zip(duty).map(|(a, b)| a / h + *b as f32 / d).collect();
        let mut pairs: Vec<(f32, usize, usize)> = Vec::new();
        for l in (0..worth.len()).step_by(n_exp) {
            let mut on: Vec<usize> = (l..l + n_exp).filter(|&i| self.on[i]).collect();
            let mut off: Vec<usize> = (l..l + n_exp).filter(|&i| !self.on[i]).collect();
            on.sort_unstable_by(|&a, &b| worth[a].total_cmp(&worth[b]));
            off.sort_unstable_by(|&a, &b| worth[b].total_cmp(&worth[a]));
            pairs.extend(off.iter().zip(&on).map(|(&i, &o)| (worth[i] - worth[o], i, o)).take_while(|x| x.0 > 0.0));
        }
        pairs.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        pairs.truncate(most);
        for &(_, i, o) in &pairs {
            (self.on[i], self.on[o]) = (true, false);
        }
        pairs.len() as u64
    }
}

const END: u32 = u32::MAX;

/// Card room as a list of experts, least lately used first out. Every step takes the same short time.
pub struct Lru {
    on: Vec<bool>,
    next: Vec<u32>,
    prev: Vec<u32>,
    head: u32,
    tail: u32,
    room: usize,
    n: usize,
}

impl Lru {
    pub fn new(all: usize, room: usize) -> Self {
        Self { on: vec![false; all], next: vec![END; all], prev: vec![END; all], head: END, tail: END, room: room.max(1), n: 0 }
    }
    pub fn has(&self, i: usize) -> bool {
        self.on[i]
    }
    fn cut(&mut self, i: usize) {
        let (p, n) = (self.prev[i], self.next[i]);
        if p == END { self.head = n } else { self.next[p as usize] = n }
        if n == END { self.tail = p } else { self.prev[n as usize] = p }
    }
    /// Uses expert `i`; true when it had to be brought in.
    pub fn touch(&mut self, i: usize) -> bool {
        let new = !self.on[i];
        if !new {
            self.cut(i);
        } else if self.n == self.room {
            let old = self.tail as usize;
            self.cut(old);
            self.on[old] = false;
        } else {
            self.n += 1;
        }
        self.on[i] = true;
        (self.prev[i], self.next[i]) = (END, self.head);
        if self.head == END { self.tail = i as u32 } else { self.prev[self.head as usize] = i as u32 }
        self.head = i as u32;
        new
    }
}

/// `least` answer tokens of a duty before its own layout is used (the base until then).
pub fn score(v: &[Piece], turns: &[Turn], n_exp: usize, room: usize, least: u64, warm: usize, swaps: usize, at_start: usize) -> BTreeMap<String, Line> {
    let n_layer = v.iter().map(|p| p.n_layer).max().unwrap_or(0);
    let all = n_layer * n_exp;
    let zero = || Use { counts: vec![0; all], tokens: 0 };
    let mut base = zero();
    // answers and prompts apart: answers choose the layout, prompts are what a new prompt is compared with
    let mut own: BTreeMap<&str, (Use, Use)> = BTreeMap::new();
    let mut out: BTreeMap<String, Line> = BTreeMap::new();
    let mut held: Vec<Vec<bool>> = vec![vec![false; all]; N];
    let mut lru = Lru::new(all, room);
    let mut few: Vec<Few> = (0..3).map(|_| Few::new(all, swaps, 128.0)).collect();
    
    for (n, t) in turns.iter().enumerate() {
        let mut prompt = zero();
        count(v, &t.prompt, n_exp, &mut prompt);
        let mut ans = zero();
        count(v, &[t.answer], n_exp, &mut ans);
        let of = |d: &str| own.get(d).filter(|u| u.0.tokens >= least).map_or(&base.counts, |u| &u.0.counts);
        let guess = own.iter().filter(|(_, u)| u.0.tokens >= least).map(|(d, u)| (cosine(&prompt.counts, &u.1.counts), *d)).max_by(|a, b| a.0.total_cmp(&b.0)).map(|x| x.1);
        let sets = [
            Some(top(&base.counts, &base.counts, room)),
            Some(top(of(&t.duty), &base.counts, room)),
            Some(top(guess.map_or(&base.counts, |d| of(d)), &base.counts, room)),
            Some(top(&prompt.counts, &base.counts, room)),
            None,
            None,
            None,
            None,
            Some(top(&ans.counts, &base.counts, room)),
        ];
        let score_it = n >= warm && !t.repeat;
        let mut line = Line { answers: 1, tokens: ans.tokens, lookups: ans.counts.iter().sum(), guessed_right: (guess == Some(t.duty.as_str())) as u64, ..Default::default() };
        for (w, s) in sets.into_iter().enumerate() {
            if let Some(s) = s {
                line.served[w] = s.iter().zip(&ans.counts).filter(|x| *x.0).map(|x| x.1).sum();
                line.loads[w] = s.iter().zip(&held[w]).filter(|x| *x.0 && !*x.1).count() as u64;
                held[w] = s;
            }
        }
        // the engine's way starts from the base after the first answers; the two others get the duty's layout when the duty changes
        if n == warm.min(turns.len() / 2) {
            let b = top(&base.counts, &base.counts, room);
            few.iter_mut().for_each(|f| { f.set(&b); });
        }
        let known = |d: &str| own.get(d).is_some_and(|u| u.0.tokens >= least);
        for &i in t.prompt.iter().chain([&t.answer]) {
            if i == t.answer {
                if known(&t.duty) {
                    line.loads[6] += few[1].shift(of(&t.duty), n_exp, at_start);
                }
                if let Some(d) = guess {
                    line.loads[7] += few[2].shift(of(d), n_exp, at_start);
                }
            }
            let p = &v[i];
            for tk in 0..p.tokens.len() {
                for l in 0..p.n_layer {
                    for e in p.picks(tk, l) {
                        let new = lru.touch(l * n_exp + e);
                        line.loads[4] += new as u64;
                        line.served[4] += (!new && p.answer) as u64;
                    }
                }
                for (w, f) in few.iter_mut().enumerate() {
                    let (h, n) = f.token(p, tk, n_exp);
                    line.served[5 + w] += if p.answer { h } else { 0 };
                    line.loads[5 + w] += n;
                }
            }
        }
        if score_it {
            for key in ["all", t.duty.as_str()] {
                let o = out.entry(key.to_string()).or_default();
                o.answers += 1;
                o.tokens += line.tokens;
                o.lookups += line.lookups;
                o.guessed_right += line.guessed_right;
                (0..N).for_each(|w| {
                    o.served[w] += line.served[w];
                    o.loads[w] += line.loads[w];
                });
            }
        }
        let u = own.entry(t.duty.as_str()).or_insert_with(|| (zero(), zero()));
        for (to, from) in [(&mut u.0, &ans), (&mut u.1, &prompt), (&mut base, &ans)] {
            to.counts.iter_mut().zip(&from.counts).for_each(|(a, b)| *a += b);
            to.tokens += from.tokens;
        }


    }
    out
}

pub fn table(v: &[Piece], turns: &[Turn], n_exp: usize, shares: &[f64], least: u64, warm: usize, swaps: usize, at_start: usize) -> Vec<(f64, usize, BTreeMap<String, Line>)> {
    let all = v.iter().map(|p| p.n_layer).max().unwrap_or(0) * n_exp;
    shares.par_iter().map(|&s| { let room = ((all as f64 * s) as usize).max(1); (s, room, score(v, turns, n_exp, room, least, warm, swaps, at_start)) }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(answer: bool, picks: &[u16]) -> Piece {
        Piece { id: String::new(), seat: "s".into(), when: (0, 0), answer, text: String::new(), tokens: vec![0; picks.len()], n_layer: 1, k: 1, rows: picks.to_vec() }
    }

    #[test]
    fn two_duties_with_their_own_experts() {
        // duty a uses expert 0, duty b expert 1, room for one expert
        let v: Vec<Piece> = (0..12).flat_map(|i| { let e = (i / 3 % 2) as u16; [p(false, &[e]), p(true, &[e, e])] }).collect();
        let t: Vec<Turn> = (0..12).map(|i| Turn { prompt: vec![2 * i], answer: 2 * i + 1, duty: if i / 3 % 2 == 0 { "a" } else { "b" }.into(), repeat: false }).collect();
        let r = &score(&v, &t, 4, 1, 1, 6, 1, 4)["all"];
        assert_eq!((r.answers, r.lookups), (6, 12));
        assert_eq!((r.served[1], r.served[2], r.served[3], r.served[8]), (12, 12, 12, 12));
        assert!(r.served[0] < 12);
        assert_eq!(r.guessed_right, 6);
    }

    #[test]
    fn the_least_lately_used_goes_out() {
        let mut l = Lru::new(4, 2);
        assert_eq!([0, 1, 0, 2, 0, 1].map(|i| l.touch(i)), [true, true, false, true, false, true]);
        assert!(!l.has(2));
    }
}

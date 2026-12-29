//! Drafts copied from the context, and whether checking them pays.
//!
//! [`Copied`] finds where the context's last few tokens stood before and proposes what followed them there. The model checks a
//! draft in one longer pass, so the text does not change. [`Price`] decides per pass how many copied tokens to check, from the
//! passes' own measured times and from how often copies after a match of that length were right: a pass is as long as gives the
//! most expected tokens per millisecond, one token when nothing pays. Nothing here touches a card: `lb-pack copied` replays
//! recorded answers through the same code.
//!
//! The pricing (a scale that follows every pass, a base per length that follows its own passes, a prior shape until measured, a
//! few tries before a guessed price can rule a length out) started from Basalt's `src/spec/draft_policy.cpp`, changed where our tests
//! showed it lose (a dear length tried again and again, a dear length making every pass look dear):
//! Copyright (c) 2026 Jesús Gulfo, MIT License. Classes by length of the match are in Basalt and in Keyhole (`lookup.rs`).

use std::collections::HashMap;

/// The longest pass (its first token included): the card's row matvecs decode a weight once for up to 8 tokens.
pub const MOST: usize = 8;
/// The longest a [`Price`] can be told to go to ([`Price::up_to`]).
const LIMIT: usize = 16;
/// Runs looked up, longest first.
const RUNS: [usize; 4] = [16, 8, 5, 3];
/// A match is measured back this far at most.
const LONGEST: usize = 64;
/// Match lengths from which a class starts, and how often the next copied token was right (`lb-pack copied`, Qwen 4's recorded
/// answers of 2026-12-22 to 24).
const CLASS: [usize; 6] = [3, 5, 8, 16, 32, 64];
const PRIOR: [f64; 6] = [0.58, 0.72, 0.80, 0.89, 0.94, 0.97];
/// What the prior counts for, in tested tokens.
const PRIOR_N: f64 = 8.0;
/// Older tests fade by this with every pass that tested the class.
const FADE: f64 = 0.98;

pub fn class(matched: usize) -> usize {
    CLASS.iter().rposition(|&c| matched >= c).unwrap_or(0)
}

/// The context and where its runs of tokens last ended.
#[derive(Default)]
pub struct Copied {
    text: Vec<u32>,
    /// ends entered so far: every end below this
    entered: usize,
    /// hash of a run (its length mixed in) -> the position after it, at its newest place
    at: HashMap<u64, u32>,
}

fn key(run: &[u32]) -> u64 {
    run.iter().fold(0xCBF2_9CE4_8422_2325 ^ run.len() as u64, |h, &t| (h ^ t as u64).wrapping_mul(0x0000_0100_0000_01B3))
}

impl Copied {
    pub fn new() -> Self {
        Self::default()
    }

    /// The context is now `seq` and then `next`. What it shares with the last one is kept.
    pub fn sync(&mut self, seq: &[u32], next: Option<u32>) {
        let n = self.text.len().min(seq.len());
        let same = if self.text[..n] == seq[..n] { n } else { self.text.iter().zip(seq).take_while(|(a, b)| a == b).count() };
        // `next` of the last call is most often the first new token of this one
        self.text.truncate(same);
        self.text.extend_from_slice(&seq[same..]);
        self.text.extend(next);
        self.enter(same);
    }

    /// One more token.
    pub fn push(&mut self, t: u32) {
        self.text.push(t);
        self.enter(self.text.len() - 1);
    }

    fn enter(&mut self, same: usize) {
        self.entered = self.entered.min(same);
        // the end of the text itself is entered when the next token comes: it must not find itself
        for e in self.entered.max(1)..self.text.len() {
            for r in RUNS {
                if e >= r {
                    self.at.insert(key(&self.text[e - r..e]), e as u32);
                }
            }
        }
        self.entered = self.text.len();
    }

    /// What followed the newest earlier place of the longest run that ends the text, at most `most` tokens, and how many
    /// tokens before it match.
    pub fn find(&self, most: usize) -> Option<(&[u32], usize)> {
        let t = &self.text;
        for r in RUNS {
            if t.len() <= r {
                continue;
            }
            // an entry can be of a text since taken back, or of another run with the same hash: the match is counted on the text
            let Some(&e) = self.at.get(&key(&t[t.len() - r..])) else { continue };
            let e = e as usize;
            if e >= t.len() {
                continue;
            }
            let m = t[..e].iter().rev().zip(t.iter().rev()).take(LONGEST).take_while(|(a, b)| a == b).count();
            if m >= r {
                return Some((&t[e..(e + most).min(t.len())], m));
            }
        }
        None
    }
}

/// Passes after which a length's own price is old: the next measurement counts for half.
const STALE: u64 = 64;
const TRIES: u64 = 3;
/// A pass counts as at most this many times its known price.
const JUMP: f64 = 2.0;
/// Passes after which a pass of one token is measured again.
const PLAIN_OLD: u64 = 512;
/// The longest wait between two tries of a length that does not pay, in passes.
const WAIT_MOST: u64 = 4096;

/// Prices of passes by length, and how good copies are.
pub struct Price {
    /// before a second length is measured: what one more token adds to a pass, in passes of one token
    row: f64,
    /// a longer pass must win by this
    margin: f64,
    /// the longest pass
    most: usize,
    /// ms of a pass = scale x base[length]
    scale: f64,
    base: [f64; LIMIT + 1],
    seen: [u64; LIMIT + 1],
    /// passes of a length ever, and passes to wait before it is tried again though it does not pay
    passes: [u64; LIMIT + 1],
    wait: [u64; LIMIT + 1],
    round: u64,
    right: [f64; CLASS.len()],
    tested: [f64; CLASS.len()],
}

impl Price {
    pub fn new(row: f64, margin: f64) -> Self {
        Price { row, margin, most: MOST, scale: 0.0, base: [0.0; LIMIT + 1], seen: [0; LIMIT + 1], passes: [0; LIMIT + 1], wait: [STALE; LIMIT + 1], round: 0, right: [0.0; CLASS.len()], tested: [0.0; CLASS.len()] }
    }

    /// Passes of up to `most` tokens (at most 16) instead of [`MOST`].
    pub fn up_to(mut self, most: usize) -> Self {
        self.most = most.clamp(1, LIMIT);
        self
    }

    fn shape(&self, t: usize) -> f64 {
        1.0 + self.row * (t as f64 - 1.0)
    }

    /// A length's price in passes of `scale`: its own once measured, else from the measured ones next to it: between two, the line
    /// through them; past the largest, on from the two largest; else the prior shape scaled.
    fn rel(&self, t: usize) -> f64 {
        let ok = |u: &usize| self.passes[*u] > 0;
        if ok(&t) {
            return self.base[t];
        }
        let mut lower = (1..t).rev().filter(ok);
        let (lo, below, hi) = (lower.next(), lower.next(), (t + 1..=self.most).find(ok));
        let b = &self.base;
        match (lo, below, hi) {
            (Some(l), _, Some(h)) => b[l] + (b[h] - b[l]) * (t - l) as f64 / (h - l) as f64,
            (Some(l), Some(k), None) => b[l] + ((b[l] - b[k]) / (l - k) as f64).max(0.0) * (t - l) as f64,
            (Some(u), None, None) | (None, _, Some(u)) => b[u] * self.shape(t) / self.shape(u),
            _ => self.shape(t),
        }
    }

    /// Milliseconds of a pass of `t` tokens; before any pass, in passes of one token.
    pub fn ms(&self, t: usize) -> f64 {
        let t = t.clamp(1, self.most);
        (if self.scale > 0.0 { self.scale } else { 1.0 }) * self.rel(t)
    }

    /// How often the next copied token is right after a match of this length.
    pub fn sure(&self, matched: usize) -> f64 {
        let c = class(matched);
        (self.right[c] + PRIOR_N * PRIOR[c]) / (self.tested[c] + PRIOR_N)
    }

    /// How many of `have` copied tokens to check in the next pass. `against`: tokens a millisecond of what would run instead
    /// (`None`: a pass of one token).
    pub fn drafts(&self, have: usize, matched: usize, against: Option<f64>) -> usize {
        let have = have.min(self.most - 1);
        // without a pass of one token measured there is nothing to weigh a longer one against
        if have == 0 || self.passes[1] == 0 || self.round - self.seen[1] > PLAIN_OLD {
            return 0;
        }
        let q = self.sure(matched);
        let (mut e, mut all, mut best) = (1.0, 1.0, (0, 0.0));
        for k in 1..=have {
            all *= q;
            e += all;
            let r = e / self.ms(k + 1);
            if r > best.1 {
                best = (k, r);
            }
        }
        if best.1 > against.unwrap_or(1.0 / self.ms(1)) * (1.0 + self.margin) {
            return best.0;
        }
        // a guessed or old price must not rule a length out for good: a few tries at first, then one now and then, ever more rarely
        let t = have + 1;
        if q >= 0.85 && (self.passes[t] < TRIES || self.round >= self.seen[t] + self.wait[t]) {
            return have;
        }
        0
    }

    /// A pass of `t` tokens took this long.
    pub fn took(&mut self, t: usize, ms: f64) {
        let t = t.clamp(1, self.most);
        self.round += 1;
        if ms <= 0.0 {
            return;
        }
        let late = self.round - self.seen[t] >= STALE;
        if self.round == 1 || self.scale <= 0.0 {
            self.scale = ms / self.shape(t);
            self.base[t] = self.shape(t);
        } else if self.passes[t] < TRIES && self.passes.iter().enumerate().any(|(u, &n)| u != t && n > 0) {
            // a length new here says what IT costs, not that every pass got dearer; its first passes can only be too slow (kernels
            // still compiling, caches cold)
            let r = ms / self.scale;
            self.base[t] = if self.passes[t] == 0 { r } else { self.base[t].min(r) };
        } else {
            // one pass that waited for something else (the first after a long prompt: 250 ms) says little; a card that stays slow says it again
            let ms = ms.min(JUMP * self.scale * self.base[t]);
            self.scale += 0.2 * (ms / self.base[t] - self.scale);
            let w = if late { 0.5 } else { 0.1 };
            self.base[t] += w * (ms / self.scale - self.base[t]);
        }
        self.passes[t] += 1;
        // taken because it pays: soon again; tried though it does not: later
        self.wait[t] = if late { (2 * self.wait[t]).min(WAIT_MOST) } else { STALE };
        self.seen[t] = self.round;
    }

    /// A request is over. The next may be another kind of text: what this one taught counts for less, so copies that were bad here
    /// are tried again there.
    pub fn next_request(&mut self) {
        for v in self.right.iter_mut().chain(&mut self.tested) {
            *v *= 0.8;
        }
    }

    /// Of `drafted` copied tokens after a match of this length, the first `right` were what the model wrote.
    pub fn was(&mut self, matched: usize, drafted: usize, right: usize) {
        if drafted == 0 {
            return;
        }
        let c = class(matched);
        // those after the first wrong one were never tested
        self.right[c] = FADE * self.right[c] + right as f64;
        self.tested[c] = FADE * self.tested[c] + (right + (right < drafted) as usize) as f64;
    }
}

/// Drafts of the model's own draft layer: how far its word can be trusted, and whether asking it pays. Costs come from [`Price`] (the checking
/// passes) and from the drafts' own measured times.
pub struct Guess {
    /// tokens that were right, and what the layer had said they would be (faded)
    right: f64,
    said: f64,
    /// ms of one draft
    draft: f64,
    /// tokens and ms of the steps that asked (faded)
    tokens: f64,
    ms: f64,
    /// steps to go without asking, and how many the next time
    rest: u32,
    next_rest: u32,
}

/// Steps the first rest takes when asking does not pay; it doubles up to [`REST_MOST`].
const REST: u32 = 16;
const REST_MOST: u32 = 256;

impl Default for Guess {
    fn default() -> Self {
        Self::new()
    }
}

impl Guess {
    pub fn new() -> Self {
        Guess { right: 0.0, said: 0.0, draft: 0.0, tokens: 0.0, ms: 0.0, rest: 0, next_rest: REST }
    }

    /// What a probability the layer gives is worth, from what became of the ones before.
    fn trust(&self) -> f64 {
        ((self.right + 8.0) / (self.said + 8.0)).min(1.25)
    }

    /// Ask for a draft in this step? Not while the price of a plain pass is old: everything is weighed against it.
    pub fn ask(&mut self, price: &Price) -> bool {
        if price.round - price.seen[1] >= STALE {
            return false;
        }
        if self.rest > 0 {
            self.rest -= 1;
            return false;
        }
        true
    }

    /// Tokens a millisecond with the first `k` of `said` checked, `drafts` having been made.
    fn rate(&self, price: &Price, said: &[f32], k: usize, drafts: usize) -> f64 {
        let t = self.trust();
        let mut all = 1.0;
        let e: f64 = 1.0 + said[..k].iter().map(|&p| { all *= (p as f64 * t).min(1.0); all }).sum::<f64>();
        e / (price.ms(k + 1) + drafts as f64 * self.draft)
    }

    /// How many of the drafts to check: `said` is the probability the layer gave each, in order.
    pub fn check(&self, price: &Price, said: &[f32]) -> usize {
        (0..=said.len().min(MOST - 1)).map(|k| (k, self.rate(price, said, k, said.len()))).fold((0, 0.0), |b, r| if r.1 > b.1 { r } else { b }).0
    }

    /// Is one more draft worth its time? The next one is taken to be as likely as the last.
    pub fn more(&self, price: &Price, said: &[f32]) -> bool {
        let Some(&p) = said.last() else { return true };
        let n = said.len();
        if n + 1 >= MOST {
            return false;
        }
        let next = [said, &[p]].concat();
        self.rate(price, &next, n + 1, n + 1) > self.rate(price, said, self.check(price, said), n)
    }

    /// A step that asked: the drafts made took `draft_ms`, the first `checked` of `said` were checked and `right` of them were right; the
    /// whole step took `ms`.
    pub fn was(&mut self, price: &Price, said: &[f32], draft_ms: f64, checked: usize, right: usize, ms: f64) {
        if !said.is_empty() {
            let d = draft_ms / said.len() as f64;
            self.draft = if self.draft == 0.0 { d } else { self.draft + 0.1 * (d - self.draft) };
        }
        // those after the first wrong one were never tested
        let tested = checked.min(right + 1);
        self.right = FADE * self.right + right as f64;
        self.said = FADE * self.said + said[..tested].iter().map(|&p| p as f64).sum::<f64>();
        self.tokens = FADE * self.tokens + 1.0 + right as f64;
        self.ms = FADE * self.ms + ms;
        // enough steps seen: does asking pay at all with this text?
        if self.ms > 24.0 * price.ms(1) {
            if self.tokens / self.ms < 1.0 / price.ms(1) {
                self.rest = self.next_rest;
                self.next_rest = (2 * self.next_rest).min(REST_MOST);
                (self.tokens, self.ms) = (0.0, 0.0);
            } else {
                self.next_rest = REST;
            }
        }
    }

    /// A request is over: the next may be another kind of text.
    pub fn next_request(&mut self) {
        (self.right, self.said) = (0.5 * self.right, 0.5 * self.said);
        (self.tokens, self.ms, self.rest, self.next_rest) = (0.0, 0.0, 0, REST);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_newest_longest_place_wins_and_a_cut_text_is_forgotten() {
        let mut c = Copied::new();
        c.sync(&[1, 2, 3, 9, 5, 1, 2, 3, 7, 8, 1, 2], Some(3));
        assert_eq!(c.find(4), Some((&[7, 8, 1, 2][..], 3)));
        // eight before it match at the older place: the longer run is asked first
        let old: Vec<u32> = (20..30).collect();
        let mut s = [&old[..], &[40, 41], &[27, 28, 29, 50], &old[..9]].concat();
        c.sync(&s, Some(29));
        assert_eq!(c.find(2), Some((&[40, 41][..], 10)));
        // taken back to the start: only what is still there is proposed
        s.truncate(4);
        c.sync(&s, Some(27));
        assert_eq!(c.find(4), None);
        // and pushing gives the same as a sync
        let (mut a, mut b) = (Copied::new(), Copied::new());
        let t = [1, 2, 3, 4, 1, 2, 3];
        t.iter().for_each(|&x| a.push(x));
        b.sync(&t[..6], Some(3));
        assert_eq!((a.find(3), a.find(3).unwrap().0), (b.find(3), &[4, 1, 2][..]));
    }

    #[test]
    fn copies_are_checked_where_they_pay_and_left_where_they_do_not() {
        // cheap rows, copies always right: the whole draft
        let mut p = Price::new(0.35, 0.03);
        assert_eq!(p.drafts(7, 64, None), 0);
        for _ in 0..40 {
            let k = p.drafts(7, 20, None);
            p.took(1, 20.0);
            p.took(k + 1, 20.0 * (1.0 + 0.15 * k as f64));
            p.was(20, k, k);
        }
        assert_eq!(p.drafts(7, 20, None), 7);
        // never right: soon none
        for _ in 0..40 {
            let k = p.drafts(7, 3, None);
            p.took(k + 1, 20.0 * (1.0 + 0.15 * k as f64));
            p.was(3, k, 0);
        }
        assert_eq!(p.drafts(7, 3, None), 0);
        // and in another request they get a new chance
        (0..8).for_each(|_| p.next_request());
        assert!(p.drafts(7, 3, None) > 0);
        // rows as dear as passes: nothing pays, however sure
        let mut p = Price::new(0.35, 0.03);
        let mut tries = 0;
        for _ in 0..2000 {
            let k = p.drafts(7, 64, None);
            p.took(k + 1, 20.0 * (1.0 + 1.1 * k as f64));
            if k > 0 {
                p.was(64, k, k);
                tries += 1;
            }
        }
        assert!(tries <= 10, "{tries} dear passes");
    }

    /// Passes of 1 to 4 tokens as measured on a T10 and a P100 (2026-12-27).
    fn pair() -> Price {
        let mut p = Price::new(0.35, 0.03);
        for _ in 0..4 {
            for (t, ms) in [(1, 17.8), (2, 23.3), (3, 28.3), (4, 35.0)] {
                p.took(t, ms);
            }
        }
        p
    }

    #[test]
    fn a_likely_draft_is_checked_and_an_unlikely_one_is_not() {
        let (p, mut g) = (pair(), Guess::new());
        g.was(&p, &[0.9], 2.5, 1, 1, 25.8);
        assert_eq!(g.check(&p, &[0.9]), 1);
        assert_eq!(g.check(&p, &[0.1]), 0);
        assert_eq!(g.check(&p, &[0.95, 0.95, 0.05]), 2);
        assert!(g.more(&p, &[0.95]) && !g.more(&p, &[0.3]));
    }

    #[test]
    fn a_layer_that_promises_too_much_is_believed_less() {
        let (p, mut g) = (pair(), Guess::new());
        assert_eq!(g.check(&p, &[0.5]), 1);
        for _ in 0..60 {
            g.was(&p, &[0.5], 2.5, 1, 0, 25.8);
        }
        assert_eq!(g.check(&p, &[0.5]), 0);
    }

    /// As on the pair, 2026-12-27: the pass after a prompt of 4,222 tokens waited for the prompt's work and took 250 ms. Three out of four requests
    /// after it were written with passes thought to take 66 ms, and nothing was copied any more.
    #[test]
    fn one_slow_pass_does_not_spoil_the_price_of_the_rest() {
        let ms = [0.0, 17.8, 23.3, 28.3, 35.0];
        let (mut p, mut g) = (Price::new(0.35, 0.03), Guess::new());
        for (t, ms) in [(1, 21.8), (2, 24.5), (3, 29.4), (4, 36.0)] {
            p.took(t, ms);
        }
        (0..3).for_each(|_| p.took(1, ms[1]));
        p.took(1, 250.0);
        let mut plain = 0;
        for _ in 0..150 {
            let k = if g.ask(&p) {
                let k = g.check(&p, &[0.8]);
                g.was(&p, &[0.8], 2.9, k, k, ms[k + 1] + 2.9);
                k
            } else {
                0
            };
            plain += (k == 0) as u32;
            p.took(k + 1, ms[k + 1]);
        }
        assert!((p.ms(1) - 17.8).abs() < 2.0, "a pass of one: {}", p.ms(1));
        assert!((p.ms(2) - 23.3).abs() < 2.0, "a pass of two: {}", p.ms(2));
        assert!((1..15).contains(&plain), "{plain} plain passes");
        assert!(p.drafts(3, 64, None) > 0, "copies are checked again");
    }

    /// A card that really got slower is believed, only not at once.
    #[test]
    fn a_card_that_stays_slow_is_believed() {
        let mut p = pair();
        (0..40).for_each(|_| p.took(1, 40.0));
        assert!((p.ms(1) - 40.0).abs() < 4.0, "{}", p.ms(1));
    }

    #[test]
    fn asking_rests_where_it_does_not_pay_and_comes_back() {
        let (p, mut g) = (pair(), Guess::new());
        let mut asked = 0;
        for _ in 0..400 {
            if g.ask(&p) {
                asked += 1;
                g.was(&p, &[0.1], 2.5, 0, 0, 20.3);
            }
        }
        assert!((40..200).contains(&asked), "asked {asked} of 400");
        // text it knows: asked every time
        g.next_request();
        for _ in 0..400 {
            assert!(g.ask(&p));
            g.was(&p, &[0.9], 2.5, 1, 1, 25.8);
        }
    }
}

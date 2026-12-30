//! Conversations kept in host memory besides the one whose state is on the card, so that somebody else's request in between (another
//! chat, a health check of 30 tokens) does not cost a long conversation its whole prompt again. What is kept is checkpoints
//! (`Decoder::Checkpoint`) with the tokens they cover. Only decoders whose checkpoint is the whole state take part
//! (`Decoder::whole_checkpoints`): the others can go back in the conversation on the card, not to another one.
//!
//! This file knows nothing about models or cards: it finds the best kept state for a prompt and keeps the total under a budget. The
//! checkpoints are shared (`Rc`): the conversation on the card and a kept one that began the same way (one system prompt, two chats)
//! hold the same state once. It is the tier between the card and the saved reads on disk (`saved.rs`).

use std::collections::HashMap;
use std::rc::Rc;

/// Prompts shorter than this are read again: a state costs about as much to keep and to put back as they do.
pub const MIN_KEEP: usize = 64;
/// Two prompts that share at least this many tokens get a state kept where they part (a system prompt, a document).
pub const MIN_SHARED: usize = 256;

pub type Checkpoints<C> = Vec<(usize, Rc<C>)>;

/// How many tokens more than what is there already a state after `at` tokens must cover to be put back. Putting back takes about 0.03 ms a
/// token it covers (41 kB of cells) and 20 ms for the rest of the state, reading 5 ms a token (qwen4exp on an MI25).
pub fn min_gain(at: usize) -> usize {
    16 + at / 128
}

/// A conversation that is not on the card.
pub struct Kept<C> {
    /// its tokens, prompt and answer
    pub toks: Vec<u32>,
    /// how many of them were its last prompt
    pub asked: usize,
    /// states of it, positions ascending
    pub cps: Checkpoints<C>,
}

/// Is `prompt`, which begins with the first `shared` tokens of a conversation whose last prompt had `asked`, that conversation's next turn?
/// The end of a prompt (the answer's header, a closed reasoning block) is often not repeated in the next turn's history: `tail` tokens.
pub fn next_turn(shared: usize, asked: usize, tail: usize) -> bool {
    shared + tail + 1 >= asked
}

/// The kept conversations, the one used longest ago first.
pub struct Shelf<C> {
    items: Vec<Kept<C>>,
}

/// A kept state that is a start of a prompt.
#[derive(Debug, PartialEq, Clone, Copy)]
pub struct Found {
    item: usize,
    cp: usize,
    /// tokens it covers
    pub at: usize,
}

impl<C> Default for Shelf<C> {
    fn default() -> Self {
        Shelf { items: Vec::new() }
    }
}

impl<C> Shelf<C> {
    pub fn len(&self) -> usize {
        self.items.len()
    }

    /// The state that covers most of `prompt` (at least one token must still run), when that is worth it with `have` tokens covered already
    /// ([`min_gain`]); and how many tokens the prompt shares with the kept conversation most like it.
    pub fn find(&self, prompt: &[u32], have: usize) -> (Option<Found>, usize) {
        let mut best: Option<Found> = None;
        let mut most = 0;
        for (item, k) in self.items.iter().enumerate() {
            let shared = lb_lfm2::prefix::common_prefix(&k.toks, prompt);
            most = most.max(shared);
            let limit = shared.min(prompt.len().saturating_sub(1));
            if let Some(cp) = k.cps.iter().rposition(|(p, _)| *p <= limit && *p >= have + min_gain(*p)) {
                let at = k.cps[cp].0;
                if best.is_none_or(|b| at >= b.at) {
                    best = Some(Found { item, cp, at });
                }
            }
        }
        (best, most)
    }

    /// Take a found state for a prompt: the states up to it. The conversation leaves the shelf when the prompt is its next turn, else it
    /// stays, as the one used last.
    pub fn take(&mut self, f: Found, prompt: &[u32], tail: usize) -> Checkpoints<C> {
        let k = self.items.remove(f.item);
        let cps = k.cps[..=f.cp].to_vec();
        if !next_turn(lb_lfm2::prefix::common_prefix(&k.toks, prompt), k.asked, tail) {
            self.items.push(k);
        }
        cps
    }

    /// Keep a conversation. Of its states the first and the last two stay (the others are the ends of older turns), or all of them when they
    /// are `cheap`; an earlier turn of the same conversation that is still here goes.
    pub fn put(&mut self, cheap: bool, mut k: Kept<C>) {
        if k.cps.is_empty() {
            return;
        }
        if k.cps.len() > 3 && !cheap {
            k.cps.drain(1..k.cps.len() - 2);
        }
        self.items.retain(|o| !k.toks.starts_with(&o.toks[..o.asked.min(o.toks.len())]));
        self.items.push(k);
    }

    /// Let conversations go, the one used longest ago first, until everything kept here and the states `live` of the conversation on the
    /// card hold at most `budget` bytes. `pieces`: what a checkpoint holds, as (address, bytes); a piece two of them share counts once.
    /// Returns the bytes left.
    pub fn trim(&mut self, budget: usize, live: &[(usize, Rc<C>)], pieces: impl Fn(&C) -> Vec<(usize, usize)>) -> usize {
        let mut all: HashMap<usize, usize> = live.iter().flat_map(|(_, c)| pieces(c)).collect();
        let mut keep = self.items.len();
        // newest first: as many as fit
        for (n, k) in self.items.iter().rev().enumerate() {
            let more: HashMap<usize, usize> = k.cps.iter().flat_map(|(_, c)| pieces(c)).filter(|p| !all.contains_key(&p.0)).collect();
            if all.values().sum::<usize>() + more.values().sum::<usize>() > budget {
                keep = n;
                break;
            }
            all.extend(more);
        }
        self.items.drain(..self.items.len() - keep);
        all.values().sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A state: (its own address, its bytes) and those it shares.
    type P = Vec<(usize, usize)>;

    fn conv(base: u32, n: u32) -> Vec<u32> {
        (0..n).map(|i| base + i).collect()
    }

    fn kept(toks: Vec<u32>, asked: usize, cps: &[usize]) -> Kept<P> {
        let id = toks[0] as usize * 1000;
        let cps = cps.iter().map(|&p| (p, Rc::new(vec![(id + p, 100)]))).collect();
        Kept { toks, asked, cps }
    }

    #[test]
    fn a_health_check_in_between_costs_nothing() {
        let mut s = Shelf::default();
        let long = conv(1000, 2300);
        s.put(false, kept(long.clone(), 2200, &[2168, 2200]));
        // the next turn: the prompt without its last header, the answer written again a little differently
        let mut next = long[..2196].to_vec();
        next.extend(conv(90_000, 150));
        let (f, shared) = s.find(&next, 0);
        assert_eq!((f.unwrap().at, shared), (2168, 2196));
        let cps = s.take(f.unwrap(), &next, 32);
        assert_eq!(cps.iter().map(|c| c.0).collect::<Vec<_>>(), [2168]);
        assert_eq!(s.len(), 0, "the conversation is on the card again");
    }

    #[test]
    fn another_chat_with_the_same_beginning_leaves_the_first_one_kept() {
        let mut s = Shelf::default();
        let mut a = conv(1, 3000);
        a.extend(conv(50_000, 9000));
        s.put(false, kept(a.clone(), 11_900, &[3000, 11_868, 11_900]));
        let mut b = conv(1, 3000);
        b.extend(conv(70_000, 40));
        let (f, shared) = s.find(&b, 0);
        assert_eq!((f.unwrap().at, shared), (3000, 3000));
        assert_eq!(s.take(f.unwrap(), &b, 32).len(), 1);
        assert_eq!(s.len(), 1);
        // and the first one still finds all of its state
        assert_eq!(s.find(&a, 0).0.unwrap().at, 11_900);
    }

    #[test]
    fn a_state_must_leave_a_token_to_run_and_be_worth_it() {
        let mut s = Shelf::default();
        let a = conv(1, 500);
        s.put(false, kept(a.clone(), 500, &[468, 500]));
        assert_eq!(s.find(&a, 0).0.unwrap().at, 468);
        assert_eq!(s.find(&a, 468 - 19).0.unwrap().at, 468);
        assert_eq!(s.find(&a, 468 - 18).0, None);
        assert_eq!(s.find(&a, 468).0, None);
        assert_eq!(s.find(&conv(9_000, 500), 0), (None, 0));
        assert!(next_turn(468, 500, 32) && !next_turn(466, 500, 32));
    }

    #[test]
    fn a_later_turn_replaces_the_earlier_one_and_old_states_are_thinned() {
        let mut s = Shelf::default();
        let a = conv(1, 4000);
        s.put(false, kept(a[..1000].to_vec(), 900, &[868, 900]));
        s.put(false, kept(conv(20_000, 700), 600, &[600]));
        s.put(false, kept(a.clone(), 3900, &[256, 868, 900, 2000, 3868, 3900]));
        assert_eq!(s.len(), 2);
        assert_eq!(s.items[1].cps.iter().map(|c| c.0).collect::<Vec<_>>(), [256, 3868, 3900]);
        // cheap ones all stay: another question about the same text may part from it anywhere
        let mut s = Shelf::default();
        s.put(true, kept(a.clone(), 3900, &[256, 1000, 2000, 3868, 3900]));
        assert_eq!(s.find(&[&a[..2500], &[7; 40]].concat(), 0).0.unwrap().at, 2000);
    }

    #[test]
    fn the_budget_counts_shared_pieces_once_and_the_oldest_goes_first() {
        let mut s: Shelf<P> = Shelf::default();
        let state = |own: usize| Rc::new(vec![(own, 50), (7, 1000)]);
        for i in 0..4usize {
            s.put(false, Kept { toks: conv(10_000 * (i as u32 + 1), 200), asked: 200, cps: vec![(200, state(100 + i))] });
        }
        let live = vec![(150, state(99))];
        // the piece all five share counts once: 1000 + 5 x 50
        assert_eq!(s.trim(1250, &live, |c| c.clone()), 1250);
        assert_eq!(s.len(), 4);
        assert_eq!(s.trim(1160, &live, |c| c.clone()), 1150);
        assert_eq!(s.items.iter().map(|k| k.toks[0]).collect::<Vec<_>>(), [30_000, 40_000]);
        assert_eq!(s.trim(10, &live, |c| c.clone()), 1050);
        assert_eq!(s.len(), 0);
    }
}

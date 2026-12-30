//! Where to compute the experts of one layer that no card holds.
//!
//! There are up to three ways, and they can be used side by side:
//!
//! * **here**: this machine's processor computes them where they lie in its RAM;
//! * **copied**: the bus brings them to the card, which computes them (this keeps the processor busy too: it hands them over);
//! * **far**: another machine that holds them in its RAM computes them, at the same time as this one does its share ([`crate::far`]).
//!
//! An expert that is not in this machine's RAM costs a wait for the disk on top, unless the far machine computes it.
//!
//! None of these costs is known beforehand: each is timed when the model is loaded, with this model on this machine, and corrected by what is
//! seen while it answers. [`best`] only compares them. A cost is the time a visit takes ON AVERAGE, slow visits included: a far machine that
//! answers in 0.13 ms nine times of ten and in 8 ms the tenth time costs 0.9 ms, and that is what a token pays.

/// How the misses of one layer are shared out. What neither `far` nor `copy` names is computed here.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Split {
    pub far: usize,
    pub here: usize,
    pub copy: usize,
    /// what the layer waits for them, milliseconds
    pub ms: f64,
}

/// The milliseconds of each way for 0, 1, 2 ... experts of one size.
#[derive(Clone, Copy, Debug)]
pub struct Ways<'a> {
    pub here: &'a [f64],
    pub copy: &'a [f64],
    /// empty: no far machine (or it is away); shorter than the others: it holds only so many of these experts
    pub far: &'a [f64],
    /// of a far visit, the part this machine's processor is busy with
    pub send: f64,
    /// waiting for the disk, for each expert that is not in this machine's RAM
    pub disk: f64,
}

/// A second machine is only asked when it saves at least this share of the time: below that it is noise, and its answers can be late.
const WORTH: f64 = 0.03;

/// The cheapest way to share out `n` misses, of which `absent` are not in this machine's RAM. Of those the far machine takes as many as it can.
/// `copies`: false when nothing may be copied to the card for this layer. On a tie the way with fewer copies: they push other experts out.
pub fn best(w: &Ways<'_>, n: usize, absent: usize, copies: bool) -> Split {
    let mut own = Split { ms: f64::INFINITY, ..Split::default() };
    let mut with = own;
    for far in 0..=w.far.len().saturating_sub(1).min(n) {
        for copy in 0..=if copies { n - far } else { 0 } {
            let here = n - far - copy;
            let own_ms = w.here[here] + w.copy[copy] + absent.saturating_sub(far) as f64 * w.disk;
            let ms = if far == 0 { own_ms } else { w.far[far].max(w.send + own_ms) };
            let to = if far == 0 { &mut own } else { &mut with };
            if ms < to.ms {
                *to = Split { far, here, copy, ms };
            }
        }
    }
    if with.ms < own.ms * (1.0 - WORTH) { with } else { own }
}

/// For a batch of tokens, where one expert is wanted by several of them: how many of `n` experts the other machine takes, the first of the
/// caller's order. `far(f)` = its time for the first `f` (at least 1), `own(f)` = this machine's for the rest; both work at the same time.
pub fn share(n: usize, far: impl Fn(usize) -> f64, own: impl Fn(usize) -> f64) -> usize {
    let alone = own(0);
    let (f, ms) = (1..=n).map(|f| (f, far(f).max(own(f)))).min_by(|a, b| a.1.total_cmp(&b.1)).unwrap_or((0, f64::INFINITY));
    if ms < alone * (1.0 - WORTH) { f } else { 0 }
}

/// A cost for 0..=k experts as timed at load, from `visits[j]` = the times of visits of `j` experts: what a visit of that size usually takes,
/// plus what all visits together were slower than usual, on average. (The slow ones are rare and come at any size: with 40 visits a size, the
/// mean of one size alone says more about luck.)
pub fn typical(visits: &[Vec<f64>]) -> Vec<f64> {
    let mid: Vec<f64> = visits.iter().map(|v| { let mut v = v.clone(); v.sort_by(f64::total_cmp); v.get(v.len() / 2).copied().unwrap_or(0.0) }).collect();
    let (n, over) = visits.iter().zip(&mid).fold((0usize, 0.0), |(n, s), (v, m)| (n + v.len(), s + v.iter().map(|t| t - m).sum::<f64>()));
    let extra = (over / n.max(1) as f64).max(0.0);
    let mut out: Vec<f64> = mid.iter().enumerate().map(|(j, m)| if j == 0 { 0.0 } else { m + extra }).collect();
    // fewer experts never take longer
    for j in (1..out.len().saturating_sub(1)).rev() {
        out[j] = out[j].min(out[j + 1]);
    }
    out
}

/// How much longer a way takes while answering than when it was timed at load: a running mean that forgets, so that a way that was given up is
/// tried again.
#[derive(Clone, Copy, Debug)]
pub struct Live(f64);

impl Default for Live {
    fn default() -> Self {
        Live(1.0)
    }
}

impl Live {
    pub fn factor(&self) -> f64 {
        self.0
    }
    /// A visit took `ratio` times as long as timed. The rare slow ones count in full (they are part of what the way costs), but one of them
    /// alone never settles it. `exact`: false when it took AT MOST that long.
    pub fn took(&mut self, ratio: f64, exact: bool) {
        if exact || ratio < self.0 {
            self.0 += (ratio.min(64.0) - self.0) / 64.0;
        }
    }
    /// A token went by without this way being used.
    pub fn idle(&mut self) {
        self.0 = 1.0 + (self.0 - 1.0) * 0.998;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(first: f64, next: f64) -> Vec<f64> {
        (0..=8).map(|j| if j == 0 { 0.0 } else { first + next * (j - 1) as f64 }).collect()
    }

    fn split(w: &Ways<'_>, n: usize, absent: usize) -> (usize, usize, usize) {
        let s = best(w, n, absent, true);
        assert_eq!(s.far + s.here + s.copy, n);
        (s.far, s.here, s.copy)
    }

    #[test]
    fn two_machines_of_the_same_speed_do_half_each() {
        let (here, copy, far) = (line(0.14, 0.1), line(0.5, 0.5), line(0.14, 0.1));
        let w = Ways { here: &here, copy: &copy, far: &far, send: 0.01, disk: 0.0 };
        assert_eq!(split(&w, 8, 0), (4, 4, 0));
        assert_eq!(split(&w, 1, 0), (0, 1, 0), "one expert cannot be shared, and here it costs no visit");
        assert_eq!(split(&Ways { far: &[], ..w }, 8, 0), (0, 8, 0), "the far machine is away");
        assert!(best(&w, 8, 0, true).ms < 0.6 * here[8]);
    }

    #[test]
    fn a_far_machine_that_is_slow_now_and_then_is_left_alone_unless_the_disk_is_slower_still() {
        let here = line(0.14, 0.1);
        let copy = line(0.5, 0.5);
        // usually 0.13 ms, one visit in ten 8 ms
        let far = typical(&(0..=8).map(|j| (0..40).map(|i| 0.13 + 0.1 * (j as f64 - 1.0).max(0.0) + if i % 10 == 3 { 7.87 } else { 0.0 }).collect()).collect::<Vec<_>>());
        assert!((far[1] - 0.917).abs() < 0.01, "{far:?}");
        let w = Ways { here: &here, copy: &copy, far: &far, send: 0.01, disk: 1.1 };
        assert_eq!(split(&w, 4, 0), (0, 4, 0));
        assert_eq!(split(&w, 4, 2), (2, 2, 0), "the two that are not in RAM go to the other machine");
        assert_eq!(split(&w, 1, 1), (1, 0, 0));
    }

    #[test]
    fn a_fast_bus_keeps_the_copies_and_no_copy_is_made_where_none_may_be() {
        let (here, copy, far) = (line(0.36, 0.2), line(0.11, 0.1), line(0.2, 0.1));
        let w = Ways { here: &here, copy: &copy, far: &far, send: 0.01, disk: 0.0 };
        assert_eq!(split(&w, 1, 0), (0, 0, 1));
        let s = best(&w, 6, 0, true);
        assert!(s.far > 0 && s.copy > 0 && s.here == 0, "the card and the other machine side by side: {s:?}");
        let s = best(&w, 3, 0, false);
        assert_eq!((s.copy, s.far + s.here), (0, 3));
        assert!(s.far >= 2, "{s:?}");
    }

    #[test]
    fn a_gain_too_small_to_tell_from_noise_asks_nobody() {
        let (here, copy) = (line(0.2, 0.2), line(9.0, 9.0));
        let far = vec![0.0, 0.196, 9.0];
        let w = Ways { here: &here[..3], copy: &copy[..3], far: &far, send: 0.0, disk: 0.0 };
        assert_eq!(split(&w, 1, 0), (0, 1, 0));
        assert_eq!(split(&w, 2, 0), (1, 1, 0));
    }

    #[test]
    fn a_batch_is_shared_by_what_its_experts_are_used() {
        let uses = [1usize, 1, 2, 4, 8, 16];
        let sum = |v: &[usize]| v.iter().sum::<usize>() as f64;
        let f = share(6, |f| 0.2 + 0.1 * sum(&uses[..f]), |f| 0.1 * sum(&uses[f..]));
        assert_eq!(f, 5, "16 uses each");
        assert_eq!(share(6, |f| 9.0 + 0.1 * sum(&uses[..f]), |f| 0.1 * sum(&uses[f..])), 0, "a far machine that takes 9 ms to answer");
        assert_eq!(share(0, |_| 0.0, |_| 1.0), 0);
    }

    #[test]
    fn a_way_that_got_slow_is_dropped_and_tried_again() {
        let mut l = Live::default();
        (0..400).for_each(|i| l.took(if i % 10 == 0 { 30.0 } else { 1.0 }, true));
        assert!((2.5..6.0).contains(&l.factor()), "the mean, not the usual: {}", l.factor());
        let was = l.factor();
        l.took(50.0, false);
        assert_eq!(l.factor(), was, "at most 50 times as long says nothing");
        l.took(1.0, false);
        assert!(l.factor() < was);
        (0..2000).for_each(|_| l.idle());
        assert!(l.factor() < 1.1);
    }
}

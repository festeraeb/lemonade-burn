//! Settings learned on this machine: a trial that compares two values while the engine answers, and the file its verdicts go to.
//!
//! Order of precedence: environment > learned here > card profile > code default. Only settings that leave the text as it is may be
//! tried ([`LIVE`]). A trial alternates the value in use (A) and the other one (B) in short blocks, A B B A, inside whatever is
//! being answered: the same text, context and neighbours are on both sides, and a drift in speed cancels. B is taken when it is surely
//! faster by [`GAIN`], dropped as soon as that is out of reach, and A stays when nothing is sure after [`MOST`] rounds.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

/// B must be this much faster to be taken.
pub const GAIN: f64 = 0.03;
/// Rounds (A B B A) before a verdict, and at most.
const LEAST: usize = 8;
const MOST_ROUNDS: usize = 48;
/// Passes in a block, and how many at its start are not counted (work queued under the other value).
const BLOCK: usize = 12;
const SETTLE: usize = 2;

/// The settings a running engine may try by itself, with the values worth trying. They change where and when a pass does its work, never
/// what it computes. The engine names those that fit the card and the load.
pub const LIVE: &[(&str, &[&str])] = &[
    // layers the host lets a batched pass run ahead before it waits for the card; 40 is as deep as the model: no wait inside a pass.
    // CUDA only: a long chain without a wait hangs a graphics job on Vega
    ("LB_Q4_BATCH_PIPE", &["40", "6"]),
    // send the queued launches to the card at every step of a layer instead of when the queue is full
    ("LB_Q4_FLUSH", &["0", "1"]),
    // experts that may change places on the card a token
    ("LB_Q4_SWAPS", &["0", "2", "8"]),
];

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Verdict {
    Open,
    /// B is faster: mean gain and its lower bound
    Take { gain: f64, low: f64 },
    Keep { gain: f64 },
}

/// One comparison.
#[derive(Debug, Default)]
pub struct Trial {
    pass: usize,
    /// ms and expected ms of the four blocks of this round
    part: [(f64, f64); 4],
    /// per round: ln(time of B / time of A)
    rounds: Vec<f64>,
}

impl Trial {
    /// Whether the next pass runs with B.
    pub fn on_b(&self) -> bool {
        matches!(self.pass / BLOCK, 1 | 2)
    }

    /// The pass took `ms`; `expected` is what a pass of its length usually takes (any unit), so passes of several lengths compare.
    pub fn took(&mut self, ms: f64, expected: f64) -> Verdict {
        let block = self.pass / BLOCK;
        if self.pass % BLOCK >= SETTLE {
            self.part[block].0 += ms;
            self.part[block].1 += expected;
        }
        self.pass += 1;
        if self.pass < 4 * BLOCK {
            return Verdict::Open;
        }
        let r = |i: usize| (self.part[i].0 / self.part[i].1.max(1e-9)).max(1e-9).ln();
        self.rounds.push((r(1) + r(2) - r(0) - r(3)) / 2.0);
        (self.pass, self.part) = (0, Default::default());
        self.verdict()
    }

    /// An answer ended: what is half measured is dropped, the rounds stay.
    pub fn pause(&mut self) {
        (self.pass, self.part) = (0, Default::default());
    }

    fn verdict(&self) -> Verdict {
        // the median of the rounds is the gain and their order gives its bounds: one round beside a neighbour's burst moves nothing
        let n = self.rounds.len();
        if n < LEAST {
            return Verdict::Open;
        }
        let mut v = self.rounds.clone();
        v.sort_by(f64::total_cmp);
        let gain = |x: f64| (-x).exp() - 1.0;
        // sign-test bounds of the median, 2.33 standard deviations: the trial is looked at after every round
        let cut = (n as f64 / 2.0 - 2.33 * (n as f64).sqrt() / 2.0).floor().max(0.0) as usize;
        let (low, mid, high) = (gain(v[n - 1 - cut]), gain((v[(n - 1) / 2] + v[n / 2]) / 2.0), gain(v[cut]));
        if low > 0.0 && mid >= GAIN {
            Verdict::Take { gain: mid, low }
        } else if high < GAIN || n >= MOST_ROUNDS {
            Verdict::Keep { gain: mid }
        } else {
            Verdict::Open
        }
    }
}

/// What a verdict holds for: anything else that changes makes a new entry, never a wrong one.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Place {
    pub model: String,
    pub card: String,
    pub engine: String,
    /// context, expert budget and what else shapes a pass
    pub layout: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Entry {
    pub place: Place,
    pub knob: String,
    /// the value in use after the trial, the one it was compared with, and the measured gain of the second over the first
    pub value: String,
    pub against: String,
    pub gain: f64,
    pub unix: u64,
}

/// The verdicts of this machine, one JSON file.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Learned {
    pub entries: Vec<Entry>,
}

impl Learned {
    /// A missing file is an empty store; a damaged one is reported and not used.
    pub fn read(path: &Path) -> Result<Self, String> {
        match std::fs::read(path) {
            Ok(b) => serde_json::from_slice(&b).map_err(|e| format!("{}: {e}", path.display())),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(e) => Err(format!("{}: {e}", path.display())),
        }
    }

    pub fn write(&self, path: &Path) -> std::io::Result<()> {
        let tmp = path.with_extension("tmp");
        let f = std::fs::File::create(&tmp)?;
        serde_json::to_writer_pretty(&f, self)?;
        f.sync_all()?;
        std::fs::rename(&tmp, path)
    }

    /// The values in use at this place, from the newest verdicts.
    pub fn at(&self, place: &Place) -> BTreeMap<&str, &str> {
        self.entries.iter().filter(|e| &e.place == place).map(|e| (e.knob.as_str(), e.value.as_str())).collect()
    }

    pub fn tried(&self, place: &Place, knob: &str, value: &str) -> bool {
        self.entries.iter().any(|e| &e.place == place && e.knob == knob && (e.value == value || e.against == value))
    }

    /// The next comparison nobody has made here: a live knob the environment does not set, and a value of it not tried yet.
    pub fn next(&self, place: &Place, knobs: &[&str], now: &dyn Fn(&str) -> Option<String>, env: &dyn Fn(&str) -> Option<String>) -> Option<(&'static str, &'static str)> {
        LIVE.iter()
            .filter(|(k, _)| knobs.contains(k) && env(k).is_none())
            .flat_map(|(k, vs)| vs.iter().map(move |v| (*k, *v)))
            .find(|(k, v)| now(k).is_some_and(|n| n != *v) && !self.tried(place, k, v))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Passes of 20 ms with noise, a slow drift and now and then a burst; B takes `b` times as long.
    fn run(b: f64) -> (Verdict, usize) {
        let mut t = Trial::default();
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        for i in 0..MOST_ROUNDS * 4 * BLOCK {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let noise = 1.0 + 0.2 * ((x >> 40) as f64 / 16777216.0 - 0.5);
            let burst = if x % 97 == 0 { 3.0 } else { 1.0 };
            let long = if x % 3 == 0 { 1.45 } else { 1.0 };
            let ms = 20.0 * long * noise * burst * (1.0 + i as f64 * 1e-4) * if t.on_b() { b } else { 1.0 };
            let v = t.took(ms, long);
            if v != Verdict::Open {
                return (v, t.rounds.len());
            }
        }
        panic!("no verdict");
    }

    #[test]
    fn a_faster_value_is_taken_and_the_same_or_a_slower_one_is_not() {
        let (v, n) = run(0.85);
        assert!(matches!(v, Verdict::Take { gain, low } if (0.10..0.26).contains(&gain) && low > 0.0) && n <= 20, "{v:?} after {n}");
        for b in [1.0, 1.02, 1.2] {
            let (v, n) = run(b);
            assert!(matches!(v, Verdict::Keep { .. }), "{b}: {v:?} after {n}");
        }
        assert!(run(1.2).1 <= 12);
    }

    #[test]
    fn verdicts_hold_for_their_place_only_and_each_value_is_tried_once() {
        let place = |m: &str| Place { model: m.into(), card: "cuda sm_60".into(), engine: "e1".into(), layout: "ctx 16384".into() };
        let mut l = Learned::default();
        let now = |k: &str| Some(if k == "LB_Q4_BATCH_PIPE" { "2" } else { "4" }.to_string());
        let none = |_: &str| None;
        let ks = ["LB_Q4_BATCH_PIPE"];
        assert_eq!(l.next(&place("a"), &ks, &now, &none), Some(("LB_Q4_BATCH_PIPE", "40")));
        l.entries.push(Entry { place: place("a"), knob: ks[0].into(), value: "40".into(), against: "2".into(), gain: 0.1, unix: 0 });
        assert_eq!(l.at(&place("a")).get(ks[0]), Some(&"40"));
        assert!(l.at(&place("b")).is_empty());
        assert_eq!(l.next(&place("a"), &ks, &now, &none), Some(("LB_Q4_BATCH_PIPE", "6")));
        // what the environment sets is never tried
        assert_eq!(l.next(&place("b"), &ks, &now, &|_| Some("1".into())), None);
        let f = std::env::temp_dir().join(format!("lb-learned-{}.json", std::process::id()));
        assert!(Learned::read(&f).unwrap().entries.is_empty());
        l.write(&f).unwrap();
        assert_eq!(Learned::read(&f).unwrap().entries.len(), 1);
        std::fs::write(&f, "{").unwrap();
        assert!(Learned::read(&f).is_err());
        std::fs::remove_file(&f).unwrap();
    }
}

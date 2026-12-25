//! The measured miss: what to do with a routed expert that is not on the card (`LB_Q4_LANE`: not set = decide by the timing, 1 = always, 0 = never).
//!
//! At load the engine times, on this machine and for each expert size of the file, (a) computing 1..=k experts on the CPU and (b) copying
//! 1..=k experts to the card. From these it takes, for every number of misses in a layer, the cheapest split between the two; it ranks the
//! experts it starts with by milliseconds saved per byte of card memory; and it swaps an expert in while answering only when the use it has
//! had lately pays for the copy. Nothing here is a constant of one machine.

use lb_expert_host::spin::{swiglu_batch_any, swiglu_jobs, SpinPool};
use lb_gguf::QuantMat;
use std::time::{Duration, Instant};

/// Swaps a token: what a swap must gain is the limit, not a count.
const NO_LIMIT: usize = 1 << 20;

/// Milliseconds for 0..=k experts of one size, and how many of `n` misses go to the CPU.
#[derive(Clone, Debug)]
pub struct Costs {
    pub stride: usize,
    pub cpu_ms: Vec<f64>,
    pub copy_ms: Vec<f64>,
    pub to_cpu: Vec<usize>,
}

/// The number of `n` misses to compute on the CPU: the cheapest `cpu[j] + copy[n - j]`; on a tie the CPU, which leaves the cache alone.
pub fn best_split(cpu_ms: &[f64], copy_ms: &[f64], n: usize) -> usize {
    (0..=n).rev().min_by(|&a, &b| (cpu_ms[a] + copy_ms[n - a]).total_cmp(&(cpu_ms[b] + copy_ms[n - b]))).unwrap_or(0)
}

impl Costs {
    pub fn new(stride: usize, cpu_ms: Vec<f64>, copy_ms: Vec<f64>) -> Self {
        let k = cpu_ms.len() - 1;
        let to_cpu = (0..=k).map(|n| best_split(&cpu_ms, &copy_ms, n)).collect();
        Costs { stride, cpu_ms, copy_ms, to_cpu }
    }
    /// The costs with the CPU `live` times as slow as when it was timed at load.
    pub fn at(&self, live: f64) -> Costs {
        Costs::new(self.stride, self.cpu_ms.iter().map(|v| v * live).collect(), self.copy_ms.clone())
    }
    /// what one use of an expert costs when it is not on the card
    pub fn miss_ms(&self) -> f64 {
        self.cpu_ms[1].min(self.copy_ms[1])
    }
    /// uses an expert must be ahead of the one it replaces before copying it in pays
    pub fn margin(&self) -> f32 {
        (self.copy_ms[1] / self.miss_ms().max(1e-6)) as f32
    }
    /// how often a guess must be right for loading it early to pay: a copy takes this share of what a miss costs (never under 1 in 4: a
    /// wrong guess also pushes an expert off the card)
    pub fn guess_pays(&self) -> f64 {
        (0.5 * self.copy_ms[1] / self.miss_ms().max(1e-6)).max(0.25)
    }
    /// uses in one batch from which copying an expert is cheaper than computing every use on the CPU (many at a time, both sides)
    pub fn copy_from(&self) -> usize {
        let k = self.cpu_ms.len() - 1;
        (self.copy_ms[k] / self.cpu_ms[k].max(1e-9)).ceil().max(1.0) as usize
    }
}

pub struct Lane {
    pub pool: SpinPool,
    /// the costs in use: as timed at load, the CPU side corrected by what it takes while answering
    pub costs: Vec<Costs>,
    timed: Vec<Costs>,
    /// how many times as long as at load the CPU takes while answering (it shares its cores with the driver, the server and other
    /// programs then). Drifts back to 1, so a CPU that was given up on is tried again.
    pub live: f64,
    /// results of the last [`Lane::compute`]
    pub out: Vec<Vec<f32>>,
    /// tokens in which a use loses half its weight
    pub half: usize,
    /// swaps allowed a token
    pub swaps: usize,
    pub tokens: u64,
    pub swapped_now: usize,
    /// how often the uses are halved before the pass that began last
    pub fades: u32,
    /// layers a later layer's routing is asked early (`LB_Q4_AHEAD`, 0 = never)
    pub ahead: usize,
    /// the later layer's stream mixer too, not only its router: better guesses, more work for the card (`LB_Q4_AHEAD_MIXER=1`)
    pub ahead_mixer: bool,
    /// early copies on a device stream of their own (`LB_Q4_AHEAD_SIDE=1`)
    pub ahead_side: bool,
    /// load a guess when its rank was right at least this often (`LB_Q4_AHEAD_P`, else from the measured costs)
    pub ahead_p: Option<f64>,
    /// by rank of the guess: how many were not on the card, and how many of those their layer then used
    pub guess: Vec<(u64, u64)>,
    pub n_early: u64,
    pub early_s: f64,
    pub n_cpu: u64,
    pub n_copy: u64,
    pub n_swap: u64,
    pub cpu_s: f64,
    pub swap_s: f64,
}

type Expert<'a> = (QuantMat<'a>, QuantMat<'a>, QuantMat<'a>);

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// Median milliseconds to compute `j` experts, each repeat on experts not used before (their bytes come from RAM, as a miss's do).
fn time_cpu<'a>(pool: &SpinPool, j: usize, next: &mut usize, n_expert: usize, expert: &dyn Fn(usize) -> Expert<'a>, x: &[f32]) -> f64 {
    let mut out = vec![Vec::new(); j];
    median(
        (0..25)
            .map(|_| {
                let mats: Vec<Expert<'a>> = (0..j).map(|i| expert((*next + i) % n_expert)).collect();
                *next += j;
                let t = Instant::now();
                swiglu_batch_any(pool, &mats, x, &mut out);
                t.elapsed().as_secs_f64() * 1e3
            })
            .collect(),
    )
}

impl Lane {
    /// Pick the thread count (`LB_Q4_CPU_THREADS`, else the fewest threads within 5 % of the fastest) and time the CPU side.
    /// `classes`: one (expert bytes, expert getter) per size; `copy(j)` copies `j` experts of that size to the card and waits.
    pub fn measure<'a>(k: usize, n_expert: usize, n_embd: usize, classes: &[(usize, &dyn Fn(usize) -> Expert<'a>)], copy: &dyn Fn(usize, usize) -> f64) -> Self {
        let env = |n: &str| std::env::var(n).ok().and_then(|v| v.parse::<usize>().ok());
        let x: Vec<f32> = (0..n_embd).map(|i| ((i * 7919) % 1000) as f32 / 1000.0 - 0.5).collect();
        // read the experts used below once: the timing is of RAM, not of the disk
        for (_, e) in classes {
            use rayon::prelude::*;
            let all: Vec<&'a [u8]> = (0..n_expert).flat_map(|i| { let (g, u, d) = e(i); [g.bytes, u.bytes, d.bytes] }).collect();
            std::hint::black_box(all.par_iter().map(|b| b.iter().step_by(4096).map(|&v| v as u64).sum::<u64>()).sum::<u64>());
        }
        let allowed = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
        let mk = |t: usize| SpinPool::new(t, Duration::from_millis(5));
        let mut next = 0usize;
        let threads = env("LB_Q4_CPU_THREADS").unwrap_or_else(|| {
            let tried: Vec<(usize, f64)> = [2usize, 4, 6, 8, 12, 16, 20, 24, 32].iter().filter(|&&t| t <= allowed).map(|&t| (t, time_cpu(&mk(t), 3.min(k), &mut next, n_expert, classes[0].1, &x))).collect();
            let best = tried.iter().map(|t| t.1).fold(f64::INFINITY, f64::min);
            eprintln!("measured: 3 experts on the CPU by threads: {}", tried.iter().map(|(t, ms)| format!("{t}: {ms:.2} ms")).collect::<Vec<_>>().join(", "));
            tried.iter().find(|t| t.1 <= best * 1.05).map(|t| t.0).unwrap_or(1)
        });
        let pool = mk(threads);
        let costs: Vec<Costs> = classes
            .iter()
            .enumerate()
            .map(|(ci, (stride, e))| {
                let mut cpu: Vec<f64> = (0..=k).map(|j| if j == 0 { 0.0 } else { time_cpu(&pool, j, &mut next, n_expert, *e, &x) }).collect();
                // fewer experts never take longer: a value above a later one was disturbed by other work on the machine
                for j in (1..k).rev() {
                    cpu[j] = cpu[j].min(cpu[j + 1]);
                }
                let cp: Vec<f64> = (0..=k).map(|j| if j == 0 { 0.0 } else { copy(ci, j) }).collect();
                let c = Costs::new(*stride, cpu, cp);
                eprintln!(
                    "measured: expert of {:.2} MB, {threads} threads: CPU 1/2/4/{k} = {:.2}/{:.2}/{:.2}/{:.2} ms, copy to the card = {:.2}/{:.2}/{:.2}/{:.2} ms; of 1..{k} misses the CPU takes {:?}; a swap must gain {:.1} uses",
                    *stride as f64 / 1e6, c.cpu_ms[1], c.cpu_ms[2.min(k)], c.cpu_ms[4.min(k)], c.cpu_ms[k], c.copy_ms[1], c.copy_ms[2.min(k)], c.copy_ms[4.min(k)], c.copy_ms[k], &c.to_cpu[1..], c.margin()
                );
                c
            })
            .collect();
        // the dearer a copy, the longer an expert must have been in use before it is worth one: 16 tokens where a copy costs one use, 128
        // where it costs 8. Measured on c3, a copy at 1.0 to 1.5 uses, no limit on swaps, one run each: 128 / 32 / 8 tokens 12.1 / 15.2 /
        // 16.0 tok/s on one text; 16 tokens against the old 128 and 4 swaps 17.5 / 16.7 on another (docs/QWEN4.md round 22)
        let margin = costs.iter().map(|c| c.margin()).fold(1.0f32, f32::max);
        let half = env("LB_Q4_HEAT_HALF").unwrap_or(((16.0 * margin) as usize).min(128)).max(1);
        Lane { pool, timed: costs.clone(), costs, live: 1.0, out: vec![Vec::new(); k], half, swaps: env("LB_Q4_SWAPS").unwrap_or(NO_LIMIT), tokens: 0, swapped_now: 0, fades: 0, ahead: env("LB_Q4_AHEAD").unwrap_or(0), ahead_mixer: env("LB_Q4_AHEAD_MIXER") == Some(1), ahead_side: env("LB_Q4_AHEAD_SIDE") == Some(1), ahead_p: std::env::var("LB_Q4_AHEAD_P").ok().and_then(|v| v.parse().ok()), guess: vec![(0, 0); k], n_early: 0, early_s: 0.0, n_cpu: 0, n_copy: 0, n_swap: 0, cpu_s: 0.0, swap_s: 0.0 }
    }

    /// Does the CPU compute one missed expert sooner than the bus brings it, for some size of this file? One miss is the common case.
    pub fn pays(&self) -> bool {
        self.costs.iter().any(|c| c.to_cpu[1] == 1)
    }

    /// The share of guesses of this rank that were right so far (one right guess of one before any was seen: they are tried first).
    pub fn guess_right(&self, rank: usize) -> f64 {
        let (n, hit) = self.guess[rank];
        (hit + 1) as f64 / (n + 1) as f64
    }

    pub fn class(&self, stride: usize) -> usize {
        self.costs.iter().position(|c| c.stride == stride).expect("every expert size was measured")
    }

    /// A pass of `n` tokens begins.
    pub fn begin(&mut self, n: usize) {
        let h = self.half as u64;
        self.fades = ((self.tokens + n as u64) / h - self.tokens / h).min(32) as u32;
        self.tokens += n as u64;
        self.swapped_now = 0;
        self.live = 1.0 + (self.live - 1.0) * 0.998f64.powi(n as i32);
        if std::env::var_os("LB_Q4_LIVE").is_none_or(|v| v != "0") {
            self.costs = self.timed.iter().map(|c| c.at(self.live)).collect();
        }
    }

    /// One token's misses of class `ci` just took the CPU `ms`.
    fn took(&mut self, ci: usize, n: usize, ms: f64) {
        let ratio = (ms / self.timed[ci].cpu_ms[n].max(1e-6)).clamp(0.25, 16.0);
        self.live += (ratio - self.live) / 16.0;
    }

    /// Experts for several tokens: (expert, index of its token in `xs`).
    pub fn compute_jobs(&mut self, jobs: &[(Expert<'_>, usize)], xs: &[&[f32]]) {
        let t = Instant::now();
        if self.out.len() < jobs.len() {
            self.out.resize(jobs.len(), Vec::new());
        }
        swiglu_jobs(&self.pool, jobs, xs, &mut self.out);
        self.n_cpu += jobs.len() as u64;
        self.cpu_s += t.elapsed().as_secs_f64();
    }

    pub fn compute(&mut self, ci: usize, mats: &[Expert<'_>], x: &[f32]) {
        let t = Instant::now();
        swiglu_batch_any(&self.pool, mats, x, &mut self.out);
        self.n_cpu += mats.len() as u64;
        let d = t.elapsed().as_secs_f64();
        self.cpu_s += d;
        self.took(ci, mats.len(), d * 1e3);
    }

    /// What was done with the misses so far.
    pub fn report(&self) -> String {
        let t = self.tokens.max(1) as f64;
        let ahead = if self.ahead == 0 { String::new() } else { format!("; {} layers ahead {:.2} loaded early ({:.2} ms), guesses not on the card that were right, by rank: {}", self.ahead, self.n_early as f64 / t, self.early_s * 1e3 / t, self.guess.iter().map(|g| format!("{:.0}% of {:.1}", 100.0 * g.1 as f64 / g.0.max(1) as f64, g.0 as f64 / t)).collect::<Vec<_>>().join(", ")) };
        format!("measured misses: the CPU takes {:.2} x the time measured at load; a token {:.2} experts on the CPU ({:.2} ms), {:.2} copied and used at once, {:.2} swapped in for later ({:.2} ms){ahead}", self.live, self.n_cpu as f64 / t, self.cpu_s * 1e3 / t, self.n_copy as f64 / t, self.n_swap as f64 / t, self.swap_s * 1e3 / t)
    }
}

/// The experts of one layer that are on the card: which slot holds which, and how much each expert was used lately.
pub struct Bank {
    /// expert -> slot, `u32::MAX` = not on the card
    pub idx: Vec<u32>,
    /// slot -> expert, `u32::MAX` = empty
    pub owner: Vec<u32>,
    pub heat: Vec<f32>,
}

impl Bank {
    pub fn new(idx: Vec<u32>, slots: usize, heat: Vec<f32>) -> Self {
        let mut owner = vec![u32::MAX; slots];
        for (e, &s) in idx.iter().enumerate() {
            if s != u32::MAX {
                owner[s as usize] = e as u32;
            }
        }
        Bank { idx, owner, heat }
    }
    pub fn fade(&mut self, times: u32) {
        if times > 0 {
            let f = 0.5f32.powi(times as i32);
            self.heat.iter_mut().for_each(|h| *h *= f);
        }
    }
    /// An empty slot, else the slot of the expert used least lately, never one of `keep`.
    pub fn victim(&self, keep: &[usize]) -> Option<(usize, f32)> {
        (0..self.owner.len())
            .filter(|&s| self.owner[s] == u32::MAX || !keep.contains(&(self.owner[s] as usize)))
            .map(|s| (s, if self.owner[s] == u32::MAX { f32::NEG_INFINITY } else { self.heat[self.owner[s] as usize] }))
            .min_by(|a, b| a.1.total_cmp(&b.1))
    }
    pub fn put(&mut self, e: usize, slot: usize) {
        if self.owner[slot] != u32::MAX {
            self.idx[self.owner[slot] as usize] = u32::MAX;
        }
        self.owner[slot] = e as u32;
        self.idx[e] = slot as u32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cpu_that_is_slower_while_answering_loses_its_misses_and_is_tried_again() {
        let c = Costs::new(4, (0..=8).map(|n| 0.34 * n as f64).collect(), (0..=8).map(|n| if n == 0 { 0.0 } else { 0.2 + 0.25 * n as f64 }).collect());
        assert_eq!(c.to_cpu[1], 1);
        assert_eq!(c.at(3.0).to_cpu, vec![0; 9]);
        assert_eq!(c.at(1.0).to_cpu, c.to_cpu);
    }

    #[test]
    fn the_cheaper_side_takes_the_misses() {
        // a slow bus: all to the CPU; a slow CPU: all copied; a CPU that is good at one but not at four: split
        let flat = |ms: f64| (0..=4).map(|j| j as f64 * ms).collect::<Vec<_>>();
        assert_eq!(Costs::new(1, flat(0.2), flat(1.0)).to_cpu, vec![0, 1, 2, 3, 4]);
        assert_eq!(Costs::new(1, flat(5.0), flat(1.0)).to_cpu, vec![0, 0, 0, 0, 0]);
        assert_eq!(Costs::new(1, vec![0.0, 0.2, 0.4, 2.0, 5.0], flat(1.0)).to_cpu, vec![0, 1, 2, 2, 2]);
    }

    #[test]
    fn many_uses_in_a_batch_pay_for_a_copy() {
        let flat = |ms: f64| (0..=4).map(|j| j as f64 * ms).collect::<Vec<_>>();
        assert_eq!(Costs::new(1, flat(0.1), flat(1.0)).copy_from(), 10);
        assert_eq!(Costs::new(1, flat(5.0), flat(1.0)).copy_from(), 1);
    }

    #[test]
    fn a_slot_never_belongs_to_two_experts() {
        let mut b = Bank::new(vec![0, u32::MAX, 1, u32::MAX], 3, vec![5.0, 9.0, 1.0, 9.0]);
        assert_eq!(b.victim(&[]).unwrap().0, 2, "the empty slot first");
        b.put(1, 2);
        assert_eq!(b.victim(&[]).unwrap(), (1, 1.0), "then the coldest expert");
        assert_eq!(b.victim(&[2]).unwrap(), (0, 5.0), "but not one this token uses");
        b.put(3, 1);
        assert_eq!(b.idx, vec![0, 2, u32::MAX, 1]);
        assert_eq!(b.owner, vec![0, 3, 1]);
        for (s, &e) in b.owner.iter().enumerate() {
            assert_eq!(b.idx[e as usize] as usize, s, "the two tables name the same slot");
        }
        assert!(b.victim(&[0, 1, 3]).is_none());
    }
}

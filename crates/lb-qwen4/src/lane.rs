//! The measured miss: what to do with a routed expert that is not on the card (`LB_Q4_LANE`: not set = decide by the timing, 1 = always, 0 = never).
//!
//! At load the engine times, on this machine and for each expert size of the file, (a) computing 1..=k experts on the CPU and (b) copying
//! 1..=k experts to the card. From these it takes, for every number of misses in a layer, the cheapest split between the two; it ranks the
//! experts it starts with by milliseconds saved per byte of card memory; and it swaps an expert in while answering only when the use it has
//! had lately pays for the copy. Nothing here is a constant of one machine.
//!
//! `LB_Q4_FAR=rdma://host:port` names a third way: another machine that holds the experts in its RAM and computes them ([`FarSide`]). It is
//! timed in the same way, and gets a share of a layer's misses where that is measured to be faster, side by side with this machine
//! ([`lb_expert_host::route`]).

use lb_expert_host::far::{Ask, Far, Took};
use lb_expert_host::route::{self, Live, Split, Ways};
use lb_expert_host::spin::{swiglu_batch_any, swiglu_jobs, SpinPool};
use lb_gguf::QuantMat;
use std::sync::Arc;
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
    /// what a miss waits for the disk on top, on average over all misses (0 when RAM holds every expert): the same whoever computes it
    pub wait_ms: f64,
}

/// The number of `n` misses to compute on the CPU: the cheapest `cpu[j] + copy[n - j]`; on a tie the CPU, which leaves the cache alone.
pub fn best_split(cpu_ms: &[f64], copy_ms: &[f64], n: usize) -> usize {
    (0..=n).rev().min_by(|&a, &b| (cpu_ms[a] + copy_ms[n - a]).total_cmp(&(cpu_ms[b] + copy_ms[n - b]))).unwrap_or(0)
}

impl Costs {
    pub fn new(stride: usize, cpu_ms: Vec<f64>, copy_ms: Vec<f64>) -> Self {
        let k = cpu_ms.len() - 1;
        let to_cpu = (0..=k).map(|n| best_split(&cpu_ms, &copy_ms, n)).collect();
        Costs { stride, cpu_ms, copy_ms, to_cpu, wait_ms: 0.0 }
    }
    /// The costs with the CPU `live` times as slow as when it was timed at load, and `wait_ms` for the disk.
    pub fn at(&self, live: f64, wait_ms: f64) -> Costs {
        Costs { wait_ms, ..Costs::new(self.stride, self.cpu_ms.iter().map(|v| v * live).collect(), self.copy_ms.clone()) }
    }
    /// what one use of an expert costs when it is not on the card
    pub fn miss_ms(&self) -> f64 {
        self.cpu_ms[1].min(self.copy_ms[1]) + self.wait_ms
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

/// The number of threads that compute experts. Which is best depends on what else the machine does at that moment, so for each the engine keeps
/// what it took: the milliseconds for three experts when timed at load, times how much longer it took while answering.
pub struct Gears {
    /// (threads, milliseconds at load)
    tried: Vec<(usize, f64)>,
    live: Vec<f64>,
    /// the one in use, and the one the costs were timed with
    at: usize,
    base: usize,
    shifts: u64,
}

impl Gears {
    /// `tried` = (threads, milliseconds at load), fewest first. Starts with the fewest threads within 5 % of the fastest.
    pub fn new(tried: Vec<(usize, f64)>) -> Self {
        let best = tried.iter().map(|t| t.1).fold(f64::INFINITY, f64::min);
        let base = tried.iter().position(|t| t.1 <= best * 1.05).unwrap_or(0);
        Gears { live: vec![1.0; tried.len()], tried, at: base, base, shifts: 0 }
    }
    pub fn threads(&self) -> usize {
        self.tried[self.at].0
    }
    fn ms(&self, i: usize) -> f64 {
        self.tried[i].1 * self.live[i]
    }
    /// how many times as long as timed at load an expert takes now
    pub fn factor(&self) -> f64 {
        self.ms(self.at) / self.ms_at_load()
    }
    fn ms_at_load(&self) -> f64 {
        self.tried[self.base].1.max(1e-9)
    }
    /// Work just took `ratio` times as long as timed at load. A small step towards it, however far off it was: this follows what is usual, not
    /// the few that something else held up.
    fn took(&mut self, ratio: f64) {
        let live = &mut self.live[self.at];
        *live += (ratio * self.tried[self.base].1.max(1e-9) / self.tried[self.at].1.max(1e-9) - *live).clamp(-1.0, 1.0) / 16.0;
    }
    /// `n` tokens later: what was seen of a number of threads that is not in use gets old, so it is tried again after a while. True when another
    /// number takes less than three quarters of the time now and is used from here on. (Up to 1.3 times as long as at load is normal while
    /// answering, with any number of threads: no reason to try others.)
    fn shift(&mut self, n: usize) -> bool {
        for (i, l) in self.live.iter_mut().enumerate() {
            let keep: f64 = if i == self.at { 0.998 } else { 0.99 };
            *l = 1.0 + (*l - 1.0) * keep.powi(n as i32);
        }
        let best = (0..self.tried.len()).min_by(|&a, &b| self.ms(a).total_cmp(&self.ms(b))).unwrap_or(self.at);
        let better = self.ms(best) < 0.75 * self.ms(self.at);
        if better {
            self.at = best;
            self.shifts += 1;
        }
        better
    }
}

/// What a layer gains when its launches are ready before the CPU has done its part of the layer before (milliseconds; c4, 2026-12-25, tokens with and
/// without: 0.12 on an Instinct MI25, 0.2 on an RX 6700 XT).
const FLOW_MS: f64 = 0.12;

/// `missing`: the share of layers that miss an expert.
fn flow_pays(costs: &[Costs], missing: f64) -> bool {
    costs.iter().all(|c| c.cpu_ms.iter().zip(&c.copy_ms).skip(1).take(2).all(|(cpu, copy)| missing * (cpu - copy) < FLOW_MS))
}

/// The other machine, and what it costs to ask it.
pub struct FarSide {
    pub link: Arc<Far>,
    /// by expert size: milliseconds for 0..=k experts as timed at load (shorter: it holds only so many), and now
    timed: Vec<Vec<f64>>,
    now: Vec<Vec<f64>>,
    /// a request for many uses at once (a batch of a prompt): milliseconds for the visit and for each use; `None`: not asked for batches
    batch: Option<(f64, f64)>,
    live_batch: Live,
    /// uses computed for batches, and the visits
    pub n_batch: u64,
    pub visits_batch: u64,
    /// what this processor spends on one request
    send: f64,
    live: Live,
    /// asked in the running token
    used: bool,
    pub n: u64,
    pub visits: u64,
    /// visits without an answer: their experts were computed here after all
    pub failed: u64,
    /// how long the visits took
    pub s: f64,
}

/// Rounds of the timing for each number of experts, and the time after which it is content with fewer.
const VISITS: usize = 40;
const VISITS_MS: f64 = 300.0;

pub struct Lane {
    pub pool: SpinPool,
    pub far: Option<FarSide>,
    /// what an expert that is in neither the card's memory nor RAM waited for the disk lately
    pub disk_ms: f64,
    /// the costs in use: as timed at load, the CPU side corrected by what it takes while answering
    pub costs: Vec<Costs>,
    timed: Vec<Costs>,
    /// how many threads compute, and how much longer they take while answering than at load (they share the cores with the driver, the server and
    /// other programs then). Drifts back to 1, so a CPU that was given up on is tried again.
    pub gears: Gears,
    /// what a miss waited for the disk lately, on average over all misses
    pub wait_ms: f64,
    waits_seen: u64,
    /// results of the last [`Lane::compute`]
    pub out: Vec<Vec<f32>>,
    /// tokens in which a use loses half its weight
    pub half: usize,
    /// swaps allowed a token
    pub swaps: usize,
    /// uses a swap must gain, when it is not a matter of what a copy costs: `LB_Q4_MARGIN`, or a thread of its own writes into the card
    /// ([`direct`](Self::direct))
    pub margin: Option<f32>,
    /// ms a use in a batch, running mean ([`use_ms`](Self::use_ms))
    job_ms: Option<f64>,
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
    /// of the experts loaded early, those that were there when their layer looked and used by it
    pub in_time: u64,
    /// how long the CPU waits for the card at a layer's routing, lately (microseconds): so long it may wait for early copies without holding it up
    behind_us: f64,
    waited_us: f64,
    pub n_cpu: u64,
    pub n_copy: u64,
    pub n_swap: u64,
    pub cpu_s: f64,
    pub swap_s: f64,
    /// layers whose experts were all on the card, and the others: how many, and the seconds from their start to the next one's
    pub layers: [(u64, f64); 2],
    /// misses of the layer at work
    pub missed: usize,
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
    /// Pick the number of threads (`LB_Q4_CPU_THREADS`, else the fewest within 5 % of the fastest; that can change while answering) and time the
    /// CPU side. `classes`: one (expert bytes, expert getter) per size; `copy(j)` copies `j` experts of that size to the card and waits.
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
        // some are left for the driver, the server and the readers of the disk: with all of them the CPU was fastest at load and 9 times slower
        // while answering (c4, 20 threads on 20 CPUs: 8.3 tok/s for 12.3; docs/QWEN4.md round 23)
        let most = allowed.saturating_sub((allowed / 8).max(2)).max(1);
        let fixed = env("LB_Q4_CPU_THREADS").map(|t| t.max(1));
        let pool = SpinPool::new(fixed.unwrap_or(most), Duration::from_millis(5));
        let mut next = 0usize;
        let mut tried: Vec<(usize, f64)> = match fixed {
            Some(_) => vec![(pool.threads(), 1.0)],
            None => [1usize, 2, 4, 6, 8, 12, 16, 20, 24, 32].iter().filter(|&&t| t <= most && (t > 1 || most < 4)).map(|&t| (t, f64::INFINITY)).collect(),
        };
        if fixed.is_none() {
            // twice, up and down again: a number something else disturbed once is not ruled out
            for i in (0..tried.len()).chain((0..tried.len()).rev()) {
                pool.set_threads(tried[i].0);
                tried[i].1 = tried[i].1.min(time_cpu(&pool, 3.min(k), &mut next, n_expert, classes[0].1, &x));
            }
            eprintln!("measured: 3 experts on the CPU by threads: {}", tried.iter().map(|(t, ms)| format!("{t}: {ms:.2} ms")).collect::<Vec<_>>().join(", "));
        }
        let gears = Gears::new(tried);
        let threads = gears.threads();
        pool.set_threads(threads);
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
        let mut l = Lane::plain(costs, gears, pool, k);
        l.half = half;
        l
    }

    /// A lane with these costs; the knobs from the environment.
    fn plain(costs: Vec<Costs>, gears: Gears, pool: SpinPool, k: usize) -> Self {
        let env = |n: &str| std::env::var(n).ok().and_then(|v| v.parse::<usize>().ok());
        Lane { pool, far: None, disk_ms: 0.0, timed: costs.clone(), costs, gears, wait_ms: 0.0, waits_seen: 0, job_ms: None, out: vec![Vec::new(); k], half: 16, swaps: env("LB_Q4_SWAPS").unwrap_or(NO_LIMIT), margin: std::env::var("LB_Q4_MARGIN").ok().and_then(|v| v.parse().ok()), tokens: 0, swapped_now: 0, fades: 0, ahead: env("LB_Q4_AHEAD").unwrap_or(0), ahead_mixer: env("LB_Q4_AHEAD_MIXER") == Some(1), ahead_side: env("LB_Q4_AHEAD_SIDE") == Some(1), ahead_p: std::env::var("LB_Q4_AHEAD_P").ok().and_then(|v| v.parse().ok()), guess: vec![(0, 0); k], n_early: 0, early_s: 0.0, in_time: 0, behind_us: 0.0, waited_us: 0.0, n_cpu: 0, n_copy: 0, n_swap: 0, cpu_s: 0.0, swap_s: 0.0, layers: [(0, 0.0); 2], missed: 0 }
    }

    /// Time the other machine: `layers[ci]` = the layer to take experts of size `ci` from.
    pub fn time_far(&mut self, link: Arc<Far>, n_expert: usize, n_embd: usize, layers: &[usize]) {
        let k = self.out.len();
        let x: Vec<f32> = (0..n_embd).map(|i| ((i * 7919) % 1000) as f32 / 1000.0 - 0.5).collect();
        let (mut timed, mut sends) = (Vec::new(), Vec::new());
        for &il in layers {
            let held: Vec<u16> = link.turn().map_or(Vec::new(), |t| t.held(il, n_expert));
            let mut next = 0;
            let mut visits: Vec<Vec<f64>> = vec![Vec::new()];
            for j in 1..=k.min(held.len()) {
                let (mut v, t0) = (Vec::new(), Instant::now());
                while v.len() < VISITS && (v.len() < 8 || t0.elapsed().as_secs_f64() * 1e3 < VISITS_MS) {
                    let ids: Vec<u16> = (0..j).map(|i| held[(next + i) % held.len()]).collect();
                    next += j;
                    let Some(sent) = link.turn().and_then(|t| t.send(&Ask { layer: il as u16, ids, x: &x })) else { break };
                    let (Some(_), took) = sent.collect() else { break };
                    v.push(took.all);
                    sends.push(took.send);
                }
                if v.len() < 8 {
                    break;
                }
                visits.push(v);
            }
            timed.push(route::typical(&visits));
        }
        for (c, far) in self.costs.iter().zip(&timed) {
            let show = |v: &[f64]| [1, 2, 4, k].iter().map(|&j| v.get(j.min(k)).map_or("-".into(), |ms| format!("{ms:.2}"))).collect::<Vec<_>>().join("/");
            eprintln!("measured: expert of {:.2} MB on the other machine, slow visits included: 1/2/4/{k} = {} ms (computed here {} ms)", c.stride as f64 / 1e6, show(far), show(&c.cpu_ms));
        }
        let send = if sends.is_empty() { 0.0 } else { median(sends) };
        // many uses at once, as a batch of a prompt has them: a small visit and a large one give the visit's own cost and that of a use
        let batch = layers.first().filter(|_| std::env::var_os("LB_Q4_FAR_READ").is_none_or(|v| v != "0")).and_then(|&il| {
            let held: Vec<u16> = link.turn()?.held(il, n_expert);
            let rows = 32usize;
            let xs: Vec<f32> = (0..rows).flat_map(|r| x.iter().map(move |v| v + r as f32 * 1e-3)).collect();
            let mut next = 0;
            let mut visit = |experts: usize, each: usize| -> Option<f64> {
                let experts = experts.min(held.len());
                let (mut sum, rounds) = (0.0, 12);
                for i in 0..=rounds {
                    let ids: Vec<u16> = (0..experts).map(|i| held[(next + i) % held.len()]).collect();
                    next += experts;
                    let group: Vec<u32> = (0..each as u32).collect();
                    let (y, took) = link.turn()?.within(Duration::from_secs(1)).send_rows(il as u16, &ids, &vec![&group[..]; experts], &xs, rows)?.collect();
                    y?;
                    // the first one makes room for the numbers
                    sum += if i == 0 { 0.0 } else { took.all };
                }
                Some(sum / rounds as f64)
            };
            if held.is_empty() {
                return None;
            }
            let (few, many) = (visit(8, 2)?, visit(16, 16)?);
            let (u, v) = (8.min(held.len()) * 2, 16.min(held.len()) * 16);
            let one = ((many - few) / (v - u) as f64).max(1e-6);
            eprintln!("measured: a batch on the other machine: {u} uses {few:.2} ms, {v} uses {many:.2} ms (here about {:.3} ms a use)", self.use_ms(0));
            Some(((few - one * u as f64).max(0.0), one))
        });
        if batch.is_none() {
            eprintln!("measured: the other machine is not asked for batches ({})", link.line());
        }
        self.far = Some(FarSide { batch, live_batch: Live::default(), n_batch: 0, visits_batch: 0, link, now: timed.clone(), timed, send, live: Live::default(), used: false, n: 0, visits: 0, failed: 0, s: 0.0 });
    }

    /// How to share out `n` misses of size `ci`, of which `absent` are not in RAM and the other machine could take `far`.
    pub fn split(&self, ci: usize, n: usize, absent: usize, far: usize, copies: bool) -> Split {
        let c = &self.costs[ci];
        let Some(f) = self.far.as_ref().filter(|_| far > 0) else {
            let here = if copies { c.to_cpu[n] } else { n };
            return Split { far: 0, here, copy: n - here, ms: c.cpu_ms[here] + c.copy_ms[n - here] };
        };
        let v = &f.now[ci];
        route::best(&Ways { here: &c.cpu_ms, copy: &c.copy_ms, far: &v[..v.len().min(far + 1)], send: f.send, disk: self.disk_ms }, n, absent, copies)
    }

    /// `n` experts of size `ci` were asked from the other machine.
    pub fn far_took(&mut self, ci: usize, n: usize, took: Took, answered: bool) {
        let Some(f) = &mut self.far else { return };
        f.used = true;
        f.visits += 1;
        f.n += if answered { n as u64 } else { 0 };
        f.failed += !answered as u64;
        f.s += took.all / 1e3;
        f.live.took(took.all / f.timed[ci][n].max(1e-6), took.waited || !answered);
    }

    /// Milliseconds the other machine takes for `uses` uses of a batch; `None`: it is not asked for batches.
    pub fn far_batch_ms(&self) -> Option<impl Fn(usize) -> f64> {
        let f = self.far.as_ref()?;
        let ((visit, one), by) = (f.batch?, f.live_batch.factor());
        Some(move |uses: usize| (visit + one * uses as f64) * by)
    }

    /// `uses` uses of a batch were asked from the other machine.
    pub fn far_batch_took(&mut self, uses: usize, took: Took, answered: bool) {
        let Some(f) = &mut self.far else { return };
        let Some((visit, one)) = f.batch else { return };
        f.visits_batch += 1;
        f.n_batch += if answered { uses as u64 } else { 0 };
        f.failed += !answered as u64;
        f.live_batch.took(took.all / (visit + one * uses as f64).max(1e-6), took.waited || !answered);
    }

    /// `n` experts that were not in RAM kept the CPU waiting for the disk for `ms`, all together.
    pub fn disk_took(&mut self, n: usize, ms: f64) {
        if n > 0 {
            let one = ms / n as f64;
            self.disk_ms += (one - self.disk_ms) / 32.0;
        }
    }

    /// Does the CPU compute one missed expert sooner than the bus brings it, for some size of this file? One miss is the common case.
    pub fn pays(&self) -> bool {
        self.costs.iter().any(|c| c.to_cpu[1] == 1)
    }

    /// Is it better to compute every miss than to copy those a copy brings sooner? Then nothing has to be launched for a layer after the CPU has seen
    /// its routing, and the next layer's launches can be put together ahead of it (`flow` in `dev`). That saves [`FLOW_MS`] in every layer; it costs
    /// what the CPU takes longer than a copy in the layers that miss one or two (more are rare).
    pub fn flows(&self) -> bool {
        let [(none, _), (some, _)] = self.layers;
        if let Some(f) = &self.far {
            // with the other machine's share of the work: what the best way without a copy costs, against the best way of all
            let with: Vec<Costs> = self.costs.iter().enumerate().map(|(ci, c)| {
                let of = |copies: bool| (0..=2.min(self.out.len())).map(|n| if n == 0 { 0.0 } else { self.split(ci, n, 0, f.now[ci].len().saturating_sub(1), copies).ms }).collect::<Vec<_>>();
                Costs { cpu_ms: of(false), copy_ms: of(true), ..c.clone() }
            }).collect();
            return flow_pays(&with, if none + some < 200 { 1.0 } else { some as f64 / (none + some) as f64 });
        }
        flow_pays(&self.costs, if none + some < 200 { 1.0 } else { some as f64 / (none + some) as f64 })
    }

    /// The share of guesses of this rank that were right so far (one right guess of one before any was seen: they are tried first).
    pub fn guess_right(&self, rank: usize) -> f64 {
        let (n, hit) = self.guess[rank];
        (hit + 1) as f64 / (n + 1) as f64
    }

    /// Experts on their way to the card for the layer that is about to look for them: wait until `there`, but no longer than the card needs
    /// to get to that point anyway.
    pub fn wait_early(&mut self, there: impl Fn() -> bool) {
        self.waited_us = 0.0;
        if self.ahead == 0 {
            return;
        }
        let t = Instant::now();
        while !there() && t.elapsed().as_secs_f64() * 1e6 < 0.7 * self.behind_us {
            std::hint::spin_loop();
        }
        self.waited_us = t.elapsed().as_secs_f64() * 1e6;
    }

    /// The CPU just waited this long for the card to get to a layer's routing.
    pub fn card_behind(&mut self, d: Duration) {
        self.behind_us += (d.as_secs_f64() * 1e6 + self.waited_us - self.behind_us) / 64.0;
    }

    /// From here on swaps are written into the card's memory by a thread of their own while everything else goes on: they cost nobody's time,
    /// so one more use lately is enough for one, and what counts as lately is short.
    pub fn direct(&mut self) {
        self.margin = self.margin.or(Some(1.0));
        self.ahead_p = self.ahead_p.or(Some(0.5));
        if std::env::var_os("LB_Q4_HEAT_HALF").is_none() {
            self.half = 16;
        }
    }

    /// Uses an expert of class `ci` must be ahead of the one it replaces.
    pub fn margin(&self, ci: usize) -> f32 {
        self.margin.unwrap_or_else(|| self.costs[ci].margin())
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
        if std::env::var_os("LB_Q4_LIVE").is_none_or(|v| v != "0") {
            if self.gears.shift(n) {
                self.pool.set_threads(self.gears.threads());
            }
            self.costs = self.timed.iter().map(|c| c.at(self.gears.factor(), self.wait_ms)).collect();
            if let Some(f) = &mut self.far {
                if !std::mem::take(&mut f.used) {
                    f.live.idle();
                }
                let by = f.live.factor();
                f.now.iter_mut().zip(&f.timed).for_each(|(n, t)| n.iter_mut().zip(t).for_each(|(n, t)| *n = t * by));
            }
        }
    }

    /// `n` misses waited `ms` for the disk before they could be computed or copied.
    pub fn waited(&mut self, n: usize, ms: f64) {
        self.wait_ms += (ms / n.max(1) as f64 - self.wait_ms) / 256.0;
    }

    /// One token's misses of class `ci` just took the CPU `ms`. Not counted when some of it was waiting for the disk (`disk`, or the system says
    /// so): the copy to the card would have waited as long. (Counted as slowness it turned every miss into a copy: c4, half of the experts on
    /// the disk, 6.4 tok/s for 12.4.)
    fn took(&mut self, ci: usize, n: usize, ms: f64, disk: bool) {
        let timed = self.timed[ci].cpu_ms[n].max(1e-6);
        if disk {
            return;
        }
        if ms > 2.0 * timed {
            let w = crate::stage::disk_waits();
            if std::mem::replace(&mut self.waits_seen, w) < w {
                return;
            }
        }
        self.gears.took(ms / timed);
    }

    /// Experts for several tokens: (expert, index of its token in `xs`).
    pub fn compute_jobs(&mut self, jobs: &[(Expert<'_>, usize)], xs: &[&[f32]]) {
        let t = Instant::now();
        if self.out.len() < jobs.len() {
            self.out.resize(jobs.len(), Vec::new());
        }
        swiglu_jobs(&self.pool, jobs, xs, &mut self.out);
        self.n_cpu += jobs.len() as u64;
        let d = t.elapsed().as_secs_f64();
        self.cpu_s += d;
        if jobs.len() >= 8 {
            let ms = d * 1e3 / jobs.len() as f64;
            self.job_ms = Some(self.job_ms.map_or(ms, |v| v + (ms - v) / 32.0));
        }
    }

    /// Milliseconds one of many uses in a batch takes the CPU: as measured in the batches so far, before that as timed at load.
    pub fn use_ms(&self, ci: usize) -> f64 {
        self.job_ms.unwrap_or_else(|| { let v = &self.costs[ci].cpu_ms; v[v.len() - 1] / (v.len() - 1).max(1) as f64 })
    }

    /// Experts for one token; `disk`: their bytes may still have to come from the disk, so this says nothing about the CPU.
    pub fn compute(&mut self, ci: usize, mats: &[Expert<'_>], x: &[f32], disk: bool) {
        let t = Instant::now();
        swiglu_batch_any(&self.pool, mats, x, &mut self.out);
        self.n_cpu += mats.len() as u64;
        let d = t.elapsed().as_secs_f64();
        self.cpu_s += d;
        self.took(ci, mats.len(), d * 1e3, disk);
    }

    /// What was done with the misses so far.
    pub fn report(&self) -> String {
        let t = self.tokens.max(1) as f64;
        let ahead = if self.ahead == 0 { String::new() } else { format!("; {} layers ahead {:.2} loaded early ({:.2} ms), {:.2} there in time, the CPU is {:.0} us ahead of the card; guesses not on the card that were right, by rank: {}", self.ahead, self.n_early as f64 / t, self.early_s * 1e3 / t, self.in_time as f64 / t, self.behind_us, self.guess.iter().map(|g| format!("{:.0}% of {:.1}", 100.0 * g.1 as f64 / g.0.max(1) as f64, g.0 as f64 / t)).collect::<Vec<_>>().join(", ")) };
        let disk = if self.wait_ms < 0.001 { String::new() } else { format!(", a miss waits {:.2} ms for the disk", self.wait_ms) };
        let of = |i: usize| format!("{:.1} of {:.2} ms", self.layers[i].0 as f64 / t, self.layers[i].1 * 1e3 / self.layers[i].0.max(1) as f64);
        let layers = if self.layers[0].0 + self.layers[1].0 == 0 { String::new() } else { format!("; layers without a miss {}, with {}", of(0), of(1)) };
        let far = self.far.as_ref().map_or(String::new(), |f| format!("; the other machine computed {:.2} a token in {:.2} visits of {:.2} ms ({:.2} x the time measured at load, {} without an answer), {} uses of batches in {} visits ({:.2} x), an expert not in RAM waits {:.2} ms for the disk", f.n as f64 / t, f.visits as f64 / t, f.s * 1e3 / f.visits.max(1) as f64, f.live.factor(), f.failed, f.n_batch, f.visits_batch, f.live_batch.factor(), self.disk_ms));
        let shifts = if self.gears.shifts == 0 { String::new() } else { format!(" (changed {} times)", self.gears.shifts) };
        format!("measured misses: {} threads{shifts}, the CPU takes {:.2} x the time measured at load{disk}; a token {:.2} experts on the CPU ({:.2} ms), {:.2} copied and used at once, {:.2} swapped in for later ({:.2} ms){far}{layers}{ahead}", self.gears.threads(), self.gears.factor(), self.n_cpu as f64 / t, self.cpu_s * 1e3 / t, self.n_copy as f64 / t, self.n_swap as f64 / t, self.swap_s * 1e3 / t)
    }
}

/// The experts of one layer that are on the card: which slot holds which, and how much each expert was used lately.
pub struct Bank {
    /// expert -> slot, `u32::MAX` = not on the card
    pub idx: Vec<u32>,
    /// slot -> expert, `u32::MAX` = empty, `BUSY` = being written
    pub owner: Vec<u32>,
    pub heat: Vec<f32>,
}

const BUSY: u32 = u32::MAX - 1;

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
            .filter(|&s| self.owner[s] == u32::MAX || self.owner[s] != BUSY && !keep.contains(&(self.owner[s] as usize)))
            .map(|s| (s, if self.owner[s] == u32::MAX { f32::NEG_INFINITY } else { self.heat[self.owner[s] as usize] }))
            .min_by(|a, b| a.1.total_cmp(&b.1))
    }
    pub fn put(&mut self, e: usize, slot: usize) {
        self.leave(slot);
        self.owner[slot] = e as u32;
        self.idx[e] = slot as u32;
    }
    /// The slot is being written: no expert is in it until [`put`](Self::put), and it is nobody's victim.
    pub fn begin(&mut self, slot: usize) {
        self.leave(slot);
        self.owner[slot] = BUSY;
    }
    /// What was being written into `slot` is there. (Empty instead when a copy brought the expert to another slot meanwhile.)
    pub fn arrived(&mut self, e: usize, slot: usize) {
        if self.idx[e] == u32::MAX { self.put(e, slot) } else { self.owner[slot] = u32::MAX }
    }
    fn leave(&mut self, slot: usize) {
        if self.owner[slot] < BUSY {
            self.idx[self.owner[slot] as usize] = u32::MAX;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cpu_that_is_slower_while_answering_loses_its_misses_and_is_tried_again() {
        let c = Costs::new(4, (0..=8).map(|n| 0.34 * n as f64).collect(), (0..=8).map(|n| if n == 0 { 0.0 } else { 0.2 + 0.25 * n as f64 }).collect());
        assert_eq!(c.to_cpu[1], 1);
        assert_eq!(c.at(3.0, 0.0).to_cpu, vec![0; 9]);
        assert_eq!(c.at(1.0, 0.0).to_cpu, c.to_cpu);
        let d = c.at(1.0, 2.0);
        assert_eq!(d.to_cpu, c.to_cpu, "both sides wait for the disk");
        assert!(d.margin() < 0.25 && c.margin() > 1.0, "but what comes from the disk is worth a place on the card sooner");
    }

    #[test]
    fn the_number_of_threads_follows_what_it_takes_while_answering() {
        let mut g = Gears::new(vec![(4, 0.5), (8, 0.25), (12, 0.2), (16, 0.196)]);
        assert_eq!(g.threads(), 12, "the fewest within 5 % of the fastest");
        // one token has 40 experts for the CPU; `real` = times as long as at load with each number of threads
        let run = |g: &mut Gears, tokens: usize, real: [f64; 4]| {
            let mut used = [0usize; 4];
            for _ in 0..tokens {
                g.shift(1);
                used[g.at] += 1;
                for _ in 0..40 {
                    let r = g.tried[g.at].1 * real[g.at] / g.tried[g.base].1;
                    g.took(r);
                }
            }
            used
        };
        let u = run(&mut g, 300, [1.1, 1.1, 1.15, 1.15]);
        assert_eq!((u[0], u[1]), (0, 0), "as at load: no reason to use fewer ({u:?})");
        assert!((g.factor() - 1.15).abs() < 0.05, "{}", g.factor());
        // another program takes cores: many threads wait for one another
        let u = run(&mut g, 300, [1.2, 1.3, 5.0, 9.0]);
        assert!(u[1] > 270 && g.threads() == 8, "{u:?}");
        assert!((g.factor() - 1.3 * 0.25 / 0.2).abs() < 0.1, "the costs are those of 8 threads now: {}", g.factor());
        // it is gone again: back within some hundred tokens
        run(&mut g, 600, [1.1, 1.1, 1.1, 1.1]);
        assert!(g.threads() >= 12, "{}", g.threads());
        // one number of threads, given by hand: never another
        let mut g = Gears::new(vec![(20, 1.0)]);
        g.took(9.0);
        assert!(!g.shift(1) && g.threads() == 20 && g.factor() > 1.05);
    }

    #[test]
    fn the_cheaper_side_takes_the_misses() {
        // a slow bus: all to the CPU; a slow CPU: all copied; a CPU that is good at one but not at four: split
        let flat = |ms: f64| (0..=4).map(|j| j as f64 * ms).collect::<Vec<_>>();
        // a copy that is a little sooner is not worth the wait it brings into every layer; one that is much sooner is, unless misses are rare
        assert!(flow_pays(&[Costs::new(1, flat(0.30), flat(0.28))], 1.0));
        assert!(!flow_pays(&[Costs::new(1, flat(0.45), flat(0.1))], 1.0));
        assert!(flow_pays(&[Costs::new(1, flat(0.45), flat(0.1))], 0.15));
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
    fn a_slot_that_is_being_written_belongs_to_nobody() {
        let mut b = Bank::new(vec![0, 1, u32::MAX, u32::MAX], 2, vec![5.0, 1.0, 9.0, 3.0]);
        let (s, _) = b.victim(&[]).unwrap();
        assert_eq!(s, 1);
        b.begin(s);
        assert_eq!((b.idx[1], b.victim(&[]).map(|v| v.0), b.victim(&[0])), (u32::MAX, Some(0), None), "expert 1 is gone, its slot is not given away again");
        b.arrived(2, s);
        assert_eq!((b.idx[2], b.idx[1], b.idx[0], b.owner[1]), (1, u32::MAX, 0, 2));
        b.begin(0);
        b.put(3, 1);
        b.arrived(3, 0);
        assert_eq!((b.idx[3], b.owner[0], b.victim(&[]).map(|v| v.0)), (1, u32::MAX, Some(0)), "it came by another way first: this slot is empty");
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

    /// A lane with made-up costs and another machine beside it.
    fn with_far(here: f64, copy: f64, far: f64) -> Lane {
        let flat = |ms: f64| (0..=8).map(|j| j as f64 * ms).collect::<Vec<_>>();
        let costs = vec![Costs::new(4, flat(here), flat(copy))];
        let link = Arc::new(Far::new(lb_expert_host::far::FarKnobs::new("tcp://127.0.0.1:1"), [0; 16], 4));
        Lane { far: Some(FarSide { batch: Some((0.1, far)), live_batch: Live::default(), n_batch: 0, visits_batch: 0, link, timed: vec![flat(far)], now: vec![flat(far)], send: 0.01, live: Live::default(), used: false, n: 0, visits: 0, failed: 0, s: 0.0 }), ..Lane::plain(costs, Gears::new(vec![(1, here)]), SpinPool::new(1, Duration::ZERO), 8) }
    }

    #[test]
    fn the_other_machine_gets_a_share_while_it_is_fast_and_none_when_it_is_not() {
        let mut l = with_far(0.2, 0.9, 0.2);
        let s = l.split(0, 6, 0, 8, true);
        assert_eq!((s.far, s.here, s.copy), (3, 3, 0));
        assert_eq!(l.split(0, 6, 0, 1, true).far, 1, "it holds only one of them");
        assert_eq!(l.split(0, 6, 0, 0, true).here, 6, "it is away");
        assert!(l.flows(), "nothing has to be copied");
        // it is busy with something else now
        for _ in 0..400 {
            l.begin(1);
            l.far_took(0, 3, Took { send: 0.01, all: 6.0, waited: true }, true);
        }
        l.begin(1);
        assert_eq!(l.split(0, 6, 0, 8, true).far, 0);
        // but not slower than a disk that is slower still
        l.disk_ms = 30.0;
        assert_eq!(l.split(0, 6, 2, 8, true).far, 2);
        l.disk_ms = 0.0;
        // nobody asks it for a while: then it gets another try
        (0..3000).for_each(|_| l.begin(1));
        assert_eq!(l.split(0, 6, 0, 8, true).far, 3);
    }

    #[test]
    fn a_bus_that_beats_both_machines_keeps_the_copies() {
        let l = with_far(0.4, 0.1, 0.35);
        assert_eq!(l.split(0, 1, 0, 8, true).copy, 1);
        assert!(!l.flows());
    }
}

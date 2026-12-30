//! Where a token's time goes: seconds by part of the pass, summed over a run. Off unless `LB_NC_TIMES=1` (then a span costs two clock
//! reads). Parts may nest only as listed: a product through the engine is counted under `products` and not under the part that asked.
//! With `LB_NC_TIMES=2` the engine also waits for the card after every launch and counts it by name and card ([`tick`]): the pass is slower
//! then, and every launch's time holds one such wait (the line "nothing" says how long that is).

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

pub const READ: usize = 0;
pub const WRITE: usize = 1;
pub const PRODUCTS: usize = 2;
pub const DELTA: usize = 3;
pub const ATTEND: usize = 4;
pub const ROUTE: usize = 5;
pub const NARROW: usize = 6;
pub const EXPERTS: usize = 7;
pub const WIDE: usize = 8;
pub const SMALL: usize = 9;
pub const HOST: usize = 10;
pub const TRIP: usize = 11;
pub const COLD: usize = 12;
pub const QUEUE: usize = 13;
pub const WAIT: usize = 14;
pub const ALGEBRA: usize = 15;
const N: usize = 16;
const NAMES: [&str; N] = [
    "stream reads and norms",
    "stream writes",
    "products through the engine (waits for the cards included)",
    "delta-net on the processor (convolution, state, gate, norm)",
    "attention on the processor (indexer, cache, softmax)",
    "router (product and choice)",
    "narrowing to the latent",
    "routed and shared experts through the engine",
    "widening from the latent (sum, norm, product)",
    "element-wise steps of the plain feed-forward",
    "card path: processor work between trips",
    "card path: trips (launches and the wait for their results)",
    "card path: experts of the RAM and file tiers on the processor",
    "card path: a trip's launches being queued (processor)",
    "card path: the wait for a trip's results",
    "card path: the reads' bases and the streams' update (processor)",
];
static NS: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];
static CALLS: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];

pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("LB_NC_TIMES").is_ok_and(|v| v == "1" || v == "2"))
}

/// Every launch by itself.
pub fn deep() -> bool {
    static DEEP: OnceLock<bool> = OnceLock::new();
    *DEEP.get_or_init(|| std::env::var("LB_NC_TIMES").is_ok_and(|v| v == "2"))
}

/// `LB_NC_TRACE=1`: a line for every trip of a block (when it set off, was handed over, was waited for, was back).
pub fn trace() -> bool {
    static T: OnceLock<bool> = OnceLock::new();
    *T.get_or_init(|| std::env::var("LB_NC_TRACE").is_ok_and(|v| v == "1"))
}

/// (card, name) -> nanoseconds and times; and when the last one ended
type Ops = std::collections::BTreeMap<(usize, &'static str), (u64, u64)>;
static OPS: Mutex<(Ops, Option<Instant>)> = Mutex::new((Ops::new(), None));

/// Count the time since the last tick for `what` on `card`; `None`: start the clock.
pub fn tick(card: usize, what: Option<&'static str>) {
    let now = Instant::now();
    let mut o = OPS.lock().unwrap_or_else(|e| e.into_inner());
    if let (Some(w), Some(t)) = (what, o.1) {
        let e = o.0.entry((card, w)).or_default();
        *e = (e.0 + (now - t).as_nanos() as u64, e.1 + 1);
    }
    o.1 = Some(now);
}

/// Count `ns` for `what` on `card`.
pub fn add(card: usize, what: &'static str, ns: u64) {
    let mut o = OPS.lock().unwrap_or_else(|e| e.into_inner());
    let e = o.0.entry((card, what)).or_default();
    *e = (e.0 + ns, e.1 + 1);
}

pub struct Span(usize, Option<Instant>);

/// Time from here to the end of the scope goes to `part`.
pub fn span(part: usize) -> Span {
    Span(part, on().then(Instant::now))
}

impl Drop for Span {
    fn drop(&mut self) {
        if let Some(t) = self.1 {
            NS[self.0].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            CALLS[self.0].fetch_add(1, Ordering::Relaxed);
        }
    }
}

pub fn reset() {
    *OPS.lock().unwrap_or_else(|e| e.into_inner()) = (Ops::new(), None);
    for i in 0..N {
        NS[i].store(0, Ordering::Relaxed);
        CALLS[i].store(0, Ordering::Relaxed);
    }
}

/// One line a part that was used, in milliseconds a token.
pub fn report(tokens: usize) -> String {
    let mut out = String::new();
    let t = tokens.max(1) as f64;
    for i in 0..N {
        let (ns, c) = (NS[i].load(Ordering::Relaxed), CALLS[i].load(Ordering::Relaxed));
        if c > 0 {
            out += &format!("  {:7.2} ms a token, {:5.0} calls a token: {}\n", ns as f64 / 1e6 / t, c as f64 / t, NAMES[i]);
        }
    }
    for ((card, what), (ns, c)) in &OPS.lock().unwrap_or_else(|e| e.into_inner()).0 {
        out += &format!("  {:7.2} ms a token, {:5.1} calls a token, {:6.0} us each: card {card}, {what}\n", *ns as f64 / 1e6 / t, *c as f64 / t, *ns as f64 / 1e3 / *c as f64);
    }
    out
}

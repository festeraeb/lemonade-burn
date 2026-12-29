//! Where a token's time goes: seconds by part of the pass, summed over a run. Off unless `LB_NC_TIMES=1` (then a span costs two clock
//! reads). Parts may nest only as listed: a product through the engine is counted under `products` and not under the part that asked.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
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
    *ON.get_or_init(|| std::env::var("LB_NC_TIMES").is_ok_and(|v| v == "1"))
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
    out
}

//! Vendored addition: what the program prefers where its user set no switch. Looked at when the first device or stream opens.

use core::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};

static MAPPED: AtomicBool = AtomicBool::new(false);
static SPIN_US: AtomicU32 = AtomicU32::new(0);
static TASKS: AtomicU32 = AtomicU32::new(32);

/// `ProfilingToken` id that asks `abandon_profile` for something else: hand what is queued to the card now. The client has a call for that
/// (`flush`) which waits for the device thread; this one goes with the launches and nobody waits.
pub const SUBMIT_NOW: u64 = u64::MAX - 1;

/// Map card memory on a discrete GPU whose whole memory the CPU can reach (`CUBECL_WGPU_BAR=0` or `1` wins).
pub fn prefer_mapped_card_memory(on: bool) {
    MAPPED.store(on, Relaxed);
}

/// Look for the end of a read-back this many microseconds before sleeping on it (`CUBECL_WGPU_POLL_SPIN_US` wins).
pub fn prefer_poll_spin(us: u32) {
    SPIN_US.store(us, Relaxed);
}

/// Hand launches to the card in groups of this many (`CUBECL_WGPU_MAX_TASKS` wins). A program that waits for the card many times a token wants
/// small groups: the card stands still while a group is put together.
pub fn prefer_tasks_max(n: u32) {
    TASKS.store(n.max(1), Relaxed);
}

pub(crate) fn tasks_max() -> usize {
    TASKS.load(Relaxed) as usize
}

#[allow(dead_code)]
pub(crate) fn mapped_card_memory() -> bool {
    std::env::var("CUBECL_WGPU_BAR").map_or_else(|_| MAPPED.load(Relaxed), |v| v == "1")
}

pub(crate) fn poll_spin() -> core::time::Duration {
    let us = std::env::var("CUBECL_WGPU_POLL_SPIN_US").ok().and_then(|v| v.trim().parse().ok());
    core::time::Duration::from_micros(us.unwrap_or_else(|| SPIN_US.load(Relaxed)) as u64)
}

//! Vendored addition: what the program prefers where its user set no switch. Looked at when the first device or stream opens.

use core::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};
use std::sync::Mutex;

static MAPPED: AtomicBool = AtomicBool::new(false);
static SPIN_US: AtomicU32 = AtomicU32::new(0);
static TASKS: AtomicU32 = AtomicU32::new(32);

/// `ProfilingToken` id that asks `abandon_profile` for something else: hand what is queued to the card now. The client has a call for that
/// (`flush`) which waits for the device thread; this one goes with the launches and nobody waits.
pub const SUBMIT_NOW: u64 = u64::MAX - 1;

/// As [`SUBMIT_NOW`], a token id: what is queued goes to the card, and the launches from here on are put together and kept back until [`GO`],
/// however many they are. For launches that wait for something the CPU is still computing: their commands are written meanwhile. Between the two
/// a stream takes no write, no read and no sync (it panics: the order of the queue would not be the program's any more).
pub const HOLD: u64 = u64::MAX - 2;
/// Write the commands of what is kept back now (else [`GO`] does it).
pub const READY: u64 = u64::MAX - 3;
/// What was kept back goes to the card, and nothing is kept back from here on.
pub const GO: u64 = u64::MAX - 4;

static WATCHED: Mutex<Vec<u64>> = Mutex::new(Vec::new());
static MADE: Mutex<Vec<usize>> = Mutex::new(Vec::new());

/// The next buffer of `bytes` bytes (a persistent allocation takes exactly that) shall lie where the CPU sees what a launch writes while the card
/// works on: in RAM, past the card's own cache (`VK_AMD_device_coherent_memory`). [`is_watched`] says whether it does.
pub fn next_is_watched(bytes: u64) {
    WATCHED.lock().expect("watched buffers").push(bytes);
}

/// Is the buffer this process sees at `address` one of those?
pub fn is_watched(address: usize) -> bool {
    MADE.lock().expect("watched buffers").contains(&address)
}

#[allow(dead_code)]
pub(crate) fn take_watched(bytes: u64) -> bool {
    let mut w = WATCHED.lock().expect("watched buffers");
    let at = w.iter().position(|&b| b == bytes);
    at.map(|i| w.swap_remove(i)).is_some()
}

#[allow(dead_code)]
pub(crate) fn watched_made(address: usize) {
    MADE.lock().expect("watched buffers").push(address);
}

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

//! The engine measures itself: how much of each card and of the RAM this process really uses, how fast it reads and writes, and
//! what it wrote down the last time it ran this way. No model has to know about it.
//!
//! * `GET /v1/memory`: the use now, in the form Lemonade's `memory_path` expects, and the highest use so far.
//! * One small file for each way of running (model file, cards, context, settings) in `LB_LEARNED_DIR`; not set:
//!   `/var/lib/lemonade/burn-learned` where that can be written; `0`: none. One line of JSON, a row as `lb-pack pick` reads them.
//! * [`spare_mb`]: the working memory this way of running needed the last time, for the next start.
//!
//! Where the numbers come from: AMD, the kernel's own count for this process (`/proc/self/fdinfo`; under HIP `/sys/class/kfd`).
//! NVIDIA, the driver library (NVML) for this process id. A card of which neither says anything is left out, never guessed.

use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct CardUse {
    /// PCI address, "0000:3d:00.0"
    pub pci: String,
    /// NVIDIA's "GPU-..."; empty on AMD
    pub uuid: String,
    pub name: String,
    pub bytes: u64,
}

// ------------------------------------------------------------------ AMD

/// Card memory by PCI address out of the texts of `/proc/PID/fdinfo/*`. A client that is open under several numbers counts once.
pub fn of_fdinfo(files: &[String]) -> BTreeMap<String, u64> {
    let mut seen = std::collections::BTreeSet::new();
    let mut by: BTreeMap<String, u64> = BTreeMap::new();
    for t in files {
        let get = |k: &str| t.lines().find_map(|l| l.strip_prefix(k)?.strip_prefix(':')).map(str::trim);
        let (Some(pci), Some(client)) = (get("drm-pdev"), get("drm-client-id")) else { continue };
        let Some(v) = get("drm-resident-vram").or_else(|| get("drm-memory-vram")) else { continue };
        let mut w = v.split_whitespace();
        let n = w.next().and_then(|n| n.parse::<u64>().ok()).unwrap_or(0);
        let unit = match w.next() { Some("KiB") => 1 << 10, Some("MiB") => 1 << 20, Some("GiB") => 1 << 30, _ => 1 };
        if seen.insert((pci.to_string(), client.to_string())) {
            *by.entry(pci.to_string()).or_default() += n * unit;
        }
    }
    by
}

fn fdinfo() -> Vec<String> {
    std::fs::read_dir("/proc/self/fdinfo").into_iter().flatten().flatten().filter_map(|e| std::fs::read_to_string(e.path()).ok()).filter(|t| t.contains("drm-pdev")).collect()
}

fn amd() -> Vec<CardUse> {
    let mut by = of_fdinfo(&fdinfo());
    // HIP: the compute driver counts by its own card number, whose PCI address is in the topology
    let own = PathBuf::from(format!("/sys/class/kfd/kfd/proc/{}", std::process::id()));
    for e in std::fs::read_dir(own).into_iter().flatten().flatten() {
        let n = e.file_name().to_string_lossy().into_owned();
        let Some(id) = n.strip_prefix("vram_") else { continue };
        let bytes = std::fs::read_to_string(e.path()).ok().and_then(|t| t.trim().parse::<u64>().ok()).unwrap_or(0);
        if let (Some(pci), true) = (kfd_pci(Path::new("/sys/class/kfd/kfd/topology/nodes"), id), bytes > 0) {
            let had = by.entry(pci).or_default();
            // memory from the compute driver can show up in both counts
            *had = (*had).max(bytes);
        }
    }
    by.into_iter().filter(|x| x.1 > 0).map(|(pci, bytes)| CardUse { name: String::new(), uuid: String::new(), pci, bytes }).collect()
}

/// Bytes the AMD driver could not keep on a card and put into RAM instead, from the same texts. It does this without an error, and the
/// work gets slower: Qwen 4 on an RX 6700 XT wrote 33 tokens a second instead of 53 with 343 MiB pushed out (2026-12-31).
pub fn pushed_out(files: &[String]) -> u64 {
    let mut seen = std::collections::BTreeSet::new();
    files.iter().filter_map(|t| {
        let get = |k: &str| t.lines().find_map(|l| l.strip_prefix(k)?.strip_prefix(':')).map(str::trim);
        let kib = |k: &str| get(k)?.strip_suffix("KiB")?.trim().parse::<u64>().ok();
        let new = seen.insert((get("drm-pdev")?.to_string(), get("drm-client-id")?.to_string()));
        new.then_some(kib("amd-requested-vram")?.saturating_sub(kib("drm-resident-vram")?) << 10)
    }).sum()
}

fn kfd_pci(nodes: &Path, gpu_id: &str) -> Option<String> {
    std::fs::read_dir(nodes).ok()?.flatten().find_map(|n| {
        if std::fs::read_to_string(n.path().join("gpu_id")).ok()?.trim() != gpu_id { return None; }
        let p = std::fs::read_to_string(n.path().join("properties")).ok()?;
        let get = |k: &str| p.lines().find_map(|l| l.strip_prefix(k)?.trim().parse::<u32>().ok());
        let (at, dom) = (get("location_id ")?, get("domain ").unwrap_or(0));
        Some(format!("{dom:04x}:{:02x}:{:02x}.{}", at >> 8 & 0xff, at >> 3 & 0x1f, at & 7))
    })
}

// ------------------------------------------------------------------ NVIDIA

#[cfg(target_os = "linux")]
mod nvml {
    use super::CardUse;
    use std::ffi::{c_char, c_int, c_uint, c_void, CStr};

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct Proc { pid: c_uint, bytes: u64, gi: c_uint, ci: c_uint }
    /// `nvmlPciInfo_t`
    #[repr(C)]
    struct Pci { legacy: [c_char; 16], domain: c_uint, bus: c_uint, device: c_uint, ids: c_uint, sub: c_uint, bus_id: [c_char; 32] }

    type Dev = *mut c_void;
    pub struct Nvml {
        count: unsafe extern "C" fn(*mut c_uint) -> c_int,
        at: unsafe extern "C" fn(c_uint, *mut Dev) -> c_int,
        procs: unsafe extern "C" fn(Dev, *mut c_uint, *mut Proc) -> c_int,
        uuid: unsafe extern "C" fn(Dev, *mut c_char, c_uint) -> c_int,
        name: unsafe extern "C" fn(Dev, *mut c_char, c_uint) -> c_int,
        pci: unsafe extern "C" fn(Dev, *mut Pci) -> c_int,
    }

    impl Nvml {
        pub fn open() -> Option<Self> {
            // SAFETY: the library stays loaded for the whole run; each symbol is cast to the type nvml.h gives it, and a missing one ends it here
            unsafe {
                let lib = libc::dlopen(c"libnvidia-ml.so.1".as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
                if lib.is_null() { return None; }
                let sym = |n: &CStr| { let p = libc::dlsym(lib, n.as_ptr()); (!p.is_null()).then_some(p) };
                let init: unsafe extern "C" fn() -> c_int = std::mem::transmute(sym(c"nvmlInit_v2")?);
                let me = Nvml {
                    count: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*mut c_uint) -> c_int>(sym(c"nvmlDeviceGetCount_v2")?),
                    at: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(c_uint, *mut Dev) -> c_int>(sym(c"nvmlDeviceGetHandleByIndex_v2")?),
                    procs: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(Dev, *mut c_uint, *mut Proc) -> c_int>(sym(c"nvmlDeviceGetComputeRunningProcesses_v3")?),
                    uuid: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(Dev, *mut c_char, c_uint) -> c_int>(sym(c"nvmlDeviceGetUUID")?),
                    name: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(Dev, *mut c_char, c_uint) -> c_int>(sym(c"nvmlDeviceGetName")?),
                    pci: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(Dev, *mut Pci) -> c_int>(sym(c"nvmlDeviceGetPciInfo_v3")?),
                };
                (init() == 0).then_some(me)
            }
        }

        pub fn of(&self, pid: u32) -> Vec<CardUse> {
            let mut out = vec![];
            // SAFETY: plain calls into the loaded library with buffers of the sizes that are passed along
            unsafe {
                let mut n = 0;
                if (self.count)(&mut n) != 0 { return out; }
                for i in 0..n {
                    let mut d: Dev = std::ptr::null_mut();
                    if (self.at)(i, &mut d) != 0 { continue; }
                    let mut list = [Proc::default(); 128];
                    let mut k = list.len() as c_uint;
                    if (self.procs)(d, &mut k, list.as_mut_ptr()) != 0 { continue; }
                    // all ones: the driver does not say
                    let bytes: u64 = list[..(k as usize).min(128)].iter().filter(|p| p.pid == pid && p.bytes != u64::MAX).map(|p| p.bytes).sum();
                    if bytes == 0 { continue; }
                    let word = |f: unsafe extern "C" fn(Dev, *mut c_char, c_uint) -> c_int| { let mut b = [0 as c_char; 96]; if f(d, b.as_mut_ptr(), 96) == 0 { CStr::from_ptr(b.as_ptr()).to_string_lossy().into_owned() } else { String::new() } };
                    let mut p: Pci = std::mem::zeroed();
                    let pci = if (self.pci)(d, &mut p) == 0 { format!("{:04x}:{:02x}:{:02x}.0", p.domain, p.bus, p.device) } else { String::new() };
                    out.push(CardUse { pci, uuid: word(self.uuid), name: word(self.name), bytes });
                }
            }
            out
        }
    }
}

fn cards_now() -> Vec<CardUse> {
    #[allow(unused_mut)]
    let mut v = amd();
    #[cfg(target_os = "linux")]
    {
        static N: OnceLock<Option<nvml::Nvml>> = OnceLock::new();
        if let Some(n) = N.get_or_init(nvml::Nvml::open) { v.extend(n.of(std::process::id())); }
    }
    v
}

/// (memory of its own, memory shared with other engines, file pages it has mapped), bytes
fn ram_now() -> (u64, u64, u64) {
    let t = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let get = |k: &str| t.lines().find_map(|l| l.strip_prefix(k)?.split_whitespace().next()?.parse::<u64>().ok()).unwrap_or(0) << 10;
    (get("RssAnon:"), get("RssShmem:"), get("RssFile:"))
}

// ------------------------------------------------------------------ what is written down

#[derive(Default)]
struct State {
    file: Option<PathBuf>,
    /// what this run was told: model, quant, ctx, settings, ...
    head: Value,
    /// the row of earlier runs
    old: Value,
    /// use of each card when the weights were on it, before the first token
    loaded: Vec<CardUse>,
    peak: Vec<CardUse>,
    /// the highest use while no picture was looked at
    calm: Vec<CardUse>,
    /// use of each card when the picture now looked at began
    picture: Option<Vec<CardUse>>,
    /// the most a picture of about the largest size took, bytes
    picture_bytes: u64,
    /// loading took this much more of a card than the engine had planned, bytes
    load_extra: u64,
    /// the room this start kept free, MB
    kept: Option<u64>,
    peak_ram: u64,
    longest_read: u64,
    requests: u64,
    /// the latest reading speed for each size of prompt (rounded down to a power of two)
    read: BTreeMap<u32, (u32, f64)>,
    /// the latest writing speeds
    write: Vec<f64>,
    failed_for_memory: bool,
    /// the engine's own rule for the room kept free, MB
    usual: u64,
    /// the most the driver kept pushed out into RAM while requests ran, bytes
    out: u64,
    /// what was out at the latest looks, two seconds apart
    outs: [u64; LOOKS],
    dirty: bool,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);
fn state<T>(f: impl FnOnce(&mut State) -> T) -> Option<T> { STATE.lock().unwrap_or_else(|e| e.into_inner()).as_mut().map(f) }

fn raise(peak: &mut Vec<CardUse>, now: &[CardUse]) {
    for c in now {
        match peak.iter_mut().find(|p| p.pci == c.pci) { Some(p) => p.bytes = p.bytes.max(c.bytes), None => peak.push(c.clone()) }
    }
}

/// "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf" -> ("Qwen4-35B-A3B", "Q4_K_XL"), the way `lb-pack pick` compares them.
pub fn model_and_quant(path: &Path) -> (String, String) {
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
    let stem = match stem.rsplit_once("-of-") { Some((a, n)) if n.bytes().all(|b| b.is_ascii_digit()) => a.rsplit_once('-').map_or(a, |x| x.0), _ => stem };
    let is = |w: &str| { let u = w.to_ascii_uppercase(); let b = u.strip_prefix('I').unwrap_or(&u); b.strip_prefix('Q').is_some_and(|r| r.starts_with(|c: char| c.is_ascii_digit())) || ["F16", "BF16", "F32"].contains(&u.as_str()) };
    match stem.rsplit_once('-') {
        Some((a, q)) if is(q) => (a.strip_suffix("-UD").unwrap_or(a).to_string(), q.to_string()),
        _ => (stem.to_string(), String::new()),
    }
}

/// Settings that change what a run needs, sorted. Not the ones that only say where files are, and not the spare memory, which is
/// what is being learned.
fn settings() -> Vec<String> {
    const NOT: [&str; 9] = ["LB_LEARNED", "LB_SAVED_READS", "LB_CAPTURE", "LB_SCRAPE", "LB_TRACE", "LB_Q4_SPARE_MB", "LB_ROUTE", "LB_REQUEST", "LB_WARMUP"];
    let mut v: Vec<String> = std::env::vars().filter(|(k, _)| k.starts_with("LB_") && !NOT.iter().any(|n| k.starts_with(n))).map(|(k, x)| format!("{k}={x}")).collect();
    v.extend(["CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"].iter().filter_map(|k| std::env::var(k).ok().map(|x| format!("{k}={x}"))));
    v.sort();
    v
}

/// FNV-1a: the same words give the same file name in every build.
fn key(words: &str) -> String { format!("{:016x}", words.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3))) }

fn folder() -> Option<PathBuf> {
    let d = match std::env::var("LB_LEARNED_DIR") {
        Ok(v) if v.trim().is_empty() || v == "0" => return None,
        Ok(v) => PathBuf::from(v),
        Err(_) => { let home = Path::new("/var/lib/lemonade"); if !home.is_dir() { return None; } home.join("burn-learned") }
    };
    std::fs::create_dir_all(&d).ok()?;
    Some(d)
}

/// Before the model is loaded: what this run is, and what an earlier one wrote down about it. `args`: the command line's own settings.
pub fn begin(model: &Path, ctx: usize, args: &str) {
    let (name, quant) = model_and_quant(model);
    let set = settings();
    let id = key(&format!("{}|{ctx}|{args}|{}", model.display(), set.join(" ")));
    let file = folder().map(|d| d.join(format!("{}-{id}.json", name.chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).take(60).collect::<String>())));
    let old = file.as_ref().and_then(|f| std::fs::read_to_string(f).ok()).and_then(|t| serde_json::from_str(&t).ok()).unwrap_or(Value::Null);
    let head = json!({"id": id, "model": name, "quant": quant, "engine": "lemonade-burn", "recipe": "as-it-ran", "ctx": ctx, "settings": set.into_iter().chain([args.to_string()]).filter(|s| !s.is_empty()).collect::<Vec<_>>()});
    *STATE.lock().unwrap_or_else(|e| e.into_inner()) = Some(State { file, head, old, ..Default::default() });
    if let Err(e) = std::thread::Builder::new().name("lb-learned".into()).spawn(|| loop {
        std::thread::sleep(Duration::from_secs(2));
        look();
    }) { eprintln!("lemonade-burn-server: no thread for the memory watch: {e}"); }
}

fn look() {
    let (now, ram, out) = (cards_now(), ram_now(), pushed_out(&fdinfo()));
    let write = state(|s| {
        let before = (s.peak.clone(), s.peak_ram);
        // while the weights come in, buffers move about: only once requests run does it count
        if s.requests > 0 { s.dirty |= stays_out(s, out); }
        s.see(&now);
        s.peak_ram = s.peak_ram.max(ram.0);
        s.dirty |= s.requests > 0 && before != (s.peak.clone(), s.peak_ram);
        std::mem::take(&mut s.dirty).then(|| s.file.clone().map(|f| (f, row(s)))).flatten()
    }).flatten();
    if let Some((f, r)) = write { save(&f, &r); }
}

fn save(f: &Path, r: &Value) {
    let tmp = f.with_extension(format!("{}.new", std::process::id()));
    if let Err(e) = std::fs::write(&tmp, format!("{r}\n")).and_then(|_| std::fs::rename(&tmp, f)) {
        static ONCE: OnceLock<()> = OnceLock::new();
        ONCE.get_or_init(|| eprintln!("lemonade-burn-server: {}: {e} (what this run learns is not kept)", f.display()));
    }
}

/// The weights are where they belong and no token was read yet.
pub fn loaded() {
    let now = cards_now();
    state(|s| { s.see(&now); s.calm = now.clone(); s.loaded = now; });
}

/// A request ended well. `read` tokens were not in memory from before.
pub fn request(read: usize, ms_read: Option<f64>, wrote: usize, ms_write: Option<f64>) {
    let now = cards_now();
    state(|s| {
        s.see(&now);
        s.requests += 1;
        s.longest_read = s.longest_read.max(read as u64);
        // short ones say more about the clock than about the engine
        if let Some(ms) = ms_read.filter(|ms| read >= 128 && *ms > 0.0) { s.read.insert(1 << read.ilog2(), (read as u32, read as f64 / ms * 1e3)); }
        if let Some(ms) = ms_write.filter(|ms| wrote >= 32 && *ms > 0.0) { s.write.push(wrote as f64 / ms * 1e3); if s.write.len() > 31 { s.write.remove(0); } }
        s.dirty = true;
    });
}

/// A request or the start failed; `why` as the driver said it. Written at once: the process may not live to the next look.
pub fn failed(why: &str) {
    let w = why.to_lowercase();
    if !["out of memory", "outofmemory", "out_of_memory", "can't allocate", "cannot allocate", "outofdevicememory"].iter().any(|x| w.contains(x)) { return; }
    let got = state(|s| { s.failed_for_memory = true; s.file.clone().map(|f| (f, row(s))) }).flatten();
    if let Some((f, r)) = got { save(&f, &r); }
}

/// The highest use beyond the weights, over all cards: what the work itself needs.
fn work(s: &State) -> Option<u64> {
    if s.loaded.is_empty() { return None; }
    let grown = lb_card_profile::CONTEXT_GROWN.load(std::sync::atomic::Ordering::Relaxed);
    more_than(&s.loaded, &s.calm).map(|b| b.saturating_sub(grown))
}

/// The largest growth of a card from `a` to `b`.
fn more_than(a: &[CardUse], b: &[CardUse]) -> Option<u64> { a.iter().filter_map(|l| b.iter().find(|p| p.pci == l.pci).map(|p| p.bytes.saturating_sub(l.bytes))).max() }

impl State {
    fn see(&mut self, now: &[CardUse]) {
        raise(&mut self.peak, now);
        if self.picture.is_none() { raise(&mut self.calm, now); }
    }
}

/// A picture on its way through the picture part. What the card holds meanwhile is the picture's, not the text's. Drop it when the picture's
/// memory was given back.
pub struct Looking;

impl Looking {
    pub fn start() -> Looking {
        let now = cards_now();
        state(|s| s.picture = Some(now));
        Looking
    }

    /// The picture is through and its memory not given back yet. `cells` of at most `most`: a small one says nothing about the largest.
    pub fn through(&self, cells: usize, most: usize) {
        let now = cards_now();
        state(|s| {
            raise(&mut s.peak, &now);
            if let Some(took) = s.picture.as_ref().and_then(|b| more_than(b, &now)).filter(|_| cells * 10 >= most * 9) {
                s.picture_bytes = s.picture_bytes.max(took);
                s.dirty = true;
            }
        });
    }
}

impl Drop for Looking {
    fn drop(&mut self) { state(|s| s.picture = None); }
}

/// The room this start keeps free for the work, for an engine that has no `LB_Q4_SPARE_MB`.
pub fn kept(mb: u64) { state(|s| s.kept = Some(mb)); }

/// After loading, a card had this many bytes less than planned.
pub fn load_extra(bytes: u64) { state(|s| s.load_extra = bytes); }

/// What loading took beyond the plan the last time, MB.
pub fn load_extra_mb() -> u64 { state(|s| s.old["load_extra_bytes"].as_u64().unwrap_or(0).div_ceil(1_000_000)).unwrap_or(0) }

fn row(s: &State) -> Value {
    let mut r = s.head.clone();
    let most = |k: &str, now: u64| s.old[k].as_u64().unwrap_or(0).max(now);
    r["cards_at"] = json!(s.peak.iter().map(|c| &c.pci).collect::<Vec<_>>());
    r["card_names"] = json!(s.peak.iter().map(|c| &c.name).collect::<Vec<_>>());
    r["card_bytes"] = json!(s.peak.iter().map(|c| c.bytes).collect::<Vec<_>>());
    r["loaded_bytes"] = json!(s.loaded.iter().map(|c| c.bytes).collect::<Vec<_>>());
    r["ram_bytes"] = json!(s.peak_ram);
    r["work_bytes"] = json!(most("work_bytes", work(s).unwrap_or(0)));
    let (pic, extra) = (most("picture_bytes", s.picture_bytes), most("load_extra_bytes", s.load_extra));
    if pic > 0 { r["picture_bytes"] = json!(pic); }
    if extra > 0 { r["load_extra_bytes"] = json!(extra); }
    r["longest_read"] = json!(most("longest_read", s.longest_read));
    r["requests"] = json!(s.old["requests"].as_u64().unwrap_or(0) + s.requests);
    // sizes and speeds this run has not seen stay from the run before
    let mut read: BTreeMap<u32, (u32, f64)> = s.old["lanes"][0]["read"].as_array().into_iter().flatten().filter_map(|p| { let n = p[0].as_u64()? as u32; Some((1 << n.checked_ilog2()?, (n, p[1].as_f64()?))) }).collect();
    read.extend(s.read.iter());
    let mut w = s.write.clone();
    w.sort_by(f64::total_cmp);
    let text = w.get(w.len() / 2).copied().or(s.old["lanes"][0]["write"]["text"].as_f64());
    let tenth = |x: f64| (x * 10.0).round() / 10.0;
    r["lanes"] = json!([{"read": read.values().map(|(n, t)| json!([n, tenth(*t)])).collect::<Vec<_>>(), "write": text.map_or(json!({}), |t| json!({"text": tenth(t)}))}]);
    // memory ran out with this much set aside: the next start sets aside more. A run that then works does not forget it.
    let used = s.kept.or_else(|| std::env::var("LB_Q4_SPARE_MB").ok().and_then(|v| v.parse::<u64>().ok()));
    let short = s.old["too_little_mb"].as_u64().unwrap_or(0).max(if s.failed_for_memory { used.unwrap_or(1) } else { 0 });
    if short > 0 { r["too_little_mb"] = json!(short); }
    // the driver put part of the card's memory into RAM: so much more room, and 200 MB, next time. Not forgotten by a run that then fits.
    let more = if s.out > PUSHED { used.unwrap_or(s.usual) + s.out / 1_000_000 + 200 } else { 0 };
    let needs = s.old["needs_mb"].as_u64().unwrap_or(0).max(more);
    if needs > 0 { r["needs_mb"] = json!(needs); }
    r["pushed_out_bytes"] = json!(s.out);
    let day = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs() / 86_400);
    r["date"] = json!(iso(day as i64));
    r["source"] = json!("the engine itself");
    r["note"] = json!(format!("{} requests, the longest prompt read {} tokens", r["requests"], r["longest_read"]));
    r
}

fn iso(days: i64) -> String {
    let z = days + 719_468;
    let (era, doe) = (z.div_euclid(146_097), z.rem_euclid(146_097));
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    format!("{:04}-{m:02}-{:02}", yoe + era * 400 + i64::from(m <= 2), doy - (153 * mp + 2) / 5 + 1)
}

/// Card memory to leave free for the work, in MB, from what earlier runs of the same kind needed; `usual` is the engine's own
/// rule. `None`: nothing to go by, or the longest prompt was shorter than one batch, so that the work was never at its largest.
/// `picture`: MB on top for a picture of the largest size, by rule (0: this card sees none).
pub fn spare_mb(usual: u64, picture: u64, batch: usize) -> Option<u64> { state(|s| { s.usual = usual + picture; spare_with(&s.old, usual, picture, batch) }).flatten() }

/// How many looks in a row memory must be out of the card. A buffer that was asked for and is not on the card yet looks the same for a
/// moment: a WX 5100 with 1.1 GB free had 72 MB "out" once, and 22 MB a little later (2026-12-31).
const LOOKS: usize = 4;

/// Takes one look; true when more than ever before was out during all the latest ones.
fn stays_out(s: &mut State, now: u64) -> bool {
    s.outs.rotate_left(1);
    s.outs[LOOKS - 1] = now;
    let kept = s.outs.iter().copied().min().unwrap_or(0);
    let more = kept > s.out;
    s.out = s.out.max(kept);
    more
}

/// Less than this out of the card is no sign of a full one.
const PUSHED: u64 = 64_000_000;

#[cfg(test)]
fn spare_from(old: &Value, usual: u64, batch: usize) -> Option<u64> { spare_with(old, usual, 0, batch) }

fn spare_with(old: &Value, usual: u64, picture: u64, batch: usize) -> Option<u64> {
    let short = old["too_little_mb"].as_u64().unwrap_or(0);
    // 1: it ran out with the engine's own rule, so half more than that
    let short = if short == 1 { usual + picture } else { short };
    if short > 0 { return Some((short + short / 2).max(usual + picture)); }
    let needs = old["needs_mb"].as_u64().filter(|n| *n > 0);
    // the two are learned apart: a text can be long before the first picture comes, and the other way round
    let text = text_by_use(old, batch);
    // a tenth and 100 MB over the largest one seen; one of about the largest size, or it is not in the row
    let seen = old["picture_bytes"].as_u64().filter(|b| *b > 0 && picture > 0).map(|b| (b + b / 10) / 1_000_000 + 100);
    let both = (text.is_some() || seen.is_some()).then(|| text.unwrap_or(usual) + seen.unwrap_or(picture));
    both.max(needs)
}

fn text_by_use(old: &Value, batch: usize) -> Option<u64> {
    let need = old["work_bytes"].as_u64().filter(|b| *b > 0)?;
    if old["longest_read"].as_u64()? < batch as u64 || old["requests"].as_u64()? < 3 { return None; }
    // a tenth and 200 MB over what was seen
    Some((need + need / 10) / 1_000_000 + 200)
}

/// `GET /v1/memory`
pub fn report() -> Value {
    let (now, (ram, shared, mapped)) = (cards_now(), ram_now());
    let peak = state(|s| { s.see(&now); s.peak.clone() }).unwrap_or_default();
    let devices: Vec<Value> = now.iter().map(|c| json!({"uuid": if c.uuid.is_empty() { &c.pci } else { &c.uuid }, "pci": c.pci, "bytes": c.bytes, "evictable": true,
        "peak_bytes": peak.iter().find(|p| p.pci == c.pci).map_or(c.bytes, |p| p.bytes)})).collect();
    json!({"schema": "lemonade-burn.memory.v1", "devices": devices, "pinned_host": lb_card_profile::PAGE_LOCKED.load(std::sync::atomic::Ordering::Relaxed), "remote": 0, "disk": 0,
        "ram": {"own": ram, "shared": shared, "mapped_file": mapped}, "pushed_out": pushed_out(&fdinfo()), "learned": state(|s| s.old.clone()).unwrap_or(Value::Null)})
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_client_open_twice_counts_once() {
        let f = |pci: &str, id: u32, v: &str| format!("pos:\t0\ndrm-driver:\tamdgpu\ndrm-client-id:\t{id}\ndrm-pdev:\t{pci}\n{v}\n");
        let by = of_fdinfo(&[f("0000:da:00.0", 7, "drm-memory-vram:\t1024 KiB\ndrm-resident-vram:\t1024 KiB"), f("0000:da:00.0", 7, "drm-resident-vram:\t1024 KiB"), f("0000:da:00.0", 8, "drm-resident-vram:\t2 MiB"), f("0000:3d:00.0", 9, "drm-memory-vram:\t5 KiB"), "pos: 0".into()]);
        assert_eq!(by, [("0000:da:00.0".to_string(), 3 << 20), ("0000:3d:00.0".to_string(), 5 << 10)].into());
    }

    #[test]
    fn names_of_files() {
        for (f, m, q) in [("/m/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", "Qwen4-35B-A3B", "Q4_K_XL"), ("Muse-Glimmer-IQ4_XS.gguf", "Muse-Glimmer", "IQ4_XS"), ("nemochonk.gguf", "nemochonk", ""), ("Qwen3-Coder.gguf", "Qwen3-Coder", "")] {
            assert_eq!(model_and_quant(Path::new(f)), (m.to_string(), q.to_string()));
        }
    }

    #[test]
    fn the_next_start_learns_only_from_real_work() {
        let old = |work: u64, longest: u64, n: u64| json!({"work_bytes": work, "longest_read": longest, "requests": n});
        assert_eq!(spare_from(&Value::Null, 1038, 256), None);
        assert_eq!(spare_from(&old(500_000_000, 200, 9), 1038, 256), None);
        assert_eq!(spare_from(&old(500_000_000, 4000, 2), 1038, 256), None);
        assert_eq!(spare_from(&old(500_000_000, 4000, 9), 1038, 256), Some(750));
        // more than the rule: also right, that card would have run out
        assert_eq!(spare_from(&old(2_000_000_000, 4000, 9), 1038, 256), Some(2400));
        // it ran out once: never less than the rule again
        let mut o = old(500_000_000, 4000, 9);
        o["too_little_mb"] = json!(750);
        assert_eq!(spare_from(&o, 1038, 256), Some(1125));
        assert_eq!(spare_from(&json!({"too_little_mb": 1}), 1038, 256), Some(1557));
    }

    #[test]
    fn what_the_driver_pushed_out_is_kept_free_next_time() {
        // as read on the RX 6700 XT, once more for the same client
        let t = "drm-client-id:\t8365\ndrm-pdev:\t0000:b1:00.0\ndrm-resident-vram:\t11880852 KiB\namd-requested-vram:\t12223892 KiB\n".to_string();
        assert_eq!(pushed_out(&[t.clone(), t]), 343_040 << 10);
        assert_eq!(pushed_out(&["drm-client-id:\t1\ndrm-pdev:\tx\ndrm-resident-vram:\t9 KiB\namd-requested-vram:\t5 KiB\n".into(), "pos: 0".into()]), 0);
        let mut s = State { head: json!({}), usual: 1038, out: 343_040 << 10, requests: 3, ..Default::default() };
        let r = row(&s);
        assert_eq!(r["needs_mb"], json!(1038 + 351 + 200));
        // the run after that fits, and does not forget; its small use of the work does not win either
        s.old = json!({"needs_mb": 789, "work_bytes": 35_000_000, "longest_read": 4000, "requests": 6});
        s.out = 0;
        assert_eq!(row(&s)["needs_mb"], json!(789));
        assert_eq!(spare_from(&s.old, 1038, 256), Some(789));
        // out for a moment is not out: the WX 5100's 72 MB between smaller ones
        let mut m = State::default();
        for x in [22, 72, 72, 33, 72, 22, 22] { stays_out(&mut m, x << 20); }
        assert_eq!(m.out, 33 << 20);
        // the RX 6700 XT's stayed
        for _ in 0..LOOKS { stays_out(&mut m, 335 << 20); }
        assert_eq!(m.out, 335 << 20);
        // a little is no sign of a full card
        s.old = Value::Null;
        s.out = 5_000_000;
        assert!(row(&s)["needs_mb"].is_null());
    }

    #[test]
    fn pictures_and_text_are_learned_apart() {
        let text = |b: u64| json!({"work_bytes": b, "longest_read": 4000, "requests": 9});
        // no picture of the largest size yet: the rule for it stays
        assert_eq!(spare_with(&text(100_000_000), 1038, 1600, 256), Some(310 + 1600));
        assert_eq!(spare_with(&json!({"picture_bytes": 1_000_000_000u64}), 1038, 1600, 256), Some(1038 + 1200));
        let mut both = text(100_000_000);
        both["picture_bytes"] = json!(1_000_000_000u64);
        assert_eq!(spare_with(&both, 1038, 1600, 256), Some(310 + 1200));
        // a card without pictures
        assert_eq!(spare_with(&both, 1038, 0, 256), Some(310));
        assert_eq!(spare_with(&Value::Null, 1038, 1600, 256), None);
        both["needs_mb"] = json!(2000);
        assert_eq!(spare_with(&both, 1038, 1600, 256), Some(2000));
        both["too_little_mb"] = json!(1510);
        assert_eq!(spare_with(&both, 1038, 1600, 256), Some(2638));
        // use while a picture is looked at is not the text's
        let mut s = State { loaded: vec![card(1000)], calm: vec![card(1000)], ..Default::default() };
        s.see(&[card(1300)]);
        s.picture = Some(vec![card(1300)]);
        s.see(&[card(9000)]);
        s.picture = None;
        s.see(&[card(1200)]);
        assert_eq!((work(&s), s.peak[0].bytes), (Some(300), 9000));
    }

    fn card(bytes: u64) -> CardUse { CardUse { pci: "a".into(), bytes, ..Default::default() } }

    #[test]
    fn a_row_keeps_what_this_run_has_not_seen() {
        let old = json!({"work_bytes": 900, "longest_read": 5000, "requests": 4, "lanes": [{"read": [[300, 100.0], [4100, 900.0]], "write": {"text": 30.0}}]});
        let mut s = State { head: json!({"model": "m"}), old, loaded: vec![card(1000)], peak: vec![card(1500)], calm: vec![card(1500)], requests: 1, longest_read: 280, ..Default::default() };
        s.read.insert(256, (280, 120.0));
        let r = row(&s);
        assert_eq!((r["work_bytes"].as_u64(), r["longest_read"].as_u64(), r["requests"].as_u64()), (Some(900), Some(5000), Some(5)));
        assert_eq!(r["lanes"][0], json!({"read": [[280, 120.0], [4100, 900.0]], "write": {"text": 30.0}}));
        assert!(r["too_little_mb"].is_null());
        s.failed_for_memory = true;
        assert!(row(&s)["too_little_mb"].as_u64().unwrap() >= 1);
    }

    #[test]
    fn days() { assert_eq!((iso(0), iso(19_782)), ("1970-01-01".to_string(), "2024-02-29".to_string())); }
}

//! inkling2-check: parity of the Inkling-2-Mini CPU reference against llama.cpp reference files.
//!
//! Reference files, as written by `scripts/inkling2/run_ref.sh` (evalcb.cpp, ref_logits.c):
//! - `<ref>/<i>/dump/<name>-<slot>.bin` (f32) or `.i32` (integer tensors), raw little-endian, with a
//!   `<name>-<slot>.meta` sidecar: one JSON line `{"dtype":..,"ne":[4 dims]}` per appended chunk
//!   (one per ubatch / decode call, in evaluation order). Model-level tensors have no `-<slot>`.
//! - `<ref>/ids.txt`: one prompt per line, space-separated ids, no BOS.
//! - `<ref>/logits.f32`, `<ref>/logits1.f32`: `[total tokens][n_vocab]` f32 (batched / token by
//!   token), prompts concatenated in ids.txt order. n_vocab is inferred from the file size; only
//!   the first `n_vocab_unpadded` columns are compared.
//! - `<ref>/greedy.jsonl`: `{"prompt": i, "ids": [...], "gen": [...]}` per prompt.
//!
//! Modes (any combination; one JSON line per result to `--out`, then a final `gate` line):
//! - `--isolate all|s1,s2` (needs `--ref-dir`): every op fed the reference dump of its input
//!   tap(s), output compared with the reference dump of its output tap -> `iso` lines.
//! - chain (`--ref-dir`, unless `--skip-chain`): our `forward_all` with taps, every tapped name
//!   with a reference -> `slot` lines, expert sets -> `experts` lines.
//! - `--ref-logits [--ref-logits1]`: teacher-forced logits -> `pos` lines.
//! - `--gen N --expect greedy.jsonl`: greedy continuation -> `gen` lines.
//!
//! Reference names: one table maps our tap names (`lb_inkling2::tap`) to llama.cpp's names
//! (`--list-taps` prints it; `--ref-names FILE` with lines `ours=theirs` overrides entries,
//! `ours=` disables one). A missing reference file gives a `missing` line and the run goes on.
//!
//! `--self-dump DIR` writes OUR taps / logits / greedy ids for the prompt in the reference format
//! (as prompt 2 of DIR/ids.txt, after a 3-token dummy prompt 1 so offsets are exercised), to
//! check this tool end to end without llama.cpp.

use anyhow::{anyhow, bail, Context, Result};
use clap::Parser;
use lb_gguf::GgufSet;
use lb_inkling2::attn::{conv_off_ffn, conv_region, conv_state_len};
use lb_inkling2::math::{convolve_step, norm_row, sigmoid, MIX_EPS};
use lb_inkling2::model::column;
use lb_inkling2::{depth_mix, route, tap, AttnInputs, Cache, Config, Model, SlotKv, Taps};
use serde_json::{json, Value};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

/// Gate thresholds (Task 9 / global constraints).
const ISO_MAX_REL_L2: f64 = 1e-3;
/// Expert agreement counts only tokens whose reference 8th-vs-9th biased-score margin exceeds this.
const EXPERT_MARGIN: f32 = 1e-3;
/// A greedy divergence is accepted when our top-1 minus top-2 at that step is below this.
const GREEDY_MARGIN: f32 = 1e-2;

#[derive(Parser)]
#[command(about = "Inkling-2-Mini parity against llama.cpp reference files")]
struct Args {
    /// Model GGUF (not needed for --list-taps).
    #[arg(long)]
    model: Option<PathBuf>,
    /// ids file: one prompt per line, space-separated token ids (no BOS).
    #[arg(long)]
    ids: Option<PathBuf>,
    /// 1-based line of --ids to use as the prompt.
    #[arg(long, default_value_t = 1)]
    line: usize,
    /// Reference dump directory: DIR/<line>/dump if that exists, else DIR itself.
    #[arg(long)]
    ref_dir: Option<PathBuf>,
    /// Isolated per-op parity on these slots: `all` (execution order) or a comma list.
    #[arg(long)]
    isolate: Option<String>,
    /// With --ref-dir, skip the chain comparison (and the forward pass if nothing else needs it).
    #[arg(long, default_value_t = false)]
    skip_chain: bool,
    /// Reference batched logits ([total tokens][n_vocab] f32).
    #[arg(long)]
    ref_logits: Option<PathBuf>,
    /// Reference token-by-token logits (same layout), for the reference's own top-1 agreement.
    #[arg(long)]
    ref_logits1: Option<PathBuf>,
    /// Greedy continuation length.
    #[arg(long, default_value_t = 0)]
    gen: usize,
    /// Expected greedy ids (greedy.jsonl).
    #[arg(long)]
    expect: Option<PathBuf>,
    /// JSON-lines output (stdout if absent).
    #[arg(long)]
    out: Option<PathBuf>,
    /// Print the tap-name table (after --ref-names overrides) and exit.
    #[arg(long, default_value_t = false)]
    list_taps: bool,
    /// Name overrides, lines `ours=theirs` (`ours=` disables an entry; `#` comments).
    #[arg(long)]
    ref_names: Option<PathBuf>,
    /// Write our own taps / logits / greedy ids in the reference format into DIR and exit.
    #[arg(long)]
    self_dump: Option<PathBuf>,
    #[arg(long, env = "LB_THREADS", default_value_t = 8)]
    threads: usize,
}

// ---------------------------------------------------------------- metrics

/// A non-finite value on either side, or a non-finite result, is an infinite error: no metric
/// may report a NaN or inf as agreement.
fn finite_or_inf(a: &[f32], r: &[f32], f: impl FnOnce() -> f64) -> f64 {
    if a.iter().chain(r).any(|v| !v.is_finite()) {
        return f64::INFINITY;
    }
    let v = f();
    if v.is_finite() {
        v
    } else {
        f64::INFINITY
    }
}

/// `|a - r| / |r|` over one row (f64; a zero reference row with a zero difference gives 0;
/// any NaN or inf gives inf).
fn rel_l2(a: &[f32], r: &[f32]) -> f64 {
    finite_or_inf(a, r, || {
        let num: f64 = a.iter().zip(r).map(|(x, y)| ((*x as f64) - (*y as f64)).powi(2)).sum::<f64>().sqrt();
        let den: f64 = r.iter().map(|y| (*y as f64).powi(2)).sum::<f64>().sqrt();
        if num == 0.0 {
            0.0
        } else {
            num / den.max(1e-30)
        }
    })
}

/// `max|a - r| / max|r|` over one row (any NaN or inf gives inf).
fn max_rel(a: &[f32], r: &[f32]) -> f64 {
    finite_or_inf(a, r, || {
        let ma = a.iter().zip(r).map(|(x, y)| ((*x as f64) - (*y as f64)).abs()).fold(0.0, pmax);
        let mr = r.iter().map(|y| (*y as f64).abs()).fold(0.0, pmax);
        if ma == 0.0 {
            0.0
        } else {
            ma / mr.max(1e-30)
        }
    })
}

/// Max over rows of width `w` of (`rel_l2`, `max_rel`), NaN-propagating.
fn errs(a: &[f32], r: &[f32], w: usize) -> (f64, f64) {
    assert_eq!(a.len(), r.len());
    a.chunks_exact(w).zip(r.chunks_exact(w)).fold((0.0, 0.0), |(x, y), (ar, rr)| (pmax(x, rel_l2(ar, rr)), pmax(y, max_rel(ar, rr))))
}

fn log_softmax(x: &[f32]) -> Vec<f64> {
    let mx = x.iter().fold(f64::NEG_INFINITY, |m, &v| m.max(v as f64));
    let lse = mx + x.iter().map(|&v| (v as f64 - mx).exp()).sum::<f64>().ln();
    x.iter().map(|&v| v as f64 - lse).collect()
}

/// KL(softmax(r) || softmax(a)) for logit rows `r` (reference) and `a` (ours); inf on any NaN/inf.
fn kl(r: &[f32], a: &[f32]) -> f64 {
    finite_or_inf(a, r, || {
        let (lr, la) = (log_softmax(r), log_softmax(a));
        lr.iter().zip(&la).map(|(p, q)| p.exp() * (p - q)).sum()
    })
}

/// `k`-th minus `(k+1)`-th largest value.
fn margin_k(v: &[f32], k: usize) -> f32 {
    assert!(v.len() > k && k > 0);
    let mut s = v.to_vec();
    s.sort_by(|a, b| b.total_cmp(a));
    s[k - 1] - s[k]
}

/// 8th minus 9th largest value (the top-8 router cut; `margin_k` with k = 8).
#[cfg(test)]
fn margin_8_9(v: &[f32]) -> f32 {
    margin_k(v, 8)
}

/// (argmax, top-1 minus top-2).
fn top1(v: &[f32]) -> (usize, f32) {
    let (mut i1, mut v1, mut v2) = (0usize, f32::NEG_INFINITY, f32::NEG_INFINITY);
    for (i, &x) in v.iter().enumerate() {
        if x > v1 {
            (v2, v1, i1) = (v1, x, i);
        } else if x > v2 {
            v2 = x;
        }
    }
    (i1, v1 - v2)
}

// ---------------------------------------------------------------- tap-name table

#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind {
    F32,
    I32,
}

#[derive(Clone, Debug)]
struct TapRef {
    ours: &'static str,
    /// Reference base name (`None` = not compared).
    theirs: Option<String>,
    kind: Kind,
    /// Model-level tensor (no `-<slot>` suffix).
    bare: bool,
}

#[derive(Clone, Debug)]
struct Table(Vec<TapRef>);

impl Table {
    /// Best guesses: llama.cpp's `cb()` names where known (`ffn_moe_*`, `ffn_out`, `l_out`,
    /// `result_*`), our provisional names elsewhere. Part B aligns them with `--ref-names`.
    fn default_table() -> Self {
        let mut v = Vec::new();
        let mut add = |ours: &'static str, kind: Kind, bare: bool| v.push(TapRef { ours, theirs: Some(ours.to_string()), kind, bare });
        add(tap::INP_EMBD, Kind::F32, true);
        add(tap::INP_NORM, Kind::F32, true);
        for n in [tap::LAYER_INP, tap::ATTN_MIX, tap::LOOP_MSG] {
            add(n, Kind::F32, false);
        }
        for n in tap::ATTN_CTRL.iter().chain(&tap::ATTN_NORM) {
            add(n, Kind::F32, false);
        }
        for n in [
            tap::ATTN_Q,
            tap::ATTN_K,
            tap::ATTN_V,
            tap::ATTN_REL,
            tap::ATTN_SINK,
            tap::ATTN_GATED,
            tap::ATTN_OUT,
            tap::FFN_INP,
            tap::FFN_MIX,
            tap::FFN_CTRL,
            tap::FFN_NORM,
            tap::FFN_MOE_LOGITS,
            tap::FFN_MOE_PROBS,
        ] {
            add(n, Kind::F32, false);
        }
        add(tap::FFN_MOE_TOPK, Kind::I32, false);
        for n in [tap::FFN_MOE_WEIGHTS, tap::FFN_MOE_OUT, tap::FFN_OUT, tap::L_OUT] {
            add(n, Kind::F32, false);
        }
        for n in [tap::RESULT_MIX, tap::RESULT_NORM, tap::RESULT_OUTPUT] {
            add(n, Kind::F32, true);
        }
        Table(v)
    }

    /// Apply `ours=theirs` lines (`ours=` disables; blank lines and `#` comments ignored).
    fn apply_overrides(&mut self, text: &str) -> Result<()> {
        for (i, raw) in text.lines().enumerate() {
            let line = raw.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let (o, t) = line.split_once('=').ok_or_else(|| anyhow!("ref-names line {}: expected ours=theirs: {raw:?}", i + 1))?;
            let (o, t) = (o.trim(), t.trim());
            let e = self.0.iter_mut().find(|e| e.ours == o).ok_or_else(|| anyhow!("ref-names line {}: unknown tap {o:?} (see --list-taps)", i + 1))?;
            e.theirs = (!t.is_empty()).then(|| t.to_string());
        }
        Ok(())
    }

    fn get(&self, ours: &str) -> Option<&TapRef> {
        self.0.iter().find(|e| e.ours == ours)
    }

    fn print(&self) {
        println!("# ours\ttheirs\tkind\tscope");
        for e in &self.0 {
            let k = if e.kind == Kind::I32 { "i32" } else { "f32" };
            let s = if e.bare { "model" } else { "layer" };
            println!("{}\t{}\t{k}\t{s}", e.ours, e.theirs.as_deref().unwrap_or("-"));
        }
    }
}

// ---------------------------------------------------------------- reference dumps

/// Reference rows: `n` tokens of width `w` (row-major, token-major).
#[derive(Clone, Debug)]
struct Rows {
    data: Vec<f32>,
    w: usize,
    n: usize,
}

impl Rows {
    /// The last `k` rows.
    fn last(&self, k: usize) -> &[f32] {
        &self.data[(self.n - k) * self.w..]
    }
}

#[derive(Debug)]
enum Got {
    Rows(Rows),
    /// No table entry (or disabled).
    NoEntry,
    /// File stem looked for.
    Missing(String),
    /// Present but unusable.
    Bad(String),
}

struct RefDir {
    dir: PathBuf,
    table: Table,
    /// Prompt length: every reference must hold this many tokens, except the cropped taps.
    m: usize,
    /// The slot llama.cpp crops to the output tokens after attention (the last one executed).
    crop_slot: usize,
}

/// Layer taps llama.cpp may hold for the last tokens only on the crop slot (`inp_out_ids` is
/// applied after attention on the last layer); model-level `result_*` taps may be cropped too.
const CROPPED_LAYER_TAPS: [&str; 12] = [
    tap::ATTN_OUT,
    tap::FFN_INP,
    tap::FFN_MIX,
    tap::FFN_CTRL,
    tap::FFN_NORM,
    tap::FFN_MOE_LOGITS,
    tap::FFN_MOE_PROBS,
    tap::FFN_MOE_TOPK,
    tap::FFN_MOE_WEIGHTS,
    tap::FFN_MOE_OUT,
    tap::FFN_OUT,
    tap::L_OUT,
];

fn may_crop(ours: &str, slot: Option<usize>, crop_slot: usize) -> bool {
    match slot {
        None => [tap::RESULT_MIX, tap::RESULT_NORM, tap::RESULT_OUTPUT].contains(&ours),
        Some(s) => s == crop_slot && CROPPED_LAYER_TAPS.contains(&ours),
    }
}

/// One `.meta` line: dtype and the 4 ggml dims.
type MetaChunk = (String, [usize; 4]);

/// `.meta` chunks, one per line (None if there is no `.meta`).
fn read_meta(p: &Path) -> Result<Option<Vec<MetaChunk>>> {
    let Ok(s) = std::fs::read_to_string(p) else { return Ok(None) };
    let mut v = Vec::new();
    for l in s.lines().filter(|l| !l.trim().is_empty()) {
        let j: Value = serde_json::from_str(l).with_context(|| format!("{}: bad meta line {l:?}", p.display()))?;
        let ne = j["ne"].as_array().ok_or_else(|| anyhow!("{}: meta line without ne", p.display()))?;
        let mut d = [1usize; 4];
        for (i, x) in ne.iter().take(4).enumerate() {
            d[i] = x.as_u64().ok_or_else(|| anyhow!("{}: non-integer ne", p.display()))? as usize;
        }
        v.push((j["dtype"].as_str().unwrap_or("").to_string(), d));
    }
    Ok(Some(v))
}

impl RefDir {
    /// Reference rows of our tap `ours` (layer tap for `Some(slot)`, model-level for `None`),
    /// `w` values per token. With a `.meta`, each chunk's row width is the prefix product of its
    /// `ne` equal to `w` (`ne[0]`, `ne[0]*ne[1]`, ...); a chunk whose `ne[0]` is wider than `w`
    /// (the padded vocab row of `result_output`) keeps the first `w` columns of each row; any
    /// other shape is refused. Without a `.meta` the token count is `len / w`. The file
    /// extension must match the table kind and the meta dtype.
    fn load(&self, ours: &str, slot: Option<usize>, w: usize) -> Got {
        let Some(e) = self.table.get(ours) else { return Got::NoEntry };
        let Some(theirs) = &e.theirs else { return Got::NoEntry };
        let stems: Vec<String> = match slot {
            Some(s) => vec![format!("{theirs}-{s}")],
            None => vec![theirs.clone(), format!("{theirs}--1")],
        };
        for stem in &stems {
            for (ext, int) in [("bin", false), ("i32", true)] {
                let p = self.dir.join(format!("{stem}.{ext}"));
                let Ok(bytes) = std::fs::read(&p) else { continue };
                if int != (e.kind == Kind::I32) {
                    return Got::Bad(format!("{}: tap {ours} is {:?} in the table", p.display(), e.kind));
                }
                return match self.decode(&bytes, int, &self.dir.join(format!("{stem}.meta")), w) {
                    Ok(r) => Got::Rows(r),
                    Err(err) => Got::Bad(format!("{}: {err}", p.display())),
                };
            }
        }
        Got::Missing(stems[0].clone())
    }

    fn decode(&self, bytes: &[u8], int: bool, meta: &Path, w: usize) -> Result<Rows> {
        if bytes.is_empty() || w == 0 {
            bail!("empty file");
        }
        if !bytes.len().is_multiple_of(4) {
            bail!("size {} not a multiple of 4", bytes.len());
        }
        let data: Vec<f32> = bytes.as_chunks::<4>().0.iter().map(|&b| if int { i32::from_le_bytes(b) as f32 } else { f32::from_le_bytes(b) }).collect();
        let Some(chunks) = read_meta(meta)? else {
            if !data.len().is_multiple_of(w) {
                bail!("{} values do not split into rows of {w} (no .meta)", data.len());
            }
            let n = data.len() / w;
            return Ok(Rows { data, w, n });
        };
        let want = if int { "i32" } else { "f32" };
        let total: usize = chunks.iter().map(|(_, d)| d.iter().product::<usize>()).sum();
        if total != data.len() {
            bail!("meta says {total} elements, file has {}", data.len());
        }
        let (mut out, mut n, mut off) = (Vec::with_capacity(data.len()), 0usize, 0usize);
        for (dt, ne) in &chunks {
            if dt != want {
                bail!("meta dtype {dt:?}, file is {want}");
            }
            let elems: usize = ne.iter().product();
            let part = &data[off..off + elems];
            let prefix = [ne[0], ne[0] * ne[1], ne[0] * ne[1] * ne[2], elems];
            if prefix.contains(&w) {
                out.extend_from_slice(part);
                n += elems / w;
            } else if ne[0] > w {
                part.chunks_exact(ne[0]).for_each(|r| out.extend_from_slice(&r[..w]));
                n += elems / ne[0];
            } else {
                bail!("chunk ne {ne:?} has no row width {w}");
            }
            off += elems;
        }
        Ok(Rows { data: out, w, n })
    }
}

// ---------------------------------------------------------------- report

/// What the gate is computed from; filled while the checks run.
#[derive(Default, Clone, Debug)]
struct Gate {
    iso_requested: bool,
    /// Max rel L2 over the compared (non-diag) isolated ops.
    iso_max: Option<f64>,
    /// Non-diag isolated ops compared on at least one token.
    iso_compared: usize,
    /// Isolated (slot, op) pairs that could not run: an input or output missing, unusable, or skipped.
    iso_missing: usize,
    /// Non-diag isolated comparisons over zero tokens.
    iso_zero: usize,
    /// Slots whose expert sets were compared.
    experts_slots: usize,
    /// Some slot disagreed on a token with a reference margin above `EXPERT_MARGIN`.
    experts_false: bool,
    /// Some slot's expert comparison could not be made or margin-restricted (files missing).
    experts_null: bool,
    /// Tokens (over all slots) with a reference margin above `EXPERT_MARGIN`.
    experts_elig: usize,
    pos_n: usize,
    pos_agree: usize,
    self_n: usize,
    self_agree: usize,
    greedy_ok: Option<bool>,
    greedy: Value,
}

/// The final gate line. An item that was not evaluated, or was evaluated on incomplete inputs
/// without failing, is null; only a complete evaluation can be true.
fn gate_line(g: &Gate) -> Value {
    let iso_ok = if !g.iso_requested {
        None
    } else if g.iso_max.is_some_and(|v| v.is_nan() || v > ISO_MAX_REL_L2) {
        Some(false)
    } else if g.iso_compared == 0 || g.iso_missing > 0 || g.iso_zero > 0 {
        None
    } else {
        Some(true)
    };
    let experts_ok = if g.experts_false {
        Some(false)
    } else if g.experts_slots == 0 || g.experts_null || g.experts_elig == 0 {
        None
    } else {
        Some(true)
    };
    let top1_agree = (g.pos_n > 0).then(|| g.pos_agree as f64 / g.pos_n as f64);
    let ref_self = (g.self_n > 0).then(|| g.self_agree as f64 / g.self_n as f64);
    let top1_ok = match (top1_agree, ref_self) {
        (Some(x), Some(y)) => Some(x >= y),
        _ => None,
    };
    json!({
        "kind": "gate",
        "iso_max_rel_l2": g.iso_max.map(num),
        "iso_ok": iso_ok,
        "n_iso_compared": g.iso_compared,
        "n_iso_missing": g.iso_missing,
        "n_iso_zero_tokens": g.iso_zero,
        "experts_ok": experts_ok,
        "experts_slots": g.experts_slots,
        "experts_n_margin": g.experts_elig,
        "top1_agree": top1_agree,
        "ref_self_agree": ref_self,
        "top1_ok": top1_ok,
        "greedy_ok": g.greedy_ok,
        "greedy": g.greedy,
    })
}

/// A metric as JSON: a number, or the string "inf" / "nan" (serde_json would write `null`, which
/// reads as "not evaluated").
fn num(x: f64) -> Value {
    if x.is_finite() {
        json!(x)
    } else if x.is_nan() {
        json!("nan")
    } else {
        json!(if x > 0.0 { "inf" } else { "-inf" })
    }
}

/// Max that propagates NaN (as +inf), so a bad value can never lower an error.
fn pmax(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::INFINITY
    } else {
        a.max(b)
    }
}

struct Report {
    w: Box<dyn Write>,
    gate: Gate,
    /// (name, slot) already reported as missing / unusable.
    missing_seen: std::collections::HashSet<(String, Option<usize>)>,
    /// Isolated (slot, op) pairs that could not run.
    iso_failed: std::collections::HashSet<(Option<usize>, String)>,
}

impl Report {
    fn new(w: Box<dyn Write>) -> Self {
        Report { w, gate: Gate::default(), missing_seen: Default::default(), iso_failed: Default::default() }
    }

    fn emit(&mut self, v: Value) -> Result<()> {
        writeln!(self.w, "{v}")?;
        self.w.flush()?;
        Ok(())
    }

    /// Record that isolated op `op` (None = not an isolated op) on `slot` could not run.
    fn fail_op(&mut self, slot: Option<usize>, op: Option<&str>) {
        if let Some(op) = op {
            self.iso_failed.insert((slot, op.to_string()));
            self.gate.iso_missing = self.iso_failed.len();
        }
    }

    /// Emit a missing / shape line once per (name, slot) per run.
    fn report_once(&mut self, ours: &str, slot: Option<usize>, v: Value) -> Result<()> {
        if self.missing_seen.insert((ours.to_string(), slot)) {
            self.emit(v)?;
        }
        Ok(())
    }

    /// Load a reference input/output for `op`; a missing or unusable reference (including one
    /// with a token count other than the prompt's, except a cropped tap with fewer) is reported
    /// once, counts `op` as not run, and gives None.
    fn need(&mut self, rd: &RefDir, op: Option<&str>, ours: &str, slot: Option<usize>, w: usize) -> Result<Option<Rows>> {
        let got = match rd.load(ours, slot, w) {
            Got::Rows(r) if r.n == rd.m || (r.n > 0 && r.n < rd.m && may_crop(ours, slot, rd.crop_slot)) => return Ok(Some(r)),
            Got::Rows(r) => Got::Bad(format!("reference has {} tokens, the prompt {}", r.n, rd.m)),
            g => g,
        };
        self.fail_op(slot, op);
        match got {
            Got::NoEntry => self.report_once(ours, slot, json!({"kind": "missing", "name": ours, "slot": slot, "op": op, "ref": null}))?,
            Got::Missing(stem) => self.report_once(ours, slot, json!({"kind": "missing", "name": ours, "slot": slot, "op": op, "ref": stem}))?,
            Got::Bad(msg) => self.report_once(ours, slot, json!({"kind": "shape", "name": ours, "slot": slot, "op": op, "error": msg}))?,
            Got::Rows(_) => unreachable!(),
        }
        Ok(None)
    }

    /// A stateful op that cannot run on the references it got.
    fn skip(&mut self, slot: usize, op: &str, reason: &str) -> Result<()> {
        self.fail_op(Some(slot), Some(op));
        self.emit(json!({"kind": "skip", "slot": slot, "op": op, "reason": reason}))
    }

    /// Compare `ours` (rows of `r.w`) with the reference, end-aligned (a reference cropped to
    /// the last tokens is compared with our last tokens).
    fn iso(&mut self, slot: Option<usize>, op: &str, ours: &[f32], r: &Rows, diag: bool) -> Result<()> {
        let n_ours = ours.len() / r.w;
        let n = n_ours.min(r.n);
        let (rel, mx) = if n == 0 { (f64::NAN, f64::NAN) } else { errs(&ours[(n_ours - n) * r.w..], r.last(n), r.w) };
        if !diag {
            if n == 0 {
                self.gate.iso_zero += 1;
            } else {
                self.gate.iso_compared += 1;
                self.gate.iso_max = Some(self.gate.iso_max.map_or(rel, |g| pmax(g, rel)));
            }
        }
        let (rel, mx) = if n == 0 { (Value::Null, Value::Null) } else { (num(rel), num(mx)) };
        let mut v = json!({"kind": "iso", "slot": slot, "op": op, "rel_l2": rel, "max_rel": mx, "tokens": n});
        if diag {
            v["diag"] = json!(true);
        }
        self.emit(v)
    }
}

// ---------------------------------------------------------------- inputs

fn read_ids(p: &Path) -> Result<Vec<Vec<u32>>> {
    let s = std::fs::read_to_string(p).with_context(|| format!("read {}", p.display()))?;
    s.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| l.split_whitespace().map(|x| x.parse::<u32>().with_context(|| format!("bad id {x:?}"))).collect())
        .collect()
}

/// Expected greedy ids of prompt `line` from greedy.jsonl (`"prompt" == line`, else the line-th line).
fn read_expect(p: &Path, line: usize) -> Result<Vec<u32>> {
    let s = std::fs::read_to_string(p).with_context(|| format!("read {}", p.display()))?;
    let objs: Vec<Value> = s.lines().filter(|l| !l.trim().is_empty()).map(serde_json::from_str).collect::<std::result::Result<_, _>>()?;
    let o = objs
        .iter()
        .find(|o| o["prompt"].as_u64() == Some(line as u64))
        .or_else(|| objs.get(line - 1))
        .ok_or_else(|| anyhow!("{}: no entry for prompt {line}", p.display()))?;
    o["gen"].as_array().ok_or_else(|| anyhow!("{}: entry without gen", p.display()))?.iter().map(|v| v.as_u64().map(|x| x as u32).ok_or_else(|| anyhow!("bad gen id"))).collect()
}

/// Row reader over a `[tokens][nv]` f32 logits file.
struct LogitsFile {
    f: std::fs::File,
    nv: usize,
}

impl LogitsFile {
    /// `n_vocab = size / (4 * total_tokens)`, which must be one of `vocabs` (the model's padded
    /// or unpadded vocab), so a file of another prompt set cannot be read with shifted rows.
    fn open(p: &Path, total_tokens: usize, vocabs: &[usize]) -> Result<Self> {
        let f = std::fs::File::open(p).with_context(|| format!("open {}", p.display()))?;
        let len = f.metadata()?.len() as usize;
        if total_tokens == 0 || !len.is_multiple_of(4 * total_tokens) {
            bail!("{}: {len} bytes is not 4 * {total_tokens} tokens * n_vocab", p.display());
        }
        let nv = len / (4 * total_tokens);
        if !vocabs.contains(&nv) {
            bail!("{}: {len} bytes over {total_tokens} tokens gives n_vocab {nv}, expected one of {vocabs:?}", p.display());
        }
        Ok(LogitsFile { f, nv })
    }

    /// The first `keep` columns of row `row`.
    fn row(&mut self, row: usize, keep: usize) -> Result<Vec<f32>> {
        self.f.seek(SeekFrom::Start((row * self.nv * 4) as u64))?;
        let mut b = vec![0u8; keep * 4];
        self.f.read_exact(&mut b)?;
        Ok(b.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect())
    }
}

// ---------------------------------------------------------------- slots and blocks

/// Slots whose layer input is a depth block for physical layer `ip` on loop pass `pass`: block
/// starts `b` (`b % attn_res_block == 0`) below `ip` (or up to `ip` with `incl`). Loop blocks
/// come from the same pass inside the loop, from the last pass after it. `ip = n_layer` gives the
/// output head's blocks.
fn block_slots(c: &Config, ip: usize, pass: usize, incl: bool) -> Vec<usize> {
    let in_loop = |b: usize| (c.loop_start..c.loop_end).contains(&b);
    let p = if in_loop(ip) { pass } else { c.loop_count - 1 };
    (0..c.n_layer.min(ip + incl as usize)).filter(|b| b.is_multiple_of(c.attn_res_block)).map(|b| if in_loop(b) { c.slot_of(p, b) } else { b }).collect()
}

/// Loop message bank for pass `pass` > 0: the block starts inside the loop after the first one,
/// on the previous pass; and `bank_out` = the previous pass's last loop layer.
fn bank_slots(c: &Config, pass: usize) -> (Vec<usize>, usize) {
    let starts: Vec<usize> = (c.loop_start..c.loop_end).filter(|b| b.is_multiple_of(c.attn_res_block)).collect();
    let bank = starts.iter().skip(1).map(|&b| c.slot_of(pass - 1, b)).collect();
    (bank, c.slot_of(pass - 1, c.loop_end - 1))
}

fn parse_slots(s: &str, c: &Config) -> Result<Vec<usize>> {
    if s.trim() == "all" {
        return Ok(c.exec_order());
    }
    s.split(',')
        .filter(|x| !x.trim().is_empty())
        .map(|x| {
            let v: usize = x.trim().parse().with_context(|| format!("bad slot {x:?}"))?;
            if v >= c.n_slots() {
                bail!("slot {v} out of range ({} slots)", c.n_slots());
            }
            Ok(v)
        })
        .collect()
}

// ---------------------------------------------------------------- isolated ops

/// End-align a set of reference inputs to their common last `n` rows.
fn common_n(rs: &[&Rows]) -> usize {
    rs.iter().map(|r| r.n).min().unwrap_or(0)
}

fn isolate(model: &Model, rd: &RefDir, rep: &mut Report, slots: &[usize], prompt: &[u32]) -> Result<()> {
    let c = &model.cfg;
    let (e, m, k, nx) = (c.n_embd, prompt.len(), c.n_expert_used, c.n_expert);

    // Model-level: embedding (input = the tokens).
    let mut taps = Taps::new();
    let emb = model.embed(prompt, Some(&mut taps));
    if let Some(r) = rep.need(rd, Some("embed"), tap::INP_EMBD, None, e)? {
        rep.iso(None, "embed", &taps[tap::INP_EMBD], &r, false)?;
    }
    if let Some(r) = rep.need(rd, Some("embed"), tap::INP_NORM, None, e)? {
        rep.iso(None, "embed_norm", &emb, &r, false)?;
    }

    for &s in slots {
        let ip = c.phys(s);
        let pass = c.pass_of(s);
        let l = &model.layers[ip];
        let swa = c.is_swa_slot(s);
        let nq = if swa { 1 } else { 3 };
        let msgs = pass > 0;
        let sl = Some(s);

        // Depth blocks (layer inputs of block-start slots) for the attention and FFN mixes.
        let load_blocks = |rep: &mut Report, op: &str, incl: bool| -> Result<Option<Vec<Rows>>> {
            let mut v = Vec::new();
            let mut ok = true;
            for b in block_slots(c, ip, pass, incl) {
                match rep.need(rd, Some(op), tap::LAYER_INP, Some(b), e)? {
                    Some(r) => v.push(r),
                    None => ok = false,
                }
            }
            Ok(ok.then_some(v))
        };

        // attn_mix: mix(blocks, layer_inp, attn_res_query).
        if let Some(q) = &l.attn_res_query {
            let blocks = load_blocks(rep, "attn_mix", false)?;
            let cur = rep.need(rd, Some("attn_mix"), tap::LAYER_INP, sl, e)?;
            let out = rep.need(rd, Some("attn_mix"), tap::ATTN_MIX, sl, nq * e)?;
            if let (Some(blocks), Some(cur), Some(out)) = (blocks, cur, out) {
                let mut all: Vec<&Rows> = blocks.iter().collect();
                all.push(&cur);
                let n = common_n(&all);
                let br: Vec<&[f32]> = blocks.iter().map(|b| b.last(n)).collect();
                let y = depth_mix(&br, cur.last(n), q, nq, n, e, MIX_EPS);
                rep.iso(sl, "attn_mix", &y, &out, false)?;
            }
        }

        // loop_msg: mix(bank, bank_out, loop_msg_query) from the previous pass.
        if msgs {
            let (bank, last) = bank_slots(c, pass);
            let mut bv = Vec::new();
            let mut ok = true;
            for b in bank {
                match rep.need(rd, Some("loop_msg"), tap::LAYER_INP, Some(b), e)? {
                    Some(r) => bv.push(r),
                    None => ok = false,
                }
            }
            let bo = rep.need(rd, Some("loop_msg"), tap::L_OUT, Some(last), e)?;
            let out = rep.need(rd, Some("loop_msg"), tap::LOOP_MSG, sl, 4 * e)?;
            if let (true, Some(bo), Some(out)) = (ok, bo, out) {
                let mut all: Vec<&Rows> = bv.iter().collect();
                all.push(&bo);
                let n = common_n(&all);
                let br: Vec<&[f32]> = bv.iter().map(|b| b.last(n)).collect();
                let y = model.loop_messages(ip, &br, bo.last(n), n);
                rep.iso(sl, "loop_msg", &y, &out, false)?;
            }
        }

        // attn_ctrl_{q,k,v}: control(attn_mix column, loop_msg column).
        if msgs {
            let mx = rep.need(rd, Some("attn_ctrl"), tap::ATTN_MIX, sl, nq * e)?;
            let mg = rep.need(rd, Some("attn_ctrl"), tap::LOOP_MSG, sl, 4 * e)?;
            for (j, name) in tap::ATTN_CTRL.iter().enumerate() {
                let out = rep.need(rd, Some(name), name, sl, e)?;
                if let (Some(mx), Some(mg), Some(out)) = (&mx, &mg, out) {
                    let n = common_n(&[mx, mg]);
                    let cur = column(mx.last(n), nq, if swa { 0 } else { j }, n, e);
                    let y = model.loop_control(ip, j, &cur, &column(mg.last(n), 4, j, n, e), n);
                    rep.iso(sl, name, &y, &out, false)?;
                }
            }
        }

        // attn_norm_{q,k,v}: norm selection on the attention inputs.
        {
            let ins: Option<[Vec<f32>; 3]> = if msgs {
                let r: Vec<Option<Rows>> = tap::ATTN_CTRL.iter().map(|n| rep.need(rd, Some("attn_norm"), n, sl, e)).collect::<Result<_>>()?;
                match (&r[0], &r[1], &r[2]) {
                    (Some(a), Some(b), Some(d)) => {
                        let n = common_n(&[a, b, d]);
                        Some([a.last(n).to_vec(), b.last(n).to_vec(), d.last(n).to_vec()])
                    }
                    _ => None,
                }
            } else if l.attn_res_query.is_some() {
                rep.need(rd, Some("attn_norm"), tap::ATTN_MIX, sl, nq * e)?.map(|mx| {
                    let col = |j: usize| column(&mx.data, nq, if swa { 0 } else { j }, mx.n, e);
                    [col(0), col(1), col(2)]
                })
            } else {
                rep.need(rd, Some("attn_norm"), tap::LAYER_INP, sl, e)?.map(|x| [x.data.clone(), x.data.clone(), x.data])
            };
            if let Some(ins) = ins {
                let normed = model.norm_attn_inputs(s, [&ins[0], &ins[1], &ins[2]], msgs);
                for (name, y) in tap::ATTN_NORM.iter().zip(&normed) {
                    if let Some(out) = rep.need(rd, Some(name), name, sl, e)? {
                        rep.iso(sl, name, y, &out, false)?;
                    }
                }
            }
        }

        // attention: stateful, driven by the reference inputs of every token in order.
        {
            let r: Vec<Option<Rows>> = tap::ATTN_NORM.iter().map(|n| rep.need(rd, Some("attention"), n, sl, e)).collect::<Result<_>>()?;
            let out = rep.need(rd, Some("attention"), tap::ATTN_OUT, sl, e)?;
            if let (Some(q), Some(kk), Some(v), Some(out)) = (&r[0], &r[1], &r[2], out) {
                if q.n == m && kk.n == m && v.n == m {
                    let mut kv = SlotKv::new();
                    let mut conv = vec![0f32; conv_state_len(c)];
                    let mut t = Taps::new();
                    let y = model.attention(s, AttnInputs { q: &q.data, k: &kk.data, v: &v.data }, m, 0, &mut kv, &mut conv, Some(&mut t));
                    rep.iso(sl, "attention", &y, &out, false)?;
                    for name in [tap::ATTN_Q, tap::ATTN_K, tap::ATTN_V, tap::ATTN_REL, tap::ATTN_SINK, tap::ATTN_GATED] {
                        let ours = &t[&tap::key(name, s)];
                        if let Got::Rows(rr) = rd.load(name, sl, ours.len() / m) {
                            rep.iso(sl, &format!("attention.{name}"), ours, &rr, true)?;
                        }
                    }
                } else {
                    rep.skip(s, "attention", "reference inputs do not cover every prompt token")?;
                }
            }
        }

        // ffn_mix: mix(blocks incl. this layer's push, ffn_inp, ffn_res_query).
        {
            let blocks = load_blocks(rep, "ffn_mix", true)?;
            let cur = rep.need(rd, Some("ffn_mix"), tap::FFN_INP, sl, e)?;
            let out = rep.need(rd, Some("ffn_mix"), tap::FFN_MIX, sl, e)?;
            if let (Some(blocks), Some(cur), Some(out)) = (blocks, cur, out) {
                let mut all: Vec<&Rows> = blocks.iter().collect();
                all.push(&cur);
                let n = common_n(&all);
                let br: Vec<&[f32]> = blocks.iter().map(|b| b.last(n)).collect();
                let y = depth_mix(&br, cur.last(n), &l.ffn_res_query, 1, n, e, MIX_EPS);
                rep.iso(sl, "ffn_mix", &y, &out, false)?;
            }
        }

        // ffn_ctrl: control(ffn_mix, loop_msg column 3).
        if msgs {
            let x = rep.need(rd, Some("ffn_ctrl"), tap::FFN_MIX, sl, e)?;
            let mg = rep.need(rd, Some("ffn_ctrl"), tap::LOOP_MSG, sl, 4 * e)?;
            let out = rep.need(rd, Some("ffn_ctrl"), tap::FFN_CTRL, sl, e)?;
            if let (Some(x), Some(mg), Some(out)) = (x, mg, out) {
                let n = common_n(&[&x, &mg]);
                let y = model.loop_control(ip, 3, x.last(n), &column(mg.last(n), 4, 3, n, e), n);
                rep.iso(sl, "ffn_ctrl", &y, &out, false)?;
            }
        }

        // ffn_norm: ffn_norm on the (controlled) FFN mix.
        {
            let x = rep.need(rd, Some("ffn_norm"), if msgs { tap::FFN_CTRL } else { tap::FFN_MIX }, sl, e)?;
            let out = rep.need(rd, Some("ffn_norm"), tap::FFN_NORM, sl, e)?;
            if let (Some(x), Some(out)) = (x, out) {
                let mut y = x.data.clone();
                y.chunks_exact_mut(e).for_each(|r| norm_row(r, &l.ffn_norm, c.eps));
                rep.iso(sl, "ffn_norm", &y, &out, false)?;
            }
        }

        // router logits, then top-k and weights from the reference logits.
        let xn = rep.need(rd, Some("router"), tap::FFN_NORM, sl, e)?;
        let lg = rep.need(rd, Some("router"), tap::FFN_MOE_LOGITS, sl, nx)?;
        if let (Some(xn), Some(lg)) = (&xn, &lg) {
            let y = model.router_logits(ip, &xn.data, xn.n);
            rep.iso(sl, "router", &y, lg, false)?;
        }
        let tk = rep.need(rd, Some("topk"), tap::FFN_MOE_TOPK, sl, k)?;
        let wt = rep.need(rd, Some("weights"), tap::FFN_MOE_WEIGHTS, sl, k)?;
        if let (Some(lg), Some(tk)) = (&lg, &tk) {
            let n = common_n(&[lg, tk]);
            let (mut agree, mut elig, mut agree_elig) = (0usize, 0usize, 0usize);
            let (mut ws_ours, mut ws_ref) = (Vec::new(), Vec::new());
            for t in 0..n {
                let lt = &lg.last(n)[t * nx..(t + 1) * nx];
                let (sel, w) = route(lt, &l.exp_probs_b, k, c.expert_weights_scale);
                let rsel: Vec<usize> = tk.last(n)[t * k..(t + 1) * k].iter().map(|&v| v as usize).collect();
                let same = sorted(&sel) == sorted(&rsel);
                let biased: Vec<f32> = lt.iter().zip(&l.exp_probs_b).map(|(&x, &b)| sigmoid(x) + b).collect();
                let big = margin_k(&biased, k) > EXPERT_MARGIN;
                agree += same as usize;
                elig += big as usize;
                agree_elig += (same && big) as usize;
                // Weights compared as dense per-expert vectors on tokens whose sets agree.
                if let (true, Some(wt)) = (same, &wt) {
                    if wt.n >= n {
                        let mut a = vec![0f32; nx];
                        let mut b = vec![0f32; nx];
                        sel.iter().zip(&w).for_each(|(&x, &v)| a[x] = v);
                        rsel.iter().zip(&wt.last(n)[t * k..(t + 1) * k]).for_each(|(&x, &v)| b[x.min(nx - 1)] = v);
                        ws_ours.extend(a);
                        ws_ref.extend(b);
                    }
                }
            }
            let frac = |a: usize, b: usize| if b == 0 { 1.0 } else { a as f64 / b as f64 };
            rep.emit(json!({"kind": "iso", "slot": s, "op": "topk", "agree_frac": frac(agree, n), "agree_frac_margin": frac(agree_elig, elig), "n_margin": elig, "tokens": n, "diag": true}))?;
            if !ws_ref.is_empty() {
                let nn = ws_ref.len() / nx;
                rep.iso(sl, "weights", &ws_ours, &Rows { data: ws_ref, w: nx, n: nn }, false)?;
            }
        }

        // experts: weighted expert sum with the reference selection and weights.
        {
            let out = rep.need(rd, Some("experts"), tap::FFN_MOE_OUT, sl, e)?;
            if let (Some(xn), Some(tk), Some(wt), Some(out)) = (&xn, &tk, &wt, out) {
                let n = common_n(&[xn, tk, wt]);
                let sel: Vec<Vec<usize>> = tk.last(n).chunks_exact(k).map(|r| r.iter().map(|&v| v as usize).collect()).collect();
                if sel.iter().flatten().any(|&x| x >= nx) {
                    rep.fail_op(sl, Some("experts"));
                    rep.emit(json!({"kind": "shape", "name": tap::FFN_MOE_TOPK, "slot": s, "op": "experts", "error": "expert id out of range"}))?;
                } else {
                    let wts: Vec<Vec<f32>> = wt.last(n).chunks_exact(k).map(|r| r.to_vec()).collect();
                    let y = model.experts(ip, xn.last(n), n, &sel, &wts);
                    rep.iso(sl, "experts", &y, &out, false)?;
                }
            }
        }

        // ffn_post_conv: stateful, every token in order from a zero state.
        {
            let x = rep.need(rd, Some("ffn_post_conv"), tap::FFN_MOE_OUT, sl, e)?;
            let out = rep.need(rd, Some("ffn_post_conv"), tap::FFN_OUT, sl, e)?;
            if let (Some(x), Some(out)) = (x, out) {
                if x.n == m {
                    let mut conv = vec![0f32; conv_state_len(c)];
                    let mut y = Vec::with_capacity(m * e);
                    for t in 0..m {
                        y.extend(convolve_step(&x.data[t * e..(t + 1) * e], &l.ffn_post_conv, None, c.head_dim, conv_region(&mut conv, conv_off_ffn(c), e)));
                    }
                    rep.iso(sl, "ffn_post_conv", &y, &out, false)?;
                } else {
                    rep.skip(s, "ffn_post_conv", "reference input does not cover every prompt token")?;
                }
            }
        }
    }

    // Model-level: output depth mix and head.
    let last = *c.exec_order().last().expect("slots");
    let mut bv = Vec::new();
    let mut ok = true;
    for b in block_slots(c, c.n_layer, 0, false) {
        match rep.need(rd, Some("result_mix"), tap::LAYER_INP, Some(b), e)? {
            Some(r) => bv.push(r),
            None => ok = false,
        }
    }
    let cur = rep.need(rd, Some("result_mix"), tap::L_OUT, Some(last), e)?;
    let out = rep.need(rd, Some("result_mix"), tap::RESULT_MIX, None, e)?;
    if let (true, Some(cur), Some(out)) = (ok, cur, &out) {
        let mut all: Vec<&Rows> = bv.iter().collect();
        all.push(&cur);
        let n = common_n(&all);
        let br: Vec<&[f32]> = bv.iter().map(|b| b.last(n)).collect();
        let y = depth_mix(&br, cur.last(n), &model.output_res_query, 1, n, e, MIX_EPS);
        rep.iso(None, "result_mix", &y, out, false)?;
    }
    let lo = rep.need(rd, Some("output_head"), tap::RESULT_OUTPUT, None, c.n_vocab_unpadded)?;
    if let (Some(x), Some(lo)) = (&out, lo) {
        let mut t = Taps::new();
        let y = model.output_head(&x.data, x.n, Some(&mut t));
        rep.iso(None, "output_head", &y, &lo, false)?;
        if let Got::Rows(rn) = rd.load(tap::RESULT_NORM, None, e) {
            rep.iso(None, "output_head.result_norm", &t[tap::RESULT_NORM], &rn, true)?;
        }
    }
    Ok(())
}

fn sorted(v: &[usize]) -> Vec<usize> {
    let mut s = v.to_vec();
    s.sort_unstable();
    s
}

// ---------------------------------------------------------------- chain

fn chain(model: &Model, rd: &RefDir, rep: &mut Report, taps: &Taps, m: usize) -> Result<()> {
    let c = &model.cfg;
    let (k, nx) = (c.n_expert_used, c.n_expert);
    let compare = |rep: &mut Report, e: &TapRef, slot: Option<usize>| -> Result<()> {
        let key = slot.map_or(e.ours.to_string(), |s| tap::key(e.ours, s));
        let Some(mine) = taps.get(&key) else { return Ok(()) };
        if e.theirs.is_none() || e.ours == tap::FFN_MOE_TOPK {
            return Ok(()); // no reference name: not compared; ids are compared as expert sets
        }
        let w = mine.len() / m;
        if let Some(r) = rep.need(rd, None, e.ours, slot, w)? {
            let n = m.min(r.n);
            let (rel, mx) = errs(&mine[(m - n) * w..], r.last(n), w);
            rep.emit(json!({"kind": "slot", "slot": slot, "name": e.ours, "rel_l2": num(rel), "max_rel": num(mx), "tokens": n}))?;
        }
        Ok(())
    };
    for e in rd.table.0.iter().filter(|e| e.bare && e.ours != tap::RESULT_MIX && e.ours != tap::RESULT_NORM && e.ours != tap::RESULT_OUTPUT) {
        compare(rep, e, None)?;
    }
    for s in c.exec_order() {
        for e in rd.table.0.iter().filter(|e| !e.bare) {
            compare(rep, e, Some(s))?;
        }
        // Expert sets.
        let Some(mine) = taps.get(&tap::key(tap::FFN_MOE_TOPK, s)) else { continue };
        let Some(tk) = rep.need(rd, None, tap::FFN_MOE_TOPK, Some(s), k)? else {
            rep.gate.experts_null = true;
            continue;
        };
        let lg = match rd.load(tap::FFN_MOE_LOGITS, Some(s), nx) {
            Got::Rows(r) => Some(r),
            _ => None,
        };
        let bias = &model.layers[c.phys(s)].exp_probs_b;
        let n = m.min(tk.n).min(lg.as_ref().map_or(usize::MAX, |r| r.n));
        let (mut agree, mut elig, mut agree_elig) = (0usize, 0usize, 0usize);
        let mut diff = Vec::new();
        for t in 0..n {
            let a: Vec<usize> = mine[(m - n + t) * k..(m - n + t + 1) * k].iter().map(|&v| v as usize).collect();
            let b: Vec<usize> = tk.last(n)[t * k..(t + 1) * k].iter().map(|&v| v as usize).collect();
            let same = sorted(&a) == sorted(&b);
            agree += same as usize;
            if !same && diff.len() < 16 {
                diff.push(m - n + t);
            }
            if let Some(lg) = &lg {
                let biased: Vec<f32> = lg.last(n)[t * nx..(t + 1) * nx].iter().zip(bias).map(|(&x, &b)| sigmoid(x) + b).collect();
                if margin_k(&biased, k) > EXPERT_MARGIN {
                    elig += 1;
                    agree_elig += same as usize;
                }
            }
        }
        // agree_frac_margin is null when the router logits are missing or no token is eligible.
        let afm = (lg.is_some() && elig > 0).then(|| agree_elig as f64 / elig as f64);
        let af = (n > 0).then(|| agree as f64 / n as f64);
        rep.gate.experts_slots += 1;
        rep.gate.experts_elig += elig;
        if lg.is_none() || n == 0 {
            rep.gate.experts_null = true;
        }
        if afm.is_some_and(|v| v < 1.0) {
            rep.gate.experts_false = true;
        }
        rep.emit(json!({"kind": "experts", "slot": s, "agree_frac": af, "agree_frac_margin": afm, "n_margin": elig, "tokens": n, "diff_tokens": diff}))?;
    }
    for e in rd.table.0.iter().filter(|e| e.bare && (e.ours == tap::RESULT_MIX || e.ours == tap::RESULT_NORM || e.ours == tap::RESULT_OUTPUT)) {
        compare(rep, e, None)?;
    }
    Ok(())
}

// ---------------------------------------------------------------- self dump

fn write_f32(p: &Path, v: impl Iterator<Item = f32>) -> Result<()> {
    let mut f = BufWriter::new(std::fs::File::create(p)?);
    for x in v {
        f.write_all(&x.to_le_bytes())?;
    }
    f.flush()?;
    Ok(())
}

/// One tap as a reference dump: two chunks (tokens split in half) with `.meta` lines, as evalcb
/// appends one chunk per ubatch. Depth-mix taps get 3-D shapes; `result_output` is padded to
/// the full vocab row.
fn dump_tap(dir: &Path, stem: &str, e: &TapRef, v: &[f32], m: usize, c: &Config) -> Result<()> {
    let w = v.len() / m;
    let (data, w): (Vec<f32>, usize) = if e.ours == tap::RESULT_OUTPUT && c.n_vocab > w {
        (v.chunks_exact(w).flat_map(|r| r.iter().copied().chain(std::iter::repeat_n(0.0, c.n_vocab - w))).collect(), c.n_vocab)
    } else {
        (v.to_vec(), w)
    };
    let int = e.kind == Kind::I32;
    let mut bin = BufWriter::new(std::fs::File::create(dir.join(format!("{stem}.{}", if int { "i32" } else { "bin" })))?);
    let mut meta = String::new();
    let h = m / 2;
    for (t0, t1) in [(0, h), (h, m)] {
        if t1 == t0 {
            continue;
        }
        let n = t1 - t0;
        for &x in &data[t0 * w..t1 * w] {
            bin.write_all(&if int { (x as i32).to_le_bytes() } else { x.to_le_bytes() })?;
        }
        let ne = if (e.ours == tap::ATTN_MIX || e.ours == tap::LOOP_MSG) && w > c.n_embd { [c.n_embd, w / c.n_embd, n, 1] } else { [w, n, 1, 1] };
        let dtype = if int { "i32" } else { "f32" };
        meta.push_str(&format!("{}\n", json!({"dtype": dtype, "ne": ne})));
    }
    bin.flush()?;
    std::fs::write(dir.join(format!("{stem}.meta")), meta)?;
    Ok(())
}

fn self_dump(dir: &Path, table: &Table, c: &Config, prompt: &[u32], taps: &Taps, logits: &[f32], gen: &[u32]) -> Result<()> {
    let m = prompt.len();
    let dummy = [1u32, 2, 3];
    let dd = dir.join("2").join("dump");
    std::fs::create_dir_all(&dd)?;
    let join = |v: &[u32]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" ");
    std::fs::write(dir.join("ids.txt"), format!("{}\n{}\n", join(&dummy), join(prompt)))?;
    let mut n_files = 0;
    for e in &table.0 {
        let Some(theirs) = &e.theirs else { continue };
        if e.bare {
            if let Some(v) = taps.get(e.ours) {
                dump_tap(&dd, theirs, e, v, m, c)?;
                n_files += 1;
            }
        } else {
            for s in 0..c.n_slots() {
                if let Some(v) = taps.get(&tap::key(e.ours, s)) {
                    dump_tap(&dd, &format!("{theirs}-{s}"), e, v, m, c)?;
                    n_files += 1;
                }
            }
        }
    }
    // Logits: 3 dummy rows, then ours, every row padded to the full vocab with -30 (the softcap floor).
    let (nu, nv) = (c.n_vocab_unpadded, c.n_vocab);
    let rows = || {
        let dummy_rows = (0..dummy.len()).flat_map(move |_| (0..nv).map(|j| (j % 7) as f32 - 3.0));
        let ours = logits.chunks_exact(nu).flat_map(move |r| r.iter().copied().chain(std::iter::repeat_n(-30.0, nv - nu)));
        dummy_rows.chain(ours)
    };
    write_f32(&dir.join("logits.f32"), rows())?;
    write_f32(&dir.join("logits1.f32"), rows())?;
    std::fs::write(
        dir.join("greedy.jsonl"),
        format!("{}\n{}\n", json!({"prompt": 1, "ids": dummy, "gen": []}), json!({"prompt": 2, "ids": prompt, "gen": gen})),
    )?;
    eprintln!("self-dump: {n_files} tap files, logits for {} + {m} tokens (n_vocab {nv}), {} greedy ids in {}", dummy.len(), gen.len(), dir.display());
    Ok(())
}

// ---------------------------------------------------------------- main

fn main() -> Result<()> {
    let a = Args::parse();
    let mut table = Table::default_table();
    if let Some(p) = &a.ref_names {
        table.apply_overrides(&std::fs::read_to_string(p).with_context(|| format!("read {}", p.display()))?)?;
    }
    if a.list_taps {
        table.print();
        return Ok(());
    }
    rayon::ThreadPoolBuilder::new().num_threads(a.threads).build_global().ok();
    let mp = a.model.as_ref().ok_or_else(|| anyhow!("--model is required"))?;
    let ids_path = a.ids.as_ref().ok_or_else(|| anyhow!("--ids is required"))?;
    let all_ids = read_ids(ids_path)?;
    if a.line == 0 || a.line > all_ids.len() {
        bail!("--line {} out of range: {} has {} prompts", a.line, ids_path.display(), all_ids.len());
    }
    let prompt = all_ids[a.line - 1].clone();
    let offset: usize = all_ids[..a.line - 1].iter().map(|v| v.len()).sum();
    let total: usize = all_ids.iter().map(|v| v.len()).sum();
    let m = prompt.len();

    let g = GgufSet::open(mp).context("open model")?;
    let model = Model::load(&g)?;
    let c = &model.cfg;
    let nu = c.n_vocab_unpadded;
    eprintln!("inkling2-check: prompt line {} ({m} tokens, offset {offset}), {} slots, threads {}", a.line, c.n_slots(), a.threads);

    let rd = a.ref_dir.as_ref().map(|d| {
        let sub = d.join(a.line.to_string()).join("dump");
        RefDir { dir: if sub.is_dir() { sub } else { d.clone() }, table: table.clone(), m, crop_slot: *c.exec_order().last().expect("slots") }
    });
    if let Some(rd) = &rd {
        eprintln!("reference dumps: {}", rd.dir.display());
    }
    let w: Box<dyn Write> = match (&a.out, &a.self_dump) {
        (Some(p), None) => Box::new(BufWriter::new(std::fs::File::create(p).with_context(|| format!("create {}", p.display()))?)),
        _ => Box::new(std::io::stdout()),
    };
    let mut rep = Report::new(w);

    // Isolated ops (no forward pass needed).
    rep.gate.iso_requested = a.isolate.is_some();
    if let Some(sl) = &a.isolate {
        let rd = rd.as_ref().ok_or_else(|| anyhow!("--isolate needs --ref-dir"))?;
        let slots = parse_slots(sl, c)?;
        let t0 = std::time::Instant::now();
        isolate(&model, rd, &mut rep, &slots, &prompt)?;
        eprintln!("isolate: {} slots in {:.1} s", slots.len(), t0.elapsed().as_secs_f64());
    }

    let do_chain = rd.is_some() && !a.skip_chain && a.self_dump.is_none();
    let need_fwd = do_chain || a.ref_logits.is_some() || a.gen > 0 || a.self_dump.is_some();
    // Reference top-1 minus top-2 at the last prompt position (greedy step 0), from --ref-logits.
    let mut ref_last_margin: Option<f32> = None;
    if need_fwd {
        let mut cache = Cache::new(c);
        let mut taps = Taps::new();
        let tapping = do_chain || a.self_dump.is_some();
        let t0 = std::time::Instant::now();
        let logits = model.forward_all(&prompt, &mut cache, tapping.then_some(&mut taps))?;
        eprintln!("forward_all: {m} tokens in {:.1} s", t0.elapsed().as_secs_f64());

        if do_chain {
            chain(&model, rd.as_ref().expect("ref dir"), &mut rep, &taps, m)?;
        }

        if let Some(lp) = &a.ref_logits {
            let vocabs = [c.n_vocab, nu];
            let mut lf = LogitsFile::open(lp, total, &vocabs)?;
            let mut lf1 = a.ref_logits1.as_ref().map(|p| LogitsFile::open(p, total, &vocabs)).transpose()?;
            eprintln!("reference logits: n_vocab {} in file, comparing the first {nu}", lf.nv);
            for t in 0..m {
                let r = lf.row(offset + t, nu)?;
                let ours = &logits[t * nu..(t + 1) * nu];
                let (to, _) = top1(ours);
                let (tr, rm) = top1(&r);
                if t + 1 == m {
                    ref_last_margin = Some(rm);
                }
                rep.gate.pos_n += 1;
                rep.gate.pos_agree += (to == tr) as usize;
                let mut v = json!({"kind": "pos", "pos": t, "top1_ours": to, "top1_ref": tr, "agree": to == tr, "kl": num(kl(&r, ours)), "ref_margin": rm});
                if let Some(f1) = lf1.as_mut() {
                    let (t1, _) = top1(&f1.row(offset + t, nu)?);
                    rep.gate.self_n += 1;
                    rep.gate.self_agree += (t1 == tr) as usize;
                    v["top1_ref1"] = json!(t1);
                }
                rep.emit(v)?;
            }
        }

        // Greedy continuation from the prompt.
        let mut gen_ids = Vec::new();
        if a.gen > 0 {
            let expect = a.expect.as_ref().map(|p| read_expect(p, a.line)).transpose()?;
            let mut lg = logits[(m - 1) * nu..].to_vec();
            let mut matched = 0usize;
            let mut diverged = false;
            for i in 0..a.gen {
                let (ours, our_margin) = top1(&lg);
                gen_ids.push(ours as u32);
                let rf = expect.as_ref().and_then(|e| e.get(i).copied());
                let mut v = json!({"kind": "gen", "i": i, "ours": ours, "ref": rf});
                if let Some(rf) = rf {
                    if rf as usize != ours {
                        // Near-tie test: the reference's own margin where its logits cover the
                        // step (step 0 = the last prompt position), else ours.
                        let (margin, source) = match (i, ref_last_margin) {
                            (0, Some(rm)) => (rm, "ref"),
                            _ => (our_margin, "ours"),
                        };
                        v["margin"] = json!(margin);
                        v["margin_source"] = json!(source);
                        rep.emit(v)?;
                        rep.gate.greedy_ok = Some(margin < GREEDY_MARGIN);
                        rep.gate.greedy = json!({"matched": matched, "diverged_at": i, "margin": margin, "margin_source": source});
                        diverged = true;
                        break;
                    }
                    matched += 1;
                }
                rep.emit(v)?;
                if i + 1 < a.gen {
                    lg = model.forward(&[ours as u32], &mut cache, None)?;
                }
            }
            if let (Some(e), false) = (&expect, diverged) {
                let full = matched == a.gen && e.len() >= a.gen;
                rep.gate.greedy_ok = Some(full);
                rep.gate.greedy = json!({"matched": matched, "diverged_at": null, "expected": e.len()});
            }
        }

        if let Some(dir) = &a.self_dump {
            self_dump(dir, &table, c, &prompt, &taps, &logits, &gen_ids)?;
            return Ok(());
        }
    }

    let gate = gate_line(&rep.gate);
    eprintln!("{gate}");
    rep.emit(gate)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rel_l2_zero_on_equal() {
        assert_eq!(rel_l2(&[1., 0.], &[1., 0.]), 0.0);
    }

    #[test]
    fn rel_l2_ten_percent() {
        assert!((rel_l2(&[1.1, 0.], &[1., 0.]) - 0.1).abs() < 1e-6);
    }

    #[test]
    fn kl_zero_on_equal() {
        let p = [0.5f32, -1.0, 3.0, 2.0];
        assert_eq!(kl(&p, &p), 0.0);
    }

    #[test]
    fn kl_positive_and_matches_hand_value() {
        // ref logits [0, ln 3] -> p = [1/4, 3/4]; ours [0, 0] -> q = [1/2, 1/2].
        let r = [0f32, 3f32.ln()];
        let a = [0f32, 0.0];
        let want = 0.25 * (0.25f64 / 0.5).ln() + 0.75 * (0.75f64 / 0.5).ln();
        assert!((kl(&r, &a) - want).abs() < 1e-6);
    }

    #[test]
    fn margin_8_9_hand_vector() {
        // Sorted descending: 10, 9, 8, 7, 6, 5, 4, 3.5, 3.25, 1, 0 -> 8th 3.5, 9th 3.25.
        let v = [3.25f32, 10.0, 0.0, 9.0, 4.0, 8.0, 3.5, 7.0, 1.0, 6.0, 5.0];
        assert_eq!(margin_8_9(&v), 0.25);
    }

    #[test]
    fn top1_and_margin() {
        assert_eq!(top1(&[1.0, 4.0, 3.5, -2.0]), (1, 0.5));
    }

    #[test]
    fn metrics_never_hide_nan_or_inf() {
        let inf = f64::INFINITY;
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert_eq!(rel_l2(&[bad, 0.], &[1., 0.]), inf, "ours {bad}");
            assert_eq!(rel_l2(&[1., 0.], &[bad, 0.]), inf, "ref {bad}");
            assert_eq!(max_rel(&[bad, 0.], &[1., 0.]), inf, "ours {bad}");
            assert_eq!(max_rel(&[1., 0.], &[bad, 0.]), inf, "ref {bad}");
            // A bad row after a good one, and before one, both dominate the max over rows.
            assert_eq!(errs(&[1., 0., bad, 0.], &[1., 0., 1., 0.], 2), (inf, inf), "second row {bad}");
            assert_eq!(errs(&[1., 0., 1., 0.], &[bad, 0., 1., 0.], 2), (inf, inf), "first row ref {bad}");
            assert_eq!(kl(&[0., 1.], &[bad, 1.]), inf, "kl ours {bad}");
            assert_eq!(kl(&[bad, 1.], &[0., 1.]), inf, "kl ref {bad}");
        }
        // A full NaN row.
        assert_eq!(errs(&[f32::NAN; 4], &[1.; 4], 2), (inf, inf));
    }

    fn complete_iso() -> Gate {
        Gate { iso_requested: true, iso_max: Some(0.0), iso_compared: 10, ..Gate::default() }
    }

    #[test]
    fn gate_is_null_when_nothing_was_evaluated() {
        let g = gate_line(&Gate::default());
        for k in ["iso_ok", "experts_ok", "top1_agree", "ref_self_agree", "top1_ok", "greedy_ok", "iso_max_rel_l2"] {
            assert!(g[k].is_null(), "{k}: {g}");
        }
        assert_eq!(g["kind"], "gate");
    }

    #[test]
    fn gate_iso_cases() {
        assert_eq!(gate_line(&complete_iso())["iso_ok"], true);
        // Missing, skipped or zero-token ops, or nothing compared: not a pass.
        assert!(gate_line(&Gate { iso_missing: 1, ..complete_iso() })["iso_ok"].is_null());
        assert!(gate_line(&Gate { iso_zero: 1, ..complete_iso() })["iso_ok"].is_null());
        assert!(gate_line(&Gate { iso_compared: 0, iso_max: None, ..complete_iso() })["iso_ok"].is_null());
        // A failing op is a failure even when others are missing.
        assert_eq!(gate_line(&Gate { iso_max: Some(2e-3), iso_missing: 3, ..complete_iso() })["iso_ok"], false);
        let g = gate_line(&Gate { iso_max: Some(f64::INFINITY), ..complete_iso() });
        assert_eq!((&g["iso_ok"], &g["iso_max_rel_l2"]), (&json!(false), &json!("inf")));
        let g = gate_line(&Gate { iso_missing: 2, iso_zero: 1, ..complete_iso() });
        assert_eq!((g["n_iso_compared"].as_u64(), g["n_iso_missing"].as_u64(), g["n_iso_zero_tokens"].as_u64()), (Some(10), Some(2), Some(1)));
        // Not requested: null whatever else is set.
        assert!(gate_line(&Gate { iso_requested: false, ..complete_iso() })["iso_ok"].is_null());
    }

    #[test]
    fn gate_experts_cases() {
        let ok = Gate { experts_slots: 48, experts_elig: 200, ..Gate::default() };
        assert_eq!(gate_line(&ok)["experts_ok"], true);
        assert_eq!(gate_line(&ok)["experts_n_margin"].as_u64(), Some(200));
        assert_eq!(gate_line(&Gate { experts_false: true, ..ok.clone() })["experts_ok"], false);
        assert!(gate_line(&Gate { experts_null: true, ..ok.clone() })["experts_ok"].is_null());
        assert!(gate_line(&Gate { experts_elig: 0, ..ok.clone() })["experts_ok"].is_null());
        assert!(gate_line(&Gate { experts_slots: 0, ..ok })["experts_ok"].is_null());
    }

    #[test]
    fn gate_top1_and_greedy_cases() {
        let g = Gate { pos_n: 10, pos_agree: 9, self_n: 10, self_agree: 9, ..Gate::default() };
        assert_eq!(gate_line(&g)["top1_ok"], true);
        assert_eq!(gate_line(&Gate { pos_agree: 8, ..g.clone() })["top1_ok"], false);
        assert!(gate_line(&Gate { self_n: 0, self_agree: 0, ..g })["top1_ok"].is_null());
        assert_eq!(gate_line(&Gate { greedy_ok: Some(false), ..Gate::default() })["greedy_ok"], false);
    }

    #[test]
    fn logits_vocab_must_be_known() {
        let d = tmpdir("logits");
        let p = d.join("l.f32");
        write_f32(&p, (0..16).map(|x| x as f32)).unwrap(); // 2 tokens x 8
        let lf = LogitsFile::open(&p, 2, &[8, 6]).unwrap();
        assert_eq!(lf.nv, 8);
        assert!(LogitsFile::open(&p, 1, &[8, 6]).is_err(), "half the rows must not double n_vocab");
        assert!(LogitsFile::open(&p, 4, &[8, 6]).is_err());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn decode_uses_meta_shape_and_dtype() {
        let d = tmpdir("meta");
        let rd = RefDir { dir: d.clone(), table: Table::default_table(), m: 2, crop_slot: 23 };
        // attn_mix-5 as [E=2, 3, T=2]: rows of 6.
        write_f32(&d.join("attn_mix-5.bin"), (0..12).map(|x| x as f32)).unwrap();
        std::fs::write(d.join("attn_mix-5.meta"), "{\"dtype\":\"f32\",\"ne\":[2,3,2,1]}\n").unwrap();
        assert!(matches!(rd.load(tap::ATTN_MIX, Some(5), 6), Got::Rows(r) if r.n == 2));
        // 12 values divide into rows of 6, but the meta says rows of 4: refuse.
        write_f32(&d.join("ffn_mix-5.bin"), (0..12).map(|x| x as f32)).unwrap();
        std::fs::write(d.join("ffn_mix-5.meta"), "{\"dtype\":\"f32\",\"ne\":[4,3,1,1]}\n").unwrap();
        assert!(matches!(rd.load(tap::FFN_MIX, Some(5), 6), Got::Bad(_)));
        // dtype disagrees with the extension.
        write_f32(&d.join("l_out-5.bin"), (0..4).map(|x| x as f32)).unwrap();
        std::fs::write(d.join("l_out-5.meta"), "{\"dtype\":\"i32\",\"ne\":[2,2,1,1]}\n").unwrap();
        assert!(matches!(rd.load(tap::L_OUT, Some(5), 2), Got::Bad(_)));
        // An f32 tap stored as .i32 disagrees with the table kind.
        std::fs::write(d.join("ffn_out-5.i32"), [0u8; 16]).unwrap();
        assert!(matches!(rd.load(tap::FFN_OUT, Some(5), 2), Got::Bad(_)));
        // Empty file.
        std::fs::write(d.join("ffn_inp-5.bin"), []).unwrap();
        assert!(matches!(rd.load(tap::FFN_INP, Some(5), 2), Got::Bad(_)));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn need_allows_short_references_only_for_cropped_taps_and_reports_missing_once() {
        let d = tmpdir("need");
        let rd = RefDir { dir: d.clone(), table: Table::default_table(), m: 3, crop_slot: 23 };
        let buf = Shared::default();
        let mut rep = Report::new(Box::new(buf.clone()));
        write_f32(&d.join("l_out-23.bin"), [1.0f32, 2.0].into_iter()).unwrap(); // last token only
        write_f32(&d.join("l_out-5.bin"), [1.0f32, 2.0].into_iter()).unwrap(); // cropped where it must not be
        write_f32(&d.join("l_out-6.bin"), (0..6).map(|x| x as f32)).unwrap();
        write_f32(&d.join("l_out-7.bin"), (0..8).map(|x| x as f32)).unwrap(); // more tokens than the prompt
        assert!(rep.need(&rd, Some("a"), tap::L_OUT, Some(23), 2).unwrap().is_some());
        assert!(rep.need(&rd, Some("a"), tap::L_OUT, Some(5), 2).unwrap().is_none());
        assert!(rep.need(&rd, Some("a"), tap::L_OUT, Some(6), 2).unwrap().is_some());
        assert!(rep.need(&rd, Some("a"), tap::L_OUT, Some(7), 2).unwrap().is_none());
        assert!(rep.need(&rd, Some("b"), tap::L_OUT, Some(9), 2).unwrap().is_none());
        assert!(rep.need(&rd, Some("c"), tap::L_OUT, Some(9), 2).unwrap().is_none());
        let out = String::from_utf8(buf.0.borrow().clone()).unwrap();
        let lines: Vec<Value> = out.lines().map(|l| serde_json::from_str(l).unwrap()).collect();
        let n9 = lines.iter().filter(|v| v["kind"] == "missing" && v["slot"] == 9).count();
        assert_eq!(n9, 1, "l_out-9 reported once: {out}");
        let shapes: Vec<u64> = lines.iter().filter(|v| v["kind"] == "shape").map(|v| v["slot"].as_u64().unwrap()).collect();
        assert_eq!(shapes, vec![5, 7], "{out}");
        // Failed ops: (5, a), (7, a), (9, b), (9, c).
        assert_eq!(rep.gate.iso_missing, 4);
        // Chain lookups (no op) do not count against the isolated ops.
        assert!(rep.need(&rd, None, tap::L_OUT, Some(10), 2).unwrap().is_none());
        assert_eq!(rep.gate.iso_missing, 4);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn overrides_rename_and_disable() {
        let mut t = Table::default_table();
        t.apply_overrides("# comment\nlayer_inp = inpSA\n\nffn_mix=\n").unwrap();
        assert_eq!(t.get("layer_inp").unwrap().theirs.as_deref(), Some("inpSA"));
        assert!(t.get("ffn_mix").unwrap().theirs.is_none());
        assert!(t.apply_overrides("no_such_tap=x").is_err());
        assert!(t.apply_overrides("missing_equals").is_err());
    }

    /// A `Write` whose bytes the test can read back.
    #[derive(Clone, Default)]
    struct Shared(std::rc::Rc<std::cell::RefCell<Vec<u8>>>);

    impl Write for Shared {
        fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
            self.0.borrow_mut().extend_from_slice(b);
            Ok(b.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    fn tmpdir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("inkling2-check-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn load_concatenates_chunks_and_cuts_padded_rows() {
        let d = tmpdir("load");
        // l_out-3: two chunks of 1 and 2 tokens, width 2, 3-D meta on the second.
        write_f32(&d.join("l_out-3.bin"), [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0].into_iter()).unwrap();
        std::fs::write(d.join("l_out-3.meta"), "{\"dtype\":\"f32\",\"ne\":[2,1,1,1]}\n{\"dtype\":\"f32\",\"ne\":[2,2,1,1]}\n").unwrap();
        // result_output: rows of 5 in the file, we keep 3.
        write_f32(&d.join("result_output.bin"), (0..10).map(|x| x as f32)).unwrap();
        std::fs::write(d.join("result_output.meta"), "{\"dtype\":\"f32\",\"ne\":[5,2,1,1]}\n").unwrap();
        // ffn_moe_topk-0 as i32.
        let ids: Vec<u8> = [7i32, 2, 9, 4].iter().flat_map(|x| x.to_le_bytes()).collect();
        std::fs::write(d.join("ffn_moe_topk-0.i32"), ids).unwrap();
        std::fs::write(d.join("ffn_moe_topk-0.meta"), "{\"dtype\":\"i32\",\"ne\":[2,2,1,1]}\n").unwrap();
        // Bad meta: element count disagrees.
        write_f32(&d.join("ffn_out-1.bin"), [1.0f32, 2.0].into_iter()).unwrap();
        std::fs::write(d.join("ffn_out-1.meta"), "{\"dtype\":\"f32\",\"ne\":[4,1,1,1]}\n").unwrap();

        let rd = RefDir { dir: d.clone(), table: Table::default_table(), m: 3, crop_slot: 23 };
        match rd.load(tap::L_OUT, Some(3), 2) {
            Got::Rows(r) => {
                assert_eq!((r.w, r.n), (2, 3));
                assert_eq!(r.last(1), &[5.0, 6.0]);
            }
            g => panic!("{g:?}"),
        }
        match rd.load(tap::RESULT_OUTPUT, None, 3) {
            Got::Rows(r) => assert_eq!((r.n, r.data.clone()), (2, vec![0.0, 1.0, 2.0, 5.0, 6.0, 7.0])),
            g => panic!("{g:?}"),
        }
        match rd.load(tap::FFN_MOE_TOPK, Some(0), 2) {
            Got::Rows(r) => assert_eq!(r.data, vec![7.0, 2.0, 9.0, 4.0]),
            g => panic!("{g:?}"),
        }
        assert!(matches!(rd.load(tap::FFN_OUT, Some(1), 2), Got::Bad(_)));
        assert!(matches!(rd.load(tap::L_OUT, Some(4), 2), Got::Missing(s) if s == "l_out-4"));
        let mut t = Table::default_table();
        t.apply_overrides("l_out=").unwrap();
        let rd2 = RefDir { dir: d.clone(), table: t, m: 3, crop_slot: 23 };
        assert!(matches!(rd2.load(tap::L_OUT, Some(3), 2), Got::NoEntry));
        let _ = std::fs::remove_dir_all(&d);
    }

    fn cfg() -> Config {
        Config {
            n_embd: 4,
            n_layer: 24,
            n_head: 3,
            n_head_kv: 1,
            head_dim: 2,
            n_expert: 16,
            n_expert_used: 8,
            n_ff_exp: 2,
            loop_start: 6,
            loop_end: 18,
            loop_count: 3,
            loop_rank: 2,
            swa: vec![true; 24],
            n_swa: 8,
            rel_len: 2,
            rel_extent: 8,
            qk_clip: 1.0,
            rel_clip: 1.0,
            log_scale_floor: 1.0,
            log_scale_alpha: 0.1,
            situ_beta: 4.0,
            situ_linear_beta: 25.0,
            expert_weights_scale: 8.0,
            attn_res_block: 6,
            softcap: 30.0,
            eps: 1e-6,
            n_vocab: 8,
            n_vocab_unpadded: 6,
            conv_len: 4,
        }
    }

    #[test]
    fn blocks_follow_the_loop() {
        let c = cfg();
        // Pre-loop layer 3: [emb] (layer_inp-0). Layer 0 FFN mix includes its own push.
        assert_eq!(block_slots(&c, 3, 0, false), vec![0]);
        assert_eq!(block_slots(&c, 0, 0, false), Vec::<usize>::new());
        assert_eq!(block_slots(&c, 0, 0, true), vec![0]);
        // Loop layer 13 on pass 2 (slot 24 + 12 + 7 = 43): [emb, h6, h12] of pass 2.
        assert_eq!(block_slots(&c, 13, 2, false), vec![0, 36, 42]);
        // Layer 12 pass 1: attention sees [emb, h6], FFN sees [emb, h6, h12] (slot 30).
        assert_eq!(block_slots(&c, 12, 1, false), vec![0, 24]);
        assert_eq!(block_slots(&c, 12, 1, true), vec![0, 24, 30]);
        // Post-loop layer 20 and the output head: loop blocks from the last pass, plus layer 18.
        assert_eq!(block_slots(&c, 20, 0, false), vec![0, 36, 42, 18]);
        assert_eq!(block_slots(&c, 24, 0, false), vec![0, 36, 42, 18]);
        // Bank for pass 2: h12 of pass 1 (slot 30); bank_out = layer 17 of pass 1 (slot 35).
        assert_eq!(bank_slots(&c, 2), (vec![30], 35));
        assert_eq!(bank_slots(&c, 1), (vec![12], 17));
    }
}

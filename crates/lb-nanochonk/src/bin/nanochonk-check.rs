//! nanochonk-check: the NemoChonk CPU reference decoder against llama.cpp reference files.
//!
//! Reference files as written by `scripts/inkling2/run_ref.sh` (how to make them for this model: `docs/NANOCHONK.md`):
//! - `<ref>/ids.txt`: one prompt a line, space-separated ids, no BOS
//! - `<ref>/<i>/dump/<name>-<layer>.bin` (f32) or `.i32`, raw little-endian, `[token][dim]`; the head's two values without `-<layer>`
//! - `<ref>/logits.f32`, `<ref>/logits1.f32`: `[all tokens][n_vocab]`, prompts one after the other (one batch / token by token)
//! - `<ref>/greedy.jsonl`: `{"prompt": i, "ids": [...], "gen": [...]}`
//!
//! What is checked, each with one line a result and a verdict at the end:
//! - `iso`: every layer ALONE on the reference's own input (the streams the reference had before that layer, token by
//!   token, with our state of that layer): our streams after the layer against the reference's. An error cannot pile up
//!   over layers here. Also the router's scores, the chosen experts and the experts' sum on those inputs, and the head.
//! - `chain`: the whole pass on our own numbers, every named value against the reference.
//! - `logits`: every position of every prompt: same best token, and how far the numbers are apart.
//! - `greedy`: N tokens written after each prompt against the reference's.
//!
//! The limits are fixed here and are the ones `inkling2-check` uses; a value over its limit is reported as FAIL.

use anyhow::{anyhow, bail, Context, Result};
use clap::Parser;
use lb_gguf::GgufSet;
use lb_nanochonk::{deinterleave, interleave, math::argmax, tap, FfnKind, Model, Taps};
use serde_json::{json, Value};
use std::io::Write;
use std::path::{Path, PathBuf};

/// A value inside a layer that stands on the reference's input (`inkling2-check`: `ISO_MAX_REL_L2`).
const STEP_MAX_REL_L2: f64 = 1e-3;
/// A whole layer alone on the reference's input: up to six products in a row, each of which ggml feeds a rounded input, so
/// a difference of 1e-7 before a product can move a value over a rounding step after it. `inkling2-check` gives such chains
/// this limit (`ISO_CHAIN_MAX_REL_L2`); how many layers stay within the step limit is printed too.
const ISO_MAX_REL_L2: f64 = 5e-3;
/// The whole pass on our own numbers.
const CHAIN_MAX_REL_L2: f64 = 5e-3;
/// A different best token counts as a miss only when the reference's own lead over its second is above this.
const TOP1_MARGIN: f32 = 1e-2;

#[derive(Parser)]
#[command(about = "NemoChonk CPU reference against llama.cpp reference files")]
struct Args {
    /// first part of the model file
    #[arg(long)]
    model: PathBuf,
    #[arg(long)]
    ref_dir: PathBuf,
    /// prompts to run (1-based, comma separated); default all
    #[arg(long)]
    prompts: Option<String>,
    /// exact f32 products instead of llama.cpp's rounding of the inputs (to see how much of a difference is rounding)
    #[arg(long)]
    no_round: bool,
    #[arg(long)]
    skip_iso: bool,
    #[arg(long)]
    skip_chain: bool,
    /// tokens to write after each prompt and compare with greedy.jsonl (0 = none)
    #[arg(long, default_value_t = 0)]
    gen: usize,
    /// one JSON line a result
    #[arg(long)]
    out: Option<PathBuf>,
}

fn read_f32(p: &Path) -> Result<Vec<f32>> {
    let b = std::fs::read(p).with_context(|| format!("{}", p.display()))?;
    Ok(b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

fn read_i32(p: &Path) -> Result<Vec<i32>> {
    let b = std::fs::read(p).with_context(|| format!("{}", p.display()))?;
    Ok(b.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

/// `|a - b| / |b|` and the largest single difference. A value that is not a number on either side makes the first NaN, so
/// that it cannot pass a limit; the count of such values is printed once.
fn diff(a: &[f32], b: &[f32]) -> (f64, f64) {
    let (mut d2, mut b2, mut mx) = (0f64, 0f64, 0f64);
    let (bad_a, bad_b) = (a.iter().filter(|v| !v.is_finite()).count(), b.iter().filter(|v| !v.is_finite()).count());
    if bad_a + bad_b > 0 {
        let first = a.iter().zip(b).position(|(x, y)| !x.is_finite() || !y.is_finite()).unwrap_or(0);
        println!("    not finite: ours {bad_a}, reference {bad_b} of {} values; first at index {first} (ours {}, reference {})", a.len(), a[first], b[first]);
    }
    for (x, y) in a.iter().zip(b) {
        let d = (*x - *y) as f64;
        d2 += d * d;
        b2 += (*y as f64) * (*y as f64);
        mx = mx.max(d.abs());
    }
    ((d2 / b2.max(1e-30)).sqrt(), mx)
}

struct Report {
    out: Option<std::fs::File>,
    fails: Vec<String>,
    worst_iso: f64,
    worst_step: f64,
    worst_chain: f64,
    iso_layers: usize,
    iso_layers_tight: usize,
}

impl Report {
    fn line(&mut self, v: Value) {
        if let Some(f) = self.out.as_mut() {
            let _ = writeln!(f, "{v}");
        }
    }
    fn fail(&mut self, what: String) {
        println!("  FAIL {what}");
        self.fails.push(what);
    }
}

/// The reference's value of a layer for prompt `i`, or why there is none.
fn ref_tap(dir: &Path, i: usize, name: &str, il: Option<usize>) -> Result<Vec<f32>> {
    let stem = match il {
        Some(l) => format!("{name}-{l}"),
        None => name.to_string(),
    };
    read_f32(&dir.join(i.to_string()).join("dump").join(format!("{stem}.bin")))
}

fn main() -> Result<()> {
    let args = Args::parse();
    let g = GgufSet::open(&args.model).map_err(|e| anyhow!("{}: {e:?}", args.model.display()))?;
    let mut m = Model::load(&g)?;
    m.round = !args.no_round;
    let c = m.cfg.clone();
    println!("model: {} layers, hidden {}, {} experts ({} used), rounding like llama.cpp: {}", c.n_layer, c.n_embd, c.n_expert, c.n_expert_used[c.n_layer - 1], m.round);
    let ids_txt = std::fs::read_to_string(args.ref_dir.join("ids.txt")).context("ids.txt")?;
    let prompts: Vec<Vec<u32>> = ids_txt.lines().filter(|l| !l.trim().is_empty()).map(|l| l.split_whitespace().map(|t| t.parse().map_err(|_| anyhow!("ids.txt: {t:?} is not an id"))).collect()).collect::<Result<_>>()?;
    let total: usize = prompts.iter().map(|p| p.len()).sum();
    let want: Vec<usize> = match &args.prompts {
        Some(s) => s.split(',').map(|x| x.trim().parse().map_err(|_| anyhow!("--prompts: {x:?}"))).collect::<Result<_>>()?,
        None => (1..=prompts.len()).collect(),
    };
    let mut rep = Report { out: args.out.as_ref().map(std::fs::File::create).transpose()?, fails: Vec::new(), worst_iso: 0.0, worst_step: 0.0, worst_chain: 0.0, iso_layers: 0, iso_layers_tight: 0 };
    let logits_ref = |name: &str| -> Result<Option<(Vec<f32>, usize)>> {
        let p = args.ref_dir.join(name);
        if !p.exists() {
            return Ok(None);
        }
        let v = read_f32(&p)?;
        if v.len() % total != 0 {
            bail!("{name}: {} values do not divide into {total} tokens", v.len());
        }
        let nv = v.len() / total;
        Ok(Some((v, nv)))
    };
    // only the whole pass reads them (a reference run that is still writing them must not stop the layer checks)
    let (lg, lg1) = if args.skip_chain { (None, None) } else { (logits_ref("logits.f32")?, logits_ref("logits1.f32")?) };
    let greedy: Vec<Value> = match std::fs::read_to_string(args.ref_dir.join("greedy.jsonl")) {
        Ok(t) => t.lines().filter_map(|l| serde_json::from_str(l).ok()).collect(),
        Err(_) => Vec::new(),
    };
    let (mut pos_all, mut pos_same, mut pos_close) = (0usize, 0usize, 0usize);
    let (mut gen_all, mut gen_same) = (0usize, 0usize);

    for &pi in &want {
        let ids = prompts.get(pi - 1).ok_or_else(|| anyhow!("no prompt {pi} in ids.txt"))?;
        let n = ids.len();
        let offset: usize = prompts[..pi - 1].iter().map(|p| p.len()).sum();
        println!("== prompt {pi}: {n} tokens");

        // ---- each layer alone on the reference's input
        if !args.skip_iso {
            let mut st = m.new_state();
            let mut prev: Option<Vec<f32>> = None;
            for il in 0..c.n_layer {
                let want_out = match ref_tap(&args.ref_dir, pi, tap::L_OUT, Some(il)) {
                    Ok(v) => v,
                    Err(e) => {
                        rep.fail(format!("iso prompt {pi} layer {il}: no reference ({e})"));
                        break;
                    }
                };
                let w = c.n_stream * c.n_embd;
                if want_out.len() != n * w {
                    rep.fail(format!("iso prompt {pi} layer {il}: reference holds {} values, expected {}", want_out.len(), n * w));
                    break;
                }
                let mut taps = Taps::new();
                let mut got = Vec::with_capacity(n * w);
                for t in 0..n {
                    let mut streams = match &prev {
                        None => m.embed(ids[t])?,
                        Some(p) => deinterleave(&p[t * w..(t + 1) * w], c.n_stream),
                    };
                    m.layer(il, &mut streams, &mut st, &mut Some(&mut taps));
                    got.extend(interleave(&streams, c.n_stream));
                }
                let (rel, mx) = diff(&got, &want_out);
                rep.worst_iso = rep.worst_iso.max(rel);
                rep.iso_layers += 1;
                if rel <= STEP_MAX_REL_L2 {
                    rep.iso_layers_tight += 1;
                }
                let kind = format!("{:?}/{:?}", c.mixer[il], c.ffn[il]);
                println!("  iso layer {il:2} {kind:<22} l_out rel {rel:.2e} max {mx:.2e}");
                rep.line(json!({"check": "iso", "prompt": pi, "layer": il, "kind": kind, "rel_l2": rel, "max_abs": mx}));
                if !(rel <= ISO_MAX_REL_L2) {
                    rep.fail(format!("iso prompt {pi} layer {il} ({kind}): l_out rel {rel:.3e} above {ISO_MAX_REL_L2:e}"));
                }
                // the values inside the layer, each at most a few products after the reference's input
                let mut inner: Vec<(&str, Vec<f32>, Vec<f32>)> = Vec::new();
                for name in tap::SAME_LAYOUT {
                    if let (Some(ours), Ok(r)) = (taps.get(&tap::key(name, il)), ref_tap(&args.ref_dir, pi, name, Some(il))) {
                        inner.push((name, ours.clone(), r));
                    }
                }
                if let (Some(ours), Ok(r)) = (taps.get(&tap::key(tap::DELTA_OUT, il)), ref_tap(&args.ref_dir, pi, tap::DELTA_OUT, Some(il))) {
                    // the reference: [key width][head][token * updates]; ours: the last update, the first `d_value` of each head
                    let (h, d, v, u) = (c.groups, c.d_state, c.d_value, c.updates);
                    if r.len() == n * u * h * d {
                        let mut cut = Vec::with_capacity(n * h * v);
                        for t in 0..n {
                            for hh in 0..h {
                                let at = ((t * u + u - 1) * h + hh) * d;
                                cut.extend_from_slice(&r[at..at + v]);
                            }
                        }
                        inner.push((tap::DELTA_OUT, ours.clone(), cut));
                    } else {
                        inner.push((tap::DELTA_OUT, ours.clone(), r));
                    }
                }
                if let (Some(ours), Ok(r)) = (taps.get(&tap::key(tap::KQV, il)), ref_tap(&args.ref_dir, pi, tap::KQV, Some(il))) {
                    // the reference: [dim][token][head]; ours: [token][head][dim]
                    let (nh, hd) = (c.n_head, c.head_dim);
                    if r.len() == n * nh * hd {
                        let mut turned = vec![0f32; r.len()];
                        for t in 0..n {
                            for hh in 0..nh {
                                turned[(t * nh + hh) * hd..(t * nh + hh + 1) * hd].copy_from_slice(&r[(hh * n + t) * hd..(hh * n + t + 1) * hd]);
                            }
                        }
                        inner.push((tap::KQV, ours.clone(), turned));
                    } else {
                        inner.push((tap::KQV, ours.clone(), r));
                    }
                }
                for (name, ours, r) in &inner {
                    if r.len() != ours.len() {
                        rep.fail(format!("iso prompt {pi} layer {il}: {name}: reference holds {} values, ours {}", r.len(), ours.len()));
                        continue;
                    }
                    let (rel, mx) = diff(ours, r);
                    rep.worst_step = rep.worst_step.max(rel);
                    rep.line(json!({"check": "iso_tap", "prompt": pi, "layer": il, "name": name, "rel_l2": rel, "max_abs": mx}));
                    if !(rel <= STEP_MAX_REL_L2) {
                        rep.fail(format!("iso prompt {pi} layer {il}: {name} rel {rel:.3e} above {STEP_MAX_REL_L2:e} (max {mx:.2e})"));
                    }
                }
                if matches!(c.ffn[il], FfnKind::Moe(_)) {
                    let ours = &taps[&tap::key(tap::MOE_TOPK, il)];
                    match read_i32(&args.ref_dir.join(pi.to_string()).join("dump").join(format!("{}-{il}.i32", tap::MOE_TOPK))) {
                        Ok(r) if r.len() == ours.len() => {
                            let k = c.n_expert_used[il];
                            let same_set = (0..n).filter(|t| {
                                let mut a: Vec<i32> = ours[t * k..(t + 1) * k].iter().map(|v| *v as i32).collect();
                                let mut b = r[t * k..(t + 1) * k].to_vec();
                                a.sort_unstable();
                                b.sort_unstable();
                                a == b
                            }).count();
                            rep.line(json!({"check": "iso_experts", "prompt": pi, "layer": il, "tokens": n, "same_set": same_set}));
                            if same_set != n {
                                rep.fail(format!("iso prompt {pi} layer {il}: the chosen experts are the reference's for {same_set} of {n} tokens"));
                            }
                        }
                        Ok(r) => rep.fail(format!("iso prompt {pi} layer {il}: chosen experts: reference holds {} ids, ours {}", r.len(), ours.len())),
                        Err(e) => rep.fail(format!("iso prompt {pi} layer {il}: chosen experts: no reference ({e})")),
                    }
                }
                prev = Some(want_out);
            }
            // the head on the reference's last streams
            if let (Some(p), Ok(rn), Ok(ro)) = (&prev, ref_tap(&args.ref_dir, pi, tap::RESULT_NORM, None), ref_tap(&args.ref_dir, pi, tap::RESULT_OUTPUT, None)) {
                let w = c.n_stream * c.n_embd;
                let rows = rn.len() / c.n_embd;
                // the reference keeps the rows it was asked logits for: the last `rows` tokens
                let mut ours_n = Vec::new();
                let mut ours_o = Vec::new();
                for t in n - rows..n {
                    let h = m.head_norm(&deinterleave(&p[t * w..(t + 1) * w], c.n_stream));
                    ours_n.extend_from_slice(&h);
                }
                for r in 0..rows {
                    ours_o.extend(m.logits(&rn[r * c.n_embd..(r + 1) * c.n_embd]));
                }
                let (rel_n, _) = diff(&ours_n, &rn);
                let nv = ro.len() / rows;
                let ours_cut: Vec<f32> = ours_o.chunks(c.n_vocab).flat_map(|r| r[..nv.min(c.n_vocab)].to_vec()).collect();
                let (rel_o, _) = diff(&ours_cut, &ro);
                println!("  iso head: result_norm rel {rel_n:.2e}, result_output rel {rel_o:.2e} ({rows} row(s))");
                rep.line(json!({"check": "iso_head", "prompt": pi, "rows": rows, "result_norm_rel_l2": rel_n, "result_output_rel_l2": rel_o}));
                rep.worst_step = rep.worst_step.max(rel_n).max(rel_o);
                if !(rel_n <= STEP_MAX_REL_L2) || !(rel_o <= STEP_MAX_REL_L2) {
                    rep.fail(format!("iso prompt {pi} head: result_norm rel {rel_n:.3e}, result_output rel {rel_o:.3e}, limit {STEP_MAX_REL_L2:e}"));
                }
            } else {
                rep.fail(format!("iso prompt {pi} head: no reference for result_norm / result_output"));
            }
        }

        // ---- the whole pass on our own numbers
        if !args.skip_chain {
            let mut st = m.new_state();
            let mut taps = Taps::new();
            let mut all_logits: Vec<Vec<f32>> = Vec::with_capacity(n);
            for &tok in ids.iter() {
                all_logits.push(m.forward(&mut st, tok, true, Some(&mut taps))?.unwrap());
            }
            for il in 0..c.n_layer {
                for name in [tap::ATTN_NORM, tap::L_OUT] {
                    let ours = &taps[&tap::key(name, il)];
                    if let Ok(r) = ref_tap(&args.ref_dir, pi, name, Some(il)) {
                        if r.len() != ours.len() {
                            rep.fail(format!("chain prompt {pi} layer {il}: {name}: reference holds {} values, ours {}", r.len(), ours.len()));
                            continue;
                        }
                        let (rel, mx) = diff(ours, &r);
                        rep.line(json!({"check": "chain", "prompt": pi, "layer": il, "name": name, "rel_l2": rel, "max_abs": mx}));
                        if name == tap::L_OUT {
                            rep.worst_chain = rep.worst_chain.max(rel);
                            if il % 8 == 7 || il == c.n_layer - 1 {
                                println!("  chain layer {il:2} l_out rel {rel:.2e} max {mx:.2e}");
                            }
                            if !(rel <= CHAIN_MAX_REL_L2) {
                                rep.fail(format!("chain prompt {pi} layer {il}: l_out rel {rel:.3e} above {CHAIN_MAX_REL_L2:e}"));
                            }
                        }
                    }
                }
            }
            for (label, r) in [("logits", &lg), ("logits1", &lg1)] {
                let Some((v, nv)) = r else { continue };
                let (mut same, mut close, mut worst) = (0usize, 0usize, 0f64);
                for t in 0..n {
                    let theirs = &v[(offset + t) * nv..(offset + t + 1) * nv];
                    let ours = &all_logits[t][..(*nv).min(c.n_vocab)];
                    let (rel, _) = diff(ours, theirs);
                    worst = worst.max(rel);
                    let (a, b) = (argmax(ours), argmax(theirs));
                    if a == b {
                        same += 1;
                    } else {
                        // the reference's own lead over the token we chose
                        if theirs[b] - theirs[a] <= TOP1_MARGIN {
                            close += 1;
                        }
                        println!("    {label} position {t}: ours {a}, reference {b} (reference prefers its own by {:.4})", theirs[b] - theirs[a]);
                    }
                }
                println!("  {label}: same best token at {same} of {n} positions ({close} more within {TOP1_MARGIN}), worst rel {worst:.2e}");
                rep.line(json!({"check": label, "prompt": pi, "positions": n, "same_top1": same, "within_margin": close, "worst_rel_l2": worst}));
                if label == "logits" {
                    pos_all += n;
                    pos_same += same;
                    pos_close += close;
                }
                if same + close != n {
                    rep.fail(format!("{label} prompt {pi}: best token differs at {} of {n} positions beyond the margin", n - same - close));
                }
            }
            // ---- writing on
            if args.gen > 0 {
                let want_gen: Vec<u32> = greedy.iter().find(|g| g["prompt"] == pi).and_then(|g| g["gen"].as_array()).map(|a| a.iter().filter_map(|v| v.as_u64().map(|x| x as u32)).collect()).unwrap_or_default();
                let mut logits = all_logits.last().cloned().unwrap();
                let mut ours = Vec::new();
                let mut note = String::new();
                for step in 0..args.gen.min(want_gen.len()) {
                    let tok = argmax(&logits) as u32;
                    ours.push(tok);
                    if tok != want_gen[step] {
                        let mut sorted = logits.clone();
                        sorted.sort_by(|a, b| b.partial_cmp(a).unwrap());
                        note = format!("step {step}: ours {tok}, reference {}, our lead over our second {:.4}", want_gen[step], sorted[0] - sorted[1]);
                        break;
                    }
                    logits = m.forward(&mut st, tok, true, None)?.unwrap();
                }
                let asked = args.gen.min(want_gen.len());
                let same = ours.iter().zip(&want_gen).take_while(|(a, b)| a == b).count();
                gen_all += asked;
                gen_same += same;
                println!("  greedy: {same} of {asked} tokens equal{}", if note.is_empty() { String::new() } else { format!(" ({note})") });
                rep.line(json!({"check": "greedy", "prompt": pi, "asked": asked, "equal": same, "note": note}));
                if same != asked {
                    rep.fail(format!("greedy prompt {pi}: {same} of {asked} tokens equal; {note}"));
                }
            }
        }
    }
    println!("\n== verdict");
    println!("layers alone on the reference's input: {} of {} within {STEP_MAX_REL_L2:e}, worst rel {:.2e} (limit {ISO_MAX_REL_L2:e}); worst value inside a layer: rel {:.2e} (limit {STEP_MAX_REL_L2:e})", rep.iso_layers_tight, rep.iso_layers, rep.worst_iso, rep.worst_step);
    println!("the whole pass: worst l_out rel {:.2e} (limit {CHAIN_MAX_REL_L2:e})", rep.worst_chain);
    println!("logits: same best token at {pos_same} of {pos_all} positions ({pos_close} more within the margin); greedy: {gen_same} of {gen_all} tokens equal");
    rep.line(json!({"check": "gate", "pass": rep.fails.is_empty(), "fails": rep.fails.len(), "worst_iso": rep.worst_iso, "iso_layers": rep.iso_layers, "iso_layers_within_step_limit": rep.iso_layers_tight, "worst_step": rep.worst_step, "worst_chain": rep.worst_chain, "positions": pos_all, "same_top1": pos_same, "greedy_asked": gen_all, "greedy_equal": gen_same}));
    if rep.fails.is_empty() {
        println!("PASS");
        Ok(())
    } else {
        println!("FAIL: {} check(s) over their limit", rep.fails.len());
        std::process::exit(1)
    }
}

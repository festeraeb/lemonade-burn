//! glimmer-check: our Muse Glimmer decoder against llama.cpp, number by number.
//!
//! Reference files are made by `scripts/inkling2/run_ref.sh` with `scripts/glimmer/tap_names.txt` (see docs/GLIMMER.md):
//! - `<ref>/<i>/dump/<name>-<layer>.bin` (f32, raw little-endian) with a `.meta` sidecar, one JSON line `{"dtype","ne":[4]}` a
//!   chunk; whole-model tensors have no `-<layer>`. Only the first chunk is read: llama.cpp gives the projections and their
//!   reshaped views the same name.
//! - `<ref>/ids.txt`: a prompt a line, token ids, no BOS.
//! - `<ref>/logits.f32`: `[all tokens][n_vocab]` f32, the prompts one after another (every token's logits, one batch a prompt);
//!   `<ref>/logits1.f32`: the same, fed token by token.
//! - `<ref>/greedy.jsonl`: `{"prompt": i, "ids": [...], "gen": [...]}`.
//!
//! What it checks (each prints a line a result and counts towards the verdict at the end):
//! - `--isolate`: every step fed llama.cpp's own input, its output compared with llama.cpp's output. Gate: relative L2 below
//!   `--iso-max` (default 1e-3) on every layer.
//! - chain (unless `--skip-chain`): our whole forward pass, every step compared and reported. llama.cpp's CPU matmul rounds its
//!   input to 8 bits (Q8_K blocks of 256 for these Q4_K weights), and that makes the pass as a whole touchy: two of OUR OWN
//!   runs whose embeddings differ by 1e-7 are 3e-3 apart after the first layer and 5e-2 after the last (measured 2026-12-29;
//!   with the rounding off, `LB_INK_ACT_EMU=0`, they stay within 5e-5). So the whole pass has no fixed gate. The gate is
//!   measured in the same run (`--wobble`, default 1e-6): our difference from llama.cpp after the last layer must not be
//!   more than twice the difference between two of our own runs, and the top token must be llama.cpp's.
//! - `--logits`: every position's logits against `logits.f32` (one batch) and `logits1.f32` (token by token): the same top
//!   token, and the size of the difference. llama.cpp's two files differ from each other, too (2026-12-29: 1e-1 to 2e-1 at the
//!   first position, 2e-2 to 3e-2 at the middle one, another top token at 2 of 102 positions of the longest prompt), so that
//!   difference is printed beside ours as the yardstick. A position does not count where llama.cpp's own top two are closer
//!   than `--margin`, or where its two files name different top tokens.
//! - `--greedy N`: N tokens written from each prompt against `greedy.jsonl`; a different token is accepted only where our
//!   top two are closer than `--margin`.
//!
//! - `--tok-dir DIR`: the prompt texts `DIR/<i>.txt` through OUR tokenizer against llama.cpp's ids in `ids.txt`.
//!
//! A reference file that is missing is reported as missing and fails the verdict; nothing is skipped silently.

use anyhow::{anyhow, bail, Context, Result};
use clap::Parser;
use lb_glimmer::math::{sigmoid, silu};
use lb_glimmer::model::argmax;
use lb_glimmer::{tap, Cache, Model, Taps};
use lb_gguf::GgufSet;
use std::path::{Path, PathBuf};

#[derive(Parser)]
#[command(about = "Muse Glimmer: our decoder against llama.cpp reference files")]
struct Args {
    #[arg(long)]
    model: PathBuf,
    #[arg(long)]
    ref_dir: PathBuf,
    /// Which prompts of ids.txt (1-based, comma separated). Default: all.
    #[arg(long)]
    prompts: Option<String>,
    #[arg(long)]
    isolate: bool,
    #[arg(long)]
    skip_chain: bool,
    #[arg(long)]
    logits: bool,
    /// Write this many tokens from each prompt and compare with greedy.jsonl (0 = off).
    #[arg(long, default_value_t = 0)]
    greedy: usize,
    /// Use this sliding window instead of the file's, for reference files made with llama.cpp's
    /// `--override-kv muse-glimmer.attention.sliding_window=int:N`: with a small window a short prompt tests the window rule.
    #[arg(long)]
    swa: Option<usize>,
    /// Folder with the prompt texts `<i>.txt` that ids.txt was made from: our tokenizer must give the same ids.
    #[arg(long)]
    tok_dir: Option<PathBuf>,
    #[arg(long, default_value_t = 1e-3)]
    iso_max: f64,
    /// The whole pass may differ from llama.cpp by this many times the difference between two of our own runs.
    #[arg(long, default_value_t = 2.0)]
    chain_times: f64,
    #[arg(long, default_value_t = 1e-2)]
    margin: f32,
    /// Print every layer of every step, not only the worst.
    #[arg(long)]
    verbose: bool,
    /// Also run our own pass a second time with the embedding changed by this relative amount (random signs) and print how far
    /// the two of OUR runs are apart at every layer's output. It shows what a difference of that size at the start grows to,
    /// which is the least a whole-pass comparison with llama.cpp can show, and the gate of the chain check. 0 = off (then
    /// the chain is reported without a gate on its size).
    #[arg(long, default_value_t = 1e-6)]
    wobble: f32,
}

/// `|a - b| / |b|` over the common rows: when the reference holds fewer rows than we made (llama.cpp keeps only the rows it
/// needs on the last layer), our LAST rows are compared. Returns (relative L2, rows compared).
fn rel_l2(ours: &[f32], reference: &[f32], dim: usize) -> Result<(f64, usize)> {
    if dim == 0 || ours.len() % dim != 0 || reference.len() % dim != 0 {
        bail!("lengths {} and {} are not rows of {dim}", ours.len(), reference.len());
    }
    let (ro, rr) = (ours.len() / dim, reference.len() / dim);
    if rr > ro || rr == 0 {
        bail!("the reference has {rr} rows, we have {ro}");
    }
    let o = &ours[(ro - rr) * dim..];
    let (mut num, mut den) = (0f64, 0f64);
    for (a, b) in o.iter().zip(reference) {
        num += ((*a - *b) as f64).powi(2);
        den += (*b as f64).powi(2);
    }
    Ok(((num / den.max(1e-300)).sqrt(), rr))
}

/// The first chunk of a dump: its values and the size of dimension 0.
fn read_dump(dir: &Path, name: &str) -> Result<(Vec<f32>, usize)> {
    let meta = std::fs::read_to_string(dir.join(format!("{name}.meta"))).with_context(|| format!("no reference dump {name}"))?;
    let first: serde_json::Value = serde_json::from_str(meta.lines().next().ok_or_else(|| anyhow!("{name}.meta is empty"))?)?;
    if first["dtype"] != "f32" {
        bail!("{name}: dtype {} is not f32", first["dtype"]);
    }
    let ne: Vec<usize> = first["ne"].as_array().ok_or_else(|| anyhow!("{name}.meta: no ne"))?.iter().map(|v| v.as_u64().unwrap_or(1) as usize).collect();
    let n: usize = ne.iter().product();
    let bytes = std::fs::read(dir.join(format!("{name}.bin")))?;
    if bytes.len() < n * 4 {
        bail!("{name}.bin has {} bytes, its first chunk needs {}", bytes.len(), n * 4);
    }
    Ok((bytes[..n * 4].chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect(), ne[0]))
}

struct Tally {
    fails: Vec<String>,
    lines: usize,
}

impl Tally {
    fn fail(&mut self, what: String) {
        println!("FAIL  {what}");
        self.fails.push(what);
    }
}

/// One step over all layers: worst relative L2, and a fail when it is above `max`.
#[allow(clippy::too_many_arguments)]
fn report(t: &mut Tally, mode: &str, prompt: usize, name: &str, per_layer: &[(usize, Result<(f64, usize)>)], max: Option<f64>, verbose: bool) {
    let mut worst = (0f64, usize::MAX, 0usize);
    let mut missing = Vec::new();
    for (il, r) in per_layer {
        match r {
            Ok((d, rows)) => {
                if verbose {
                    println!("      {mode} prompt {prompt} {name}-{il}: {d:.2e} ({rows} rows)");
                }
                if *d >= worst.0 {
                    worst = (*d, *il, *rows);
                }
            }
            Err(e) => missing.push(format!("{name}-{il}: {e}")),
        }
    }
    t.lines += 1;
    let n_ok = per_layer.len() - missing.len();
    let at = if worst.1 == usize::MAX { String::new() } else { format!(" at layer {}", worst.1) };
    println!("{mode:5} prompt {prompt} {name:16} worst {:.2e}{at}, {n_ok} of {} compared", worst.0, per_layer.len());
    for m in &missing {
        t.fail(format!("{mode} prompt {prompt}: {m}"));
    }
    if let Some(max) = max {
        if n_ok > 0 && !(worst.0 < max) {
            t.fail(format!("{mode} prompt {prompt} {name}: {:.2e} at layer {} is not below {max:.0e}", worst.0, worst.1));
        }
    }
}

fn main() -> Result<()> {
    let a = Args::parse();
    let g = GgufSet::open(&a.model)?;
    let mut model = Model::load(&g)?;
    if let Some(n) = a.swa {
        model.cfg.n_swa = n;
        model.cfg.check()?;
        println!("sliding window set to {n} positions for this run");
    }
    let c = model.cfg.clone();
    let (e, qd, kvd, ff, nl) = (c.n_embd, c.q_dim(), c.kv_dim(), c.n_ff, c.n_layer);
    let ids_all: Vec<Vec<u32>> = std::fs::read_to_string(a.ref_dir.join("ids.txt"))?.lines().map(|l| l.split_whitespace().map(|x| x.parse().unwrap()).collect()).collect();
    let which: Vec<usize> = match &a.prompts {
        Some(s) => s.split(',').map(|x| x.trim().parse().context("--prompts")).collect::<Result<_>>()?,
        None => (1..=ids_all.len()).collect(),
    };
    println!("model {} | {nl} layers, width {e}, {} heads over {} key/value heads of {} | prompts {:?} with {:?} tokens", a.model.display(), c.n_head, c.n_head_kv, c.head_dim, which, which.iter().map(|i| ids_all[i - 1].len()).collect::<Vec<_>>());
    let mut t = Tally { fails: Vec::new(), lines: 0 };

    if let Some(dir) = &a.tok_dir {
        let tk = lb_glimmer::text::tokenizer(&g)?;
        for &pi in &which {
            let text = std::fs::read_to_string(dir.join(format!("{pi}.txt")))?;
            let ours = lb_glimmer::text::encode(&tk, &text)?;
            let theirs = &ids_all[pi - 1];
            t.lines += 1;
            if &ours == theirs {
                let back = lb_glimmer::text::decode(&tk, &ours)?;
                println!("tok   prompt {pi}: {} ids, the same as llama.cpp's; back to text {}", ours.len(), if back == text { "gives the prompt again" } else { "DIFFERS from the prompt" });
                if back != text {
                    t.fail(format!("tok prompt {pi}: ids back to text is not the prompt"));
                }
            } else {
                let at = ours.iter().zip(theirs).position(|(a, b)| a != b).unwrap_or(ours.len().min(theirs.len()));
                t.fail(format!("tok prompt {pi}: {} ids against llama.cpp's {}; first difference at {at}: ours {:?}, theirs {:?}", ours.len(), theirs.len(), ours.get(at), theirs.get(at)));
            }
        }
    }

    for &pi in &which {
        let ids = &ids_all[pi - 1];
        let m = ids.len();
        let dump = a.ref_dir.join(pi.to_string()).join("dump");
        let rd = |name: &str, il: usize| read_dump(&dump, &tap::key(name, il)).map(|x| x.0);
        let pos: Vec<usize> = (0..m).collect();

        if a.isolate {
            let iso = |t: &mut Tally, name: &str, dim: usize, f: &dyn Fn(usize) -> Result<Vec<f32>>| {
                let per: Vec<(usize, Result<(f64, usize)>)> = (0..nl).map(|il| (il, f(il).and_then(|o| rel_l2(&o, &rd(name, il)?, dim)))).collect();
                report(t, "iso", pi, name, &per, Some(a.iso_max), a.verbose);
            };
            // the embedding and its norm
            let embd_ref = read_dump(&dump, tap::EMBD).map(|x| x.0);
            let r = embd_ref.as_ref().map_err(|e| anyhow!("{e}")).and_then(|r| rel_l2(&model.embed(ids), r, e));
            report(&mut t, "iso", pi, tap::EMBD, &[(0, r)], Some(a.iso_max), false);
            let r = embd_ref.as_ref().map_err(|e| anyhow!("{e}")).and_then(|r| rel_l2(&model.embd_norm(r), &read_dump(&dump, tap::EMBD_NORM)?.0, e));
            report(&mut t, "iso", pi, tap::EMBD_NORM, &[(0, r)], Some(a.iso_max), false);
            // a layer's input: the embedding's norm, or the layer before
            let layer_in = |il: usize| -> Result<Vec<f32>> { if il == 0 { Ok(read_dump(&dump, tap::EMBD_NORM)?.0) } else { rd(tap::L_OUT, il - 1) } };
            iso(&mut t, tap::ATTN_NORM, e, &|il| Ok(model.attn_norm(il, &layer_in(il)?)));
            iso(&mut t, tap::QCUR, qd, &|il| Ok(model.qkv(il, &rd(tap::ATTN_NORM, il)?, m).0));
            iso(&mut t, tap::KCUR, kvd, &|il| Ok(model.qkv(il, &rd(tap::ATTN_NORM, il)?, m).1));
            iso(&mut t, tap::VCUR, kvd, &|il| Ok(model.qkv(il, &rd(tap::ATTN_NORM, il)?, m).2));
            iso(&mut t, tap::QCUR_ROPE, qd, &|il| {
                let mut q = rd(tap::QCUR, il)?;
                model.norm_rotate(il, &mut q, &model.layers[il].q_norm, &pos);
                Ok(q)
            });
            iso(&mut t, tap::KCUR_ROPE, kvd, &|il| {
                let mut k = rd(tap::KCUR, il)?;
                model.norm_rotate(il, &mut k, &model.layers[il].k_norm, &pos);
                Ok(k)
            });
            iso(&mut t, tap::ATTN_OUT, qd, &|il| {
                let mut cache = Cache::new(nl);
                cache.pos = pos.clone();
                model.store(il, &rd(tap::KCUR_ROPE, il)?, &rd(tap::VCUR, il)?, &mut cache);
                Ok(model.attention(il, &rd(tap::QCUR_ROPE, il)?, &pos, &cache))
            });
            iso(&mut t, tap::ATTN_GATE_PROJ, qd, &|il| Ok(model.gate_proj(il, &rd(tap::ATTN_NORM, il)?, m)));
            iso(&mut t, tap::ATTN_GATE_SIG, qd, &|il| Ok(rd(tap::ATTN_GATE_PROJ, il)?.iter().map(|v| sigmoid(*v)).collect()));
            iso(&mut t, tap::ATTN_GATED, qd, &|il| {
                let (h, s) = (rd(tap::ATTN_OUT, il)?, rd(tap::ATTN_GATE_SIG, il)?);
                // on the last layer llama.cpp may keep fewer rows of one of the two
                let n = h.len().min(s.len());
                Ok(h[h.len() - n..].iter().zip(&s[s.len() - n..]).map(|(a, b)| a * b).collect())
            });
            iso(&mut t, tap::ATTN_O_PROJ, e, &|il| {
                let x = rd(tap::ATTN_GATED, il)?;
                Ok(model.o_proj(il, &x, x.len() / qd))
            });
            iso(&mut t, tap::ATTN_POST_NORM, e, &|il| Ok(model.post_norm(il, &rd(tap::ATTN_O_PROJ, il)?, false)));
            iso(&mut t, tap::FFN_INP, e, &|il| {
                let (o, x) = (rd(tap::ATTN_POST_NORM, il)?, layer_in(il)?);
                let n = o.len().min(x.len());
                Ok(o[o.len() - n..].iter().zip(&x[x.len() - n..]).map(|(a, b)| a + b).collect())
            });
            iso(&mut t, tap::FFN_NORM, e, &|il| Ok(model.ffn_norm(il, &rd(tap::FFN_INP, il)?)));
            iso(&mut t, tap::FFN_UP, ff, &|il| {
                let f = rd(tap::FFN_NORM, il)?;
                Ok(model.ffn_up_gate(il, &f, f.len() / e).0)
            });
            iso(&mut t, tap::FFN_GATE, ff, &|il| {
                let f = rd(tap::FFN_NORM, il)?;
                Ok(model.ffn_up_gate(il, &f, f.len() / e).1)
            });
            iso(&mut t, tap::FFN_SWIGLU, ff, &|il| Ok(rd(tap::FFN_GATE, il)?.iter().zip(&rd(tap::FFN_UP, il)?).map(|(g, u)| silu(*g) * u).collect()));
            iso(&mut t, tap::FFN_OUT, e, &|il| {
                let h = rd(tap::FFN_SWIGLU, il)?;
                Ok(model.ffn_down(il, &h, h.len() / ff))
            });
            iso(&mut t, tap::FFN_POST_NORM, e, &|il| Ok(model.post_norm(il, &rd(tap::FFN_OUT, il)?, true)));
            iso(&mut t, tap::L_OUT, e, &|il| {
                let (d, y) = (rd(tap::FFN_POST_NORM, il)?, rd(tap::FFN_INP, il)?);
                let n = d.len().min(y.len());
                Ok(d[d.len() - n..].iter().zip(&y[y.len() - n..]).map(|(a, b)| a + b).collect())
            });
            // the head, on what llama.cpp kept of the last layer
            let r = rd(tap::L_OUT, nl - 1).and_then(|x| {
                let (n, logits) = model.head(&x);
                Ok((rel_l2(&n, &read_dump(&dump, tap::RESULT_NORM)?.0, e)?, rel_l2(&logits, &read_dump(&dump, tap::RESULT_OUTPUT)?.0, c.n_vocab)?))
            });
            match r {
                Ok((n, l)) => {
                    report(&mut t, "iso", pi, tap::RESULT_NORM, &[(nl - 1, Ok(n))], Some(a.iso_max), false);
                    report(&mut t, "iso", pi, tap::RESULT_OUTPUT, &[(nl - 1, Ok(l))], Some(a.iso_max), false);
                }
                Err(e) => t.fail(format!("iso prompt {pi} head: {e}")),
            }
        }

        if !a.skip_chain {
            let mut taps = Taps::new();
            let mut cache = Cache::new(nl);
            let logits = model.forward(ids, &mut cache, Some(&mut taps), false);
            let dims = |name: &str| match name {
                tap::QCUR | tap::QCUR_ROPE | tap::ATTN_OUT | tap::ATTN_GATE_PROJ | tap::ATTN_GATE_SIG | tap::ATTN_GATED => qd,
                tap::KCUR | tap::VCUR | tap::KCUR_ROPE => kvd,
                tap::FFN_UP | tap::FFN_GATE | tap::FFN_SWIGLU => ff,
                _ => e,
            };
            for name in tap::LAYER {
                let per: Vec<(usize, Result<(f64, usize)>)> = (0..nl).map(|il| (il, rd(name, il).and_then(|r| rel_l2(&taps[&tap::key(name, il)], &r, dims(name))))).collect();
                report(&mut t, "chain", pi, name, &per, None, a.verbose);
            }
            if a.wobble > 0.0 {
                // our own pass again from an embedding that differs by `wobble`, signs from a fixed bit mix of the index
                let mut embd = model.embed(ids);
                for (i, v) in embd.iter_mut().enumerate() {
                    let h = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 63;
                    *v *= 1.0 + if h == 0 { a.wobble } else { -a.wobble };
                }
                let mut cache = Cache::new(nl);
                cache.pos = pos.clone();
                let mut x = model.embd_norm(&embd);
                let mut line = format!("wobble prompt {pi} ({:.0e} at the embedding), difference between two of our own runs after layer:", a.wobble);
                let mut own_last = 0f64;
                for il in 0..nl {
                    x = model.layer(il, &x, &pos, &mut cache, &mut None);
                    let (d, _) = rel_l2(&x, &taps[&tap::key(tap::L_OUT, il)], e)?;
                    own_last = d;
                    if il < 4 || il % 8 == 7 || il == nl - 1 {
                        line += &format!(" {il}: {d:.1e}");
                    }
                }
                println!("{line}");
                let by_layer: Vec<String> = [0, 1, 2, 3, 7, 15, 23, 31, 39, 47, nl - 1].iter().filter(|il| **il < nl).map(|il| format!("{il}: {:.1e}", rd(tap::L_OUT, *il).and_then(|r| rel_l2(&taps[&tap::key(tap::L_OUT, *il)], &r, e)).map(|x| x.0).unwrap_or(f64::NAN))).collect();
                println!("       prompt {pi} our run against llama.cpp after layer: {}", by_layer.join(" "));
                // llama.cpp keeps only the last token's row of the last layer: compare the same row of our two runs
                let ours = &taps[&tap::key(tap::L_OUT, nl - 1)];
                let own_last_row = rel_l2(&x[x.len() - e..], &ours[ours.len() - e..], e)?.0;
                match rd(tap::L_OUT, nl - 1).and_then(|r| rel_l2(ours, &r, e)) {
                    Ok((d, _)) => {
                        t.lines += 1;
                        println!("chain prompt {pi} last layer, last token: {d:.2e} from llama.cpp; two of our own runs: {own_last_row:.2e} (all tokens {own_last:.2e})");
                        if !(d <= a.chain_times * own_last_row.max(own_last)) {
                            t.fail(format!("chain prompt {pi}: {d:.2e} from llama.cpp after the last layer is more than {} times what two of our own runs differ by ({:.2e})", a.chain_times, own_last_row.max(own_last)));
                        }
                    }
                    Err(e) => t.fail(format!("chain prompt {pi}: {e}")),
                }
            }
            match read_dump(&dump, tap::RESULT_OUTPUT) {
                Ok((r, _)) => {
                    let (d, _) = rel_l2(&logits, &r, c.n_vocab)?;
                    let (ours, theirs) = (argmax(&logits), argmax(&r));
                    println!("chain prompt {pi} logits of the last token: differ by {d:.2e}; top token ours {ours}, llama.cpp {theirs}");
                    if ours != theirs {
                        t.fail(format!("chain prompt {pi}: top token {ours}, llama.cpp has {theirs}"));
                    }
                }
                Err(e) => t.fail(format!("chain prompt {pi}: {e}")),
            }
        }
    }

    if a.logits {
        // llama.cpp's own two answers, to tell a position it is not sure about itself
        let both: Vec<Option<Vec<u8>>> = ["logits.f32", "logits1.f32"].iter().map(|f| std::fs::read(a.ref_dir.join(f)).ok()).collect();
        for (fi, (file, one_by_one)) in [("logits.f32", false), ("logits1.f32", true)].into_iter().enumerate() {
            let path = a.ref_dir.join(file);
            let Ok(bytes) = std::fs::read(&path) else {
                t.fail(format!("logits: no {}", path.display()));
                continue;
            };
            let total: usize = ids_all.iter().map(Vec::len).sum();
            if bytes.len() % (total * 4) != 0 {
                t.fail(format!("{file}: {} bytes are not rows for {total} tokens", bytes.len()));
                continue;
            }
            let nv = bytes.len() / 4 / total;
            let mut off = 0usize;
            for (i, ids) in ids_all.iter().enumerate() {
                let rows = &bytes[off * nv * 4..(off + ids.len()) * nv * 4];
                off += ids.len();
                if !which.contains(&(i + 1)) {
                    continue;
                }
                let mut cache = Cache::new(nl);
                let ours: Vec<f32> = if one_by_one { ids.iter().flat_map(|id| model.forward(&[*id], &mut cache, None, true)).collect() } else { model.forward(ids, &mut cache, None, true) };
                let (mut same, mut close, mut worst, mut worst_rel) = (0usize, 0usize, 0f32, 0f64);
                let row_of = |bytes: &[u8], p: usize| -> Vec<f32> { bytes[p * nv * 4..(p + 1) * nv * 4].chunks_exact(4).take(c.n_vocab).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect() };
                // the other file's rows of this prompt, when it is there and of the same shape
                let other: Option<&[u8]> = both[1 - fi].as_deref().filter(|b| b.len() == bytes.len()).map(|b| &b[(off - ids.len()) * nv * 4..off * nv * 4]);
                let (mut own_rels, mut own_differs) = (Vec::new(), 0usize);
                for (p, o) in ours.chunks_exact(c.n_vocab).enumerate() {
                    let r: Vec<f32> = row_of(rows, p);
                    let unsure = match other {
                        Some(ob) => {
                            let r2 = row_of(ob, p);
                            own_rels.push(rel_l2(&r2, &r, c.n_vocab)?.0);
                            let d = argmax(&r2) != argmax(&r);
                            own_differs += d as usize;
                            d
                        }
                        None => false,
                    };
                    let (to, tr) = (argmax(o), argmax(&r));
                    let second = r.iter().enumerate().filter(|x| x.0 != tr).map(|x| *x.1).fold(f32::NEG_INFINITY, f32::max);
                    if to == tr {
                        same += 1;
                    } else if unsure || r[tr] - second < a.margin {
                        close += 1;
                    } else {
                        t.fail(format!("{file} prompt {} position {p}: top token {to}, llama.cpp has {tr} (its lead over the second is {:.3})", i + 1, r[tr] - second));
                    }
                    let (dmax, drel) = (o.iter().zip(&r).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max), rel_l2(o, &r, c.n_vocab)?.0);
                    if a.verbose {
                        println!("      {file} prompt {} position {p}: top ours {to} theirs {tr}, their lead {:.3}, top logit ours {:.4} theirs {:.4}, largest difference {dmax:.4}, row {drel:.2e}", i + 1, r[tr] - second, o[to], r[tr]);
                    }
                    worst = worst.max(dmax);
                    worst_rel = worst_rel.max(drel);
                }
                t.lines += 1;
                println!("{file:11} prompt {}: same top token at {same} of {} positions ({close} more where llama.cpp is not sure itself); largest logit difference {worst:.4}, worst row {worst_rel:.2e}", i + 1, ids.len());
                if !own_rels.is_empty() {
                    own_rels.sort_by(|x, y| x.partial_cmp(y).unwrap());
                    println!("            yardstick, llama.cpp's two files against each other on this prompt: worst row {:.2e}, middle row {:.2e}, another top token at {own_differs} positions", own_rels[own_rels.len() - 1], own_rels[own_rels.len() / 2]);
                }
            }
        }
    }

    if a.greedy > 0 {
        let text = std::fs::read_to_string(a.ref_dir.join("greedy.jsonl")).context("greedy.jsonl")?;
        for line in text.lines() {
            let v: serde_json::Value = serde_json::from_str(line)?;
            let pi = v["prompt"].as_u64().unwrap_or(0) as usize;
            if !which.contains(&pi) {
                continue;
            }
            let ids: Vec<u32> = v["ids"].as_array().map(|x| x.iter().map(|y| y.as_u64().unwrap() as u32).collect()).unwrap_or_default();
            let want: Vec<u32> = v["gen"].as_array().map(|x| x.iter().map(|y| y.as_u64().unwrap() as u32).collect()).unwrap_or_default();
            let n = a.greedy.min(want.len());
            let mut cache = Cache::new(nl);
            let mut logits = model.forward(&ids, &mut cache, None, false);
            let (mut same, mut note) = (0usize, String::new());
            for (step, &w) in want.iter().take(n).enumerate() {
                let top = argmax(&logits);
                if top as u32 != w {
                    let lead = logits[top] - logits[w as usize];
                    note = format!("; at step {step} we write {top}, llama.cpp {w} (our lead {lead:.4})");
                    if lead >= a.margin {
                        t.fail(format!("greedy prompt {pi} step {step}: token {top}, llama.cpp wrote {w}, our lead {lead:.4} is not a near tie"));
                    }
                    break;
                }
                same += 1;
                // go on along llama.cpp's own text
                logits = model.forward(&[w], &mut cache, None, false);
            }
            t.lines += 1;
            println!("greedy prompt {pi}: {same} of {n} tokens equal{note}");
        }
    }

    println!("\nVERDICT: {} result lines, {} failed", t.lines, t.fails.len());
    for f in &t.fails {
        println!("  {f}");
    }
    if !t.fails.is_empty() {
        std::process::exit(1);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equal_rows_differ_by_zero_and_fewer_reference_rows_meet_our_last_ones() {
        let ours = [1.0f32, 2.0, 3.0, 4.0];
        assert_eq!(rel_l2(&ours, &ours, 2).unwrap(), (0.0, 2));
        // the reference kept one row: it is compared with our last row
        let (d, rows) = rel_l2(&ours, &[3.0, 4.0], 2).unwrap();
        assert_eq!((d, rows), (0.0, 1));
        let (d, _) = rel_l2(&ours, &[3.0, 5.0], 2).unwrap();
        assert!((d - 1.0 / 34f64.sqrt()).abs() < 1e-9);
        assert!(rel_l2(&[1.0, 2.0], &ours, 2).is_err(), "more reference rows than ours is an error, not a pass");
        assert!(rel_l2(&ours, &[1.0, 2.0, 3.0], 2).is_err());
    }

    #[test]
    fn a_dump_is_read_from_its_first_chunk_only() {
        let dir = std::env::temp_dir().join(format!("glimmer-check-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let vals: Vec<f32> = (0..12).map(|i| i as f32).collect();
        std::fs::write(dir.join("Qcur-3.bin"), vals.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        std::fs::write(dir.join("Qcur-3.meta"), "{\"dtype\":\"f32\",\"ne\":[3,2,1,1]}\n{\"dtype\":\"f32\",\"ne\":[1,3,2,1]}\n").unwrap();
        let (v, d0) = read_dump(&dir, "Qcur-3").unwrap();
        assert_eq!((v, d0), (vals[..6].to_vec(), 3));
        assert!(read_dump(&dir, "Kcur-3").is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

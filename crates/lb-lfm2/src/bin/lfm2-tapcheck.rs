//! Value-capture taps on the device paths against the host path, on a real model and card.
//!
//! The same token sequence (a prefill of the prompt, then `--decode` teacher-forced decode tokens)
//! runs four times in one process with the same residency:
//!
//! 1. device paths (device prefill + device decode), nothing armed;
//! 2. device paths, nothing armed, again (is the device run repeatable to the bit at all?);
//! 3. device paths with a capture armed for every tap on `--layers`;
//! 4. host path (both device knobs off) with the same capture armed: the reference.
//!
//! It reads both capture files back with `lb_capture::st::read` and reports, per tap and layer,
//! the largest relative L2 difference over positions (`|dev - host| / |host|` per row), whether
//! the routes (`ffn_moe_topk`) are identical (a differing position is shown with the host
//! router's selection scores around the top-k cut, from the host's own `ffn_inp` row), and
//! whether run 3's logits equal run 1's bit for bit (arming a capture must change nothing).
//!
//! Exit status 0 only when every gate holds; the gates and tolerances are printed.
//!
//! `lfm2-tapcheck --model m.gguf --tokenizer tokenizer.json --gpu-budget-mb 14500 --gpu-dense-mb 900`

use anyhow::{bail, Context, Result};
use burn::tensor::Device;
use clap::Parser;
use lb_capture::st::{self, Data, Tensor};
use lb_capture::{Hub, Positions, Scope, Spec, Tap};
use lb_lfm2::model::Lfm2;
use serde_json::json;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering::Relaxed;
use std::sync::Arc;
use std::time::Instant;

#[derive(Parser, Debug)]
struct Args {
    #[arg(long)]
    model: PathBuf,
    #[arg(long)]
    tokenizer: PathBuf,
    /// The prefill text (BOS is prepended).
    #[arg(long, default_value = "The survey boat crossed the bay at first light, towing the side-scan sonar fish thirty metres behind the stern while the magnetometer logged a steady background over the soft mud of the old channel.")]
    prompt: String,
    /// Text whose first `--decode` tokens are fed one at a time after the prefill (teacher forcing).
    #[arg(long, default_value = " Near the breakwater a sharp anomaly appeared on both instruments at once, and the crew turned back for a closer pass.")]
    continuation: String,
    #[arg(long, default_value_t = 8)]
    decode: usize,
    /// Layers to tap; empty = 0, 1, the last dense layer, the first MoE layer, the first MoE
    /// attention layer, the middle layer and the last layer.
    #[arg(long, value_delimiter = ',')]
    layers: Vec<u32>,
    #[arg(long, default_value_t = 14500)]
    gpu_budget_mb: usize,
    #[arg(long, default_value_t = 900)]
    gpu_dense_mb: usize,
    /// Replay decode tokens as a CUDA graph (knob `dd_graph`) in the unarmed device runs.
    #[arg(long, default_value_t = false)]
    graph: bool,
    /// Gate on residual taps (`l_out`, `ffn_inp`): max relative L2 difference per row.
    #[arg(long, default_value_t = 1e-2)]
    tol_residual: f64,
    /// Gate on derived taps (`attn_out`, `ffn_out`).
    #[arg(long, default_value_t = 5e-2)]
    tol_derived: f64,
    /// Capture files go here (one directory per run of this check).
    #[arg(long)]
    out: Option<PathBuf>,
    #[arg(long)]
    report: Option<PathBuf>,
    /// Run MoE layers that are not resident on the host inside the device token (knob
    /// `dd_host_moe`); device prefill then declines (it needs every MoE layer resident), so the
    /// device runs are host prefill + device decode.
    #[arg(long, default_value_t = false)]
    host_moe: bool,
    /// A work-to-weights placement that names in-box cards (`gpu://bus:...`): those MoE layers run
    /// on a second card of this process, as in the two-card seat layout. The trunk card then
    /// holds the rest; whether the device prefill takes the prompt in that layout is reported,
    /// not required.
    #[arg(long)]
    w2w_placement: Option<PathBuf>,
    /// Run the device decode through the E2 expert cache of this many MiB (as `lfm2-check --cache-mb`):
    /// no whole layers are made resident, experts stream into cache slots and the misses run on the
    /// host (`dd_host_moe` is forced on). 0 = whole-layer residency from `--gpu-budget-mb`.
    #[arg(long, default_value_t = 0)]
    cache_mb: usize,
}

struct Run {
    logits: Vec<Vec<f32>>,
    file: Option<PathBuf>,
    secs: f64,
    dd_tokens: u64,
    dp_tokens: u64,
    fallbacks: u64,
    graph_replays: u64,
}

fn main() -> Result<()> {
    #[cfg(not(feature = "gpu"))]
    bail!("lfm2-tapcheck needs the gpu feature (device paths)");
    #[cfg(feature = "gpu")]
    real_main()
}

#[cfg(feature = "gpu")]
fn real_main() -> Result<()> {
    let args = Args::parse();
    let t0 = Instant::now();
    let mut model = Lfm2::load(&args.model, &Device::default())?;
    let cfg = model.cfg().clone();
    let bytes_per_expert: Vec<usize> = (0..cfg.n_layer).map(|l| model.w.expert_bytes(l)).collect();
    let budget_mb = if args.cache_mb > 0 { 0 } else { args.gpu_budget_mb };
    model.placement = lb_lfm2::moe::Placement::whole_layers(cfg.n_expert, &bytes_per_expert, budget_mb * 1_000_000);
    let n_res = model.load_residents().map_err(|e| anyhow::anyhow!(e))?;
    let n_dense = model.load_dense(args.gpu_dense_mb * 1_000_000).map_err(|e| anyhow::anyhow!(e))?;
    if args.cache_mb > 0 {
        // same set-up as lfm2-check --cache-mb, unseeded: the cache fills from the misses of the first passes
        model.store.la = lb_lfm2::stage::LookaheadCfg::from_env();
        let la = model.store.la.clone();
        let (n_slots, bytes) = model.enable_cache_la(args.cache_mb * 1024 * 1024, 8, la.n_landings(), &[]).map_err(|e| anyhow::anyhow!(e))?;
        println!("expert cache: {n_slots} slots, {:.0} MiB, unseeded", bytes as f64 / 1048576.0);
    }
    let in_box = match &args.w2w_placement {
        Some(p) => match model.attach_inbox(p).map_err(|e| anyhow::anyhow!("--w2w-placement {}: {e}", p.display()))? {
            Some(st) => {
                println!("w2w in-box: {st}");
                true
            }
            None => anyhow::bail!("--w2w-placement {} names no in-box card", p.display()),
        },
        None => false,
    };
    let gpu_name = model.store.gpu.as_ref().map(|g| g.name.clone()).unwrap_or_default();
    let dir = args.out.clone().unwrap_or_else(|| std::env::temp_dir().join(format!("lfm2-tapcheck-{}", std::process::id())));
    let _ = std::fs::remove_dir_all(&dir);
    let hub = Arc::new(Hub::new(Some(dir.clone()), 1 << 28, "", ""));
    model.attach_hub(hub.clone());
    println!(
        "loaded {} in {:.1}s on {gpu_name}: {} layers (dense lead {}), {} experts top-{}, {n_res} experts resident, {n_dense} dense matrices",
        args.model.display(),
        t0.elapsed().as_secs_f32(),
        cfg.n_layer,
        cfg.n_dense_lead,
        cfg.n_expert,
        cfg.n_expert_used
    );

    let tok = tokenizers::Tokenizer::from_file(&args.tokenizer).map_err(|e| anyhow::anyhow!("tokenizer: {e}"))?;
    let enc = |s: &str| -> Result<Vec<u32>> { Ok(tok.encode(s, false).map_err(|e| anyhow::anyhow!("encode: {e}"))?.get_ids().to_vec()) };
    let mut prompt = enc(&args.prompt)?;
    prompt.insert(0, cfg.bos);
    let mut decode = enc(&args.continuation)?;
    decode.truncate(args.decode);
    if decode.len() < args.decode {
        bail!("the continuation has only {} tokens", decode.len());
    }
    let layers: Vec<u32> = if args.layers.is_empty() {
        let n = cfg.n_layer;
        let d = cfg.n_dense_lead;
        let first_moe_attn = (d..n).find(|&l| cfg.is_attn(l)).unwrap_or(d);
        let mut v = vec![0, 1, d.saturating_sub(1), d, first_moe_attn, n / 2, n - 1];
        v.sort_unstable();
        v.dedup();
        v.into_iter().map(|l| l as u32).collect()
    } else {
        args.layers.clone()
    };
    println!(
        "sequence: {} prefill tokens then {} teacher-forced decode tokens; layers {:?} ({}); dd_graph in unarmed device runs: {}",
        prompt.len(),
        decode.len(),
        layers,
        layers.iter().map(|&l| format!("{l}:{}{}", if cfg.is_attn(l as usize) { "attn" } else { "conv" }, if cfg.is_moe(l as usize) { "/moe" } else { "/dense" })).collect::<Vec<_>>().join(" "),
        args.graph
    );

    let spec = Spec { layers: layers.clone(), taps: Tap::ALL.to_vec(), positions: Positions::All, scope: Scope::All, tag: Some("lfm2-tapcheck".into()) };
    let k = model.knobs();
    k.set_dd_host_moe(args.host_moe || args.cache_mb > 0);
    let run = |device: bool, armed: Option<&Spec>| -> Result<Run> {
        k.set_device_decode(device);
        k.set_device_prefill(device);
        k.set_dd_graph(device && args.graph && armed.is_none());
        let t = &model.timings;
        let (dd0, dp0, fb0, gr0) = (t.dd_tokens.load(Relaxed), t.dp_tokens.load(Relaxed), t.dd_fallbacks.load(Relaxed), t.dd_graph_replays.load(Relaxed));
        if let Some(s) = armed {
            hub.arm_request(s.clone(), prompt.len() as u32, decode.len() as u32).map_err(|e| anyhow::anyhow!(e))?;
        }
        let start = Instant::now();
        let mut cache = model.new_cache();
        let lg = model.forward(&prompt, &mut cache, true).into_data().try_to_vec::<f32>().expect("f32");
        let mut logits: Vec<Vec<f32>> = lg.chunks(cfg.n_vocab).map(|c| c.to_vec()).collect();
        for &d in &decode {
            logits.push(model.forward(&[d], &mut cache, false).into_data().try_to_vec::<f32>().expect("f32"));
        }
        let secs = start.elapsed().as_secs_f64();
        let file = match armed {
            Some(_) => Some(hub.finish(&prompt, &decode).map_err(|e| anyhow::anyhow!(e))?.context("armed but nothing written")?.path),
            None => None,
        };
        Ok(Run {
            logits,
            file,
            secs,
            dd_tokens: t.dd_tokens.load(Relaxed) - dd0,
            dp_tokens: t.dp_tokens.load(Relaxed) - dp0,
            fallbacks: t.dd_fallbacks.load(Relaxed) - fb0,
            graph_replays: t.dd_graph_replays.load(Relaxed) - gr0,
        })
    };
    let show = |name: &str, r: &Run| {
        println!(
            "run {name:<22} {:.2}s, device prefill tokens {}, device decode tokens {}, fallbacks {}, graph replays {}{}",
            r.secs,
            r.dp_tokens,
            r.dd_tokens,
            r.fallbacks,
            r.graph_replays,
            r.file.as_ref().map(|p| format!(", file {}", p.display())).unwrap_or_default()
        )
    };
    // a warm-up so the first measured device run is not the one that builds `Prep` and compiles kernels
    let _ = run(true, None)?;
    let plain = run(true, None)?;
    show("device, unarmed", &plain);
    let plain2 = run(true, None)?;
    show("device, unarmed again", &plain2);
    let dev = run(true, Some(&spec))?;
    show("device, armed", &dev);
    let host = run(false, Some(&spec))?;
    show("host, armed", &host);
    let mut gates: Vec<(String, bool)> = Vec::new();
    let n_pos = prompt.len() + decode.len();
    // prompt tokens the device prefill must have taken: all of them, none with host-run MoE layers, and with in-box cards whatever
    // the unarmed run took (reported; the armed run must take the same)
    let want_dp = if args.host_moe || args.cache_mb > 0 { 0 } else if in_box { plain.dp_tokens } else { prompt.len() as u64 };
    gates.push((format!("device runs took the device paths ({want_dp} prefill + {} decode tokens each, no fallback)", decode.len()),
        [&plain, &dev].iter().all(|r| r.dp_tokens == want_dp && r.dd_tokens == decode.len() as u64 && r.fallbacks == 0)));
    gates.push(("host run took the host path (no device tokens)".into(), host.dp_tokens == 0 && host.dd_tokens == 0));

    // logits: arming changes nothing on the device path
    let bit_rows = |a: &Run, b: &Run| a.logits.iter().zip(&b.logits).filter(|(x, y)| x.len() == y.len() && x.iter().zip(y.iter()).all(|(p, q)| p.to_bits() == q.to_bits())).count();
    let repeat = bit_rows(&plain, &plain2);
    let armed_same = bit_rows(&plain, &dev);
    println!("\nlogits, device unarmed vs device unarmed again: {repeat}/{n_pos} rows bit-identical");
    println!("logits, device unarmed vs device ARMED:         {armed_same}/{n_pos} rows bit-identical");
    gates.push(("device logits with a capture armed == device logits with nothing armed, bit for bit".into(), armed_same == n_pos && plain.logits.len() == n_pos));
    let argmax = |v: &[f32]| v.iter().enumerate().fold((0usize, f32::NEG_INFINITY), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0;
    let top1 = (0..n_pos).filter(|&i| argmax(&dev.logits[i]) == argmax(&host.logits[i])).count();
    let logit_rel = (0..n_pos).map(|i| rel_l2(&dev.logits[i], &host.logits[i])).fold(0f64, f64::max);
    let logit_abs = (0..n_pos).map(|i| dev.logits[i].iter().zip(&host.logits[i]).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max)).fold(0f32, f32::max);
    println!("logits, device armed vs host armed: top-1 {top1}/{n_pos}, max |dlogit| {logit_abs:.3e}, max relative L2 {logit_rel:.3e}");

    // the capture files
    let (dt, dmeta) = st::read(dev.file.as_ref().unwrap()).map_err(|e| anyhow::anyhow!(e))?;
    let (ht, hmeta) = st::read(host.file.as_ref().unwrap()).map_err(|e| anyhow::anyhow!(e))?;
    let meta = |m: &[(String, String)], k: &str| m.iter().find(|(a, _)| a == k).map(|(_, v)| v.clone()).unwrap_or_default();
    println!("\nfiles: device {} tensors, derived = {:?}; host {} tensors, derived = {:?}", dt.len(), meta(&dmeta, "derived"), ht.len(), meta(&hmeta, "derived"));
    gates.push(("device file marks attn_out and ffn_out derived; host file marks nothing".into(), meta(&dmeta, "derived") == "attn_out,ffn_out" && meta(&hmeta, "derived").is_empty()));
    let names = |ts: &[Tensor]| ts.iter().map(|t| t.name.clone()).collect::<std::collections::BTreeSet<_>>();
    let (dn, hn) = (names(&dt), names(&ht));
    let only_d: Vec<_> = dn.difference(&hn).collect();
    let only_h: Vec<_> = hn.difference(&dn).collect();
    println!("tensor names: {} in both, only device {:?}, only host {:?}", dn.intersection(&hn).count(), only_d, only_h);
    gates.push(("both files hold the same tensors".into(), only_d.is_empty() && only_h.is_empty()));
    let get = |ts: &[Tensor], name: &str| ts.iter().find(|t| t.name == name).cloned();
    gates.push(("token_ids and positions equal".into(), get(&dt, "token_ids").map(|t| t.data.clone()) == get(&ht, "token_ids").map(|t| t.data.clone()) && get(&dt, "positions").map(|t| t.data.clone()) == get(&ht, "positions").map(|t| t.data.clone())));
    let logits_tap_present = dn.iter().any(|n| n.starts_with("ffn_moe_logits"));
    println!("ffn_moe_logits: {} (not tapped on either path)", if logits_tap_present { "PRESENT" } else { "absent from both files" });

    println!("\n{:<18} {:>5} {:>12} {:>12}  {}", "tap", "rows", "max relL2", "at pos", "gate");
    let mut rows = Vec::new();
    let mut worst: BTreeMap<&str, f64> = BTreeMap::new();
    for t in &ht {
        let Data::F32(hv) = &t.data else { continue };
        if t.shape.len() != 2 {
            continue;
        }
        let Some(d) = get(&dt, &t.name) else { continue };
        let Data::F32(dv) = &d.data else { continue };
        let w = t.shape[1];
        let tap = t.name.rsplit_once('-').map(|(a, _)| a).unwrap_or(&t.name);
        let (tol, kind) = match tap {
            "l_out" | "ffn_inp" => (args.tol_residual, "residual"),
            "attn_out" | "ffn_out" => (args.tol_derived, "derived"),
            _ => (args.tol_residual, "weights"),
        };
        let (mut m, mut at) = (0f64, 0usize);
        for (i, (a, b)) in dv.chunks(w).zip(hv.chunks(w)).enumerate() {
            let r = rel_l2(a, b);
            if r > m || r.is_nan() {
                m = r;
                at = i;
            }
        }
        let shape_ok = d.shape == t.shape;
        // route weights: compared only where both paths chose the same experts (else they weigh different experts)
        let ok = shape_ok && (kind == "weights" || m <= tol);
        if kind != "weights" {
            let e = worst.entry(kind).or_insert(0.0);
            *e = e.max(m);
            gates.push((format!("{} rel L2 {m:.2e} <= {tol:.0e}", t.name), ok));
        }
        println!("{:<18} {:>5} {:>12.3e} {:>12}  {}", t.name, t.shape[0], m, at, if kind == "weights" { "(see routes)".to_string() } else if ok { "ok".into() } else { "FAIL".into() });
        rows.push(json!({"tensor": t.name, "rows": t.shape[0], "max_rel_l2": m, "at_row": at, "kind": kind, "shape_equal": shape_ok}));
    }

    // routes
    println!();
    let positions: Vec<u32> = match get(&ht, "positions").map(|t| t.data) {
        Some(Data::U32(v)) => v,
        _ => Vec::new(),
    };
    let mut route_rows = Vec::new();
    let mut all_explained = true;
    for t in &ht {
        let Data::U32(hv) = &t.data else { continue };
        if !t.name.starts_with("ffn_moe_topk-") {
            continue;
        }
        let layer: usize = t.name.rsplit_once('-').unwrap().1.parse()?;
        let kk = t.shape[1];
        let Some(Data::U32(dv)) = get(&dt, &t.name).map(|x| x.data) else {
            println!("{}: missing from the device file", t.name);
            all_explained = false;
            continue;
        };
        let (mut same, mut same_set, mut diff) = (0usize, 0usize, Vec::new());
        let hw = match get(&ht, &format!("ffn_moe_weights-{layer}")).map(|x| x.data) {
            Some(Data::F32(v)) => v,
            _ => Vec::new(),
        };
        let dw = match get(&dt, &format!("ffn_moe_weights-{layer}")).map(|x| x.data) {
            Some(Data::F32(v)) => v,
            _ => Vec::new(),
        };
        let mut wmax = 0f64;
        for (i, (a, b)) in dv.chunks(kk).zip(hv.chunks(kk)).enumerate() {
            if a == b {
                same += 1;
                if !hw.is_empty() && !dw.is_empty() {
                    wmax = wmax.max(rel_l2(&dw[i * kk..(i + 1) * kk], &hw[i * kk..(i + 1) * kk]));
                }
                continue;
            }
            let (mut sa, mut sb) = (a.to_vec(), b.to_vec());
            sa.sort_unstable();
            sb.sort_unstable();
            if sa == sb {
                same_set += 1;
            }
            diff.push(i);
        }
        print!("{}: {}/{} positions identical", t.name, same, hv.len() / kk);
        if same_set > 0 {
            print!(" ({same_set} more with the same experts in another order)");
        }
        println!("; route weights max rel L2 where identical {wmax:.2e}");
        let mut expl = Vec::new();
        for &i in &diff {
            let pos = positions.get(i).copied().unwrap_or(i as u32);
            // the host router's selection scores from the host's own ffn_inp row at this position
            let ffn_inp = match get(&ht, &format!("ffn_inp-{layer}")).map(|x| x.data) {
                Some(Data::F32(v)) => Some(v[i * cfg.n_embd..(i + 1) * cfg.n_embd].to_vec()),
                _ => None,
            };
            let g = ffn_inp.and_then(|x| lb_lfm2::stage::predict(&model.w, layer, &x, kk + 2));
            let a = &dv[i * kk..(i + 1) * kk];
            let b = &hv[i * kk..(i + 1) * kk];
            let only_dev: Vec<u32> = a.iter().filter(|x| !b.contains(x)).copied().collect();
            let only_host: Vec<u32> = b.iter().filter(|x| !a.contains(x)).copied().collect();
            let score = |e: u32| g.as_ref().and_then(|g| g.experts.iter().position(|&x| x == e as usize).map(|p| g.scores[p]));
            let gap: Option<f32> = match (only_host.first().and_then(|&e| score(e)), only_dev.first().and_then(|&e| score(e))) {
                (Some(h), Some(d)) => Some((h - d).abs()),
                _ => None,
            };
            println!(
                "  pos {pos}: device {a:?} host {b:?}; only device {only_dev:?} (host score {:?}), only host {only_host:?} (host score {:?}); host cut margin {:?}; gap {:?}",
                only_dev.iter().map(|&e| score(e)).collect::<Vec<_>>(),
                only_host.iter().map(|&e| score(e)).collect::<Vec<_>>(),
                g.as_ref().map(|g| g.margin),
                gap
            );
            // a near tie: the swapped experts' selection scores within 1e-3 (absolute) of each other
            let near = only_dev.len() == only_host.len() && gap.is_some_and(|g| g < 1e-3);
            if !near && !only_dev.is_empty() {
                all_explained = false;
            }
            expl.push(json!({"pos": pos, "device": a, "host": b, "near_tie": near, "gap": gap}));
        }
        route_rows.push(json!({"tensor": t.name, "identical": same, "positions": hv.len() / kk, "same_set_other_order": same_set, "weights_max_rel_l2": wmax, "differing": expl}));
    }
    gates.push(("routes identical, or each differing position a near tie (selection scores within 1e-3)".into(), all_explained));

    println!("\ngates (residual tol {:.0e}, derived tol {:.0e}; worst residual {:.3e}, worst derived {:.3e}):", args.tol_residual, args.tol_derived,
        worst.get("residual").copied().unwrap_or(0.0), worst.get("derived").copied().unwrap_or(0.0));
    let mut pass = true;
    for (g, ok) in gates.iter().filter(|(g, ok)| !*ok || !g.contains(" rel L2 ")) {
        println!("  [{}] {g}", if *ok { "ok" } else { "FAIL" });
        pass &= ok;
    }
    let tap_gates = gates.iter().filter(|(g, _)| g.contains(" rel L2 ")).count();
    let tap_ok = gates.iter().filter(|(g, ok)| g.contains(" rel L2 ") && *ok).count();
    println!("  [{}] {tap_ok}/{tap_gates} residual and derived tensors within tolerance", if tap_ok == tap_gates { "ok" } else { "FAIL" });
    pass &= tap_ok == tap_gates;
    println!("\nRESULT: {}", if pass { "PASS" } else { "FAIL" });

    // a request for router logits only: the device path has no tap for it
    let only_logits = Spec { layers: layers.clone(), taps: vec![Tap::MoeLogits], positions: Positions::All, scope: Scope::All, tag: None };
    let r = run(true, Some(&only_logits));
    println!("capture of ffn_moe_logits alone on the device path: {}", match &r {
        Ok(_) => "a file was written (unexpected)".to_string(),
        Err(e) => format!("refused at finish: {e}"),
    });
    k.set_device_decode(false);
    k.set_device_prefill(false);
    k.set_dd_graph(false);
    if let Some(p) = &args.report {
        std::fs::write(p, serde_json::to_string_pretty(&json!({
            "model": args.model, "device": gpu_name, "layers": layers, "prefill": prompt.len(), "decode": decode.len(), "graph": args.graph,
            "logits_armed_bit_identical_rows": armed_same, "logits_repeat_bit_identical_rows": repeat, "positions": n_pos,
            "device_vs_host_logits": {"top1": top1, "max_abs": logit_abs, "max_rel_l2": logit_rel},
            "tol_residual": args.tol_residual, "tol_derived": args.tol_derived, "taps": rows, "routes": route_rows,
            "gates": gates.iter().map(|(g, ok)| json!({"gate": g, "ok": ok})).collect::<Vec<_>>(), "pass": pass,
            "device_file": dev.file, "host_file": host.file,
        }))?)?;
    }
    cleanup(&dir);
    if !pass {
        std::process::exit(1);
    }
    Ok(())
}

/// `|a - b| / |b|` in f64 (`b` the reference).
fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    let (mut num, mut den) = (0f64, 0f64);
    for (&x, &y) in a.iter().zip(b) {
        num += (x as f64 - y as f64).powi(2);
        den += (y as f64).powi(2);
    }
    if den == 0.0 { num.sqrt() } else { (num / den).sqrt() }
}

/// The capture files are test output: kept only when `--out` was given.
fn cleanup(dir: &Path) {
    if std::env::args().any(|a| a == "--out") {
        return;
    }
    let _ = std::fs::remove_dir_all(dir);
}

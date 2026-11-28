//! End-to-end check of `inkling2-check` without llama.cpp, gated on `LB_INK_GGUF` (build with
//! `--release`). The binary writes OUR taps, logits and greedy ids for a short prompt in the
//! reference file format (`--self-dump`, as prompt 2 after a dummy prompt 1), then checks itself
//! against them in every mode: every compared tap and every isolated op must give rel L2 == 0,
//! expert agreement 1.0, top-1 agreement 1.0, the greedy ids must match, and every gate item true.
//! This exercises file reading, chunk/meta handling, slot and block mapping, and logit offsets.

use serde_json::Value;
use std::process::Command;

#[test]
fn check_agrees_with_its_own_dump() {
    let Ok(model) = std::env::var("LB_INK_GGUF") else {
        println!("skipped: LB_INK_GGUF not set");
        return;
    };
    let bin = env!("CARGO_BIN_EXE_inkling2-check");
    let dir = std::env::temp_dir().join(format!("inkling2-check-self-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let ids_in = dir.join("ids_in.txt");
    std::fs::write(&ids_in, "9707 1052 11 1246 525 498\n").unwrap();
    let refd = dir.join("ref");
    let out = dir.join("out.jsonl");
    let (ids_in_s, refd_s, out_s) = (ids_in.to_str().unwrap(), refd.to_str().unwrap(), out.to_str().unwrap());

    let st = Command::new(bin).args(["--model", &model, "--ids", ids_in_s, "--line", "1", "--self-dump", refd_s, "--gen", "3"]).status().unwrap();
    assert!(st.success(), "self-dump failed");

    let ids = refd.join("ids.txt");
    let (l, l1, gj) = (refd.join("logits.f32"), refd.join("logits1.f32"), refd.join("greedy.jsonl"));
    let st = Command::new(bin)
        .args(["--model", &model, "--ids", ids.to_str().unwrap(), "--line", "2", "--ref-dir", refd_s, "--isolate", "all"])
        .args(["--ref-logits", l.to_str().unwrap(), "--ref-logits1", l1.to_str().unwrap()])
        .args(["--gen", "3", "--expect", gj.to_str().unwrap(), "--out", out_s])
        .status()
        .unwrap();
    assert!(st.success(), "check failed");

    let lines: Vec<Value> = std::fs::read_to_string(&out).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    let kind = |k: &'static str| lines.iter().filter(move |v| v["kind"] == k);
    let bad: Vec<&Value> = lines.iter().filter(|v| matches!(v["kind"].as_str(), Some("missing" | "shape" | "skip"))).collect();
    assert!(bad.is_empty(), "unexpected lines: {bad:?}");

    let slots: Vec<&Value> = kind("slot").collect();
    assert!(slots.len() > 48 * 15, "only {} slot lines", slots.len());
    for v in &slots {
        assert_eq!(v["rel_l2"].as_f64(), Some(0.0), "{v}");
        assert_eq!(v["tokens"].as_u64(), Some(6), "{v}");
    }
    let experts: Vec<&Value> = kind("experts").collect();
    assert_eq!(experts.len(), 48);
    for v in &experts {
        assert_eq!(v["agree_frac"].as_f64(), Some(1.0), "{v}");
        assert_eq!(v["agree_frac_margin"].as_f64(), Some(1.0), "{v}");
    }
    let iso: Vec<&Value> = kind("iso").collect();
    let ops: std::collections::BTreeSet<&str> = iso.iter().map(|v| v["op"].as_str().unwrap()).collect();
    println!("{} slot lines, {} iso lines, ops {ops:?}", slots.len(), iso.len());
    for op in ["embed", "attn_mix", "loop_msg", "attn_ctrl_q", "attn_norm_v", "attention", "ffn_mix", "ffn_ctrl", "ffn_norm", "router", "weights", "experts", "ffn_post_conv", "result_mix", "output_head"] {
        assert!(ops.contains(op), "no iso line for {op}");
    }
    for v in &iso {
        if v["op"] == "topk" {
            assert_eq!(v["agree_frac"].as_f64(), Some(1.0), "{v}");
        } else {
            assert_eq!(v["rel_l2"].as_f64(), Some(0.0), "{v}");
        }
    }
    let pos: Vec<&Value> = kind("pos").collect();
    assert_eq!(pos.len(), 6);
    for v in &pos {
        assert_eq!(v["agree"], true, "{v}");
        assert_eq!(v["kl"].as_f64(), Some(0.0), "{v}");
        assert_eq!(v["top1_ref1"], v["top1_ref"], "{v}");
    }
    let gen: Vec<&Value> = kind("gen").collect();
    assert_eq!(gen.len(), 3);
    assert!(gen.iter().all(|v| v["ours"] == v["ref"]));
    let gate = lines.last().unwrap();
    assert_eq!(gate["kind"], "gate");
    for k in ["iso_ok", "experts_ok", "top1_ok", "greedy_ok"] {
        assert_eq!(gate[k], true, "gate {k}: {gate}");
    }
    assert_eq!(gate["iso_max_rel_l2"].as_f64(), Some(0.0));
    assert_eq!(gate["top1_agree"].as_f64(), Some(1.0));
    let _ = std::fs::remove_dir_all(&dir);
}

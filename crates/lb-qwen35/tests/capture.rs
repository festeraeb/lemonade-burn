//! Value captures on a small synthetic qwen35moe model (written to a temporary GGUF, all F32, deterministic random weights):
//! the capture file holds, bit for bit, what the existing tracer callback received in the same run; the taps add up to the
//! residual stream; the router's choice matches an independent re-route; arming a capture changes no logit.
use lb_capture::st::{self, Data, Tensor};
use lb_capture::{Hub, Positions, Scope, Shape, Spec, Tap};
use lb_qwen35::{rms_norm, Model};
use std::collections::HashMap;
use std::path::PathBuf;

const N_LAYER: usize = 4;
const N_EMBD: usize = 16;
const N_HEAD: usize = 2;
const N_KV: usize = 1;
const HD: usize = 8;
const N_EXP: usize = 4;
const N_USED: usize = 2;
const FF_EXP: usize = 8;
const FF_SH: usize = 8;
const D_CONV: usize = 4;
const HEAD_K: usize = 4;
const N_KH: usize = 1;
const N_VH: usize = 2;
const D_INNER: usize = 8;
const VOCAB: usize = 32;
const EPS: f32 = 1e-6;
const CH: usize = D_INNER + 2 * N_KH * HEAD_K;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.next() * scale).collect()
    }
}

fn w_str(b: &mut Vec<u8>, s: &str) {
    b.extend_from_slice(&(s.len() as u64).to_le_bytes());
    b.extend_from_slice(s.as_bytes());
}

fn kv_u32(b: &mut Vec<u8>, k: &str, v: u32) {
    w_str(b, k);
    b.extend_from_slice(&4u32.to_le_bytes());
    b.extend_from_slice(&v.to_le_bytes());
}

fn kv_f32(b: &mut Vec<u8>, k: &str, v: f32) {
    w_str(b, k);
    b.extend_from_slice(&6u32.to_le_bytes());
    b.extend_from_slice(&v.to_le_bytes());
}

/// Writes the model; returns the path and the post-attention norm weights of every layer (the test re-routes with them).
fn write_model(tag: &str) -> (PathBuf, Vec<Vec<f32>>) {
    let mut rng = Rng(0x5eed_1234);
    let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    let mut post_norms = Vec::new();
    let mut t = |name: &str, dims: &[usize], data: Vec<f32>| {
        assert_eq!(dims.iter().product::<usize>(), data.len(), "{name}");
        tensors.push((name.to_string(), dims.to_vec(), data));
    };
    let norm = |rng: &mut Rng, n: usize| rng.vec(n, 0.1).into_iter().map(|v| 1.0 + v).collect::<Vec<f32>>();
    t("token_embd.weight", &[N_EMBD, VOCAB], rng.vec(N_EMBD * VOCAB, 1.0));
    t("output_norm.weight", &[N_EMBD], norm(&mut rng, N_EMBD));
    t("output.weight", &[N_EMBD, VOCAB], rng.vec(N_EMBD * VOCAB, 0.5));
    for il in 0..N_LAYER {
        let n = |s: &str| format!("blk.{il}.{s}");
        t(&n("attn_norm.weight"), &[N_EMBD], norm(&mut rng, N_EMBD));
        let pn = norm(&mut rng, N_EMBD);
        post_norms.push(pn.clone());
        t(&n("post_attention_norm.weight"), &[N_EMBD], pn);
        if (il + 1) % 2 != 0 {
            t(&n("attn_qkv.weight"), &[N_EMBD, CH], rng.vec(N_EMBD * CH, 0.4));
            t(&n("attn_gate.weight"), &[N_EMBD, D_INNER], rng.vec(N_EMBD * D_INNER, 0.4));
            t(&n("ssm_beta.weight"), &[N_EMBD, N_VH], rng.vec(N_EMBD * N_VH, 0.4));
            t(&n("ssm_alpha.weight"), &[N_EMBD, N_VH], rng.vec(N_EMBD * N_VH, 0.4));
            t(&n("ssm_conv1d.weight"), &[D_CONV, CH], rng.vec(D_CONV * CH, 0.5));
            t(&n("ssm_a"), &[N_VH], (0..N_VH).map(|_| -(0.5 + rng.next().abs())).collect());
            t(&n("ssm_dt.bias"), &[N_VH], rng.vec(N_VH, 0.1));
            t(&n("ssm_norm.weight"), &[D_INNER / N_VH], norm(&mut rng, D_INNER / N_VH));
            t(&n("ssm_out.weight"), &[D_INNER, N_EMBD], rng.vec(D_INNER * N_EMBD, 0.4));
        } else {
            t(&n("attn_q.weight"), &[N_EMBD, N_HEAD * HD * 2], rng.vec(N_EMBD * N_HEAD * HD * 2, 0.4));
            t(&n("attn_k.weight"), &[N_EMBD, N_KV * HD], rng.vec(N_EMBD * N_KV * HD, 0.4));
            t(&n("attn_v.weight"), &[N_EMBD, N_KV * HD], rng.vec(N_EMBD * N_KV * HD, 0.4));
            t(&n("attn_output.weight"), &[N_HEAD * HD, N_EMBD], rng.vec(N_HEAD * HD * N_EMBD, 0.4));
            t(&n("attn_q_norm.weight"), &[HD], norm(&mut rng, HD));
            t(&n("attn_k_norm.weight"), &[HD], norm(&mut rng, HD));
        }
        t(&n("ffn_gate_inp.weight"), &[N_EMBD, N_EXP], rng.vec(N_EMBD * N_EXP, 1.0));
        t(&n("ffn_gate_exps.weight"), &[N_EMBD, FF_EXP, N_EXP], rng.vec(N_EMBD * FF_EXP * N_EXP, 0.4));
        t(&n("ffn_up_exps.weight"), &[N_EMBD, FF_EXP, N_EXP], rng.vec(N_EMBD * FF_EXP * N_EXP, 0.4));
        t(&n("ffn_down_exps.weight"), &[FF_EXP, N_EMBD, N_EXP], rng.vec(FF_EXP * N_EMBD * N_EXP, 0.4));
        t(&n("ffn_gate_shexp.weight"), &[N_EMBD, FF_SH], rng.vec(N_EMBD * FF_SH, 0.4));
        t(&n("ffn_up_shexp.weight"), &[N_EMBD, FF_SH], rng.vec(N_EMBD * FF_SH, 0.4));
        t(&n("ffn_down_shexp.weight"), &[FF_SH, N_EMBD], rng.vec(FF_SH * N_EMBD, 0.4));
        t(&n("ffn_gate_inp_shexp.weight"), &[N_EMBD], rng.vec(N_EMBD, 0.5));
    }

    let mut b = Vec::new();
    b.extend_from_slice(b"GGUF");
    b.extend_from_slice(&3u32.to_le_bytes());
    b.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    let kv_pos = b.len();
    b.extend_from_slice(&0u64.to_le_bytes());
    let mut n_kv = 0u64;
    {
        w_str(&mut b, "general.architecture");
        b.extend_from_slice(&8u32.to_le_bytes());
        w_str(&mut b, "qwen35moe");
        n_kv += 1;
        for (k, v) in [
            ("block_count", N_LAYER),
            ("embedding_length", N_EMBD),
            ("attention.head_count", N_HEAD),
            ("attention.head_count_kv", N_KV),
            ("attention.key_length", HD),
            ("attention.value_length", HD),
            ("rope.dimension_count", 4),
            ("expert_count", N_EXP),
            ("expert_used_count", N_USED),
            ("expert_feed_forward_length", FF_EXP),
            ("expert_shared_feed_forward_length", FF_SH),
            ("ssm.conv_kernel", D_CONV),
            ("ssm.state_size", HEAD_K),
            ("ssm.group_count", N_KH),
            ("ssm.time_step_rank", N_VH),
            ("ssm.inner_size", D_INNER),
            ("full_attention_interval", 2),
        ] {
            kv_u32(&mut b, &format!("qwen35moe.{k}"), v as u32);
            n_kv += 1;
        }
        kv_f32(&mut b, "qwen35moe.rope.freq_base", 10000.0);
        kv_f32(&mut b, "qwen35moe.attention.layer_norm_rms_epsilon", EPS);
        n_kv += 2;
    }
    b[kv_pos..kv_pos + 8].copy_from_slice(&n_kv.to_le_bytes());
    let mut off = 0usize;
    for (name, dims, data) in &tensors {
        w_str(&mut b, name);
        b.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for d in dims {
            b.extend_from_slice(&(*d as u64).to_le_bytes());
        }
        b.extend_from_slice(&0u32.to_le_bytes()); // F32
        b.extend_from_slice(&(off as u64).to_le_bytes());
        off += (data.len() * 4).div_ceil(32) * 32;
    }
    while b.len() % 32 != 0 {
        b.push(0);
    }
    for (_, _, data) in &tensors {
        let start = b.len();
        for v in data {
            b.extend_from_slice(&v.to_le_bytes());
        }
        while (b.len() - start) % 32 != 0 {
            b.push(0);
        }
    }
    let path = std::env::temp_dir().join(format!("lb-qwen35-capture-{tag}-{}.gguf", std::process::id()));
    std::fs::write(&path, &b).unwrap();
    (path, post_norms)
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

type Rec = HashMap<(String, usize, usize), Vec<f32>>; // (tracer name, layer, position)

/// Teacher-forced pass over `ids`, with or without a hub; returns every token's logits and everything the tracer received.
fn run(m: &Model, ids: &[u32], hub: Option<&Hub>) -> (Vec<Vec<f32>>, Rec) {
    let mut st = m.new_state();
    let mut rec = Rec::new();
    let mut logits = Vec::new();
    for (pos, &t) in ids.iter().enumerate() {
        let l = m.forward_hub(&mut st, t, true, hub, &mut |name, il, v| {
            rec.insert((name.to_string(), il, pos), v.to_vec());
        });
        logits.push(l.unwrap());
    }
    (logits, rec)
}

fn tensor<'a>(ts: &'a [Tensor], name: &str) -> &'a Tensor {
    ts.iter().find(|t| t.name == name).unwrap_or_else(|| panic!("no tensor {name}"))
}

fn f32s<'a>(ts: &'a [Tensor], name: &str) -> &'a [f32] {
    match &tensor(ts, name).data {
        Data::F32(v) => v,
        _ => panic!("{name} is not F32"),
    }
}

#[test]
fn capture_equals_tracer_sums_hold_and_logits_do_not_change() {
    let (path, post_norms) = write_model("a");
    let g = lb_gguf::Gguf::open(&path).unwrap();
    let m = Model::load(&g).unwrap();
    assert_eq!(m.cfg.n_layer, N_LAYER);
    assert!(m.cfg.is_recurrent(0) && !m.cfg.is_recurrent(1), "both mixer kinds are covered");
    let ids: Vec<u32> = vec![3, 17, 5, 29, 8, 8, 21];
    let n = ids.len();

    let (plain, rec_plain) = run(&m, &ids, None);

    let dir = std::env::temp_dir().join(format!("lb-qwen35-capture-dir-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let hub = Hub::new(Some(dir.clone()), 1 << 24, "synthetic", "qwen35moe");
    hub.set_model("synthetic", "qwen35moe", Shape { n_layer: N_LAYER as u32, n_embd: N_EMBD as u32, n_expert: N_EXP as u32, top_k: N_USED as u32 }, None);
    let spec = Spec {
        layers: vec![],
        taps: vec![Tap::LOut, Tap::FfnInp, Tap::AttnOut, Tap::FfnOut, Tap::MoeTopk, Tap::MoeWeights],
        positions: Positions::All,
        scope: Scope::All,
        tag: None,
    };
    hub.arm_request(spec, n as u32, 0).unwrap();
    let (armed, rec_armed) = run(&m, &ids, Some(&hub));
    let written = hub.finish(&ids, &[]).unwrap().expect("a file");

    assert!(plain.iter().all(|l| l.iter().all(|v| v.is_finite())) && plain[0] != plain[1], "the synthetic model gives live, finite logits");
    // arming changes no logit and no tracer value
    for (p, (a, b)) in plain.iter().zip(&armed).enumerate() {
        assert_eq!(bits(a), bits(b), "logits differ at position {p}");
    }
    assert_eq!(rec_plain.len(), rec_armed.len());
    for (k, v) in &rec_plain {
        assert_eq!(bits(v), bits(&rec_armed[k]), "tracer {k:?} differs when armed");
    }

    let (ts, meta) = st::read(&written.path).unwrap();
    assert!(meta.iter().any(|(k, v)| k == "arch" && v == "qwen35moe"));
    match &tensor(&ts, "token_ids").data {
        Data::U32(v) => assert_eq!(v, &ids),
        _ => panic!("token_ids"),
    }

    // file == tracer, bit for bit, every layer, every position
    let map = [("l_out", "post_moe"), ("ffn_inp", "attn_residual"), ("attn_out", "attn_out"), ("ffn_out", "ffn_out")];
    let mut compared = 0;
    for il in 0..N_LAYER {
        for (tap, tname) in map {
            let name = format!("{tap}-{il}");
            assert_eq!(tensor(&ts, &name).shape, vec![n, N_EMBD], "{name}");
            let got = f32s(&ts, &name);
            for pos in 0..n {
                let want = &rec_plain[&(tname.to_string(), il, pos)];
                assert_eq!(bits(&got[pos * N_EMBD..(pos + 1) * N_EMBD]), bits(want), "{name} position {pos}");
                compared += N_EMBD;
            }
        }
    }
    assert_eq!(compared, N_LAYER * 4 * n * N_EMBD);

    // sum identities: l_out[N-1] + attn_out[N] = ffn_inp[N] (layer 0: the embedding), ffn_inp[N] + ffn_out[N] = l_out[N]
    let close = |a: f32, b: f32| (a - b).abs() <= 1e-5 * (1.0 + a.abs().max(b.abs()));
    for il in 0..N_LAYER {
        let (attn, ffn_inp, ffn, lout) = (f32s(&ts, &format!("attn_out-{il}")), f32s(&ts, &format!("ffn_inp-{il}")), f32s(&ts, &format!("ffn_out-{il}")), f32s(&ts, &format!("l_out-{il}")));
        for pos in 0..n {
            for d in 0..N_EMBD {
                let i = pos * N_EMBD + d;
                let prev = if il == 0 { rec_plain[&("layer_in".to_string(), 0, pos)][d] } else { f32s(&ts, &format!("l_out-{}", il - 1))[i] };
                assert!(close(prev + attn[i], ffn_inp[i]), "layer {il} pos {pos} d {d}: l_out[N-1] + attn_out != ffn_inp");
                assert!(close(ffn_inp[i] + ffn[i], lout[i]), "layer {il} pos {pos} d {d}: ffn_inp + ffn_out != l_out");
            }
        }
    }

    // routes: same experts and weights as an independent re-route from the captured ffn_inp
    for il in 0..N_LAYER {
        let topk = match &tensor(&ts, &format!("ffn_moe_topk-{il}")).data {
            Data::U32(v) => v.clone(),
            _ => panic!("topk is U32"),
        };
        let wts = f32s(&ts, &format!("ffn_moe_weights-{il}"));
        assert_eq!(tensor(&ts, &format!("ffn_moe_topk-{il}")).shape, vec![n, N_USED]);
        let ffn_inp = f32s(&ts, &format!("ffn_inp-{il}"));
        for pos in 0..n {
            let h2 = rms_norm(&ffn_inp[pos * N_EMBD..(pos + 1) * N_EMBD], &post_norms[il], EPS);
            let (ids_ref, w_ref) = m.route(il, &h2);
            let ids_ref: Vec<u32> = ids_ref.iter().map(|&i| i as u32).collect();
            assert_eq!(&topk[pos * N_USED..(pos + 1) * N_USED], &ids_ref[..], "experts, layer {il} pos {pos}");
            assert_eq!(bits(&wts[pos * N_USED..(pos + 1) * N_USED]), bits(&w_ref), "weights, layer {il} pos {pos}");
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_file(&path);
}

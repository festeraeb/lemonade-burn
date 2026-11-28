//! Real-file checks, gated on `LB_INK_GGUF` (path to the Inkling-2-Mini GGUF).

use lb_inkling2::attn::conv_state_len;
use lb_inkling2::{AttnInputs, Model, SlotKv};

fn gguf() -> Option<lb_gguf::GgufSet> {
    let Ok(p) = std::env::var("LB_INK_GGUF") else {
        println!("skipped: LB_INK_GGUF not set");
        return None;
    };
    Some(lb_gguf::GgufSet::open(std::path::Path::new(&p)).unwrap())
}

#[test]
fn real_file_loads() {
    let Some(g) = gguf() else { return };
    let m = Model::load(&g).unwrap();
    assert_eq!(m.layers.len(), 24);
    let (l0, l5, l6, l20) = (&m.layers[0], &m.layers[5], &m.layers[6], &m.layers[20]);
    assert!(l0.attn_norm.is_some() && l0.attn_q_inp_norm.is_none() && l0.attn_res_query.is_none());
    assert!(l5.attn_norm.is_none() && l5.attn_k_conv_proj.is_some());
    assert_eq!(l5.attn_res_query.as_ref().unwrap().len(), 3 * 2304);
    assert_eq!(l6.attn_res_query.as_ref().unwrap().len(), 2304);
    assert_eq!((l0.attn_q.rows, l0.attn_q.cols), (3072, 2304));
    assert_eq!((l0.attn_output.rows, l0.attn_output.cols), (2304, 3072));
    assert_eq!((l0.attn_rel.rows, l0.attn_rel.cols), (384, 2304));
    assert_eq!((l0.attn_sink_proj.rows, l0.attn_sink_proj.cols), (24, 2304));
    assert_eq!(l5.attn_k_conv_proj.as_ref().unwrap().rows, 32);
    assert_eq!(l0.attn_rel_bias.len(), 16 * 1024);
    assert_eq!((l0.ffn_gate_up_exps.rows, l0.ffn_gate_up_exps.cols), (128 * 2304, 2304));
    assert_eq!((l0.ffn_down_exps.rows, l0.ffn_down_exps.cols), (128 * 2304, 1152));
    assert_eq!((l0.ffn_gate_inp.rows, l0.ffn_gate_inp.cols), (128, 2304));
    assert!(l0.ffn_gate_up_exps_scale.is_some() && l20.ffn_gate_up_exps_scale.is_none());
    assert_eq!(m.layers.iter().filter(|l| l.ffn_down_exps_scale.is_some()).count(), 20);
    assert!(m.layers[5].loop_ctrl.is_none() && m.layers[18].loop_ctrl.is_none());
    let lc = l6.loop_ctrl.as_ref().unwrap();
    assert_eq!((lc.q.down.len(), lc.ffn.gain.len(), lc.msg_query.len()), (4608 * 64, 64 * 2304, 4 * 2304));
    assert_eq!((m.output.rows, m.token_embd.rows), (201024, 201024));
}

fn inputs(n: usize, seed: u32) -> Vec<f32> {
    (0..n).map(|i| (((i as u32).wrapping_mul(2654435761).wrapping_add(seed) >> 8) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0).collect()
}

/// Real weights, SWA slot 1 and global slot 5: a batch of 3 tokens equals 3 one-token calls
/// (outputs, cached K/V, conv state), and outputs are finite.
#[test]
fn real_file_attention_batch_matches_steps() {
    let Some(g) = gguf() else { return };
    let m = Model::load(&g).unwrap();
    let e = m.cfg.n_embd;
    let n = 3;
    for slot in [1usize, 5] {
        let x = inputs(n * e, slot as u32);
        let xs = m.norm_attn_inputs(slot, [&x, &x, &x], false);
        let (mut kv_a, mut conv_a) = (SlotKv::new(), vec![0f32; conv_state_len(&m.cfg)]);
        let a = m.attention(slot, AttnInputs { q: &xs[0], k: &xs[1], v: &xs[2] }, n, 0, &mut kv_a, &mut conv_a, None);
        let (mut kv_b, mut conv_b) = (SlotKv::new(), vec![0f32; conv_state_len(&m.cfg)]);
        let mut b = Vec::new();
        for t in 0..n {
            let r = |v: &Vec<f32>| v[t * e..(t + 1) * e].to_vec();
            let (q, k, v) = (r(&xs[0]), r(&xs[1]), r(&xs[2]));
            b.extend(m.attention(slot, AttnInputs { q: &q, k: &k, v: &v }, 1, t, &mut kv_b, &mut conv_b, None));
        }
        assert!(a.iter().all(|v| v.is_finite()));
        assert_eq!(kv_a.pos, vec![0, 1, 2]);
        let md = |p: &[f32], q: &[f32]| p.iter().zip(q).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        let amax = a.iter().fold(0f32, |s, v| s.max(v.abs()));
        let (da, dk, dc) = (md(&a, &b), md(&kv_a.k, &kv_b.k), md(&conv_a, &conv_b));
        println!("slot {slot}: |out|max {amax:.4}, batch-vs-step max diff out {da:e} k {dk:e} conv {dc:e}");
        assert!(da <= 1e-3 * amax.max(1.0) && dk <= 1e-2 && dc <= 1e-3 * amax.max(1.0));
    }
}

use lb_inkling2::attn::rel_bias;
use lb_inkling2::{attend, SlotKv};

fn kv(k: &[f32], v: &[f32], pos: &[usize]) -> SlotKv {
    SlotKv { k: k.to_vec(), v: v.to_vec(), pos: pos.to_vec() }
}

fn close(a: f32, b: f32) -> bool {
    (a - b).abs() < 1e-6
}

/// One key, score a = q.k/sqrt(hd), sink s: weight = e^a/(e^s+e^a); output = weight * v.
#[test]
fn sink_one_key() {
    let q = [1.0f32, 1.0];
    let c = kv(&[0.5, 0.25], &[3.0, -2.0], &[0]);
    let s = 0.4f32;
    let out = attend(&q, &c, &|_, _| 0.0, &[s], 1, 1, 2, None, 0);
    let a = 0.75f32 / 2f32.sqrt();
    let w = a.exp() / (s.exp() + a.exp());
    assert!(close(out[0], 3.0 * w) && close(out[1], -2.0 * w), "{out:?} vs w={w}");
}

/// Window Some(4): query at pos 10 attends keys with pos 7..=10 only; None attends all 11
/// (pos 0..=10). A key at pos 11 is in the future and never attended. All logits are 0, so each
/// attended key gets 1/(1 + n) and the output is the mean-with-sink of the key positions.
#[test]
fn swa_masks_beyond_window() {
    let pos: Vec<usize> = (0..12).collect();
    let vals: Vec<f32> = pos.iter().map(|&p| p as f32).collect();
    let c = kv(&[0.0; 12], &vals, &pos);
    let out = attend(&[0.0], &c, &|_, _| 0.0, &[0.0], 1, 1, 1, Some(4), 10);
    assert!(close(out[0], (7.0 + 8.0 + 9.0 + 10.0) / 5.0), "{out:?}");
    let out = attend(&[0.0], &c, &|_, _| 0.0, &[0.0], 1, 1, 1, None, 10);
    assert!(close(out[0], 55.0 / 12.0), "{out:?}");
}

/// bias(d) comes from table row rel_bin(d); d >= extent gives the zero row, leaving only -sink.
#[test]
fn rel_bias_uses_bin_and_zero_row() {
    // extent 4: 4 rows (bins) of rel_len 2; row b = [b+1, -(b+1)/2].
    let table: Vec<f32> = (0..4).flat_map(|b| [b as f32 + 1.0, -(b as f32 + 1.0) / 2.0]).collect();
    let r = [1.0f32, 1.0]; // row b . r = (b+1)/2
    assert_eq!(rel_bias(&table, &r, 0, 4), 0.5);
    assert_eq!(rel_bias(&table, &r, 2, 4), 1.5);
    assert_eq!(rel_bias(&table, &r, 3, 4), 2.0);
    assert_eq!(rel_bias(&table, &r, 4, 4), 0.0); // zero row
    assert_eq!(rel_bias(&table, &r, 100, 4), 0.0);

    // Through attend: q = 0, so logit_k = bias(d_k) - s. Query at pos 9; keys at 9, 7, 2
    // (d = 0, 2, 7 -> bins 0, 2, zero row).
    let pos = [9usize, 7, 2];
    let c = kv(&[0.0; 3], &[1.0, 10.0, 100.0], &pos);
    let s = 0.3f32;
    let bias = |h: usize, i: usize| rel_bias(&table, &r[h * 2..h * 2 + 2], 9 - pos[i] as isize, 4);
    let out = attend(&[0.0], &c, &bias, &[s], 1, 1, 1, None, 9);
    let l = [0.5 - s, 1.5 - s, -s];
    let z = 1.0 + l.iter().map(|x| x.exp()).sum::<f32>();
    let want = (l[0].exp() * 1.0 + l[1].exp() * 10.0 + l[2].exp() * 100.0) / z;
    assert!((out[0] - want).abs() < 1e-5, "{} vs {want}", out[0]);
}

/// q heads 0,1,2 read kv head 0; head 3 reads kv head 1 (6 q heads, 2 kv heads, hd 1).
#[test]
fn gqa_maps_three_q_heads_per_kv_head() {
    // One key: kv head 0 has k=1, v=10; kv head 1 has k=-1, v=20. q head h = 1 for all heads,
    // so logit = +1 on kv head 0 and -1 on kv head 1 (hd 1, scale 1).
    let c = kv(&[1.0, -1.0], &[10.0, 20.0], &[0]);
    let out = attend(&[1.0; 6], &c, &|_, _| 0.0, &[0.0; 6], 6, 2, 1, None, 0);
    let w = |l: f32| l.exp() / (1.0 + l.exp());
    for (h, &o) in out.iter().enumerate() {
        let want = if h < 3 { 10.0 * w(1.0) } else { 20.0 * w(-1.0) };
        assert!(close(o, want), "head {h}: {o} vs {want}");
    }
}

/// kq_scale = 1/sqrt(hd) scales Q.K only, not the bias or the sink: hd 4, q.k = 2, bias 1.
#[test]
fn kq_scale_not_applied_to_bias() {
    let c = kv(&[1.0, 1.0, 0.0, 0.0], &[2.0, 0.0, 0.0, 0.0], &[0]);
    let s = 0.25f32;
    let out = attend(&[1.0, 1.0, 0.0, 0.0], &c, &|_, _| 1.0, &[s], 1, 1, 4, None, 0);
    let l = 2.0 * 0.5 + 1.0 - s;
    let want = 2.0 * l.exp() / (1.0 + l.exp());
    assert!(close(out[0], want), "{} vs {want}", out[0]);
}

/// The sink is per head and the bias closure sees the head index.
#[test]
fn per_head_sink_and_bias() {
    let c = kv(&[0.0], &[1.0], &[0]);
    let out = attend(&[0.0, 0.0], &c, &|h, _| h as f32, &[0.0, 2.0], 2, 1, 1, None, 0);
    let w = |l: f32| l.exp() / (1.0 + l.exp());
    assert!(close(out[0], w(0.0)) && close(out[1], w(1.0 - 2.0)), "{out:?}");
}

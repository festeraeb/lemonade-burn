//! Full forward pass on the real file, gated on `LB_INK_GGUF`. Build with `--release`: every
//! token touches 48 layer slots x 8 experts.

use lb_inkling2::{Cache, Model};

fn gguf() -> Option<lb_gguf::GgufSet> {
    let Ok(p) = std::env::var("LB_INK_GGUF") else {
        println!("skipped: LB_INK_GGUF not set");
        return None;
    };
    Some(lb_gguf::GgufSet::open(std::path::Path::new(&p)).unwrap())
}

/// Arbitrary valid token ids (the tokenizer arrives later).
fn ids(n: usize) -> Vec<u32> {
    (1000..1000 + n as u32).collect()
}

#[test]
fn forward_rejects_bad_tokens() {
    let Some(g) = gguf() else { return };
    let m = Model::load(&g).unwrap();
    let mut cache = Cache::new(&m.cfg);
    assert!(m.forward(&[], &mut cache, None).is_err());
    assert!(m.forward(&[200058], &mut cache, None).is_err());
    assert!(m.forward_all(&[5, 200058], &mut cache, None).is_err());
    assert_eq!(cache.len, 0);
    assert!(cache.kv.iter().all(|k| k.is_empty()));
    assert!(cache.conv.iter().all(|s| s.iter().all(|&v| v == 0.0)), "conv state touched by a rejected call");
}

#[test]
fn logits_are_finite_and_capped() {
    let Some(g) = gguf() else { return };
    let m = Model::load(&g).unwrap();
    let mut cache = Cache::new(&m.cfg);
    let t0 = std::time::Instant::now();
    let l = m.forward(&ids(3), &mut cache, None).unwrap();
    let dt = t0.elapsed();
    assert_eq!(l.len(), 200058);
    assert!(l.iter().all(|v| v.is_finite()));
    let amax = l.iter().fold(0f32, |s, v| s.max(v.abs()));
    assert!(amax <= 30.0);
    let mean = l.iter().sum::<f32>() / l.len() as f32;
    let std = (l.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / l.len() as f32).sqrt();
    let am = l.iter().enumerate().fold((0, f32::NEG_INFINITY), |b, (i, &v)| if v > b.1 { (i, v) } else { b });
    println!("3-token forward: {dt:?}; logits mean {mean:.4} std {std:.4} |max| {amax:.4} argmax {} ({:.4}); cache.len {}", am.0, am.1, cache.len);
    assert_eq!(cache.len, 3);
}

#[test]
fn chunked_forward_matches_batched() {
    let Some(g) = gguf() else { return };
    let m = Model::load(&g).unwrap();
    let v = m.cfg.n_vocab_unpadded;
    let ids = ids(24);

    let t0 = std::time::Instant::now();
    let mut ca = Cache::new(&m.cfg);
    let a = m.forward_all(&ids, &mut ca, None).unwrap();
    let ta = t0.elapsed();
    assert_eq!(a.len(), 24 * v);
    let a_last = &a[23 * v..];

    let t1 = std::time::Instant::now();
    let mut cb = Cache::new(&m.cfg);
    let b16 = m.forward_all(&ids[..16], &mut cb, None).unwrap();
    assert_eq!(b16.len(), 16 * v);
    let t2 = std::time::Instant::now();
    let mut b = Vec::new();
    for &t in &ids[16..] {
        b = m.forward(&[t], &mut cb, None).unwrap();
    }
    let tstep = t2.elapsed() / 8;
    assert_eq!(cb.len, 24);

    let argmax = |x: &[f32]| x.iter().enumerate().fold((0, f32::NEG_INFINITY), |b, (i, &v)| if v > b.1 { (i, v) } else { b }).0;
    let d = a_last.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    let d16 = a[..16 * v].iter().zip(&b16).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    println!(
        "batched 24: {ta:?}; batched 16 + 8 steps: {:?} ({tstep:?}/token); last-row max diff {d:e}; first-16 rows diff {d16:e}; argmax {} / {}",
        t1.elapsed(),
        argmax(a_last),
        argmax(&b)
    );
    assert!(d <= 1e-3);
    assert_eq!(argmax(a_last), argmax(&b));
}

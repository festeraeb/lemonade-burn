use lb_inkling2::Config;

fn test_config() -> Config {
    let mut swa = vec![true; 24];
    for l in [5, 11, 17, 23] {
        swa[l] = false;
    }
    Config {
        n_embd: 2304,
        n_layer: 24,
        n_head: 24,
        n_head_kv: 8,
        head_dim: 128,
        n_expert: 128,
        n_expert_used: 8,
        n_ff_exp: 1152,
        loop_start: 6,
        loop_end: 18,
        loop_count: 3,
        loop_rank: 64,
        swa,
        n_swa: 1024,
        rel_len: 16,
        rel_extent: 1024,
        qk_clip: 22.62742,
        rel_clip: 8.0,
        log_scale_floor: 8192.0,
        log_scale_alpha: 0.1,
        situ_beta: 4.0,
        situ_linear_beta: 25.0,
        expert_weights_scale: 8.0,
        attn_res_block: 6,
        softcap: 30.0,
        eps: 1e-6,
        n_vocab: 201024,
        n_vocab_unpadded: 200058,
        conv_len: 4,
    }
}

#[test]
fn slot_mapping() {
    let c = test_config();
    assert_eq!(c.n_slots(), 48);
    assert_eq!(c.slot_of(1, 6), 24);
    assert_eq!(c.slot_of(2, 17), 47);
    assert_eq!(c.slot_of(0, 20), 20);
    assert_eq!(c.phys(29), 11);
    assert_eq!(c.pass_of(29), 1);
    assert_eq!(c.phys(47), 17);
    assert_eq!(c.pass_of(47), 2);
    assert_eq!((0..48).filter(|&s| !c.is_swa_slot(s)).collect::<Vec<_>>(), vec![5, 11, 17, 23, 29, 35, 41, 47]);
    let o = c.exec_order();
    assert_eq!(o.len(), 48);
    assert_eq!(&o[..7], &[0, 1, 2, 3, 4, 5, 6]);
    assert_eq!(o[18], 24);
    assert_eq!(o[42], 18);
}

#[test]
fn slot_roundtrip() {
    let c = test_config();
    for s in 0..c.n_slots() {
        assert_eq!(c.slot_of(c.pass_of(s), c.phys(s)), s);
    }
    let mut o = c.exec_order();
    o.sort();
    assert_eq!(o, (0..48).collect::<Vec<_>>());
}

#[test]
fn real_file() {
    let Ok(p) = std::env::var("LB_INK_GGUF") else {
        println!("skipped");
        return;
    };
    let g = lb_gguf::GgufSet::open(std::path::Path::new(&p)).unwrap();
    let c = Config::from_gguf(&g).unwrap();
    assert_eq!(c.n_embd, 2304);
    assert_eq!(c.n_layer, 24);
    assert_eq!(c.n_vocab_unpadded, 200058);
    assert_eq!(c.n_vocab, 201024);
    assert!((c.qk_clip - 22.62742).abs() < 1e-4);
    assert_eq!(c.softcap, 30.0);
    assert_eq!((c.n_head, c.n_head_kv, c.head_dim), (24, 8, 128));
    assert_eq!((c.loop_start, c.loop_end, c.loop_count, c.loop_rank), (6, 18, 3, 64));
    assert_eq!(c.swa.iter().filter(|&&b| !b).count(), 4);
    assert!(!c.swa[5] && !c.swa[23] && c.swa[0]);
    assert_eq!(c.n_slots(), 48);
}

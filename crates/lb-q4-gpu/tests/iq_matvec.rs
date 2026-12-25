//! The generic quantised matvec (`lb_q4_gpu::iq`) against `lb_gguf` dequantisation, on real tensors of the Qwen4 files.
//! `QWEN4_MODEL=<first shard>` (the Q4_K_XL shard 1 adds nothing the IQ2_M one lacks except more of Q4_K/Q5_K/Q6_K rows); without it the
//! test is skipped. Run on a card: `LB_CUDA_DEVICE=1 cargo test --release --features cuda -p lb-q4-gpu --test iq_matvec -- --nocapture`.
use lb_gguf::{GgufSet, QuantMat};
use lb_q4_gpu::iq::{lanes_for, qmv, qmv_multi, tables, IqMat, NO_EXPERT};
use lb_q4_gpu::Gpu;
use std::path::Path;

#[test]
fn iq_matvec_matches_cpu_dequant_on_real_tensors() {
    let Ok(p) = std::env::var("QWEN4_MODEL") else { eprintln!("QWEN4_MODEL not set, skipped"); return };
    let g = GgufSet::open(Path::new(&p)).unwrap();
    let gpu = Gpu::open().expect("device");
    let tab = tables(&gpu);
    // (tensor, first row, rows)
    let cases = [
        ("blk.0.ffn_gate_inp.weight", 0, 64), // F32
        ("blk.0.hc_attn_down_inject.weight", 0, 260), // Q8_0
        ("blk.1.ple_key.weight", 0, 100), // BF16
        ("blk.0.ffn_gate_exps.weight", 131072 / 2, 512), // IQ2_S, rows of expert 128
        ("blk.10.ffn_gate_exps.weight", 0, 512), // IQ3_XXS
        ("blk.10.ffn_down_exps.weight", 2048 * 7, 2048), // IQ3_S
        ("blk.0.ffn_down_shexp.weight", 0, 2048), // Q5_K
        ("blk.0.attn_qkv_gate.weight", 0, 777), // Q4_K
        ("blk.0.ssm_out.weight", 0, 2048), // Q6_K
        // short rows, where a row has fewer than 32 blocks and gets fewer units (`lanes_for`): 256 weights a row (Q6_K) and 512 (Q5_K),
        // whole and with a row count the cube does not divide
        ("blk.0.hc_attn_up.weight", 0, 8192),
        ("blk.0.hc_attn_up.weight", 5, 333),
        ("blk.0.ffn_down_shexp.weight", 3, 1001),
    ];
    // plus the first tensor of every other type of this file that has a device kernel (another file, e.g. the GSQ-RCO IQ3_XXS
    // one, brings IQ1_M, IQ2_XXS, IQ2_XS, IQ4_XS), up to 512 rows of it
    let mut cases: Vec<(String, usize, usize)> = cases.iter().map(|(n, a, b)| (n.to_string(), *a, *b)).collect();
    let mut seen: Vec<lb_gguf::GgmlType> = cases.iter().filter_map(|(n, _, _)| g.find(n).map(|(_, t)| t.ty)).collect();
    for (_, t) in g.tensors() {
        if lb_q4_gpu::iq::kind_of(t.ty).is_some() && !seen.contains(&t.ty) {
            // the kernel takes a row as whole blocks of 32 weights; a tensor with other rows (the 4-wide F16 `ple_conv1d` of the
            // IQ2_M file, which the engine never gives to this kernel) is no case for it: the next tensor of that type is taken
            if t.dims[0] % 32 != 0 {
                println!("{} ({}): rows of {} weights are not whole blocks of 32, not a case for this kernel", t.name, t.ty.name(), t.dims[0]);
                continue;
            }
            seen.push(t.ty);
            cases.push((t.name.clone(), 0, (t.n_elems() / t.dims[0]).min(512)));
        }
    }
    let mut seed = 0x1234_5678_9abc_def1u64;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        ((seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    };
    for (name, r0, nr) in cases {
        let name = name.as_str();
        let (f, t) = g.find(name).unwrap_or_else(|| panic!("{name}"));
        let cols = t.dims[0];
        let all = QuantMat::new(t.ty, t.n_elems() / cols, cols, f.tensor_bytes(t));
        let rb = all.row_bytes();
        let bytes = &all.bytes[r0 * rb..(r0 + nr) * rb];
        let m = IqMat::upload(&gpu, t.ty, nr, cols, bytes).unwrap();
        let x: Vec<f32> = (0..cols).map(|_| rnd() * 3.0).collect();
        let xh = gpu.upload_f32(&x);
        let out = gpu.upload_f32(&vec![0f32; nr]);
        qmv(&gpu, &tab, &m, &xh, cols, 0, &out, nr, 0);
        let got = gpu.read_all(vec![(out, nr)]).unwrap().remove(0);
        let cpu = QuantMat::new(t.ty, nr, cols, bytes);
        let mut buf = vec![0f32; cols];
        let (mut worst, mut worst_rel) = (0f64, 0f64);
        for r in 0..nr {
            cpu.dequant_row(r, &mut buf);
            let (mut want, mut mag) = (0f64, 0f64);
            for (a, b) in buf.iter().zip(&x) {
                want += *a as f64 * *b as f64;
                mag += (*a as f64 * *b as f64).abs();
            }
            let d = (got[r] as f64 - want).abs();
            worst = worst.max(d);
            worst_rel = worst_rel.max(d / mag.max(1e-30));
        }
        println!("{name} ({}): {nr} rows x {cols}: max |diff| {worst:.3e}, max diff / sum|w x| {worst_rel:.3e}", t.ty.name());
        assert!(worst_rel < 1e-5, "{name}: {worst_rel}");
    }
}

/// More than 65535 * 4 rows (F32 kind, seeded): the launch needs the 2-D grid, since wgpu caps one dispatch dimension at
/// 65535 groups. Needs no model file.
#[test]
fn iq_matvec_tall_grid() {
    let gpu = Gpu::open().expect("device");
    let tab = tables(&gpu);
    // a row of 32 weights has 8 units when the shape follows the row (16 rows a cube), 32 with `LB_Q4_LANES=32` (4 rows a cube):
    // enough rows for more than 32768 cubes either way
    let (rows, cols) = (32768 * (128 / lanes_for(1, 32, 1)) + 4093, 32usize);
    let mut seed = 0x0bad_cafe_1234_5678u64;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        ((seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    };
    let w: Vec<f32> = (0..rows * cols).map(|_| rnd()).collect();
    let bytes: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
    let m = IqMat::upload(&gpu, lb_gguf::GgmlType::F32, rows, cols, &bytes).unwrap();
    let x: Vec<f32> = (0..cols).map(|_| rnd() * 3.0).collect();
    let xh = gpu.upload_f32(&x);
    let out = gpu.upload_f32(&vec![0f32; rows]);
    qmv(&gpu, &tab, &m, &xh, cols, 0, &out, rows, 0);
    let got = gpu.read_all(vec![(out, rows)]).unwrap().remove(0);
    let mut worst_rel = 0f64;
    for r in 0..rows {
        let (mut want, mut mag) = (0f64, 0f64);
        for c in 0..cols {
            let p = w[r * cols + c] as f64 * x[c] as f64;
            want += p;
            mag += p.abs();
        }
        worst_rel = worst_rel.max((got[r] as f64 - want).abs() / mag.max(1e-30));
    }
    println!("F32 tall {rows} x {cols}: max diff / sum|w x| {worst_rel:.3e}");
    assert!(worst_rel < 1e-5, "tall: {worst_rel}");
}

/// The native-layout Q5_K kernel on the buffer the generic matvec reads (`GpuQ5KNative::on_buffer`, the qwen4 head with
/// `LB_Q4_HEAD_NATIVE`): one copy of the file's bytes on the card, both kernels against the plain sum. `QWEN4_MODEL` as above; a file
/// without a Q5_K tensor of these names has nothing to check here.
#[test]
fn q5k_native_reads_the_generic_buffer() {
    let Ok(p) = std::env::var("QWEN4_MODEL") else { eprintln!("QWEN4_MODEL not set, skipped"); return };
    let g = GgufSet::open(Path::new(&p)).unwrap();
    let gpu = Gpu::open().expect("device");
    let tab = tables(&gpu);
    let mut seed = 0x7e57_05a1_2c3d_4e5fu64;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        ((seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    };
    let mut checked = 0;
    // (tensor, first row, rows): the head's first rows, rows from its middle with a count 4 does not divide, a short-row matrix
    for (name, r0, nr) in [("output.weight", 0usize, 4096usize), ("output.weight", 100_000, 1003), ("blk.0.ffn_down_shexp.weight", 0, 2048)] {
        let Some((f, t)) = g.find(name) else { continue };
        if t.ty != lb_gguf::GgmlType::Q5K {
            println!("{name} is {} in this file: no case", t.ty.name());
            continue;
        }
        let cols = t.dims[0];
        let all = QuantMat::new(t.ty, t.n_elems() / cols, cols, f.tensor_bytes(t));
        let rb = all.row_bytes();
        let bytes = &all.bytes[r0 * rb..(r0 + nr) * rb];
        let m = IqMat::upload(&gpu, t.ty, nr, cols, bytes).unwrap();
        let nat = lb_q4_gpu::GpuQ5KNative::on_buffer(&gpu, m.w.clone(), nr, cols).unwrap();
        let x: Vec<f32> = (0..cols).map(|_| rnd() * 3.0).collect();
        let xh = gpu.upload_f32(&x);
        let out = gpu.upload_f32(&vec![0f32; nr]);
        qmv(&gpu, &tab, &m, &xh, cols, 0, &out, nr, 0);
        let on = nat.launch(&gpu, &xh, 1);
        let got = gpu.read_all(vec![(out, nr), (on, nr)]).unwrap();
        let cpu = QuantMat::new(t.ty, nr, cols, bytes);
        let mut buf = vec![0f32; cols];
        let mut worst = [0f64; 2];
        for r in 0..nr {
            cpu.dequant_row(r, &mut buf);
            let (mut want, mut mag) = (0f64, 0f64);
            for (a, b) in buf.iter().zip(&x) {
                want += *a as f64 * *b as f64;
                mag += (*a as f64 * *b as f64).abs();
            }
            for k in 0..2 {
                worst[k] = worst[k].max((got[k][r] as f64 - want).abs() / mag.max(1e-30));
            }
        }
        println!("{name} rows {r0}..{} x {cols}: max diff / sum|w x|: generic {:.3e}, native on the same buffer {:.3e}", r0 + nr, worst[0], worst[1]);
        assert!(worst[0] < 1e-5 && worst[1] < 1e-5, "{name}: {worst:?}");
        checked += 1;
    }
    println!("{checked} Q5_K cases checked");
}

/// Several matrices in one launch (the routed experts of a layer: `qmv_multi` with the ids on the card) for short rows, where the
/// cube carries 8 or 16 rows: every row of every picked matrix against the plain sum. Row counts that the cube divides and ones it
/// does not (then `lanes_for` falls back to a shape that fits). Needs no model file.
#[test]
fn iq_qmv_multi_short_rows_match_cpu() {
    let gpu = Gpu::open().expect("device");
    let tab = tables(&gpu);
    let mut seed = 0x51ed_270b_9f3a_c001u64;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        ((seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    };
    let n_exp = 6usize;
    let picks = [4u32, 0, 5, 2];
    for (rows, cols) in [(2048usize, 512usize), (256, 256), (24, 256), (20, 512), (48, 1024), (16, 64)] {
        let nk = picks.len();
        let w: Vec<f32> = (0..n_exp * rows * cols).map(|_| rnd()).collect();
        let bytes: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
        let all = IqMat::upload(&gpu, lb_gguf::GgmlType::F32, n_exp * rows, cols, &bytes).unwrap();
        let m = IqMat { w: all.w.clone(), w_words: all.w_words, kind: all.kind, rows, cols, row_bytes: all.row_bytes, w_off: all.w_off };
        // one x a pick, `cols` apart
        let x: Vec<f32> = (0..nk * cols).map(|_| rnd() * 3.0).collect();
        let xh = gpu.upload_f32(&x);
        // ids as the router writes them: the expert of pick k at word 2k
        let ids: Vec<u32> = picks.iter().flat_map(|&e| [e, 0]).collect();
        let ih = gpu.upload_u32(ids);
        let out = gpu.upload_f32(&vec![0f32; nk * rows]);
        qmv_multi(&gpu, &tab, &m, &xh, nk * cols, 0, &out, nk * rows, 0, nk, rows * all.row_bytes, cols, &ih, 2 * nk);
        let got = gpu.read_all(vec![(out, nk * rows)]).unwrap().remove(0);
        let mut worst_rel = 0f64;
        for (k, &e) in picks.iter().enumerate() {
            for r in 0..rows {
                let (mut want, mut mag) = (0f64, 0f64);
                for c in 0..cols {
                    let p = w[(e as usize * rows + r) * cols + c] as f64 * x[k * cols + c] as f64;
                    want += p;
                    mag += p.abs();
                }
                worst_rel = worst_rel.max((got[k * rows + r] as f64 - want).abs() / mag.max(1e-30));
            }
        }
        println!("F32 {nk} of {n_exp} matrices, {rows} x {cols}, {} units a row: max diff / sum|w x| {worst_rel:.3e}", lanes_for(rows, cols, nk));
        assert!(worst_rel < 1e-5, "{rows} x {cols}: {worst_rel}");
        // the same with experts the card does not have: their rows stay what they were, the others are the same to the bit
        let ids: Vec<u32> = picks.iter().enumerate().flat_map(|(k, &e)| [if k % 2 == 1 { NO_EXPERT } else { e }, 0]).collect();
        let ih = gpu.upload_u32(ids);
        let out = gpu.upload_f32(&vec![7.5f32; nk * rows]);
        qmv_multi(&gpu, &tab, &m, &xh, nk * cols, 0, &out, nk * rows, 0, nk, rows * all.row_bytes, cols, &ih, 2 * nk);
        let some = gpu.read_all(vec![(out, nk * rows)]).unwrap().remove(0);
        for (i, v) in some.iter().enumerate() {
            let want = if i / rows % 2 == 1 { 7.5 } else { got[i] };
            assert_eq!(v.to_bits(), want.to_bits(), "{rows} x {cols}: row {} of pick {}", i % rows, i / rows);
        }
    }
}

/// The card looks up which of the routed experts it has (`qw_slots`), and the layer's sum takes the rows of the others from where the CPU put
/// them (`qw_moe_combine_from`): the look-up exactly, the sum to the bit as `qw_moe_combine` gives it with all rows in one buffer.
#[test]
fn the_card_finds_its_experts_and_takes_the_other_rows_from_the_cpu() {
    let gpu = Gpu::open().expect("device");
    let (n_expert, n, k) = (256usize, 2048usize, 8usize);
    let table: Vec<u32> = (0..n_expert as u32).map(|e| if e % 3 == 0 { NO_EXPERT } else { e / 2 }).collect();
    let picks = [3u32, 200, 9, 255, 1, 0, 77, 128];
    let routes = gpu.upload_u32(picks.iter().flat_map(|&e| [e, 9]).collect());
    let pos = gpu.upload_u32(vec![5u32; 2 * k]);
    gpu.qw_slots(&routes, &gpu.upload_u32(table.clone()), n_expert, &pos, k);
    let got = gpu.read_u32(&pos, 2 * k).unwrap();
    let want: Vec<u32> = picks.iter().flat_map(|&e| [table[e as usize], 0]).collect();
    assert_eq!(got, want);
    let val = |i: usize, s: usize| ((i * 7919 + s * 104729) % 2003) as f32 / 2003.0 - 0.5;
    let rows: Vec<f32> = (0..k * n).map(|i| val(i, 1)).collect();
    let on_cpu = |i: usize| want[2 * (i / n)] == NO_EXPERT;
    let (card, cpu): (Vec<f32>, Vec<f32>) = rows.iter().enumerate().map(|(i, &v)| if on_cpu(i) { (f32::NAN, v) } else { (v, f32::NAN) }).unzip();
    let up = |v: &[f32]| gpu.upload_f32(v);
    let (x, w, shared, gate) = (up(&vec![0.0; n]), up(&(0..k).map(|i| val(i, 2) + 0.6).collect::<Vec<_>>()), up(&(0..n).map(|i| val(i, 3)).collect::<Vec<_>>()), up(&[0.3]));
    let all = gpu.qw_moe_combine(&x, &up(&rows), &w, &shared, &gate, 1, 0, n, k);
    let from = gpu.qw_moe_combine_from(&x, &up(&card), &up(&cpu), &pos, &w, &shared, &gate, 1, 0, n, k);
    let v = gpu.read_all(vec![(all, n), (from, n)]).unwrap();
    assert!(v[0].iter().any(|v| *v != 0.0) && v[0].iter().zip(&v[1]).all(|(a, b)| a.to_bits() == b.to_bits()));
}

/// Bit-parity check of IQ2_XXS, IQ2_XS, IQ1_S, IQ1_M, IQ4_XS (`qmv` and `qmvn`) against `lb_gguf` CPU dequant.
#[test]
fn iq_deepseek41_types_match_cpu_dequant() {
    use lb_gguf::GgmlType;
    use lb_q4_gpu::iq::qmvn;
    let gpu = Gpu::open().expect("device");
    let tab = tables(&gpu);
    let (rows, cols) = (64usize, 512usize);
    let mut seed = 0x51a7_beef_cafe_1214u64;
    let mut next_u64 = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mut x = vec![0f32; cols * 4];
    for v in &mut x {
        *v = ((next_u64() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0;
    }
    let xh = gpu.upload_f32(&x);
    for ty in [GgmlType::IQ2XXS, GgmlType::IQ2XS, GgmlType::IQ1S, GgmlType::IQ1M, GgmlType::IQ4XS] {
        let rb = ty.row_bytes(cols).unwrap();
        let bsz = ty.row_bytes(256).unwrap();
        let mut bytes = vec![0u8; rows * rb];
        for r in 0..rows {
            for b in 0..(rb / bsz) {
                let off = r * rb + b * bsz;
                for j in 0..bsz {
                    bytes[off + j] = (next_u64() & 0xff) as u8;
                }
                // Keep f16 block scale finite and well-conditioned (exponent in 10..18).
                if ty == GgmlType::IQ1M {
                    // Top nibbles of sc[0..4] at bytes 48..56 form the f16 scale bits:
                    // sc0>>12 (bits 0..3), sc1>>12 (bits 4..7), sc2>>12 (bits 8..11), sc3>>12 (bits 12..15).
                    // Set f16 bits to 0x3800 (0.5) | random mantissa low nibbles.
                    bytes[off + 55] = (bytes[off + 55] & 0x0f) | 0x30; // bits 12..15 = 0x3
                    bytes[off + 53] = (bytes[off + 53] & 0x0f) | 0x80; // bits 8..11 = 0x8
                } else {
                    let f16_bits: u16 = 0x3400 | ((next_u64() & 0x07ff) as u16);
                    bytes[off..off + 2].copy_from_slice(&f16_bits.to_le_bytes());
                }
            }
        }
        let m = IqMat::upload(&gpu, ty, rows, cols, &bytes).unwrap();
        // 1. qmv (single token)
        let out1 = gpu.upload_f32(&vec![0f32; rows]);
        qmv(&gpu, &tab, &m, &xh, x.len(), 0, &out1, rows, 0);
        let got1 = gpu.read_all(vec![(out1, rows)]).unwrap().remove(0);
        // 2. qmvn (4 tokens, exercises dec_sub)
        let out4 = gpu.upload_f32(&vec![0f32; rows * 4]);
        qmvn(&gpu, &tab, &m, 4, &xh, x.len(), 0, cols, &out4, rows * 4, 0, rows);
        let got4 = gpu.read_all(vec![(out4, rows * 4)]).unwrap().remove(0);

        let cpu = QuantMat::new(ty, rows, cols, &bytes);
        let mut buf = vec![0f32; cols];
        let (mut worst1, mut worst4) = (0f64, 0f64);
        for r in 0..rows {
            cpu.dequant_row(r, &mut buf);
            for t in 0..4 {
                let (mut want, mut mag) = (0f64, 0f64);
                for c in 0..cols {
                    let p = buf[c] as f64 * x[t * cols + c] as f64;
                    want += p;
                    mag += p.abs();
                }
                if t == 0 {
                    worst1 = worst1.max((got1[r] as f64 - want).abs() / mag.max(1e-30));
                }
                worst4 = worst4.max((got4[t * rows + r] as f64 - want).abs() / mag.max(1e-30));
            }
        }
        println!("{}: qmv worst_rel={worst1:.3e}, qmvn(4) worst_rel={worst4:.3e}", ty.name());
        assert!(worst1 < 1e-5, "{} qmv: {worst1}", ty.name());
        assert!(worst4 < 1e-5, "{} qmvn: {worst4}", ty.name());
    }
}

/// Fused `qmv_gate_up_swiglu_clamp` (Wave32 on RDNA2/CUDA, Wave64 on MI25/WX5100) with mixed IQ1_S / IQ2_XXS routed experts.
#[test]
fn iq_fused_gate_up_swiglu_clamp_matches_cpu() {
    use lb_gguf::GgmlType;
    use lb_q4_gpu::iq::qmv_gate_up_swiglu_clamp;
    let gpu = Gpu::open().expect("device");
    let tab = tables(&gpu);
    let (n_exp, rows, cols, nk) = (4usize, 64usize, 512usize, 2usize);
    let mut seed = 0x7777_beef_1214_9999u64;
    let mut next_u64 = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mut mk_bytes = |ty: GgmlType| -> Vec<u8> {
        let rb = ty.row_bytes(cols).unwrap();
        let bsz = ty.row_bytes(256).unwrap();
        let mut bytes = vec![0u8; n_exp * rows * rb];
        for r in 0..(n_exp * rows) {
            for b in 0..(rb / bsz) {
                let off = r * rb + b * bsz;
                for j in 0..bsz {
                    bytes[off + j] = (next_u64() & 0xff) as u8;
                }
                let f16_bits: u16 = 0x3400 | ((next_u64() & 0x07ff) as u16);
                bytes[off..off + 2].copy_from_slice(&f16_bits.to_le_bytes());
            }
        }
        bytes
    };
    let g_bytes = mk_bytes(GgmlType::IQ1S);
    let u_bytes = mk_bytes(GgmlType::IQ2XXS);
    let gm = IqMat::upload(&gpu, GgmlType::IQ1S, n_exp * rows, cols, &g_bytes).unwrap();
    let um = IqMat::upload(&gpu, GgmlType::IQ2XXS, n_exp * rows, cols, &u_bytes).unwrap();
    let mut gm_view = gm.clone();
    gm_view.rows = rows;
    let mut um_view = um.clone();
    um_view.rows = rows;
    let g_stride = rows * GgmlType::IQ1S.row_bytes(cols).unwrap();
    let u_stride = rows * GgmlType::IQ2XXS.row_bytes(cols).unwrap();

    let x: Vec<f32> = (0..cols).map(|_| ((next_u64() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0).collect();
    let xh = gpu.upload_f32(&x);
    let ids = gpu.upload_u32(vec![2u32, 0u32, 0u32, 0u32]); // experts 2 and 0
    let out = gpu.upload_f32(&vec![0f32; nk * rows]);
    let limit = 10.0f32;
    qmv_gate_up_swiglu_clamp(&gpu, &tab, &gm_view, &um_view, &xh, cols, 0, &out, nk * rows, 0, nk, g_stride, u_stride, &ids, 4, limit);
    let got = gpu.read_all(vec![(out, nk * rows)]).unwrap().remove(0);

    let g_cpu = QuantMat::new(GgmlType::IQ1S, n_exp * rows, cols, &g_bytes);
    let u_cpu = QuantMat::new(GgmlType::IQ2XXS, n_exp * rows, cols, &u_bytes);
    let mut bg = vec![0f32; cols];
    let mut bu = vec![0f32; cols];
    let mut worst_rel = 0f64;
    for (k, &eid) in [2usize, 0usize].iter().enumerate() {
        for r in 0..rows {
            g_cpu.dequant_row(eid * rows + r, &mut bg);
            u_cpu.dequant_row(eid * rows + r, &mut bu);
            let (mut gv64, mut mg64) = (0f64, 0f64);
            let (mut uv64, mut mu64) = (0f64, 0f64);
            for c in 0..cols {
                let pg = bg[c] as f64 * x[c] as f64;
                let pu = bu[c] as f64 * x[c] as f64;
                gv64 += pg;
                mg64 += pg.abs();
                uv64 += pu;
                mu64 += pu.abs();
            }
            let gv = gv64 as f32;
            let uv = uv64 as f32;
            let gc = gv.min(limit);
            let want = (gc / (1.0 + (-gc).exp())) * uv.clamp(-limit, limit);
            let scale = (mg64 * mu64.min(limit as f64)).max(1.0);
            let rel = (got[k * rows + r] as f64 - want as f64).abs() / scale;
            worst_rel = worst_rel.max(rel);
        }
    }
    println!("fused IQ1_S+IQ2_XXS gate_up_swiglu_clamp (plane={:?}): worst_rel={worst_rel:.3e}", gpu.plane_size);
    assert!(worst_rel < 1e-5, "fused gate_up_swiglu_clamp: {worst_rel}");
}

#[test]
fn q3k_and_iq4nl_match_cpu_dequant() {
    use lb_gguf::GgmlType;
    let gpu = Gpu::open().expect("device");
    let tab = tables(&gpu);
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next_u32 = || -> u32 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 32) as u32
    };
    let (rows, cols) = (16usize, 512usize);
    let x: Vec<f32> = (0..cols).map(|_| ((next_u32() & 0xffff) as f32 / 32768.0) - 1.0).collect();
    let xh = gpu.upload_f32(&x);

    for ty in [GgmlType::Q3K, GgmlType::IQ4NL] {
        let rb = ty.row_bytes(cols).unwrap();
        let mut bytes = vec![0u8; rows * rb];
        for b in &mut bytes {
            *b = (next_u32() & 0xff) as u8;
        }
        // Put sane non-NaN f16 scales in the d field of every block
        let (bsz, bb) = ty.block().unwrap();
        let d_off = if ty == GgmlType::Q3K { 108 } else { 0 };
        for r in 0..rows {
            for blk in 0..(cols / bsz) {
                let off = r * rb + blk * bb + d_off;
                bytes[off] = 0x00;
                bytes[off + 1] = 0x38; // f16 0.5
            }
        }
        let m = IqMat::upload(&gpu, ty, rows, cols, &bytes).unwrap();
        let out = gpu.upload_f32(&vec![0f32; rows]);
        qmv(&gpu, &tab, &m, &xh, cols, 0, &out, rows, 0);
        let got = gpu.read_all(vec![(out, rows)]).unwrap().remove(0);
        let cpu = QuantMat::new(ty, rows, cols, &bytes);
        let mut buf = vec![0f32; cols];
        let mut worst_rel = 0f64;
        for r in 0..rows {
            cpu.dequant_row(r, &mut buf);
            let (mut want, mut mag) = (0f64, 0f64);
            for (a, b) in buf.iter().zip(&x) {
                want += *a as f64 * *b as f64;
                mag += (*a as f64 * *b as f64).abs();
            }
            let rel = (got[r] as f64 - want).abs() / mag.max(1e-30);
            worst_rel = worst_rel.max(rel);
        }
        println!("{} ({rows}x{cols}): worst_rel={worst_rel:.3e}", ty.name());
        assert!(worst_rel < 1e-5, "{}: {worst_rel}", ty.name());
    }
}

/// Parity of the plain block formats (Q4_0, Q4_1, Q5_0, Q5_1) and Q2_K, `qmv` and `qmvn`, against `lb_gguf` CPU dequant: seeded bytes,
/// every bit pattern of the values, scales kept finite.
#[test]
fn plain_blocks_and_q2k_match_cpu_dequant() {
    use lb_gguf::GgmlType;
    use lb_q4_gpu::iq::qmvn;
    let gpu = Gpu::open().expect("device");
    let tab = tables(&gpu);
    let (rows, cols) = (64usize, 512usize);
    let mut seed = 0x2b99_1f4d_77a1_c0deu64;
    let mut next_u64 = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mut x = vec![0f32; cols * 4];
    for v in &mut x {
        *v = ((next_u64() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0;
    }
    let xh = gpu.upload_f32(&x);
    // (type, byte offsets of the f16 fields in a block)
    let types: [(GgmlType, &[usize]); 5] = [(GgmlType::Q4_0, &[0]), (GgmlType::Q4_1, &[0, 2]), (GgmlType::Q5_0, &[0]), (GgmlType::Q5_1, &[0, 2]), (GgmlType::Q2K, &[80, 82])];
    for (ty, f16s) in types {
        let (_, bsz) = ty.block().unwrap();
        let rb = ty.row_bytes(cols).unwrap();
        let mut bytes: Vec<u8> = (0..rows * rb).map(|_| next_u64() as u8).collect();
        for b in bytes.chunks_exact_mut(bsz) {
            for &o in f16s {
                // 0.25 .. 0.5, either sign
                let bits: u16 = 0x3400 | ((next_u64() & 0x03ff) as u16) | (((next_u64() & 1) as u16) << 15);
                b[o..o + 2].copy_from_slice(&bits.to_le_bytes());
            }
        }
        let m = IqMat::upload(&gpu, ty, rows, cols, &bytes).unwrap();
        let out1 = gpu.upload_f32(&vec![0f32; rows]);
        qmv(&gpu, &tab, &m, &xh, x.len(), 0, &out1, rows, 0);
        let got1 = gpu.read_all(vec![(out1, rows)]).unwrap().remove(0);
        let out4 = gpu.upload_f32(&vec![0f32; rows * 4]);
        qmvn(&gpu, &tab, &m, 4, &xh, x.len(), 0, cols, &out4, rows * 4, 0, rows);
        let got4 = gpu.read_all(vec![(out4, rows * 4)]).unwrap().remove(0);
        let cpu = QuantMat::new(ty, rows, cols, &bytes);
        let mut buf = vec![0f32; cols];
        let (mut worst1, mut worst4) = (0f64, 0f64);
        for r in 0..rows {
            cpu.dequant_row(r, &mut buf);
            for t in 0..4 {
                let (mut want, mut mag) = (0f64, 0f64);
                for c in 0..cols {
                    let p = buf[c] as f64 * x[t * cols + c] as f64;
                    want += p;
                    mag += p.abs();
                }
                if t == 0 {
                    worst1 = worst1.max((got1[r] as f64 - want).abs() / mag.max(1e-30));
                }
                worst4 = worst4.max((got4[t * rows + r] as f64 - want).abs() / mag.max(1e-30));
            }
        }
        println!("{}: qmv worst_rel={worst1:.3e}, qmvn(4) worst_rel={worst4:.3e}", ty.name());
        assert!(worst1 < 1e-5, "{} qmv: {worst1}", ty.name());
        assert!(worst4 < 1e-5, "{} qmvn: {worst4}", ty.name());
    }
}

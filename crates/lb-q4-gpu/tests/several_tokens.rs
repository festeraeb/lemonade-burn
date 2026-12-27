//! `lb_q4_gpu::several` against `lb_gguf`'s own decoding on the CPU: seeded weights, 2 to 4 tokens, the shapes in use, a matrix that begins
//! inside its buffer, tokens with room between them, and a number of rows that fills no cube. Needs a card (`LB_CUDA_DEVICE` or `LB_WGPU_DEVICE`).
use lb_gguf::{GgmlType, QuantMat};
use lb_q4_gpu::{iq::IqMat, several, spans::{Job, Shape}, Gpu};

fn silu(v: f32) -> f32 {
    v / (1.0 + (-v).exp())
}

#[test]
fn q8_0() {
    check(&[(GgmlType::Q8_0, 36, 512), (GgmlType::Q8_0, 260, 256)]);
}

#[test]
fn q6_k() {
    check(&[(GgmlType::Q6K, 36, 2048)]);
}

#[test]
fn floats() {
    check(&[(GgmlType::F32, 36, 2048), (GgmlType::BF16, 36, 2048)]);
}

fn check(of: &[(GgmlType, usize, usize)]) {
    if std::env::var_os("LB_WGPU_DEVICE").is_none() && std::env::var_os("LB_CUDA_DEVICE").is_none() {
        eprintln!("skipped: no device named (set LB_WGPU_DEVICE or LB_CUDA_DEVICE)");
        return;
    }
    let gpu = Gpu::open().unwrap_or_else(|e| panic!("no GPU: {e}"));
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s >> 32
    };
    let (mut shapes, mut built) = (0, std::time::Duration::ZERO);
    for &(ty, rows, cols) in of {
        // 4 rows before the matrix and 4 behind it belong to nobody
        let (all, rb) = (rows + 8, ty.row_bytes(cols).unwrap());
        let mut bytes: Vec<u8> = (0..all * rb).map(|_| next() as u8).collect();
        // scales of a usual size; plain floats between -1 and 1
        match ty {
            GgmlType::F32 => bytes.chunks_exact_mut(4).for_each(|b| b.copy_from_slice(&((next() % 2001) as f32 / 1000.0 - 1.0).to_le_bytes())),
            GgmlType::BF16 => bytes.chunks_exact_mut(2).for_each(|b| b.copy_from_slice(&((((next() % 2001) as f32 / 1000.0 - 1.0).to_bits() >> 16) as u16).to_le_bytes())),
            _ => {
                let (block, at) = if ty == GgmlType::Q6K { (210, 208) } else { (34, 0) };
                for b in bytes.chunks_exact_mut(block) {
                    b[at..at + 2].copy_from_slice(&(0x2000u16 + (next() % 0x800) as u16).to_le_bytes());
                }
            }
        }
        let whole = IqMat::upload(&gpu, ty, all, cols, &bytes).unwrap();
        let m = IqMat { rows, w_off: 4 * rb, ..whole };
        let mut w = vec![0f32; rows * cols];
        let q = QuantMat::new(ty, rows, cols, &bytes[4 * rb..(4 + rows) * rb]);
        for (r, row) in w.chunks_exact_mut(cols).enumerate() {
            q.dequant_row(r, row);
        }
        for nt in 2..=several::MOST {
            let (x_off, x_stride, o_off, o_stride) = (32, cols + 64, 5, rows + 7);
            let x: Vec<f32> = (0..x_off + nt * x_stride).map(|_| (next() % 2000) as f32 / 700.0 - 1.4).collect();
            let xh = gpu.upload_f32(&x);
            for (act, scale) in [(0u32, 1.0f32), (1, 0.25)] {
                let want: Vec<f64> = (0..nt * rows)
                    .map(|i| {
                        let xt = &x[x_off + i / rows * x_stride..][..cols];
                        w[i % rows * cols..][..cols].iter().zip(xt).map(|(a, b)| *a as f64 * if act == 1 { silu(b * scale) } else { *b } as f64).sum()
                    })
                    .collect();
                let rms = (want.iter().map(|v| v * v).sum::<f64>() / want.len() as f64).sqrt();
                for &(lanes, rr, direct) in shapes_for(ty, nt) {
                    // (the activation is worked out before the shape matters: one shape and the direct one)
                    if act == 1 && !(direct || (lanes, rr) == shapes_for(ty, nt).first().map(|s| (s.0, s.1)).unwrap()) {
                        continue;
                    }
                    let ol = o_off + nt * o_stride;
                    let out = gpu.upload_f32(&vec![-7.0f32; ol]);
                    let (j, sh) = (Job { x: &xh, x_len: x.len(), x_off, x_stride, x_div: 1, out: &out, out_len: ol, o_off, o_stride, nk: nt, act, xscale: scale, experts: None }, Shape { lanes, rows: rr, direct });
                    if !several::can(&m, &j, sh) {
                        continue;
                    }
                    let t = std::time::Instant::now();
                    several::launch(&gpu, &m, &j, sh);
                    gpu.sync().unwrap();
                    built += t.elapsed();
                    let got = gpu.read_all(vec![(out, ol)]).unwrap().remove(0);
                    shapes += 1;
                    for (i, g) in got.iter().enumerate() {
                        let at = i.checked_sub(o_off).map(|i| (i / o_stride, i % o_stride)).filter(|&(_, r)| r < rows);
                        match at {
                            Some((t, r)) => assert!((*g as f64 - want[t * rows + r]).abs() < 2e-5 * rms, "{ty:?} {rows} x {cols}, token {t} of {nt}, row {r}, {sh:?}, act {act}: {g} for {}", want[t * rows + r]),
                            None => assert_eq!(*g, -7.0, "{ty:?} {nt} tokens {sh:?}: wrote to place {i}, which is not its own"),
                        }
                    }
                }
            }
        }
    }
    println!("{shapes} launches, {:.1} s to build and run them", built.as_secs_f64());
    assert!(shapes >= 10, "the shapes were not run");
}

/// Units a row, rows a unit, activations straight from their buffer: what the rule hands out for `nt` tokens on some card, and for Q8_0 one that
/// adds up by planes and a direct one. (Each is a kernel of its own to build, 0.3 to 2 s.)
fn shapes_for(ty: GgmlType, nt: usize) -> &'static [(usize, usize, bool)] {
    match (ty, nt) {
        (GgmlType::Q8_0, 2) => &[(4, 1, false), (8, 1, false), (16, 1, false), (32, 2, false), (8, 2, true)],
        (GgmlType::Q8_0, 3) => &[(4, 2, false), (8, 1, false), (16, 2, false), (8, 2, true)],
        (GgmlType::Q8_0, _) => &[(4, 2, false), (8, 1, false), (16, 4, false), (8, 2, true)],
        (GgmlType::Q6K, 2) => &[(16, 2, false), (8, 2, true)],
        (GgmlType::Q6K, 3) => &[(8, 2, false), (16, 4, false)],
        (GgmlType::Q6K, _) => &[(8, 2, false), (4, 2, false)],
        (GgmlType::F32, _) => &[(16, 1, false), (32, 2, false)],
        (_, 4) => &[(32, 4, false), (32, 1, false)],
        _ => &[(16, 1, false), (16, 2, false), (32, 1, false)],
    }
}

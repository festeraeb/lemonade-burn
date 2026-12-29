//! The shared-read products of `iqgemm` on the formats Inkling 2 and Nano Chonk keep their weights in (Q8_0 with its scales apart, NVFP4, MXFP4)
//! against `lb_gguf`, with their time beside the kernels that read the weights again for every token.
//! `CUDA_VISIBLE_DEVICES=GPU-... cargo test --release --features cuda -p lb-q4-gpu --test shared_read -- --nocapture --test-threads=1` (the card by its
//! id from `nvidia-smi -L`: CUDA's own order puts the fastest card first, nvidia-smi's follows the slots).
//! `LB_SHARED_TIMES=0` leaves the timing out. A card with a fast f16 pipe runs every case twice, in full and in half precision.
use lb_gguf::{GgmlType, QuantMat};
use lb_q4_gpu::iqgemm::{iq_gemm, iq_gemm_classes, Groups};
use lb_q4_gpu::{fp4, iq, q8mv::Q8Mat, Gpu};
use std::time::Instant;

mod common;
use common::Rng;

fn file_bytes(ty: GgmlType, rows: usize, cols: usize, r: &mut Rng) -> Vec<u8> {
    let mut b: Vec<u8> = (0..rows * ty.row_bytes(cols).unwrap()).map(|_| r.byte()).collect();
    match ty {
        GgmlType::Q8_0 => b.chunks_mut(34).for_each(|b| b[..2].copy_from_slice(&half::f16::from_f32(0.001 + (r.next() >> 48) as f32 * 1e-7).to_le_bytes())),
        // scales over the whole range of the format, the special codes 0 and 127 among them
        GgmlType::NVFP4 => {}
        GgmlType::MXFP4 => b.chunks_mut(17).for_each(|b| b[0] = 118 + b[0] % 8),
        _ => unreachable!(),
    }
    b
}

/// Largest error of a sampled output against f64, as a part of the sum of the magnitudes.
fn worst(w: &QuantMat<'_>, rows: usize, pairs: &[(usize, usize)], x: &[f32], got: &[f32], o_stride: usize) -> f64 {
    let (mut bad, mut buf) = (0f64, vec![0f32; w.cols]);
    for (s, &(e, t)) in pairs.iter().enumerate().step_by((pairs.len() / 40).max(1)) {
        for r in (s % 3..rows).step_by((rows / 24).max(1)) {
            w.dequant_row(e * rows + r, &mut buf);
            let (mut want, mut mag) = (0f64, 1e-30f64);
            for (a, b) in buf.iter().zip(&x[t * w.cols..]) {
                want += *a as f64 * *b as f64;
                mag += (*a as f64 * *b as f64).abs();
            }
            let e = (got[s * o_stride + r] as f64 - want).abs() / mag;
            assert!(e.is_finite(), "slot {s} row {r}: {}", got[s * o_stride + r]);
            bad = bad.max(e);
        }
    }
    bad
}

fn ms(gpu: &Gpu, go: &dyn Fn()) -> f64 {
    go();
    gpu.sync().unwrap();
    let t = Instant::now();
    for _ in 0..20 {
        go();
    }
    gpu.sync().unwrap();
    t.elapsed().as_secs_f64() * 50.0
}

/// Full precision, then half where the card has it: name and bound.
fn precisions(gpu: &Gpu) -> Vec<(&'static str, bool, f64)> {
    let mut v = vec![("full", false, 1e-5)];
    if gpu.set_half_read(true) {
        v.push(("half", true, 2e-3)); // a row of 64 has little to average an f16's 5e-4 over
        gpu.set_half_read(false);
    }
    v
}

#[test]
fn plain() {
    let gpu = Gpu::open().expect("device");
    let times = std::env::var("LB_SHARED_TIMES").map_or(true, |v| v != "0");
    let mut r = Rng(0x1357_9bdf_2468_ace1);
    // rows, columns, first row and rows of the part that is used, tokens
    for (rows, cols, r0, part, n) in [(8576usize, 2304usize, 0usize, 8576usize, 256usize), (8576, 2304, 6528, 1024, 256), (2304, 3072, 0, 2304, 256), (8576, 2304, 0, 6528, 64), (2304, 3072, 0, 2304, 21), (37, 64, 3, 30, 7), (384, 2304, 0, 384, 1)] {
        let bytes = file_bytes(GgmlType::Q8_0, rows, cols, &mut r);
        let w = QuantMat::new(GgmlType::Q8_0, rows, cols, &bytes);
        let m = Q8Mat::upload(&gpu, &w, 1).unwrap();
        let v = m.view(r0, part);
        let used = QuantMat::new(GgmlType::Q8_0, part, cols, &bytes[r0 * w.row_bytes()..(r0 + part) * w.row_bytes()]);
        let x: Vec<f32> = (0..n * cols).map(|_| 3.0 * r.unit()).collect();
        let xh = gpu.upload_f32(&x);
        let stride = part + 5;
        let out = gpu.upload_f32(&vec![0f32; n * stride]);
        let pairs: Vec<(usize, usize)> = (0..n).map(|t| (0, t)).collect();
        for (name, half, bound) in precisions(&gpu) {
            gpu.set_half_read(half);
            let (mat, scales) = v.shared();
            let go = || iq_gemm(&gpu, scales, &mat, n, &xh, x.len(), 0, cols, &out, n * stride, 0, stride, 0, 1.0);
            go();
            let got = gpu.read_all(vec![(out.clone(), n * stride)]).unwrap().remove(0);
            let bad = worst(&used, part, &pairs, &x, &got, stride);
            let took = if times && part % 32 == 0 { format!(", {:.2} ms (one at a time {:.2})", ms(&gpu, &go), ms(&gpu, &|| v.mv(&gpu, &xh, x.len(), (0, cols), &out, n * stride, (0, stride), n))) } else { String::new() };
            println!("Q8_0 {part} x {cols}, {n} tokens, {name}: worst {bad:.1e}{took}");
            assert!(bad < bound);
        }
        gpu.set_half_read(false);
    }
}

#[test]
fn experts() {
    let gpu = Gpu::open().expect("device");
    let tab = iq::tables(&gpu);
    let times = std::env::var("LB_SHARED_TIMES").map_or(true, |v| v != "0");
    let mut r = Rng(0x0f1e_2d3c_4b5a_6978);
    for (ty, ne, rows, cols, tokens, k) in [
        (GgmlType::NVFP4, 32usize, 2304usize, 2304usize, 64usize, 8usize),
        (GgmlType::NVFP4, 32, 2304, 1152, 64, 8),
        (GgmlType::NVFP4, 5, 128, 64, 9, 2),
        (GgmlType::Q8_0, 32, 2304, 2304, 64, 8),
        (GgmlType::Q8_0, 7, 2304, 1152, 30, 3),
        (GgmlType::MXFP4, 16, 768, 1280, 40, 6),
        (GgmlType::MXFP4, 3, 64, 96, 5, 2),
    ] {
        let bytes = file_bytes(ty, ne * rows, cols, &mut r);
        let w = QuantMat::new(ty, ne * rows, cols, &bytes);
        let np = tokens * k;
        // a few experts take most of the slots, as in a real batch, and one takes none
        let ids: Vec<u32> = (0..np).map(|_| { let a = r.unit().abs() * r.unit().abs() * (ne - 1) as f32; a as u32 }).collect();
        for (per, x_div) in [("a row a token", k), ("a row a slot", 1usize)] {
            let nx = np / x_div;
            let x: Vec<f32> = (0..nx * cols).map(|_| 3.0 * r.unit()).collect();
            let xh = gpu.upload_f32(&x);
            let out = gpu.upload_f32(&vec![0f32; np * rows]);
            let pairs: Vec<(usize, usize)> = ids.iter().enumerate().map(|(s, &e)| (e as usize, s / x_div)).collect();
            let (mat, table, stride, old): (iq::IqMat, _, usize, Option<Box<dyn Fn()>>) = if ty == GgmlType::Q8_0 {
                let m = Q8Mat::upload(&gpu, &w, ne).unwrap();
                let (mat, sc) = m.shared();
                let sc = sc.clone();
                let ih = gpu.upload_u32(ids.iter().flat_map(|&e| [e, 0]).collect());
                let (g, x1, o1, xl) = (&gpu, xh.clone(), out.clone(), x.len());
                (mat, sc, rows * cols, Some(Box::new(move || m.multi(g, &x1, xl, cols, x_div, &o1, np, &ih))))
            } else {
                let mut m = fp4::Fp4Mat::upload(&gpu, ty, ne * rows, cols, w.bytes).unwrap();
                m.rows = rows;
                let e_stride = rows * m.row_bytes;
                let ih = gpu.upload_u32(ids.iter().flat_map(|&e| [e, 0]).collect());
                let (g, x1, o1, xl, m1) = (&gpu, xh.clone(), out.clone(), x.len(), m.clone());
                let old: Option<Box<dyn Fn()>> = (ty == GgmlType::NVFP4 && rows % 16 == 0).then(|| Box::new(move || fp4::nv_multi(g, &m1, &x1, xl, &o1, np, e_stride, (cols, x_div), &ih, 8, g.is_cuda())) as Box<dyn Fn()>);
                (m.shared(), tab.clone(), e_stride, old)
            };
            for (name, half, bound) in precisions(&gpu) {
                gpu.set_half_read(half);
                let groups = Groups::classed(&gpu, &ids, ne);
                let go = || iq_gemm_classes(&gpu, &table, &mat, &groups, stride, x_div, None, &xh, x.len(), 0, cols, &out, np * rows, 0, rows);
                go();
                let got = gpu.read_all(vec![(out.clone(), np * rows)]).unwrap().remove(0);
                let bad = worst(&w, rows, &pairs, &x, &got, rows);
                let took = match (&old, times) {
                    (Some(old), true) => format!(", {:.2} ms (one at a time {:.2})", ms(&gpu, &go), ms(&gpu, old)),
                    _ => String::new(),
                };
                println!("{} {ne} x {rows} x {cols}, {np} slots, {per}, {name}: worst {bad:.1e}, {} tiles{took}", ty.name(), groups.n_tiles);
                assert!(bad < bound);
            }
            gpu.set_half_read(false);
        }
    }
}

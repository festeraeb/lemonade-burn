//! A host write of fewer bytes than its handle spans must change only those bytes.
//!
//! The engine writes one row of a matrix or one expert slot of a layer buffer through `handle.offset_start(..)`, whose
//! size is the rest of the buffer. cubecl-cuda copies the data's length; cubecl-wgpu 0.11.2 copied the handle's size
//! from a staging buffer of which only the data's length had been filled, so everything behind the row or slot
//! was overwritten with whatever the staging memory held (qwen4 `LB_Q4_LANE=1` on Vulkan: NaN logits).
//! Run on the card chosen by LB_CUDA_DEVICE / LB_WGPU_DEVICE.
use lb_q4_gpu::Gpu;

/// Fill the driver's staging memory with a pattern that is a NaN as f32, so that a stale tail cannot pass for zeros.
fn dirty_staging(gpu: &Gpu, bytes: usize) {
    for _ in 0..4 {
        let h = gpu.upload_u32(vec![0xffff_ffffu32; bytes / 4]);
        gpu.sync().expect("sync");
        drop(h);
    }
}

#[test]
fn a_row_written_at_an_offset_leaves_the_other_rows_alone() {
    let gpu = Gpu::open().unwrap_or_else(|e| panic!("no GPU: {e}"));
    let (rows, cols) = (8usize, 2048usize);
    let base: Vec<f32> = (0..rows * cols).map(|i| i as f32).collect();
    let mut bad_rounds = 0usize;
    for round in 0..4 {
        dirty_staging(&gpu, rows * cols * 4);
        let h = gpu.upload_f32(&base);
        // rows 5, 2, 0 in that order, as the CPU's rows of a token arrive (by recent use, not by position)
        let mut want = base.clone();
        for (j, &k) in [5usize, 2, 0].iter().enumerate() {
            let row = vec![-(j as f32) - 1.0; cols];
            gpu.write_f32(&h.clone().offset_start((k * cols * 4) as u64), &row);
            want[k * cols..(k + 1) * cols].copy_from_slice(&row);
        }
        let got = gpu.read_all(vec![(h.clone(), rows * cols)]).expect("read").remove(0);
        let bad = got.iter().zip(&want).filter(|(g, w)| g.to_bits() != w.to_bits()).count();
        let nan = got.iter().filter(|v| v.is_nan()).count();
        if bad > 0 {
            let first = got.iter().zip(&want).position(|(g, w)| g.to_bits() != w.to_bits()).unwrap();
            eprintln!("round {round}: {bad} of {} values differ ({nan} NaN), the first at row {} column {}: card {} want {}", rows * cols, first / cols, first % cols, got[first], want[first]);
            bad_rounds += 1;
        }
    }
    assert_eq!(bad_rounds, 0, "a one-row write changed values outside its row in {bad_rounds} of 4 rounds");
}

#[test]
fn a_slot_written_at_an_offset_leaves_the_other_slots_alone() {
    let gpu = Gpu::open().unwrap_or_else(|e| panic!("no GPU: {e}"));
    // slots of an odd word count (as an expert of 2.04 MB is not a round size), 6 of them in one buffer
    let (slots, words) = (6usize, 131_075usize);
    let base: Vec<u32> = (0..slots * words).map(|i| i as u32).collect();
    dirty_staging(&gpu, slots * words * 4);
    let h = gpu.upload_u32(base.clone());
    let mut want = base;
    for (j, &s) in [4usize, 1].iter().enumerate() {
        let slot = vec![0x8000_0000u32 + j as u32; words];
        gpu.write_u32_owned(&h.clone().offset_start((s * words * 4) as u64), slot.clone());
        want[s * words..(s + 1) * words].copy_from_slice(&slot);
    }
    let got = gpu.read_u32(&h, slots * words).expect("read");
    let bad = got.iter().zip(&want).filter(|(g, w)| g != w).count();
    if bad > 0 {
        let first = got.iter().zip(&want).position(|(g, w)| g != w).unwrap();
        eprintln!("{bad} of {} words differ, the first in slot {} word {}: card {:#x} want {:#x}", slots * words, first / words, first % words, got[first], want[first]);
    }
    assert_eq!(bad, 0, "a one-slot write changed words outside its slot");
}

#[test]
fn a_write_of_an_unaligned_length_keeps_its_bytes() {
    // 6 bytes into a 16-byte handle: the copy is rounded up to 4 bytes, never to the handle
    let gpu = Gpu::open().unwrap_or_else(|e| panic!("no GPU: {e}"));
    dirty_staging(&gpu, 4096);
    let h = gpu.upload_u32(vec![0x1111_1111, 0x2222_2222, 0x3333_3333, 0x4444_4444]);
    gpu.client.write(&h, cubecl::bytes::Bytes::from_elems(vec![0xaau8, 0xbb, 0xcc, 0xdd, 0xee, 0xff]));
    let got = gpu.read_u32(&h, 4).expect("read");
    assert_eq!(got[0], 0xddcc_bbaa, "the first word");
    assert_eq!(got[1] & 0xffff, 0xffee, "the two bytes of the second word");
    assert_eq!(&got[2..], &[0x3333_3333, 0x4444_4444], "the words behind the write");
}

//! A read brings back what was asked for, not the whole buffer behind it. Needs a card (`LB_CUDA_DEVICE` or `LB_WGPU_DEVICE`).
use lb_q4_gpu::{store::first_bytes, Gpu};

#[test]
fn a_row_of_a_large_buffer() {
    if std::env::var_os("LB_WGPU_DEVICE").is_none() && std::env::var_os("LB_CUDA_DEVICE").is_none() {
        eprintln!("skipped: no device named (set LB_WGPU_DEVICE or LB_CUDA_DEVICE)");
        return;
    }
    let gpu = Gpu::open().unwrap_or_else(|e| panic!("no GPU: {e}"));
    let v: Vec<f32> = (0..4096).map(|i| i as f32).collect();
    let h = gpu.upload_f32(&v);
    let row = h.clone().offset_start(1024 * 4);
    assert_eq!(first_bytes(row.clone(), 100 * 4).size_in_used(), 400);
    assert_eq!(first_bytes(row.clone(), 6).size_in_used(), 8, "whole words");
    assert_eq!(first_bytes(row.clone(), 1 << 20).size_in_used(), 3072 * 4, "never more than there is");
    assert_eq!(gpu.read_all(vec![(row.clone(), 100), (h.clone(), 4096)]).unwrap(), [v[1024..1124].to_vec(), v.clone()]);
    let words: Vec<u32> = v[1024..1034].iter().map(|x| x.to_bits()).collect();
    assert_eq!(gpu.read_u32(&row, 10).unwrap(), words);
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    assert_eq!(gpu.read_finish(gpu.read_begin(vec![(row.clone(), 40)])).unwrap().remove(0), bytes);
    assert_eq!(gpu.read_raw(vec![(row, 40)]).unwrap().remove(0), bytes);
}

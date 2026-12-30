//! The tower's matrix products on a card, as a Burn backend extension. Burn's own routines were slow here on an MI25: of a picture of 2,072
//! tokens the scores (rows of 128 values against 8,140 rows) took 47 of 74 s with the fixed choice, and with Burn's tuning on they took 7 s but
//! the feed-forward 18 instead of 8.
//!
//! The kernel is the tiled one of `lb-q4-gpu/src/qgemm.rs` for plain numbers: a cube owns 64 x 64 results, each of its 256 units a square of
//! 4 x 4; 32 columns of both sides are staged in shared memory a step, so a value is read from the card's memory once per 64 results.

use burn::backend::tensor::FloatTensor;
use burn::backend::{backend_extension, Backend, Cube, Dispatch};
use burn::tensor::{DType, Shape, Tensor};
use burn_cubecl::kernel::into_contiguous;
use burn_cubecl::ops::numeric::empty_device_contiguous_dtype;
use burn_cubecl::tensor::CubeTensor;
use cubecl::prelude::*;

/// results on a side of a cube
pub const TILE: usize = 64;
const LD: usize = 33;

#[backend_extension(Cube)]
pub trait CardOps: Backend {
    /// `out[b, i, r] = sum_c x[b, i, c] w[b, r, c]`: `w` has a row for every result, as weights lie in a file. `x` f32, `w` f32 or f16.
    fn row_products(x: FloatTensor<Self>, w: FloatTensor<Self>) -> FloatTensor<Self>;
}

/// `dims` = `[rows of x, rows of w, columns]`; grid = (tiles of w, tiles of x, batches), 256 units a cube.
#[cube(launch)]
fn row_products_kernel<W: Float>(x: &[f32], w: &[W], dims: &[u32], out: &mut [f32]) {
    let m = dims[0] as usize;
    let rows = dims[1] as usize;
    let cols = dims[2] as usize;
    let b = CUBE_POS_Z as usize;
    let r0 = CUBE_POS_X as usize * 64usize;
    let i0 = CUBE_POS_Y as usize * 64usize;
    let (xb, wb) = (b * m * cols, b * rows * cols);
    let u = UNIT_POS as usize;
    let (ti, tr) = (u / 16usize, u % 16usize);
    let (line, part) = (u / 4usize, u % 4usize);
    let mut xs = Shared::<[f32]>::new_slice(64usize * LD);
    let mut ws = Shared::<[f32]>::new_slice(64usize * LD);
    let mut acc = Array::<f32>::new(16usize);
    #[unroll]
    for i in 0..16usize {
        acc[i] = 0.0f32;
    }
    let (has_x, has_w) = (i0 + line < m, r0 + line < rows);
    let (xl, wl) = (xb + (i0 + line) * cols, wb + (r0 + line) * cols);
    let mut c0 = 0usize;
    while c0 < cols {
        #[unroll]
        for j in 0..8usize {
            let c = c0 + part * 8usize + j;
            let mut a = 0.0f32;
            let mut v = 0.0f32;
            if c < cols {
                if has_x {
                    a = x[xl + c];
                }
                if has_w {
                    v = f32::cast_from(w[wl + c]);
                }
            }
            xs[line * LD + part * 8usize + j] = a;
            ws[line * LD + part * 8usize + j] = v;
        }
        sync_cube();
        for k in 0..32usize {
            let mut a = Array::<f32>::new(4usize);
            #[unroll]
            for i in 0..4usize {
                a[i] = xs[(ti * 4usize + i) * LD + k];
            }
            #[unroll]
            for j in 0..4usize {
                let v = ws[(tr * 4usize + j) * LD + k];
                #[unroll]
                for i in 0..4usize {
                    acc[i * 4usize + j] += a[i] * v;
                }
            }
        }
        sync_cube();
        c0 += 32usize;
    }
    #[unroll]
    for i in 0..4usize {
        let at = i0 + ti * 4usize + i;
        if at < m {
            #[unroll]
            for j in 0..4usize {
                let r = r0 + tr * 4usize + j;
                if r < rows {
                    out[(b * m + at) * rows + r] = acc[i * 4usize + j];
                }
            }
        }
    }
}

impl CardOps for Cube {
    fn row_products(x: CubeTensor, w: CubeTensor) -> CubeTensor {
        let (x, w) = (into_contiguous(x), into_contiguous(w));
        let dims = |t: &CubeTensor| {
            let s = t.meta.shape();
            assert_eq!(s.num_dims(), 3, "batches of matrices");
            [s[0], s[1], s[2]]
        };
        let ([b, m, cols], [wb, rows, wc]) = (dims(&x), dims(&w));
        assert_eq!((b, cols), (wb, wc), "matrices that fit");
        assert_eq!(x.dtype, DType::F32, "the left side is f32");
        let out = empty_device_contiguous_dtype(x.client.clone(), x.device.clone(), Shape::new([b, m, rows]), DType::F32);
        let p = x.client.create_from_slice(u32::as_bytes(&[m as u32, rows as u32, cols as u32]));
        let grid = CubeCount::Static(rows.div_ceil(TILE) as u32, m.div_ceil(TILE) as u32, b as u32);
        // SAFETY: the handles hold as many numbers as is said here (contiguous tensors of these shapes)
        unsafe {
            let (xa, wa) = (BufferArg::from_raw_parts(x.handle.clone(), b * m * cols), BufferArg::from_raw_parts(w.handle.clone(), b * rows * cols));
            let (pa, oa) = (BufferArg::from_raw_parts(p, 3), BufferArg::from_raw_parts(out.handle.clone(), b * m * rows));
            match w.dtype {
                DType::F16 => row_products_kernel::launch::<half::f16>(&x.client, grid, CubeDim::new_1d(256), xa, wa, pa, oa),
                DType::F32 => row_products_kernel::launch::<f32>(&x.client, grid, CubeDim::new_1d(256), xa, wa, pa, oa),
                t => panic!("weights of type {t:?}"),
            }
        }
        out
    }
}

pub fn row_products(x: Tensor<3>, w: Tensor<3>) -> Tensor<3> {
    Tensor::from_dispatch(Dispatch::row_products(x.into_dispatch(), w.into_dispatch()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::TensorData;

    /// On the card LB_VISION_WGPU_DEVICE (or LB_VISION_CUDA_DEVICE) names; without one the test says so and ends. Sizes that fill tiles and
    /// sizes that do not.
    #[test]
    fn the_products_are_those_of_plain_sums() {
        let mut dev = None;
        #[cfg(feature = "vulkan")]
        if let Ok(spec) = std::env::var("LB_VISION_WGPU_DEVICE") {
            dev = Some(crate::vulkan_card(&spec).unwrap());
        }
        #[cfg(feature = "cuda")]
        if let Some(n) = std::env::var("LB_VISION_CUDA_DEVICE").ok().and_then(|v| v.parse::<usize>().ok()) {
            dev = Some(burn::tensor::Device::cuda(n));
        }
        let Some(dev) = dev else { return eprintln!("no card named, not run") };
        let mut r = 7u64;
        let mut num = || {
            r = r.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            half::f16::from_f32((r >> 40) as f32 / (1u64 << 23) as f32 - 1.0)
        };
        for (b, m, rows, cols) in [(1, 64, 64, 32), (1, 1, 1, 1), (3, 67, 70, 45), (2, 130, 5, 300), (16, 65, 129, 128)] {
            let x: Vec<f32> = (0..b * m * cols).map(|_| num().to_f32()).collect();
            let w: Vec<half::f16> = (0..b * rows * cols).map(|_| num()).collect();
            let xt = Tensor::<3>::from_data(TensorData::new(x.clone(), [b, m, cols]), (&dev, DType::F32));
            for half in [true, false] {
                let wt = if half {
                    Tensor::<3>::from_data(TensorData::new(w.clone(), [b, rows, cols]), (&dev, DType::F16))
                } else {
                    Tensor::<3>::from_data(TensorData::new(w.iter().map(|v| v.to_f32()).collect::<Vec<_>>(), [b, rows, cols]), (&dev, DType::F32))
                };
                let got = row_products(xt.clone(), wt).into_data().try_to_vec::<f32>().unwrap();
                assert_eq!(got.len(), b * m * rows);
                for (at, g) in got.iter().enumerate() {
                    let (bi, i, q) = (at / (m * rows), at / rows % m, at % rows);
                    let want: f64 = (0..cols).map(|c| x[(bi * m + i) * cols + c] as f64 * w[(bi * rows + q) * cols + c].to_f64()).sum();
                    assert!((*g as f64 - want).abs() < 2e-6 * (cols as f64), "{b} {m} {rows} {cols} half {half} at {bi} {i} {q}: {g} {want}");
                }
            }
        }
    }
}

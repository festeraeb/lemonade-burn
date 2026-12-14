//! Burn layers on an Intel Movidius stick (NCS1).
//!
//! The stick is not a general tensor device: it runs a short list of fixed stages with the weights built into the
//! graph, in half precision. So it is not a Burn backend; it is a place to send whole LAYERS. Tensors come from and
//! go back to any Burn device (`x` decides which), everything else of a network stays where it was.
//!
//! The weights become part of the graph, and a new graph needs a reset and re-boot of the stick (about 2 s). Use it
//! for one layer called many times, or for a whole compiled network (`run_graph`), not for a chain of single layers.

use std::sync::Mutex;

use anyhow::{ensure, Result};
use burn::tensor::{Tensor, TensorData};
pub use movidius_rust::stick::CallInfo;
use movidius_rust::remote::Remote;
use movidius_rust::stick::{Compute, Stick};

/// Largest odd kernel the stick's convolution is checked for.
pub const MAX_KERNEL: usize = 11;

pub struct Myriad(Mutex<Box<dyn Compute + Send>>);

fn vec<const D: usize>(t: Tensor<D>) -> Result<Vec<f32>> {
    let d = t.try_into_data().map_err(|e| anyhow::anyhow!("read tensor: {e:?}"))?;
    Ok(d.iter::<f32>().collect())
}

impl Myriad {
    /// The stick, wherever it is: through the service `MOVIDIUS_URL` names, else the service on this machine (which passes work on to
    /// the node that has the stick), else a stick in this machine that no service holds. It boots on the first call.
    pub fn open() -> Result<Self> {
        match Remote::find() {
            Ok(r) => Ok(Self(Mutex::new(Box::new(r)))),
            Err(e) if std::env::var_os("MOVIDIUS_URL").is_some() => Err(e),
            Err(e) => Ok(Self(Mutex::new(Box::new(Stick::open().map_err(|s| anyhow::anyhow!("no stick: {e:#}; and here: {s:#}"))?)))),
        }
    }

    /// Through the service at `host:port`.
    pub fn open_at(addr: &str) -> Result<Self> {
        Ok(Self(Mutex::new(Box::new(Remote::open(addr)?))))
    }

    fn stick(&self) -> std::sync::MutexGuard<'_, Box<dyn Compute + Send>> {
        // A panic elsewhere cannot leave the stick half used: every call checks and reloads what it needs.
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// `x[m, k] . w[k, n] + b[n]`
    pub fn linear(&self, x: Tensor<2>, w: Tensor<2>, b: Option<Tensor<1>>) -> Result<Tensor<2>> {
        let ([m, k], [wk, n], dev) = (x.dims(), w.dims(), x.device());
        ensure!(k == wk, "linear: input has {k} columns, the weights {wk} rows");
        let b = b.map(vec).transpose()?;
        let y = self.stick().matmul(m, k, n, &vec(x)?, &vec(w)?, b.as_deref(), false)?;
        Ok(Tensor::from_data(TensorData::new(y, [m, n]), &dev))
    }

    /// Burn's `conv2d` with stride 1 and padding K/2: `x[batch, c_in, h, w]`, `w[c_out, c_in, k, k]`, `b[c_out]`.
    pub fn conv2d_same(&self, x: Tensor<4>, w: Tensor<4>, b: Option<Tensor<1>>) -> Result<Tensor<4>> {
        let ([batch, ci, h, wd], [co, wci, k, k2], dev) = (x.dims(), w.dims(), x.device());
        ensure!(ci == wci, "conv2d: input has {ci} channels, the weights {wci}");
        ensure!(k == k2 && k % 2 == 1 && k <= MAX_KERNEL, "conv2d: kernel {k} x {k2}; the stick takes odd square ones up to {MAX_KERNEL}");
        // Burn: channels first. Stick: channels last, weights [ky][kx][c_in][c_out].
        let xs = vec(x.permute([0, 2, 3, 1]))?;
        let ws = vec(w.permute([2, 3, 1, 0]))?;
        let b = b.map(vec).transpose()?;
        let mut out = Vec::with_capacity(batch * h * wd * co);
        let mut s = self.stick();
        for one in xs.chunks_exact(h * wd * ci) {
            out.extend(s.conv2d(h, wd, ci, co, k, one, &ws, b.as_deref())?);
        }
        Ok(Tensor::<4>::from_data(TensorData::new(out, [batch, h, wd, co]), &dev).permute([0, 3, 1, 2]))
    }

    /// Time and temperature of the last call on the stick.
    pub fn last(&self) -> CallInfo {
        self.stick().last()
    }
}

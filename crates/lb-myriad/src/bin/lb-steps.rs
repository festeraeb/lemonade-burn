//! `lb-steps`: how long single steps of a network take on each unit of this machine: processor, cards, stick.
//!
//! The planner's figures. A time is the whole call as a caller sees it: the input goes to the unit, the step runs,
//! the result comes back; the weights stay on the unit. Every unit gets the same numbers, and its answer is compared
//! with the processor's: a unit that answers wrong has no time. Steps are small on purpose, so the stick can take part.
//!
//! CUDA counts the fastest card first, not the first slot: name the card with `CUDA_VISIBLE_DEVICES=GPU-...` and ask
//! for `cuda:0`. Measure on a quiet machine; `load` in each row is the processor load at the start.
use anyhow::{ensure, Result};
use burn::tensor::{module::conv2d, ops::ConvOptions, Device, Distribution, Tensor, TensorData};
use clap::Parser;
use lb_myriad::Myriad;
use serde_json::{json, Value};
use std::time::Instant;

#[derive(Parser)]
struct Args {
    /// Timed calls of each step; the middle one counts
    #[arg(long, default_value_t = 15)]
    calls: usize,
    /// Units to measure: cpu, vulkan:N, cuda:N, stick
    #[arg(long, value_delimiter = ',', default_value = "cpu")]
    units: Vec<String>,
}

enum Unit {
    Burn(Device),
    Stick(Myriad),
}

/// A step: its name, and the input and weights as plain numbers.
enum Step {
    /// x[m, k] . w[k, n]
    Linear { m: usize, k: usize, n: usize },
    /// one picture, c_in -> c_out, kernel k, h x w
    Conv { ci: usize, co: usize, k: usize, h: usize, w: usize },
}

impl Step {
    fn name(&self) -> String {
        match self {
            Self::Linear { m, k, n } => format!("linear {m}x{k} to {n}"),
            Self::Conv { ci, co, k, h, w } => format!("conv {k}x{k}, {ci} to {co}, {h}x{w}"),
        }
    }
    fn shapes(&self) -> (Vec<usize>, Vec<usize>) {
        match *self {
            Self::Linear { m, k, n } => (vec![m, k], vec![k, n]),
            Self::Conv { ci, co, k, h, w } => (vec![1, ci, h, w], vec![co, ci, k, k]),
        }
    }
}

fn numbers(n: usize, dev: &Device) -> Result<Vec<f32>> {
    let t = Tensor::<1>::random([n], Distribution::Uniform(-1.0, 1.0), dev);
    Ok(t.try_into_data().map_err(|e| anyhow::anyhow!("{e:?}"))?.iter::<f32>().collect())
}

fn read<const D: usize>(t: Tensor<D>) -> Result<Vec<f32>> {
    Ok(t.try_into_data().map_err(|e| anyhow::anyhow!("{e:?}"))?.iter::<f32>().collect())
}

/// Runs one step `calls` times on a unit: the last answer, and the time of every call in ms.
fn run(unit: &Unit, step: &Step, x: &[f32], w: &[f32], calls: usize) -> Result<(Vec<f32>, Vec<f64>)> {
    let (xs, ws) = step.shapes();
    let host = Device::flex();
    let dev = match unit { Unit::Burn(d) => d, Unit::Stick(_) => &host };
    let (mut out, mut ms) = (vec![], vec![]);
    macro_rules! timed {
        ($d:literal, $call:expr) => {{
            let wt = Tensor::<$d>::from_data(TensorData::new(w.to_vec(), ws.clone()), dev);
            for _ in 0..calls {
                let t = Instant::now();
                let xt = Tensor::<$d>::from_data(TensorData::new(x.to_vec(), xs.clone()), dev);
                out = read($call(xt, wt.clone())?)?;
                ms.push(t.elapsed().as_secs_f64() * 1e3);
            }
        }};
    }
    match step {
        Step::Linear { .. } => timed!(2, |a: Tensor<2>, b: Tensor<2>| match unit {
            Unit::Burn(_) => anyhow::Ok(a.matmul(b)),
            Unit::Stick(s) => s.linear(a, b, None),
        }),
        Step::Conv { k, .. } => timed!(4, |a: Tensor<4>, b: Tensor<4>| match unit {
            Unit::Burn(_) => anyhow::Ok(conv2d(a, b, None, ConvOptions::new([1, 1], [k / 2, k / 2], [1, 1], 1))),
            Unit::Stick(s) => s.conv2d_same(a, b, None),
        }),
    }
    Ok((out, ms))
}

fn open(name: &str) -> Result<Unit> {
    let n = |s: &str| s.parse::<usize>().map_err(|e| anyhow::anyhow!("unit {name}: {e}"));
    Ok(match name.split_once(':') {
        None if name == "cpu" => Unit::Burn(Device::flex()),
        None if name == "stick" => Unit::Stick(Myriad::open()?),
        #[cfg(feature = "vulkan")]
        Some(("vulkan", i)) => Unit::Burn(Device::vulkan(burn::tensor::DeviceKind::DiscreteGpu(n(i)?))),
        #[cfg(feature = "cuda")]
        Some(("cuda", i)) => Unit::Burn(Device::cuda(n(i)?)),
        Some((_, i)) => anyhow::bail!("unit {name}: this build cannot reach unit {}", n(i)?),
        _ => anyhow::bail!("unit {name} is not known: cpu, vulkan:N, cuda:N, stick"),
    })
}

fn main() -> Result<()> {
    let a = Args::parse();
    ensure!(a.calls > 0, "--calls must be at least 1");
    let cpu = Unit::Burn(Device::flex());
    Device::flex().seed(7);
    let steps = [
        Step::Linear { m: 64, k: 256, n: 128 },
        Step::Linear { m: 1024, k: 1024, n: 1024 },
        Step::Conv { ci: 3, co: 16, k: 3, h: 48, w: 64 },
        Step::Conv { ci: 16, co: 24, k: 5, h: 48, w: 64 },
        Step::Conv { ci: 16, co: 32, k: 3, h: 224, w: 224 },
    ];
    let mut cases = vec![];
    for s in &steps {
        let (xs, ws) = s.shapes();
        let (x, w) = (numbers(xs.iter().product(), &Device::flex())?, numbers(ws.iter().product(), &Device::flex())?);
        let right = run(&cpu, s, &x, &w, 1)?.0;
        cases.push((s, x, w, right));
    }
    let load = std::fs::read_to_string("/proc/loadavg").ok().and_then(|l| l.split(' ').next()?.parse::<f64>().ok());
    let mut rows: Vec<Value> = vec![];
    for name in &a.units {
        let unit = match open(name) {
            Ok(u) => u,
            Err(e) => { rows.push(json!({"unit": name, "error": format!("{e:#}")})); continue }
        };
        for (s, x, w, right) in &cases {
            // Two calls first: a card compiles its program, a stick loads its graph.
            // A driver that has no memory left panics inside Burn: that is one row with an error, not the end of the list.
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(&unit, s, x, w, a.calls + 2)))
                .unwrap_or_else(|_| Err(anyhow::anyhow!("the unit gave up (see the lines above)")));
            rows.push(match r {
                Err(e) => json!({"unit": name, "step": s.name(), "error": format!("{e:#}")}),
                Ok((out, ms)) => {
                    let top = right.iter().fold(0f32, |m, v| m.max(v.abs()));
                    let off = out.iter().zip(right).fold(0f32, |m, (p, q)| m.max((p - q).abs()));
                    let mut t = ms[2..].to_vec();
                    t.sort_by(f64::total_cmp);
                    let ok = out.len() == right.len() && off <= 0.02 * top;
                    json!({"unit": name, "step": s.name(), "ok": ok, "ms": if ok { json!(t[t.len() / 2]) } else { Value::Null },
                        "first_ms": ms[0], "off": off / top, "load": load})
                }
            });
        }
    }
    println!("{}", serde_json::to_string_pretty(&rows)?);
    Ok(())
}

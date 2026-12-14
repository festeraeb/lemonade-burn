//! The same Burn layers on the stick and on the CPU (Burn's flex backend), and the difference.
use anyhow::{ensure, Result};
use burn::tensor::{activation::relu, module::conv2d, ops::ConvOptions, Device, Distribution, Tensor};
use clap::Parser;
use lb_myriad::Myriad;

#[derive(Parser)]
struct Args {
    /// Calls of each layer after the first (timing)
    #[arg(long, default_value_t = 20)]
    calls: usize,
}

fn differ<const D: usize>(a: Tensor<D>, b: Tensor<D>) -> (f32, f32) {
    let v = |t: Tensor<D>| t.into_data().iter::<f32>().collect::<Vec<_>>();
    let (a, b) = (v(a), v(b));
    (a.iter().zip(&b).fold(0f32, |m, (x, y)| m.max((x - y).abs())), b.iter().fold(0f32, |m, x| m.max(x.abs())))
}

fn main() -> Result<()> {
    let args = Args::parse();
    let dev = Device::flex();
    dev.seed(7);
    let rnd = Distribution::Uniform(-1.0, 1.0);
    let stick = Myriad::open()?;
    let mut bad = 0;
    let mut say = |name: &str, (d, top): (f32, f32)| {
        let ok = d <= 0.02 * top;
        bad += usize::from(!ok);
        let i = stick.last();
        println!("{} {name}: largest difference {d:.4} of {top:.2}; stick {:.2} ms, call {:.2} ms", if ok { "ok  " } else { "FAIL" }, i.device_ms, i.wall_ms);
    };

    let (x, w, b) = (Tensor::<2>::random([64, 256], rnd, &dev), Tensor::<2>::random([256, 128], rnd, &dev), Tensor::<1>::random([128], rnd, &dev));
    let cpu = x.clone().matmul(w.clone()) + b.clone().unsqueeze::<2>();
    say("linear 64 x 256 -> 128", differ(stick.linear(x, w, Some(b))?, cpu));

    for (ci, co, k) in [(3, 16, 3), (16, 24, 5), (4, 6, 1)] {
        let (x, w, b) = (Tensor::<4>::random([2, ci, 48, 64], rnd, &dev), Tensor::<4>::random([co, ci, k, k], rnd, &dev), Tensor::<1>::random([co], rnd, &dev));
        let cpu = conv2d(x.clone(), w.clone(), Some(b.clone()), ConvOptions::new([1, 1], [k / 2, k / 2], [1, 1], 1));
        say(&format!("conv2d batch 2, {ci} -> {co}, {k} x {k}, 48 x 64"), differ(stick.conv2d_same(x, w, Some(b))?, cpu));
    }

    // A small network with one layer on the stick and the rest on the CPU, called again and again.
    let (w1, w2) = (Tensor::<4>::random([16, 3, 3, 3], rnd, &dev), Tensor::<2>::random([16, 10], rnd, &dev));
    let net = |x: Tensor<4>, on_stick: bool| -> Result<Tensor<2>> {
        let h = if on_stick { stick.conv2d_same(x, w1.clone(), None)? } else { conv2d(x, w1.clone(), None, ConvOptions::new([1, 1], [1, 1], [1, 1], 1)) };
        let h: Tensor<2> = relu(h).mean_dim(3).mean_dim(2).flatten::<2>(1, 3);
        Ok(h.matmul(w2.clone()))
    };
    let x = Tensor::<4>::random([1, 3, 64, 64], rnd, &dev);
    net(x.clone(), true)?;
    let t = std::time::Instant::now();
    for _ in 0..args.calls.max(1) {
        let x = Tensor::<4>::random([1, 3, 64, 64], rnd, &dev);
        let (a, b) = (net(x.clone(), true)?, net(x, false)?);
        let (d, top) = differ(a, b);
        ensure!(d <= 0.02 * top, "network: {d} of {top}");
    }
    say("network, conv on the stick, rest on the CPU", differ(net(x.clone(), true)?, net(x, false)?));
    println!("     {} more calls agreed, {:.1} ms each with both paths", args.calls.max(1), t.elapsed().as_secs_f64() * 1e3 / args.calls.max(1) as f64);
    ensure!(bad == 0, "{bad} layer(s) wrong");
    Ok(())
}

//! What a trip leaves for the host: `nanochonk_ops::tell` and `seal` into a buffer the host watches (`bar::Mail`), and inputs the host wrote
//! straight into the card's memory. A card the processor cannot reach whole has neither: the test then says so and passes.
//! `LB_WGPU_DEVICE=discrete:1 cargo test --release --features vulkan -p lb-q4-gpu --test nanochonk_tell -- --nocapture`.
use lb_q4_gpu::nanochonk_ops::{relu_sqr, seal, tell};
use lb_q4_gpu::{bar, Gpu};

#[test]
fn what_a_trip_leaves_is_there_when_the_seal_is() {
    bar::prefer_direct();
    let gpu = Gpu::open().expect("device");
    // sizes of a `nemochonk` trip: 3 parts, updates, products, router
    let (parts, stride, runs) = (3usize, 9216 + 18528 + 1280, [(0usize, 9216usize), (9216 + 18528, 1280), (9216, 4608)]);
    let n = parts * stride;
    let (Some(sent), Some(mail)) = (gpu.host_buf(n), gpu.mail(n + 1000)) else {
        return println!("this card's memory is not reached from the processor: nothing to test");
    };
    let mut s = 1u32;
    for round in 0..200 {
        let v: Vec<f32> = (0..n)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                (s >> 8) as f32 / 65536.0 - 100.0
            })
            .collect();
        // SAFETY: the launches of the round before have ended (their seal was seen)
        unsafe { sent.write(0, &v) };
        let used = 1 + round % parts;
        // a launch that changes what the host wrote, so that the copy has something to wait for
        relu_sqr(&gpu, &sent.h, n, 0, n, 0.0);
        // no products in every other round
        let r = if round % 2 == 0 { runs } else { [runs[0], runs[1], (9216, 0)] };
        tell(&gpu, &sent.h, n, stride, used, r, &mail, 0);
        tell(&gpu, &sent.h, n, 0, 1, [(5, 990), (0, 0), (0, 0)], &mail, n);
        seal(&gpu, &mail);
        gpu.submit_now();
        mail.wait().expect("the card answers");
        // SAFETY: after the seal, before the next launches
        let got = unsafe { mail.f32s(0, n + 1000) };
        let want = |i: usize| v[i].max(0.0) * v[i].max(0.0);
        for k in 0..used {
            for (at, len) in r {
                for i in at..at + len {
                    let i = k * stride + i;
                    assert_eq!(got[i], want(i), "round {round}, part {k}, element {i}");
                }
            }
        }
        (5..995).for_each(|i| assert_eq!(got[n + i], want(i), "round {round}, the second copy, element {i}"));
    }
}

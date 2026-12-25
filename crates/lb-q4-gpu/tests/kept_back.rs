//! Launches that are kept back (`Gpu::hold` .. `Gpu::go`) and the buffer the CPU looks at while the card works (`bar::Mail`).
//! Run on the card chosen by LB_WGPU_DEVICE, with card memory the CPU can reach. A card without such memory passes: there is nothing to test.
use lb_q4_gpu::{bar, Gpu};
use std::time::Duration;

fn open() -> Gpu {
    bar::prefer_direct();
    Gpu::open().unwrap_or_else(|e| panic!("no GPU: {e}"))
}

#[test]
fn nothing_runs_before_go_and_everything_after_it_in_order() {
    let gpu = open();
    let (n, k) = (2048usize, 8usize);
    let Some(mail) = gpu.mail(n + 4 * k) else { return };
    let routes = gpu.upload_u32((0..2 * k as u32).collect());
    let pos = gpu.upload_u32((100..100 + 2 * k as u32).collect());
    let x = gpu.upload_f32(&vec![0f32; n]);
    gpu.sync().expect("sync");
    for round in 0..300u32 {
        let first: Vec<f32> = (0..n).map(|i| (round * 7 + i as u32) as f32).collect();
        let second: Vec<f32> = (0..n).map(|i| -((round * 3 + i as u32) as f32)).collect();
        gpu.hold();
        // two writes to one buffer and a launch behind each: a write that ran ahead of what is kept back would show in the first
        gpu.write_f32(&x, &first);
        gpu.qw_tell(&x, &routes, &pos, &mail, n, k);
        gpu.write_f32(&x, &second);
        if round % 2 == 0 {
            gpu.ready();
        }
        if round < 5 {
            std::thread::sleep(Duration::from_millis(5));
            assert_eq!(mail.read(mail.seal(), 1), [0], "round {round}: the launch ran before it was let go");
        }
        gpu.go();
        mail.wait().expect("the first");
        let got = mail.read(0, n + 4 * k);
        assert!(got[..n].iter().zip(&first).all(|(g, w)| *g == w.to_bits()), "round {round}: {:?} for {:?}", f32::from_bits(got[0]), first[0]);
        assert!(got[n..n + 2 * k].iter().enumerate().all(|(i, &g)| g == i as u32) && got[n + 2 * k..].iter().enumerate().all(|(i, &g)| g == 100 + i as u32), "round {round}");
        gpu.qw_tell(&x, &routes, &pos, &mail, n, k);
        gpu.submit_now();
        mail.wait().expect("the second");
        assert!(mail.read(0, n).iter().zip(&second).all(|(g, w)| *g == w.to_bits()), "round {round}: the second write");
    }
}

#[test]
fn a_sync_lets_go_what_was_kept_back() {
    let gpu = open();
    let Some(mail) = gpu.mail(64 + 32) else { return };
    let (x, ids) = (gpu.upload_f32(&[1f32; 64]), gpu.upload_u32(vec![3u32; 16]));
    gpu.hold();
    gpu.qw_tell(&x, &ids, &ids, &mail, 64, 8);
    gpu.sync().expect("sync");
    assert_eq!(mail.read(mail.seal(), 1), [1]);
    assert_eq!(mail.read(0, 64), vec![1f32.to_bits(); 64]);
}

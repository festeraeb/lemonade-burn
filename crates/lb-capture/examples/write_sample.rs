//! Write one small capture file, for checking that other programs can read the format:
//! `cargo run -p lb-capture --example write_sample -- <dir>` prints the file's path.

use lb_capture::{Hub, Positions, Scope, Spec, Tap};

fn main() {
    let dir = std::env::args().nth(1).expect("usage: write_sample <dir>");
    let hub = Hub::new(Some(dir.into()), 1 << 20, "sample-model", "sample-arch");
    let spec = Spec { layers: vec![1, 3], taps: vec![Tap::LOut, Tap::MoeTopk, Tap::MoeWeights], positions: Positions::All, scope: Scope::All, tag: Some("sample".into()) };
    hub.arm(spec, 2, 0, None).unwrap();
    for layer in [1u32, 3] {
        let rows: Vec<f32> = (0..3 * 4).map(|i| layer as f32 + i as f32 * 0.25).collect();
        hub.put(layer, Tap::LOut, 0, 4, &rows);
        for pos in 0..3u32 {
            hub.routes(layer, pos, &[pos, pos + layer], &[0.75, 0.25]);
        }
    }
    let w = hub.finish(&[11, 12], &[13]).unwrap().unwrap();
    println!("{}", w.path.display());
}

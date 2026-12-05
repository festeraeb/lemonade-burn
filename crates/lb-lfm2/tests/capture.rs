//! Value captures on the synthetic model, host path: what the hub writes is, bit for bit, what
//! the older in-memory capture (`CapturedLayer`) holds, the taps add up to the residual stream,
//! and arming a capture does not change a single logit.

use burn::tensor::Device;
use lb_capture::st::{self, Data, Tensor};
use lb_capture::{Hub, Positions, Scope, Spec, Tap};
use lb_expert_host::testgguf;
use lb_lfm2::Lfm2;
use std::path::PathBuf;
use std::sync::Arc;

const PROMPT: [u32; 9] = [1, 17, 40, 3, 88, 21, 60, 5, 33];
const STEPS: usize = 6;

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn logits_bits(t: burn::tensor::Tensor<2>) -> Vec<u32> {
    bits(&t.into_data().try_to_vec::<f32>().unwrap())
}

fn step_token(step: usize) -> u32 {
    (7 + 13 * step as u32) % 96
}

/// Prefill over the prompt, then `STEPS` teacher-forced tokens; every pass's logits as bits.
fn run(model: &Lfm2) -> Vec<Vec<u32>> {
    let mut cache = model.new_cache();
    let mut all = vec![logits_bits(model.forward(&PROMPT, &mut cache, true))];
    for step in 0..STEPS {
        all.push(logits_bits(model.forward(&[step_token(step)], &mut cache, false)));
    }
    all
}

fn cap_dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("lb-lfm2-capture-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    d
}

fn model_with_hub(tag: &str) -> (Lfm2, Arc<Hub>, PathBuf) {
    let path = testgguf::temp_model(&format!("lfm2-capture-{tag}"), 11).unwrap();
    let mut model = Lfm2::load(&path, &Device::default()).unwrap();
    let dir = cap_dir(tag);
    let hub = Arc::new(Hub::new(Some(dir.clone()), 1 << 24, "", ""));
    model.attach_hub(hub.clone());
    (model, hub, dir)
}

fn f32s<'a>(ts: &'a [Tensor], name: &str) -> (&'a [usize], &'a [f32]) {
    let t = ts.iter().find(|t| t.name == name).unwrap_or_else(|| panic!("no tensor {name}"));
    match &t.data {
        Data::F32(v) => (&t.shape, v),
        _ => panic!("{name} is not F32"),
    }
}

fn u32s<'a>(ts: &'a [Tensor], name: &str) -> (&'a [usize], &'a [u32]) {
    let t = ts.iter().find(|t| t.name == name).unwrap_or_else(|| panic!("no tensor {name}"));
    match &t.data {
        Data::U32(v) => (&t.shape, v),
        _ => panic!("{name} is not U32"),
    }
}

#[test]
fn hub_file_equals_the_in_memory_capture_and_changes_no_logit() {
    let (model, hub, dir) = model_with_hub("all");
    let plain = run(&model);
    let (n_layer, e) = (model.cfg().n_layer, model.cfg().n_embd);
    let n = PROMPT.len() + STEPS;
    assert_eq!(hub.shape().n_layer as usize, n_layer);

    let spec = Spec { layers: vec![], taps: Tap::ALL.into_iter().filter(|t| *t != Tap::MoeLogits).collect(), positions: Positions::All, scope: Scope::All, tag: None };
    hub.arm_request(spec, PROMPT.len() as u32, STEPS as u32).unwrap();
    model.set_capture(true);
    let armed = run(&model);
    let old = model.take_capture();
    model.set_capture(false);
    assert_eq!(armed, plain, "an armed capture changed the logits");

    let generated: Vec<u32> = (0..STEPS).map(step_token).collect();
    let w = hub.finish(&PROMPT, &generated).unwrap().unwrap();
    let (ts, meta) = st::read(&w.path).unwrap();
    assert_eq!(u32s(&ts, "token_ids").1.len(), n);
    assert_eq!(u32s(&ts, "positions").1, (0..n as u32).collect::<Vec<_>>());
    assert_eq!(meta.iter().find(|(k, _)| k == "derived").unwrap().1, "", "nothing is derived on the host path");
    assert_eq!(meta.iter().find(|(k, _)| k == "arch").unwrap().1, model.cfg().arch);

    let mut moe_layers = 0;
    for li in 0..n_layer {
        // the in-memory capture, passes concatenated in position order
        let mut x_mid = Vec::new();
        let mut x_out = Vec::new();
        let mut ids: Vec<u32> = Vec::new();
        let mut wts: Vec<f32> = Vec::new();
        for c in old.iter().filter(|c| c.layer == li) {
            assert_eq!(c.pos0 * e, x_mid.len());
            x_mid.extend_from_slice(&c.x_mid);
            x_out.extend_from_slice(&c.x_out);
            for r in &c.routes {
                ids.extend(r.experts.iter().map(|&x| x as u32));
                wts.extend_from_slice(&r.weights);
            }
        }
        let (shape, l_out) = f32s(&ts, &format!("l_out-{li}"));
        assert_eq!(shape, &[n, e]);
        assert_eq!(bits(l_out), bits(&x_out), "l_out-{li}");
        let (_, ffn_inp) = f32s(&ts, &format!("ffn_inp-{li}"));
        assert_eq!(bits(ffn_inp), bits(&x_mid), "ffn_inp-{li}");
        // the taps add up to the residual stream, in the same f32 additions the pass made
        let (_, ffn_out) = f32s(&ts, &format!("ffn_out-{li}"));
        let sum: Vec<f32> = ffn_inp.iter().zip(ffn_out).map(|(a, b)| a + b).collect();
        assert_eq!(bits(&sum), bits(l_out), "ffn_inp + ffn_out != l_out at layer {li}");
        if li > 0 {
            let (_, prev) = f32s(&ts, &format!("l_out-{}", li - 1));
            let (_, attn_out) = f32s(&ts, &format!("attn_out-{li}"));
            let sum: Vec<f32> = prev.iter().zip(attn_out).map(|(a, b)| a + b).collect();
            assert_eq!(bits(&sum), bits(ffn_inp), "l_out[{}] + attn_out != ffn_inp at layer {li}", li - 1);
        }
        if ids.is_empty() {
            assert!(ts.iter().all(|t| t.name != format!("ffn_moe_topk-{li}")), "a dense layer wrote routes");
        } else {
            moe_layers += 1;
            let k = model.cfg().n_expert_used;
            let (shape, got) = u32s(&ts, &format!("ffn_moe_topk-{li}"));
            assert_eq!(shape, &[n, k]);
            assert_eq!(got, ids.as_slice());
            assert_eq!(bits(f32s(&ts, &format!("ffn_moe_weights-{li}")).1), bits(&wts));
        }
    }
    assert!(moe_layers > 0, "the synthetic model has MoE layers");
    assert!(!hub.on());
    // with nothing armed the next request writes nothing
    let again = run(&model);
    assert_eq!(again, plain);
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn thinned_capture_of_the_generated_part() {
    let (model, hub, dir) = model_with_hub("thin");
    let (e, p) = (model.cfg().n_embd, PROMPT.len() as u32);
    let spec = Spec { layers: vec![2], taps: vec![Tap::LOut], positions: Positions::Every(2), scope: Scope::Generated, tag: Some("thin".into()) };
    hub.arm_request(spec.clone(), p, STEPS as u32).unwrap();
    model.set_capture(true);
    run(&model);
    let old = model.take_capture();
    model.set_capture(false);
    let generated: Vec<u32> = (0..STEPS).map(step_token).collect();
    let w = hub.finish(&PROMPT, &generated).unwrap().unwrap();
    let (ts, _) = st::read(&w.path).unwrap();
    let want_pos: Vec<u32> = (0..STEPS as u32).step_by(2).map(|i| p + i).collect();
    assert_eq!(u32s(&ts, "positions").1, want_pos.as_slice());
    let mut want = Vec::new();
    for &pos in &want_pos {
        let c = old.iter().find(|c| c.layer == 2 && c.pos0 == pos as usize).unwrap();
        want.extend_from_slice(&c.x_out);
    }
    let (shape, got) = f32s(&ts, "l_out-2");
    assert_eq!(shape, &[want_pos.len(), e]);
    assert_eq!(bits(got), bits(&want));
    assert_eq!(ts.len(), 3, "only token_ids, positions and the one tap");
    // a request the model cannot serve is refused before anything runs
    assert!(hub.arm_request(Spec { layers: vec![999], ..spec.clone() }, p, 1).unwrap_err().contains("does not exist"));
    assert!(!hub.on());
    let _ = std::fs::remove_dir_all(&dir);
}

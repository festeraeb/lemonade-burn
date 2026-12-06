//! qwen35-hidden <model.gguf> <ids-line.txt> <ref_hidden.bin> : per-layer comparison of intermediate tensors against llama.cpp's
//! graph callbacks (`ref_hidden`), to find the first layer/sub-layer where the decoders part.
//! `--capture DIR` (after the three arguments) also writes an `lb_capture` value-capture file of the same token ids into DIR
//! (every layer; l_out, ffn_inp, attn_out, ffn_out, ffn_moe_topk, ffn_moe_weights; all positions) and prints its path.
use anyhow::Result;
use std::collections::HashMap;
use std::io::Read;

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let g = lb_gguf::Gguf::open(std::path::Path::new(&a[1]))?;
    let m = lb_qwen35::Model::load(&g)?;
    let ids: Vec<u32> = std::fs::read_to_string(&a[2])?.split_whitespace().map(|t| t.parse().unwrap()).collect();
    // reference records
    let mut raw = Vec::new();
    std::fs::File::open(&a[3])?.read_to_end(&mut raw)?;
    let mut refs: HashMap<String, (usize, Vec<f32>)> = HashMap::new();
    let mut p = 0;
    while p < raw.len() {
        let e = raw[p..].iter().position(|&b| b == 0).unwrap();
        let name = String::from_utf8_lossy(&raw[p..p + e]).to_string();
        p += e + 1;
        let nt = i32::from_le_bytes(raw[p..p + 4].try_into()?) as usize;
        let ne = i32::from_le_bytes(raw[p + 4..p + 8].try_into()?) as usize;
        p += 8;
        let v: Vec<f32> = raw[p..p + nt * ne * 4].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        p += nt * ne * 4;
        refs.insert(name, (ne, v));
    }
    let capture_dir: Option<std::path::PathBuf> = match a.get(4).map(|s| s.as_str()) {
        Some("--capture") => Some(a.get(5).ok_or_else(|| anyhow::anyhow!("--capture needs a directory"))?.into()),
        Some(other) => anyhow::bail!("unknown argument {other:?}"),
        None => None,
    };
    let hub = match capture_dir {
        None => None,
        Some(dir) => {
        use lb_capture::{Hub, Positions, Scope, Shape, Spec, Tap};
        let c = &m.cfg;
        let hub = Hub::new(Some(dir), lb_capture::hub::DEFAULT_MAX_VALUES, &a[1], "qwen35moe");
        hub.set_model(&a[1], "qwen35moe", Shape { n_layer: c.n_layer as u32, n_embd: c.n_embd as u32, n_expert: c.n_expert as u32, top_k: c.n_used as u32 }, None);
        let spec = Spec {
            layers: vec![],
            taps: vec![Tap::LOut, Tap::FfnInp, Tap::AttnOut, Tap::FfnOut, Tap::MoeTopk, Tap::MoeWeights],
            positions: Positions::All,
            scope: Scope::All,
            tag: Some("qwen35-hidden".into()),
        };
        hub.arm_request(spec, ids.len() as u32, 0).map_err(|e| anyhow::anyhow!(e))?;
        Some(hub)
        }
    };
    let mut st = m.new_state();
    for (pos, &t) in ids.iter().enumerate() {
        let mut rows: Vec<(String, usize, f64, f64)> = Vec::new();
        m.forward_hub(&mut st, t, false, hub.as_ref(), &mut |name, il, v| {
            let rname = match name {
                "attn_out" => if m.cfg.is_recurrent(il) { format!("linear_attn_out-{il}") } else { format!("attn_output-{il}") },
                n => format!("{n}-{il}"),
            };
            if let Some((ne, rv)) = refs.get(&rname) {
                let r = &rv[pos * ne..(pos + 1) * ne];
                let num: f64 = v.iter().zip(r).map(|(x, y)| ((x - y) as f64).powi(2)).sum();
                let den: f64 = r.iter().map(|y| (*y as f64).powi(2)).sum();
                let maxd = v.iter().zip(r).fold(0f32, |mm, (x, y)| mm.max((x - y).abs())) as f64;
                rows.push((rname, il, (num / den.max(1e-30)).sqrt(), maxd));
            }
        });
        println!("--- token position {pos} (id {t}): relative L2 error vs llama.cpp (first 12 layers' sub-steps, then every 4th)");
        for (n, il, rel, maxd) in &rows {
            if *il < 12 || il % 4 == 3 {
                println!("{n:<22} rel_l2 {rel:.3e} max_abs {maxd:.3e}");
            }
        }
    }
    if let Some(h) = hub {
        match h.finish(&ids, &[]).map_err(|e| anyhow::anyhow!(e))? {
            Some(w) => println!("capture written: {} ({} tokens, {} bytes)", w.path.display(), w.n_tokens, w.bytes),
            None => anyhow::bail!("capture was not armed"),
        }
    }
    Ok(())
}

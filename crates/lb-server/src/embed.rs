//! Embeddings serving (GGUF architecture `gemma-embedding`, e.g. embeddinggemma-300m), so Lemonade can run the
//! fleet's embedders on our own engine through the lemonade-burn backend (operator 2026-12-15).
//!
//!   GET  /health, /v1/health       {"status":"ok"}
//!   GET  /v1/models                the one model
//!   POST /v1/embeddings            OpenAI shape: {"input": "text" | ["text", ...], "model": "..."}
//!
//! Card: LB_CUDA_DEVICE=N (build with `embed-cuda`) or LB_WGPU_DEVICE=N (`embed-wgpu`); none = CPU.
//! A text longer than the model's context is refused with 400, never cut silently.

use axum::{extract::State, http::StatusCode, response::IntoResponse, routing::{get, post}, Json, Router};
use burn::tensor::Device;
use lb_embed::model::EmbedModel;
use lb_embed::tokenizer::SpmTokenizer;
use serde_json::{json, Value};
use std::path::Path;
use std::sync::{Arc, Mutex};

/// True when the GGUF names architecture `gemma-embedding` (reads the header only).
pub fn is_embedding_gguf(path: &Path) -> bool {
    lb_gguf::Gguf::open(path).ok().and_then(|g| g.meta_str("general.architecture").map(|a| a == "gemma-embedding")).unwrap_or(false)
}

struct App {
    model: Mutex<EmbedModel>,
    tok: SpmTokenizer,
    id: String,
    batch: usize,
}

fn device() -> (Device, String) {
    #[cfg(feature = "embed-cuda")]
    if let Some(n) = std::env::var("LB_CUDA_DEVICE").ok().and_then(|s| s.parse::<usize>().ok()) {
        return (Device::cuda(n), format!("cuda:{n}"));
    }
    #[cfg(feature = "embed-wgpu")]
    if let Some(n) = std::env::var("LB_WGPU_DEVICE").ok().and_then(|s| s.parse::<usize>().ok()) {
        return (Device::wgpu(burn::tensor::DeviceKind::DiscreteGpu(n)), format!("wgpu:{n}"));
    }
    (Device::default(), "cpu".into())
}

async fn health() -> Json<Value> {
    Json(json!({"status": "ok"}))
}

async fn models(State(app): State<Arc<App>>) -> Json<Value> {
    Json(json!({"object": "list", "data": [{"id": app.id, "object": "model", "owned_by": "lemonade-burn", "labels": ["embeddings"]}]}))
}

async fn embeddings(State(app): State<Arc<App>>, Json(b): Json<Value>) -> impl IntoResponse {
    let texts: Vec<String> = match &b["input"] {
        Value::String(s) => vec![s.clone()],
        Value::Array(a) if a.iter().all(|v| v.is_string()) => a.iter().map(|v| v.as_str().unwrap_or("").to_string()).collect(),
        _ => return (StatusCode::BAD_REQUEST, Json(json!({"error": {"message": "input must be a string or an array of strings"}}))).into_response(),
    };
    let app2 = app.clone();
    let res = tokio::task::spawn_blocking(move || -> Result<(Vec<Vec<f32>>, usize), String> {
        let m = app2.model.lock().map_err(|_| "model lock poisoned".to_string())?;
        let seqs: Vec<Vec<u32>> = texts.iter().map(|t| app2.tok.encode(t, true)).collect();
        if let Some((i, s)) = seqs.iter().enumerate().find(|(_, s)| s.len() > m.max_tokens) {
            return Err(format!("input {i} has {} tokens; the model takes at most {}", s.len(), m.max_tokens));
        }
        let tokens = seqs.iter().map(|s| s.len()).sum();
        let mut out = Vec::with_capacity(seqs.len());
        for chunk in seqs.chunks(app2.batch.max(1)) {
            out.extend(m.embed_batch(chunk, 64)?);
        }
        Ok((out, tokens))
    })
    .await;
    match res {
        Ok(Ok((vecs, tokens))) => {
            let data: Vec<Value> = vecs.into_iter().enumerate().map(|(i, v)| json!({"object": "embedding", "index": i, "embedding": v})).collect();
            Json(json!({"object": "list", "data": data, "model": app.id, "usage": {"prompt_tokens": tokens, "total_tokens": tokens}})).into_response()
        }
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, Json(json!({"error": {"message": e}}))).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": {"message": e.to_string()}}))).into_response(),
    }
}

pub fn serve(model: &Path, model_id: Option<String>, host: &str, port: u16) -> anyhow::Result<()> {
    let (dev, where_) = device();
    let t0 = std::time::Instant::now();
    let m = EmbedModel::load(model, &dev).map_err(|e| anyhow::anyhow!("embedding model: {e}"))?;
    let tok = SpmTokenizer::from_gguf(&model.display().to_string()).map_err(|e| anyhow::anyhow!("tokenizer: {e}"))?;
    let id = model_id.unwrap_or_else(|| model.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "embedding".into()));
    let batch = std::env::var("LB_EMBED_BATCH").ok().and_then(|s| s.parse().ok()).unwrap_or(32);
    eprintln!("lb-server: embeddings model {id} on {where_}, loaded in {:.1} s, batch {batch}", t0.elapsed().as_secs_f64());
    let app = Arc::new(App { model: Mutex::new(m), tok, id, batch });
    let router = Router::new()
        .route("/health", get(health))
        .route("/v1/health", get(health))
        .route("/api/v1/health", get(health))
        .route("/v1/models", get(models))
        .route("/v1/embeddings", post(embeddings))
        .with_state(app);
    let addr = format!("{host}:{port}");
    tokio::runtime::Builder::new_multi_thread().enable_all().build()?.block_on(async move {
        let l = tokio::net::TcpListener::bind(&addr).await?;
        eprintln!("lb-server: embeddings on http://{addr}/v1/embeddings");
        axum::serve(l, router).await?;
        anyhow::Ok(())
    })
}

//! Tokenizer and chat template. Chat fixtures are byte-exact jinja2 renders of the model's template; the real-vocab tests are
//! gated on `LB_INK_GGUF`; `tok.jsonl` (llama.cpp token ids) is used when present.

use lb_inkling2::chat::{generation_prefix, render, Effort, Msg};
use lb_inkling2::tokenizer::{self, decode, encode, EOS_ID, VOCAB_SIZE};
use serde::Deserialize;
use std::path::PathBuf;

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

#[derive(Deserialize)]
struct Case {
    id: String,
    file: String,
    messages: Vec<Msg>,
    tools: Option<serde_json::Value>,
    reasoning_effort: Option<String>,
    add_generation_prompt: bool,
}

#[test]
fn chat_fixtures_match_jinja_byte_for_byte() {
    let cases: Vec<Case> = serde_json::from_str(&std::fs::read_to_string(fixtures().join("chat_cases.json")).unwrap()).unwrap();
    assert_eq!(cases.len(), 5);
    for c in cases {
        let want = std::fs::read_to_string(fixtures().join(&c.file)).unwrap();
        let effort = c.reasoning_effort.as_deref().map(|s| Effort::parse(s).unwrap()).unwrap_or_default();
        let got = render(&c.messages, c.tools.as_ref(), effort, c.add_generation_prompt);
        assert_eq!(got, want, "{}", c.id);
    }
}

#[test]
fn generation_flag_is_ignored_and_prefix_is_separate() {
    let m = vec![Msg::user("hi")];
    assert_eq!(render(&m, None, Effort::High, true), render(&m, None, Effort::High, false));
    assert_eq!(generation_prefix(), "<|message_model|>");
}

#[test]
fn effort_levels_and_placement() {
    let m = vec![Msg::user("x")];
    for (e, s) in [
        (Effort::None, "0"),
        (Effort::Minimal, "0.1"),
        (Effort::Low, "0.2"),
        (Effort::Medium, "0.7"),
        (Effort::High, "0.9"),
        (Effort::XHigh, "0.99"),
        (Effort::Max, "0.99"),
    ] {
        assert!(render(&m, None, e, false).starts_with(&format!("<|message_system|><|content_text|>Thinking effort level: {s}<|end_message|>")));
    }
    // only system messages: the effort line comes last
    let sys = vec![Msg::system("s")];
    assert_eq!(
        render(&sys, None, Effort::High, false),
        "<|message_system|><|content_text|>s<|end_message|><|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>"
    );
    assert!(Effort::parse("bogus").is_none());
    assert_eq!(Effort::parse(" max "), Some(Effort::Max));
}

#[test]
fn tool_call_args_sort_top_level_only() {
    let m: Vec<Msg> = serde_json::from_str(
        r#"[{"role":"user","content":"u"},{"role":"assistant","content":"","tool_calls":[{"function":{"name":"f","arguments":{"b":{"z":1,"a":2.5},"a":"é\n"}}}]}]"#,
    )
    .unwrap();
    let r = render(&m, None, Effort::High, false);
    assert!(r.ends_with(r#"<|message_model|>f<|content_invoke_tool_json|>{"name":"f","args":{"a":"é\n","b":{"z":1,"a":2.5}}}<|end_message|><|content_model_end_sampling|>"#), "{r}");
}

fn tok_jsonl() -> Option<Vec<(String, Vec<u32>)>> {
    let p = fixtures().join("tok.jsonl");
    let Ok(s) = std::fs::read_to_string(p) else {
        println!("tok.jsonl absent, skipped");
        return None;
    };
    Some(
        s.lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| {
                let v: serde_json::Value = serde_json::from_str(l).unwrap();
                (v["text"].as_str().unwrap().to_string(), v["ids"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect())
            })
            .collect(),
    )
}

fn gguf() -> Option<lb_gguf::GgufSet> {
    let Ok(p) = std::env::var("LB_INK_GGUF") else {
        println!("skipped: LB_INK_GGUF not set");
        return None;
    };
    Some(lb_gguf::GgufSet::open(std::path::Path::new(&p)).unwrap())
}

#[test]
fn tok_jsonl_matches_llama_cpp() {
    let Some(lines) = tok_jsonl() else { return };
    let Some(g) = gguf() else { return };
    let tk = tokenizer::from_gguf(&g).unwrap();
    for (text, ids) in lines {
        assert_eq!(encode(&tk, &text).unwrap(), ids, "encode {text:?}");
        assert_eq!(decode(&tk, &ids).unwrap(), text, "decode {text:?}");
    }
}

#[test]
fn real_vocab_round_trips_and_specials() {
    let Some(g) = gguf() else { return };
    let tk = tokenizer::from_gguf(&g).unwrap();
    assert_eq!(tk.get_vocab_size(true), VOCAB_SIZE);
    for s in [
        "The quick brown fox jumps over the lazy dog.",
        "1234567",
        "你好，世界！这是一个测试。",
        "emoji 😀🎉 and more 🚀",
        "I'm sure they'll come; it's fine.",
        "line one\nline two\n\n  indented\ttab   \ntrailing spaces   ",
        "Zürich café naïve",
        "",
    ] {
        let ids = encode(&tk, s).unwrap();
        assert!(ids.iter().all(|&i| (i as usize) < VOCAB_SIZE), "{s:?}");
        assert_eq!(decode(&tk, &ids).unwrap(), s, "{s:?}");
    }
    // no BOS
    let ids = encode(&tk, "Hello").unwrap();
    assert_eq!(ids, encode(&tk, "Hello").unwrap());
    if let Some(bos) = g.meta_u64("tokenizer.ggml.bos_token_id") {
        println!("GGUF bos_token_id = {bos}; first id of 'Hello' = {}", ids[0]);
        assert_ne!(ids[0] as u64, bos);
    }
    assert_eq!(g.meta_u64("tokenizer.ggml.eos_token_id"), Some(EOS_ID as u64));
    assert_eq!(EOS_ID, 200006);
    let eos = encode(&tk, "<|content_model_end_sampling|>").unwrap();
    assert_eq!(eos, vec![EOS_ID]);
    for t in [
        "message_user", "message_model", "message_system", "message_tool", "content_text", "content_thinking", "content_xml",
        "content_invoke_tool_json", "content_image", "end_message", "content_model_end_sampling", "unused_200054",
    ] {
        let s = format!("<|{t}|>");
        let ids = encode(&tk, &s).unwrap();
        assert_eq!(ids.len(), 1, "{s} -> {ids:?}");
        println!("{s} = {}", ids[0]);
    }
    // a whole rendered conversation: specials are single ids and it decodes back
    let m = vec![Msg::user("What's the weather in Zürich?")];
    let r = render(&m, None, Effort::High, false);
    let ids = encode(&tk, &r).unwrap();
    assert_eq!(decode(&tk, &ids).unwrap(), r);
}

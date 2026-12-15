use lb_embed::tokenizer::SpmTokenizer;

const MODEL: &str = "/codebase/models/embeddinggemma-300m.Q8_0.gguf";

#[test]
fn every_fixture_case_gives_exactly_the_same_ids() {
    let fx: serde_json::Value = serde_json::from_str(include_str!("fixtures/spm_cases.json")).unwrap();
    let tok = SpmTokenizer::from_gguf(MODEL).expect("load the vocabulary");
    let mut bad = Vec::new();
    let cases = fx["cases"].as_array().unwrap();
    for c in cases {
        let text = c["text"].as_str().unwrap();
        let want: Vec<u32> = c["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
        let got = tok.encode(text, true);
        if got != want {
            bad.push(format!("{:?}\n  want {:?}\n  got  {:?}", text.chars().take(60).collect::<String>(), want, got));
        }
    }
    assert!(bad.is_empty(), "{} of {} cases differ; first ones:\n{}", bad.len(), cases.len(), bad.iter().take(5).cloned().collect::<Vec<_>>().join("\n"));
}

#[test]
fn special_tokens_only_when_asked() {
    let tok = SpmTokenizer::from_gguf(MODEL).unwrap();
    let with = tok.encode("Hello world", true);
    let without = tok.encode("Hello world", false);
    assert_eq!(with.first(), Some(&2));
    assert_eq!(with.last(), Some(&1));
    assert_eq!(&with[1..with.len() - 1], &without[..]);
}

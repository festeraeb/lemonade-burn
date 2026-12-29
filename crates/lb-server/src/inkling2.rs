//! Inkling 2 (`inkling2_loop`) behind the server: a [`Decoder`] over `lb_inkling2::dev::DevModel`. The card holds one conversation; a
//! `Cache` is its token count, a new one (0) starts over. A checkpoint is a mark (conv states) into the keys still on the card, so it costs
//! 4 MB, and is refused once the sliding windows have moved on too far or the tokens before it changed.

use crate::chat_template::{json_str, parse_tool_choice, template_messages, to_json, tool_names, ToolChoice};
use crate::tool_calls::ToolSplit;
use crate::Decoder;
use anyhow::{anyhow, Result};
use burn::tensor::{Device, Tensor, TensorData};
use lb_gguf::GgufSet;
use lb_inkling2::chat::{render, Effort, Msg};
use lb_inkling2::dev::{plan, trunk_bytes, DevCache, DevMark, DevModel, Place};
use lb_inkling2::{tokenizer, Model};
use lb_model::text::{ChatStyle, TextCodec};
use lb_q4_gpu::Gpu;
use minijinja::value::{Value, ValueKind};
use serde_json::Value as Json;
use std::cell::RefCell;
use std::path::Path;
use std::sync::Arc;

pub const KERNEL: &str = "inkling2_loop device forward (CubeCL), experts kept once per physical layer";

struct Seq {
    cache: DevCache,
    toks: Vec<u32>,
}

pub struct InkDev {
    dm: DevModel<'static, 'static>,
    seq: RefCell<Seq>,
    vocab: usize,
}

// created and used by the single model worker thread
unsafe impl Send for InkDev {}

pub struct InkCache {
    len: usize,
}

pub struct InkSnap {
    mark: DevMark,
    toks: Vec<u32>,
}

unsafe impl Send for InkSnap {}

pub fn is_inkling2(p: &Path) -> bool {
    lb_gguf::Gguf::open(p).ok().and_then(|g| g.meta_str("general.architecture").map(|a| a == "inkling2_loop")) == Some(true)
}

fn second_card() -> Result<Option<Gpu>> {
    let Ok(v) = std::env::var("LB_INK_FAR") else { return Ok(None) };
    #[cfg(feature = "inkling2-cuda")]
    if let Ok(i) = v.parse::<usize>() {
        return Gpu::open_cuda(i).map(Some).map_err(|e| anyhow!(e));
    }
    Gpu::open_wgpu(&v).map(Some).map_err(|e| anyhow!(e))
}

pub fn load(path: &Path, ctx: usize, budget_mb: usize) -> Result<(InkDev, Arc<TextCodec>, usize)> {
    let g: &'static GgufSet = Box::leak(Box::new(GgufSet::open(path).map_err(|e| anyhow!("{e}"))?));
    let model: &'static Model<'static> = Box::leak(Box::new(Model::load(g)?));
    let train = g.meta_u64("inkling2_loop.context_length").unwrap_or(8192) as usize;
    let cap = if ctx == 0 { train.min(8192) } else { ctx.min(train) };
    let codec = Arc::new(TextCodec { tok: tokenizer::from_gguf(g)?, bos: tokenizer::EOS_ID, style: ChatStyle::Inkling2, stops: vec![tokenizer::EOS_ID] });
    let trunk = trunk_bytes(model, cap);
    let room = (budget_mb << 20).checked_sub(trunk).ok_or_else(|| anyhow!("--gpu-budget-mb {budget_mb}: the model needs {} MB on the card before any expert", trunk >> 20))?;
    let far = second_card()?;
    let places = plan(model, room, if far.is_some() { Place::Far } else { Place::Host });
    let away: Vec<usize> = (0..places.len()).filter(|&i| places[i] != Place::Home).collect();
    eprintln!("inkling2: context {cap}, {} MB on the main card before experts; expert layers {}: {away:?}", trunk >> 20, if far.is_some() { "on the second card" } else { "left to the CPU" });
    let dm = DevModel::new(model, Gpu::open().map_err(|e| anyhow!(e))?, far, cap, &|i| places[i]).map_err(|e| anyhow!(e))?;
    let mut cache = dm.cache();
    if std::env::var("LB_WARMUP").map_or(true, |v| v.trim() != "0") {
        let t = std::time::Instant::now();
        dm.warm(&mut cache).map_err(|e| anyhow!(e))?;
        eprintln!("inkling2: kernels ready after {:.1} s; prompts go in batches of up to {} tokens, in {} precision", t.elapsed().as_secs_f64(), dm.batch_max(), if dm.gpu().half_read() { "half" } else { "full" });
    }
    let seq = RefCell::new(Seq { cache, toks: Vec::new() });
    Ok((InkDev { dm, seq, vocab: model.cfg.n_vocab_unpadded }, codec, cap))
}

impl Decoder for InkDev {
    type Cache = InkCache;
    type Checkpoint = InkSnap;
    fn new_cache(&self) -> InkCache {
        InkCache { len: 0 }
    }
    fn checkpoint(&self, cache: &mut InkCache, _base: Option<&InkSnap>) -> Option<InkSnap> {
        let s = self.seq.borrow();
        if s.cache.len != cache.len {
            return None;
        }
        Some(InkSnap { mark: self.dm.mark(&s.cache).ok()?, toks: s.toks.clone() })
    }
    fn rewind(&self, cache: &mut InkCache, cp: &InkSnap) -> bool {
        let mut s = self.seq.borrow_mut();
        if !s.toks.starts_with(&cp.toks) || !self.dm.rewind(&mut s.cache, &cp.mark) {
            return false;
        }
        s.toks.truncate(cp.toks.len());
        cache.len = cp.toks.len();
        true
    }
    fn checkpoint_bytes(&self, cp: &InkSnap) -> usize {
        cp.mark.bytes() + 4 * cp.toks.len()
    }
    fn forward(&self, tokens: &[u32], cache: &mut InkCache, all_logits: bool) -> Tensor<2> {
        let v = self.forward_vec(tokens, cache, all_logits);
        Tensor::from_data(TensorData::new(v, [1, self.vocab]), &Device::flex())
    }
    fn forward_vec(&self, tokens: &[u32], cache: &mut InkCache, all_logits: bool) -> Vec<f32> {
        assert!(!all_logits, "the inkling2 decoder returns the last position's logits only");
        let s = &mut *self.seq.borrow_mut();
        if cache.len == 0 {
            self.dm.reset(&mut s.cache);
            s.toks.clear();
        }
        assert_eq!(s.cache.len, cache.len, "device decoder and cache disagree");
        let last = self.dm.forward(tokens, &mut s.cache, true).expect("device forward");
        s.toks.extend_from_slice(tokens);
        cache.len += tokens.len();
        last.expect("logits")
    }
    fn max_context(&self) -> usize {
        self.dm.n_ctx()
    }
    fn bos(&self) -> u32 {
        tokenizer::EOS_ID
    }
    fn kernel_name(&self) -> &'static str {
        KERNEL
    }
}

/// The prompt of a chat request as the model file's template writes it (`lb_inkling2::chat::render`, checked byte for byte against jinja2), and
/// the reader of the tool calls in its reply (`None`: the reply is not searched, there are no tools or `tool_choice` is "none").
///
/// The template has no generation prompt, the model opens its own turn. Two things may stand behind it:
/// * thinking off and no tools: the opened answer. With tools the model must be free to call one, so there effort 0 alone says "do not think";
/// * a call that has to be made (a named function, or "required" with one tool): the opened call. Which one of several to call cannot be left
///   to the model without constrained sampling, so "required" with several is refused.
pub fn prompt(messages: &[Value], tools: Option<&Value>, tool_choice: Option<&Json>, think: bool, effort: Option<&str>) -> Result<(String, Option<ToolSplit>), String> {
    let (choice, names) = (parse_tool_choice(tool_choice)?, tool_names(tools)?);
    let listed = !names.is_empty() && choice != ToolChoice::None;
    let must = match &choice {
        ToolChoice::Auto | ToolChoice::None => None,
        _ if names.is_empty() => return Err("tool_choice asks for a tool call, but the request has no tools".into()),
        _ if think => return Err("tool_choice \"required\" or a named function works only with thinking off on this server (it has no constrained sampling): send enable_thinking=false, or tool_choice \"auto\"".into()),
        ToolChoice::Named(n) if names.contains(n) => Some(n),
        ToolChoice::Named(n) => return Err(format!("tool_choice names the function {n:?}, which is not in tools")),
        ToolChoice::Required if names.len() == 1 => names.first(),
        ToolChoice::Required => return Err("tool_choice \"required\" with several tools is not possible for Inkling 2 on this server: name the function, or send \"auto\"".into()),
    };
    let msgs = template_messages(messages)?.iter().enumerate().map(|(i, m)| message(m).map_err(|e| format!("messages[{i}]: {e}"))).collect::<Result<Vec<Msg>, String>>()?;
    let effort = match effort.and_then(Effort::parse) {
        _ if !think => Effort::None,
        Some(e) if e != Effort::None => e,
        _ => Effort::default(),
    };
    let specs = tools.filter(|_| listed).map(serde_json::to_value).transpose().map_err(|e| e.to_string())?;
    let mut text = render(&msgs, specs.as_ref(), effort, true).map_err(|e| e.to_string())?;
    let mut split = listed.then(|| ToolSplit::new(specs.as_ref()));
    if let (Some(n), Some(split)) = (must, split.as_mut()) {
        let start = format!("{{\"name\":{},\"args\":", json_str(n));
        text.push_str(&format!("<|message_model|>{n}<|content_invoke_tool_json|>{start}"));
        split.push(&format!("<tool_call>{start}"), false);
    } else if !think && !listed {
        text.push_str("<|message_model|><|content_text|>");
    }
    Ok((text, split))
}

/// One message as the template's port reads it: "developer" is "system", text parts are one text, a field that is null is not there. It goes
/// over JSON text because that keeps the order of the keys inside a call's arguments.
fn message(m: &Value) -> Result<Msg, String> {
    let mut fields: Vec<(Value, Value)> = Vec::new();
    for key in m.try_iter().map_err(|e| e.to_string())? {
        let v = m.get_item(&key).map_err(|e| e.to_string())?;
        let v = match (key.as_str(), v.kind()) {
            (_, ValueKind::None | ValueKind::Undefined) => continue,
            (Some("role"), _) if v.as_str() == Some("developer") => Value::from("system"),
            (Some("content"), kind) if kind != ValueKind::String => Value::from(crate::message_text(&serde_json::to_value(&v).map_err(|e| e.to_string())?)),
            _ => v,
        };
        fields.push((key, v));
    }
    serde_json::from_str(&to_json(&Value::from_pairs(fields))?).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::prompt;
    use lb_inkling2::chat::{render, Effort, Msg};
    use lb_model::text::{ChatMessage, TextCodec};
    use minijinja::Value;
    use serde_json::{json, Value as Json};

    /// As the server gets them: key order kept.
    fn sent(text: &str) -> Vec<Value> {
        serde_json::from_str(text).unwrap()
    }
    fn value(j: Json) -> Value {
        serde_json::from_value(j).unwrap()
    }
    fn tools() -> Json {
        json!([{"type": "function", "function": {"name": "get_weather", "description": "Weather.", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}},
               {"type": "function", "function": {"name": "find_files"}}])
    }
    fn ask(messages: &str, tools: Option<Json>, choice: Option<Json>, think: bool, effort: Option<&str>) -> Result<(String, bool), String> {
        let t = tools.map(value);
        prompt(&sent(messages), t.as_ref(), choice.as_ref(), think, effort).map(|(p, s)| (p, s.is_some()))
    }
    const HI: &str = r#"[{"role": "user", "content": "Weather in Oslo?"}]"#;
    const DECLARED: &str = concat!(
        r#"<|message_system|>tool_declare<|content_xml|>[{"description":"Weather.","name":"get_weather","parameters":{"properties":{"city":{"type":"string"}},"type":"object"},"type":"function"},"#,
        r#"{"description":"","name":"find_files","parameters":{},"type":"function"}]<|end_message|>"#
    );
    fn effort_line(e: &str) -> String {
        format!("<|message_system|><|content_text|>Thinking effort level: {e}<|end_message|>")
    }

    #[test]
    fn tools_come_first_and_the_model_opens_its_own_turn() {
        let user = "<|message_user|><|content_text|>Weather in Oslo?<|end_message|>";
        assert_eq!(ask(HI, Some(tools()), None, true, None).unwrap(), (format!("{DECLARED}{}{user}", effort_line("0.9")), true));
        // thinking off: effort 0, and no opened answer, or it could not call a tool
        assert_eq!(ask(HI, Some(tools()), None, false, None).unwrap(), (format!("{DECLARED}{}{user}", effort_line("0")), true));
        // no tools, or none wanted: as it was, the answer is opened when thinking is off
        assert_eq!(ask(HI, None, None, false, None).unwrap(), (format!("{}{user}<|message_model|><|content_text|>", effort_line("0")), false));
        assert_eq!(ask(HI, Some(tools()), Some(json!("none")), false, None).unwrap(), (format!("{}{user}<|message_model|><|content_text|>", effort_line("0")), false));
        // the effort asked for; a word the template does not know is its default
        for (word, level) in [("low", "0.2"), ("medium", "0.7"), ("minimal", "0.1"), ("max", "0.99"), ("huge", "0.9")] {
            assert_eq!(ask(HI, None, None, true, Some(word)).unwrap().0, format!("{}{user}", effort_line(level)));
        }
    }

    #[test]
    fn what_a_client_sends_back_is_written_as_the_model_wrote_it() {
        let past = r#"[{"role": "developer", "content": "Be brief."}, {"role": "user", "content": [{"type": "text", "text": "Weather "}, {"type": "text", "text": "in Oslo?"}]},
            {"role": "assistant", "content": null, "reasoning_content": "Look it up.", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"day\": 1, \"city\": \"Oslo\", \"at\": {\"z\": 1.5, \"a\": null}}"}}]},
            {"role": "tool", "tool_call_id": "call_1", "content": "snow"}, {"role": "assistant", "content": "Snow.", "tool_calls": null}, {"role": "user", "content": "Thanks", "name": null}]"#;
        let want = [
            "<|message_system|><|content_text|>Be brief.<|end_message|>",
            &effort_line("0.2"),
            "<|message_user|><|content_text|>Weather in Oslo?<|end_message|>",
            "<|message_model|><|content_thinking|>Look it up.<|end_message|>",
            r#"<|message_model|>get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":{"at":{"z":1.5,"a":null},"city":"Oslo","day":1}}<|end_message|><|content_model_end_sampling|>"#,
            "<|message_tool|>get_weather<|content_text|>snow<|end_message|>",
            "<|message_model|><|content_text|>Snow.<|end_message|><|content_model_end_sampling|>",
            "<|message_user|><|content_text|>Thanks<|end_message|>",
        ]
        .concat();
        assert_eq!(ask(past, Some(tools()), None, true, Some("low")).unwrap(), (format!("{DECLARED}{want}"), true));
    }

    #[test]
    fn a_call_can_be_opened_by_the_prompt() {
        let named = json!({"type": "function", "function": {"name": "get_weather"}});
        let t = value(tools());
        let (text, split) = prompt(&sent(HI), Some(&t), Some(&named), false, None).unwrap();
        assert!(text.ends_with(r#"<|end_message|><|message_model|>get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":"#), "{text}");
        let mut split = split.unwrap();
        assert_eq!(split.push(r#"{"city":"Oslo"}}"#, false), (String::new(), vec![]));
        let (rest, calls) = split.push("", true);
        assert_eq!((rest.as_str(), calls.len()), ("", 1));
        assert_eq!((calls[0].name.as_str(), calls[0].arguments.as_str()), ("get_weather", r#"{"city": "Oslo"}"#));
        // "required" with one tool is that tool
        let one = value(json!([tools()[1]]));
        assert!(prompt(&sent(HI), Some(&one), Some(&json!("required")), false, None).unwrap().0.ends_with(r#"<|message_model|>find_files<|content_invoke_tool_json|>{"name":"find_files","args":"#));
    }

    #[test]
    fn what_cannot_be_done_is_said() {
        let no = |m: &str, t: Option<Json>, c: Json, think: bool| ask(m, t, Some(c), think, None).unwrap_err();
        assert!(no(HI, Some(tools()), json!("required"), false).contains("name the function"));
        assert!(no(HI, Some(tools()), json!({"type": "function", "function": {"name": "get_weather"}}), true).contains("thinking off"));
        assert!(no(HI, Some(tools()), json!({"type": "function", "function": {"name": "nope"}}), false).contains("not in tools"));
        assert!(no(HI, None, json!("required"), false).contains("no tools"));
        assert!(no(r#"[{"role": "user", "content": "a"}, {"role": "robot", "content": "x"}]"#, None, json!("auto"), false).starts_with("messages[1]"));
        assert!(no(r#"[{"role": "assistant", "content": "", "tool_calls": [{"id": "a", "type": "function", "function": {"name": "f", "arguments": "[1]"}}]}]"#, None, json!("auto"), false).contains("JSON object"));
    }

    /// Plain chats: the same text as the short render in `lb_model::text`, which other programs use.
    #[test]
    fn plain_chats_are_unchanged() {
        let turns = [("system", "Be brief."), ("user", "Hi  there\n"), ("assistant", "Hello!"), ("user", "Name a lake.")];
        for n in 1..=turns.len() {
            let a: Vec<ChatMessage> = turns[..n].iter().map(|(r, c)| ChatMessage { role: r.to_string(), content: c.to_string() }).collect();
            let b: Vec<Value> = turns[..n].iter().map(|(r, c)| value(json!({"role": r, "content": c}))).collect();
            for think in [true, false] {
                assert_eq!(prompt(&b, None, None, think, None).unwrap().0, TextCodec::render_inkling2(&a, think));
            }
        }
    }

    /// The server's plain-text render against the full template port.
    #[test]
    fn render_matches_the_template_port() {
        let turns = [("system", "Be brief."), ("user", "Hi  there\n"), ("assistant", "Hello!"), ("user", "Name a lake.")];
        for n in 1..=turns.len() {
            let a: Vec<ChatMessage> = turns[..n].iter().map(|(r, c)| ChatMessage { role: r.to_string(), content: c.to_string() }).collect();
            let b: Vec<Msg> = turns[..n].iter().map(|&(r, c)| if r == "system" { Msg::system(c) } else if r == "user" { Msg::user(c) } else { Msg::assistant(c) }).collect();
            assert_eq!(TextCodec::render_inkling2(&a, true), render(&b, None, Effort::High, true).unwrap());
            let off = format!("{}<|message_model|><|content_text|>", render(&b, None, Effort::None, true).unwrap());
            assert_eq!(TextCodec::render_inkling2(&a, false), off);
        }
    }
}

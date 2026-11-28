//! Hand-ported `chat_template.jinja` (checked byte for byte against jinja2 renders in `tests/text.rs`).
//!
//! Faithful to the template: `add_generation_prompt` is ignored (there is no generation prompt and no BOS); the effort line
//! `Thinking effort level: X` precedes the first non-system message (or ends the prompt when there is none); tool declarations
//! come first with every object key sorted; tool-call top-level argument keys are sorted, nested ones keep their order.
//! `raise_exception` branches reachable through these types (assistant name vs tool-call name) are `Err`; the others
//! (unknown role, non-object or non-empty-string arguments) fail at deserialization. Not ported: content-part lists (images),
//! and Python's float repr for exotic exponents in tool arguments.

use serde::de::{MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer};
use std::fmt::Write;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

impl Role {
    fn token(self) -> &'static str {
        match self {
            Role::System => "<|message_system|>",
            Role::User => "<|message_user|>",
            Role::Assistant => "<|message_model|>",
            Role::Tool => "<|message_tool|>",
        }
    }
}

/// `reasoning_effort` (template map: none 0, minimal 0.1, low 0.2, medium 0.7, high 0.9 default, xhigh/max 0.99).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Effort {
    None,
    Minimal,
    Low,
    Medium,
    #[default]
    High,
    XHigh,
    Max,
}

impl Effort {
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s.trim() {
            "none" => Effort::None,
            "minimal" => Effort::Minimal,
            "low" => Effort::Low,
            "medium" => Effort::Medium,
            "high" => Effort::High,
            "xhigh" => Effort::XHigh,
            "max" => Effort::Max,
            _ => return None,
        })
    }

    fn text(self) -> &'static str {
        match self {
            Effort::None => "0",
            Effort::Minimal => "0.1",
            Effort::Low => "0.2",
            Effort::Medium => "0.7",
            Effort::High => "0.9",
            Effort::XHigh | Effort::Max => "0.99",
        }
    }
}

/// JSON value that keeps object key order (tool arguments are sorted at the top level only).
#[derive(Clone, Debug, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Num(serde_json::Number),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

impl<'de> Deserialize<'de> for Json {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = Json;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("any JSON value")
            }
            fn visit_unit<E>(self) -> Result<Json, E> {
                Ok(Json::Null)
            }
            fn visit_none<E>(self) -> Result<Json, E> {
                Ok(Json::Null)
            }
            fn visit_bool<E>(self, v: bool) -> Result<Json, E> {
                Ok(Json::Bool(v))
            }
            fn visit_i64<E>(self, v: i64) -> Result<Json, E> {
                Ok(Json::Num(v.into()))
            }
            fn visit_u64<E>(self, v: u64) -> Result<Json, E> {
                Ok(Json::Num(v.into()))
            }
            fn visit_f64<E: serde::de::Error>(self, v: f64) -> Result<Json, E> {
                serde_json::Number::from_f64(v).map(Json::Num).ok_or_else(|| E::custom("non-finite number"))
            }
            fn visit_str<E>(self, v: &str) -> Result<Json, E> {
                Ok(Json::Str(v.to_string()))
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut a: A) -> Result<Json, A::Error> {
                let mut v = Vec::new();
                while let Some(x) = a.next_element()? {
                    v.push(x);
                }
                Ok(Json::Arr(v))
            }
            fn visit_map<A: MapAccess<'de>>(self, mut a: A) -> Result<Json, A::Error> {
                let mut v = Vec::new();
                while let Some(kv) = a.next_entry()? {
                    v.push(kv);
                }
                Ok(Json::Obj(v))
            }
        }
        d.deserialize_any(V)
    }
}

impl From<&serde_json::Value> for Json {
    fn from(v: &serde_json::Value) -> Self {
        use serde_json::Value as V;
        match v {
            V::Null => Json::Null,
            V::Bool(b) => Json::Bool(*b),
            V::Number(n) => Json::Num(n.clone()),
            V::String(s) => Json::Str(s.clone()),
            V::Array(a) => Json::Arr(a.iter().map(Json::from).collect()),
            V::Object(o) => Json::Obj(o.iter().map(|(k, v)| (k.clone(), Json::from(v))).collect()),
        }
    }
}

/// `json.dumps(separators=(",", ":"), ensure_ascii=False, sort_keys=sort)`.
fn dump(out: &mut String, v: &Json, sort: bool) {
    match v {
        Json::Null => out.push_str("null"),
        Json::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Json::Num(n) => {
            let _ = write!(out, "{n}");
        }
        Json::Str(s) => dump_str(out, s),
        Json::Arr(a) => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                dump(out, x, sort);
            }
            out.push(']');
        }
        Json::Obj(o) => dump_obj(out, o, sort, sort),
    }
}

fn dump_str(out: &mut String, s: &str) {
    out.push_str(&serde_json::to_string(s).expect("string"));
}

fn dump_obj(out: &mut String, o: &[(String, Json)], sort_here: bool, sort_nested: bool) {
    let mut items: Vec<&(String, Json)> = o.iter().collect();
    if sort_here {
        items.sort_by(|a, b| a.0.cmp(&b.0));
    }
    out.push('{');
    for (i, (k, v)) in items.into_iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        dump_str(out, k);
        out.push(':');
        dump(out, v, sort_nested);
    }
    out.push('}');
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct Function {
    pub name: String,
    /// Parsed argument object (a JSON string is rejected by the template; here it fails to deserialize).
    #[serde(default)]
    pub arguments: Option<ArgMap>,
}

/// Ordered object of tool-call arguments.
#[derive(Clone, Debug, Default)]
pub struct ArgMap(pub Vec<(String, Json)>);

impl<'de> Deserialize<'de> for ArgMap {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        match Json::deserialize(d)? {
            Json::Obj(o) => Ok(ArgMap(o)),
            // jinja line 106: falsy arguments become {}
            Json::Null | Json::Bool(false) => Ok(ArgMap(Vec::new())),
            Json::Str(s) if s.is_empty() => Ok(ArgMap(Vec::new())),
            Json::Arr(a) if a.is_empty() => Ok(ArgMap(Vec::new())),
            Json::Num(n) if n.as_f64() == Some(0.0) => Ok(ArgMap(Vec::new())),
            Json::Str(_) => Err(serde::de::Error::custom("tool call arguments must be a parsed object, not a JSON string")),
            _ => Err(serde::de::Error::custom("tool call arguments must be an object")),
        }
    }
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct ToolCall {
    #[serde(default)]
    pub id: Option<String>,
    pub function: Function,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Msg {
    pub role: Role,
    #[serde(default)]
    /// `null` renders no text block (like the template); content-part lists fail to deserialize.
    pub content: Option<String>,
    /// `reasoning_content` in the template.
    #[serde(default, rename = "reasoning_content")]
    pub thinking: Option<String>,
    #[serde(default)]
    pub tool_calls: Vec<ToolCall>,
    #[serde(default)]
    pub name: Option<String>,
    /// Tool results: id of the call being answered (names the tool when `name` is absent).
    #[serde(default)]
    pub tool_call_id: Option<String>,
}

impl Msg {
    fn plain(role: Role, content: &str) -> Self {
        Msg { role, content: Some(content.to_string()), thinking: None, tool_calls: Vec::new(), name: None, tool_call_id: None }
    }
    pub fn system(content: &str) -> Self {
        Self::plain(Role::System, content)
    }
    pub fn user(content: &str) -> Self {
        Self::plain(Role::User, content)
    }
    pub fn assistant(content: &str) -> Self {
        Self::plain(Role::Assistant, content)
    }
}

/// A template `raise_exception`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatError(pub String);

impl std::fmt::Display for ChatError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ChatError {}

/// What the server appends to make the model start an assistant turn (not part of the jinja render; still to be confirmed
/// against llama.cpp).
pub fn generation_prefix() -> &'static str {
    "<|message_model|>"
}

fn effort_line(out: &mut String, e: Effort) {
    out.push_str("<|message_system|><|content_text|>Thinking effort level: ");
    out.push_str(e.text());
    out.push_str("<|end_message|>");
}

/// Jinja truthiness for an optional JSON value.
fn truthy(v: Option<&serde_json::Value>) -> Option<&serde_json::Value> {
    v.filter(|v| match v {
        serde_json::Value::Null => false,
        serde_json::Value::Bool(b) => *b,
        serde_json::Value::Number(n) => n.as_f64() != Some(0.0),
        serde_json::Value::String(s) => !s.is_empty(),
        serde_json::Value::Array(a) => !a.is_empty(),
        serde_json::Value::Object(o) => !o.is_empty(),
    })
}

/// Renders the conversation exactly as the jinja template does. `add_generation_prompt` has no effect (the template ignores it).
pub fn render(msgs: &[Msg], tools: Option<&serde_json::Value>, effort: Effort, _add_generation_prompt: bool) -> Result<String, ChatError> {
    let mut out = String::new();
    if let Some(list) = tools.and_then(|t| t.as_array()).filter(|a| !a.is_empty()) {
        out.push_str("<|message_system|>tool_declare<|content_xml|>[");
        for (i, tool) in list.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let f = tool.get("function").unwrap_or(tool);
            let spec = Json::Obj(vec![
                ("description".into(), truthy(f.get("description")).map(Json::from).unwrap_or(Json::Str(String::new()))),
                ("name".into(), f.get("name").map(Json::from).unwrap_or(Json::Null)),
                ("parameters".into(), truthy(f.get("parameters")).map(Json::from).unwrap_or(Json::Obj(Vec::new()))),
                ("type".into(), truthy(tool.get("type")).map(Json::from).unwrap_or(Json::Str("function".into()))),
            ]);
            dump(&mut out, &spec, true);
        }
        out.push_str("]<|end_message|>");
    }
    let mut effort_done = false;
    for m in msgs {
        if !effort_done && m.role != Role::System {
            effort_line(&mut out, effort);
            effort_done = true;
        }
        let mut rtok = m.role.token().to_string();
        match m.role {
            Role::Tool => {
                if let Some(n) = m.name.as_deref().filter(|n| !n.is_empty()) {
                    rtok.push_str(n);
                } else if let Some(id) = m.tool_call_id.as_deref().filter(|n| !n.is_empty()) {
                    for prev in msgs.iter().filter(|p| p.role == Role::Assistant) {
                        for tc in &prev.tool_calls {
                            if tc.id.as_deref() == Some(id) {
                                rtok.push_str(&tc.function.name);
                            }
                        }
                    }
                }
            }
            Role::Assistant => {
                if let Some(n) = m.name.as_deref().filter(|n| !n.is_empty()) {
                    rtok.push_str(n);
                }
            }
            _ => {}
        }
        let is_asst = m.role == Role::Assistant;
        let thinking = m.thinking.as_deref().filter(|t| !t.is_empty());
        if is_asst {
            if let Some(t) = thinking {
                let _ = write!(out, "{rtok}<|content_thinking|>{t}<|end_message|>");
            }
        }
        if let Some(c) = m.content.as_deref() {
            if !c.is_empty() || !(is_asst && (!m.tool_calls.is_empty() || thinking.is_some())) {
                let _ = write!(out, "{rtok}<|content_text|>{c}<|end_message|>");
            }
        }
        if is_asst {
            for tc in &m.tool_calls {
                if let Some(n) = m.name.as_deref().filter(|n| !n.is_empty() && *n != tc.function.name) {
                    return Err(ChatError(format!("assistant name {n} does not match its tool call {}", tc.function.name)));
                }
                out.push_str("<|message_model|>");
                out.push_str(&tc.function.name);
                out.push_str("<|content_invoke_tool_json|>{\"name\":");
                dump_str(&mut out, &tc.function.name);
                out.push_str(",\"args\":");
                let args = tc.function.arguments.as_ref().map(|a| a.0.as_slice()).unwrap_or(&[]);
                dump_obj(&mut out, args, true, false);
                out.push_str("}<|end_message|>");
            }
            out.push_str("<|content_model_end_sampling|>");
        }
    }
    if !effort_done {
        effort_line(&mut out, effort);
    }
    Ok(out)
}

//! The chat prompt from the model file's own Jinja template (`tokenizer.chat_template` of the GGUF), for requests with tools, tool
//! calls or tool results. minijinja renders it the way transformers renders it with jinja2: `trim_blocks`, `lstrip_blocks`, Python's
//! `json.dumps` behind `tojson` (key order as sent, `", "` and `": "`, no HTML escapes), `raise_exception`, Python methods on values
//! (`dict.get`, `str.strip`, ...: minijinja-contrib), and the `{% generation %}` tag as a pass-through.
//! `tests/data/qwen4_chat_cases.json` pins the output to jinja2 renders of the Qwen4 template (`scripts/qwen4/chat_cases.py`).
//! `strftime_now` is C's `strftime` of the local time (the Muse Glimmer template writes the date with it, the Qwen4 template does not call it).

use minijinja::syntax::SyntaxConfig;
use minijinja::value::{Kwargs, ValueKind};
use minijinja::{context, AutoEscape, Environment, Error, ErrorKind, Value};
use serde_json::Value as Json;

pub struct ChatTemplate {
    env: Environment<'static>,
    family: Family,
}

/// What the server has to know about a template besides its text: which switches it reads, how a call is opened, how thinking is closed.
#[derive(Debug, Clone, PartialEq)]
pub enum Family {
    /// `enable_thinking`; calls in `<tool_call>` blocks
    Qwen4,
    /// Mistral v15 (`nemochonk`): `bos_token`, `eos_token` and `reasoning_effort` (low, high or max; the template's default is high) are
    /// template variables, there is no thinking switch. Thinking off = the prompt goes on with an empty reasoning block, `[THINK][/THINK]`
    /// (checked on 2026-12-29 with llama.cpp: the model then answers at once, right on three questions of three). Calls are
    /// `[TOOL_CALLS]NAME[ARGS]{..}`.
    MistralV15 { bos: String, eos: String },
}

/// `tool_choice` of a request.
#[derive(Debug, Clone, PartialEq)]
pub enum ToolChoice {
    Auto,
    None,
    Required,
    Named(String),
}

/// A rendered chat prompt and how its reply is read.
#[derive(Debug, Clone, PartialEq)]
pub struct Prompt {
    pub text: String,
    /// The tools were written into the prompt: the reply is searched for tool calls.
    pub tools_on: bool,
    /// The start of a call that `text` already ends with (`tool_choice` "required" or a named function): the reply goes on from it.
    pub forced: Option<String>,
}

impl ChatTemplate {
    pub fn new(source: &str) -> Result<Self, String> {
        Self::for_family(source, Family::Qwen4)
    }

    pub fn for_family(source: &str, family: Family) -> Result<Self, String> {
        let mut env = Environment::new();
        env.set_syntax(SyntaxConfig::builder().trim_blocks(true).lstrip_blocks(true).build().map_err(|e| e.to_string())?);
        env.set_auto_escape_callback(|_| AutoEscape::None);
        env.set_unknown_method_callback(|state, value, method, args| match (value.as_str(), method, args.is_empty()) {
            (Some(s), "strip", true) => Ok(Value::from(py_strip(s))),
            (Some(s), "lstrip", true) => Ok(Value::from(s.trim_start_matches(py_space))),
            (Some(s), "rstrip", true) => Ok(Value::from(s.trim_end_matches(py_space))),
            _ => minijinja_contrib::pycompat::unknown_method_callback(state, value, method, args),
        });
        env.add_filter("trim", |s: String, chars: Option<String>| match chars {
            Some(chars) => s.trim_matches(|c| chars.contains(c)).to_string(),
            None => py_strip(&s).to_string(),
        });
        env.add_function("raise_exception", |msg: String| -> Result<Value, Error> { Err(Error::new(ErrorKind::InvalidOperation, msg)) });
        env.add_filter("tojson", tojson);
        env.add_function("strftime_now", |format: String| -> Result<String, Error> { local_time(&format).ok_or_else(|| Error::new(ErrorKind::InvalidOperation, format!("strftime_now: {format:?} cannot be written"))) });
        env.add_template_owned("chat", pass_generation_tags(source)).map_err(|e| format!("{e:#}"))?;
        Ok(Self { env, family })
    }

    pub fn is_mistral(&self) -> bool {
        matches!(self.family, Family::MistralV15 { .. })
    }

    /// The template's text for `messages` (already in the form templates read, see [`template_messages`]) with the generation prompt.
    /// An error is the template's own refusal (`raise_exception`) or a value it cannot work with.
    pub fn render(&self, messages: &[Value], tools: Option<&Value>, think: bool) -> Result<String, String> {
        self.render_effort(messages, tools, think, None)
    }

    /// [`ChatTemplate::render`] with a reasoning effort for the templates that read one (Mistral v15; `None`: the template's own default).
    pub fn render_effort(&self, messages: &[Value], tools: Option<&Value>, think: bool, effort: Option<&str>) -> Result<String, String> {
        let more = context! { enable_thinking => think };
        let more = match &self.family {
            Family::Qwen4 => more,
            Family::MistralV15 { bos, eos } => context! { bos_token => bos, eos_token => eos, reasoning_effort => effort, ..more },
        };
        let mut text = self.render_with(messages, tools, more)?;
        if self.is_mistral() && !think {
            text.push_str("[THINK][/THINK]");
        }
        Ok(text)
    }

    /// The same with whatever else a template reads (`reasoning_effort`, `bos_token`, ..), and nothing added.
    pub fn render_with(&self, messages: &[Value], tools: Option<&Value>, more: Value) -> Result<String, String> {
        let tmpl = self.env.get_template("chat").map_err(|e| e.to_string())?;
        let ctx = context! {
            messages => Value::from(messages.to_vec()),
            tools => tools.cloned().unwrap_or_else(|| Value::from(())),
            add_generation_prompt => true,
            ..more
        };
        tmpl.render(ctx).map_err(|e| e.detail().map(str::to_string).unwrap_or_else(|| e.to_string()))
    }

    /// The prompt of an OpenAI-style chat request. `tools` and `tool_choice` are the request's fields as sent.
    /// * "auto" (default): the tools are listed, the model decides.
    /// * "none": the tools are not listed and the reply is not searched for calls.
    /// * "required" / a named function: there is no constrained sampling here, so the prompt itself opens the call and the model goes
    ///   on from there: `<tool_call>\n<function` for "required", `<tool_call>\n<function=NAME>\n` for a named one. The first stops
    ///   before the `=` because the Qwen4 tokenizer writes `=get` or `=find` as one token: a prompt ending in `=` would not be a
    ///   start of the tokens the model itself writes (checked with `qwen4-check tokenize`, docs/QWEN4.md round 14). Only with
    ///   thinking off: with it on, the reasoning block would have to come first.
    ///
    /// Mistral v15: the same three, the opened call is `[TOOL_CALLS]` or `[TOOL_CALLS]NAME[ARGS]` (each tag is one token).
    pub fn chat_prompt(&self, messages: &[Value], tools: Option<&Value>, tool_choice: Option<&Json>, think: bool) -> Result<Prompt, String> {
        self.chat_prompt_effort(messages, tools, tool_choice, think, None, false)
    }

    /// [`ChatTemplate::chat_prompt`] with a reasoning effort for the templates that read one.
    pub fn chat_prompt_effort(&self, messages: &[Value], tools: Option<&Value>, tool_choice: Option<&Json>, think: bool, effort: Option<&str>, pictures: bool) -> Result<Prompt, String> {
        let mistral = self.is_mistral();
        let choice = parse_tool_choice(tool_choice)?;
        let names = tool_names(tools)?;
        let listed = !names.is_empty() && choice != ToolChoice::None;
        let forced = match &choice {
            ToolChoice::Auto | ToolChoice::None => None,
            _ if names.is_empty() => return Err("tool_choice asks for a tool call, but the request has no tools".into()),
            _ if think => return Err("tool_choice \"required\" or a named function works only with thinking off on this server (it has no constrained sampling): send enable_thinking=false, or tool_choice \"auto\"".into()),
            ToolChoice::Required if mistral => Some("[TOOL_CALLS]".to_string()),
            ToolChoice::Required => Some("<tool_call>\n<function".to_string()),
            ToolChoice::Named(n) if names.contains(n) && mistral => Some(format!("[TOOL_CALLS]{n}[ARGS]")),
            ToolChoice::Named(n) if names.contains(n) => Some(format!("<tool_call>\n<function={n}>\n")),
            ToolChoice::Named(n) => return Err(format!("tool_choice names the function {n:?}, which is not in tools")),
        };
        let mut text = self.render_effort(&messages_for(messages, mistral, pictures)?, tools.filter(|_| listed), think, effort)?;
        if let Some(f) = &forced {
            text.push_str(f);
        }
        Ok(Prompt { text, tools_on: listed, forced })
    }
}

#[cfg(unix)]
use libc::strftime;
#[cfg(windows)]
extern "C" {
    // in the C runtime, not in the `libc` crate for Windows
    fn strftime(out: *mut libc::c_char, most: usize, format: *const libc::c_char, tm: *const libc::tm) -> usize;
}

/// The local time in a `strftime` format, as Python's `datetime.now().strftime(format)`.
fn local_time(format: &str) -> Option<String> {
    let format = std::ffi::CString::new(format).ok()?;
    let mut out = vec![0u8; 256];
    // SAFETY: `t` and `tm` are ours, `format` ends with a NUL, and strftime writes at most `out.len()` bytes
    let n = unsafe {
        let t = libc::time(std::ptr::null_mut());
        let mut tm: libc::tm = std::mem::zeroed();
        #[cfg(unix)]
        let known = !libc::localtime_r(&t, &mut tm).is_null();
        #[cfg(windows)]
        let known = libc::localtime_s(&mut tm, &t) == 0;
        if !known {
            return None;
        }
        strftime(out.as_mut_ptr().cast(), out.len(), format.as_ptr(), &tm)
    };
    out.truncate(n);
    (n > 0).then(|| String::from_utf8(out).ok()).flatten()
}

pub fn parse_tool_choice(v: Option<&Json>) -> Result<ToolChoice, String> {
    match v {
        None | Some(Json::Null) => Ok(ToolChoice::Auto),
        Some(Json::String(s)) => match s.as_str() {
            "auto" => Ok(ToolChoice::Auto),
            "none" => Ok(ToolChoice::None),
            "required" => Ok(ToolChoice::Required),
            other => Err(format!("tool_choice {other:?} is not supported (\"auto\", \"none\", \"required\" or a named function)")),
        },
        // {"type": "function", "function": {"name": N}}; {"type": "function", "name": N} is read too
        Some(o) if o.get("type").and_then(Json::as_str) == Some("function") => match o.pointer("/function/name").or_else(|| o.get("name")).and_then(Json::as_str) {
            Some(n) if !n.is_empty() => Ok(ToolChoice::Named(n.to_string())),
            _ => Err("tool_choice of type \"function\" must name the function".into()),
        },
        Some(other) => Err(format!("tool_choice {other} is not supported (\"auto\", \"none\", \"required\" or a named function)")),
    }
}

/// The function names of a request's `tools` (empty: no tools). Only function tools are accepted: `{"type": "function", "function":
/// {"name": ..}}`, or the bare function object, which the Qwen4 template wraps itself.
pub fn tool_names(tools: Option<&Value>) -> Result<Vec<String>, String> {
    let Some(tools) = tools.filter(|t| !t.is_none() && !t.is_undefined()) else { return Ok(Vec::new()) };
    if tools.kind() != ValueKind::Seq {
        return Err("tools must be an array".into());
    }
    let mut names = Vec::new();
    for (i, t) in tools.try_iter().map_err(|e| e.to_string())?.enumerate() {
        if t.kind() != ValueKind::Map {
            return Err(format!("tools[{i}] must be an object"));
        }
        let ty = attr(&t, "type");
        if let Some(ty) = ty.as_str().filter(|ty| *ty != "function") {
            return Err(format!("tools[{i}]: type {ty:?} is not supported (only function tools)"));
        }
        let f = attr(&t, "function");
        let name = attr(if f.kind() == ValueKind::Map { &f } else { &t }, "name");
        match name.as_str().filter(|n| !n.is_empty()) {
            Some(n) => names.push(n.to_string()),
            None => return Err(format!("tools[{i}] names no function")),
        }
    }
    Ok(names)
}

/// OpenAI-style messages in the form chat templates read:
/// * `tool_calls[].function.arguments` sent as a JSON string becomes the object it holds (the Qwen4 template reads a mapping and
///   refuses anything else; a blank string is no arguments);
/// * content parts that are not text are left out: the server reads text only, and a request without tools drops them the same
///   way (the template would write picture, video or audio marks with nothing behind them).
///
/// The rest stays as sent.
pub fn template_messages(messages: &[Value]) -> Result<Vec<Value>, String> {
    messages_for(messages, false, false)
}

/// [`template_messages`]; `mistral`: arguments sent as a string stay one (that template writes a string as it is, so the prompt repeats a call
/// with the tokens the model wrote; another spacing would end the prefix the next turn can reuse), and the role "developer", which it refuses,
/// is read as "system". `pictures`: picture parts stay, the template writes a picture token for each.
fn messages_for(messages: &[Value], mistral: bool, pictures: bool) -> Result<Vec<Value>, String> {
    let mut out = Vec::with_capacity(messages.len());
    for (i, m) in messages.iter().enumerate() {
        if m.kind() != ValueKind::Map {
            return Err(format!("messages[{i}] must be an object"));
        }
        let mut m = m.clone();
        let content = attr(&m, "content");
        if content.kind() == ValueKind::Seq {
            let text: Vec<Value> = content.try_iter().map_err(|e| e.to_string())?.filter(|p| p.as_str().is_some() || match attr(p, "type").as_str() {
                Some("text") => true,
                Some("image_url" | "image") => pictures,
                _ => false,
            }).collect();
            if Some(text.len()) != content.len() {
                m = with_key(&m, "content", Value::from(text));
            }
        }
        if mistral && attr(&m, "role").as_str() == Some("developer") {
            m = with_key(&m, "role", Value::from("system"));
        }
        let m = &m;
        let calls = attr(m, "tool_calls");
        if mistral && calls.kind() == ValueKind::Seq || calls.is_none() || calls.is_undefined() {
            out.push(m.clone());
            continue;
        }
        if calls.kind() != ValueKind::Seq {
            return Err(format!("messages[{i}].tool_calls must be an array"));
        }
        let mut new_calls = Vec::new();
        for (j, c) in calls.try_iter().map_err(|e| e.to_string())?.enumerate() {
            // {"id", "type", "function": {"name", "arguments"}}; the template also reads {"name", "arguments"}
            let f = attr(&c, "function");
            let nested = f.kind() == ValueKind::Map;
            let args = attr(if nested { &f } else { &c }, "arguments");
            let Some(text) = args.as_str() else {
                new_calls.push(c);
                continue;
            };
            let parsed = if py_strip(text).is_empty() {
                Value::from_pairs(Vec::<(Value, Value)>::new())
            } else {
                let v: Value = serde_json::from_str(text).map_err(|e| format!("messages[{i}].tool_calls[{j}]: arguments is not JSON: {e}"))?;
                if v.kind() != ValueKind::Map {
                    return Err(format!("messages[{i}].tool_calls[{j}]: arguments must hold a JSON object"));
                }
                v
            };
            new_calls.push(if nested { with_key(&c, "function", with_key(&f, "arguments", parsed)) } else { with_key(&c, "arguments", parsed) });
        }
        out.push(with_key(m, "tool_calls", Value::from(new_calls)));
    }
    Ok(out)
}

/// What Python's `str.strip()` takes off: Unicode white space and, unlike Rust's `trim`, the separators U+001C to U+001F.
fn py_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

fn py_strip(s: &str) -> &str {
    s.trim_matches(py_space)
}

fn attr(v: &Value, key: &str) -> Value {
    v.get_attr(key).unwrap_or_default()
}

/// A copy of `map` with `key` set to `new`, the other entries and their order kept.
fn with_key(map: &Value, key: &str, new: Value) -> Value {
    let mut pairs: Vec<(Value, Value)> = Vec::new();
    for k in map.try_iter().into_iter().flatten() {
        let v = if k.as_str() == Some(key) { new.clone() } else { map.get_item(&k).unwrap_or_default() };
        pairs.push((k, v));
    }
    Value::from_pairs(pairs)
}

/// `{% generation %}` and `{% endgeneration %}` (transformers marks assistant text with them; they print their body unchanged) are not
/// minijinja tags: they become `{% if true %}` and `{% endif %}`, with the tag's whitespace marks kept.
fn pass_generation_tags(source: &str) -> String {
    let mut out = String::with_capacity(source.len());
    let mut rest = source;
    while let Some(open) = rest.find("{%") {
        let Some(len) = rest[open..].find("%}") else { break };
        let (tag, inner) = (&rest[open..open + len + 2], &rest[open + 2..open + len]);
        let mark = |c: Option<char>| c.filter(|c| matches!(c, '-' | '+')).map(String::from).unwrap_or_default();
        let word = match inner.trim_matches(|c: char| matches!(c, '-' | '+') || c.is_whitespace()) {
            "generation" => Some("if true"),
            "endgeneration" => Some("endif"),
            _ => None,
        };
        out.push_str(&rest[..open]);
        match word {
            Some(w) => out.push_str(&format!("{{%{} {w} {}%}}", mark(inner.chars().next()), mark(inner.chars().last()))),
            None => out.push_str(tag),
        }
        rest = &rest[open + len + 2..];
    }
    out.push_str(rest);
    out
}

/// `tojson` as transformers defines it for chat templates: `json.dumps(x, ensure_ascii=False, indent=indent)`.
fn tojson(value: Value, kwargs: Kwargs) -> Result<String, Error> {
    let indent: Option<usize> = kwargs.get("indent")?;
    if kwargs.get::<Option<bool>>("ensure_ascii")? == Some(true) {
        return Err(Error::new(ErrorKind::InvalidOperation, "tojson: ensure_ascii=true is not supported"));
    }
    kwargs.assert_all_used()?;
    let mut s = String::new();
    write_json(&mut s, &value, indent, 0)?;
    Ok(s)
}

/// `value` as Python's `json.dumps(value, ensure_ascii=False)` writes it.
pub fn to_json(value: &Value) -> Result<String, String> {
    let mut s = String::new();
    write_json(&mut s, value, None, 0).map_err(|e| e.to_string())?;
    Ok(s)
}

fn write_json(out: &mut String, v: &Value, indent: Option<usize>, depth: usize) -> Result<(), Error> {
    // between the items of a list or map at `depth`: Python writes ", " on one line, or "," and a new indented line
    let sep = |out: &mut String, first: bool, depth: usize| match indent {
        Some(n) => {
            out.push_str(if first { "\n" } else { ",\n" });
            out.push_str(&" ".repeat(n * depth));
        }
        None if !first => out.push_str(", "),
        None => {}
    };
    let close = |out: &mut String, empty: bool, depth: usize| {
        if let Some(n) = indent.filter(|_| !empty) {
            out.push('\n');
            out.push_str(&" ".repeat(n * depth));
        }
    };
    match v.kind() {
        ValueKind::Undefined | ValueKind::None => out.push_str("null"),
        ValueKind::Bool => out.push_str(if v.is_true() { "true" } else { "false" }),
        ValueKind::Number if v.is_integer() => out.push_str(&v.to_string()),
        ValueKind::Number => out.push_str(&py_float(f64::try_from(v.clone())?)),
        ValueKind::String => out.push_str(&json_str(v.as_str().unwrap_or(""))),
        ValueKind::Seq | ValueKind::Iterable => {
            out.push('[');
            let mut first = true;
            for item in v.try_iter()? {
                sep(out, first, depth + 1);
                write_json(out, &item, indent, depth + 1)?;
                first = false;
            }
            close(out, first, depth);
            out.push(']');
        }
        ValueKind::Map => {
            out.push('{');
            let mut first = true;
            for key in v.try_iter()? {
                sep(out, first, depth + 1);
                match key.as_str() {
                    Some(k) => out.push_str(&json_str(k)),
                    // json.dumps turns number, true, false and None keys into text
                    None => {
                        let mut k = String::new();
                        write_json(&mut k, &key, None, 0)?;
                        out.push_str(&json_str(&k));
                    }
                }
                out.push_str(": ");
                write_json(out, &v.get_item(&key)?, indent, depth + 1)?;
                first = false;
            }
            close(out, first, depth);
            out.push('}');
        }
        kind => return Err(Error::new(ErrorKind::InvalidOperation, format!("tojson: a value of kind {kind} cannot be written as JSON"))),
    }
    Ok(())
}

/// A JSON string literal: serde_json escapes what `json.dumps(ensure_ascii=False)` escapes (`"`, `\`, control characters).
pub fn json_str(s: &str) -> String {
    serde_json::to_string(s).unwrap_or_else(|_| "\"\"".into())
}

/// A float as Python's `repr` writes it: shortest digits that read back the same, fixed notation for exponents -4 to 15, else
/// `1e-05` / `1e+16`; integral values keep `.0`.
fn py_float(f: f64) -> String {
    if f.is_nan() {
        return "NaN".into();
    }
    if f.is_infinite() {
        return if f > 0.0 { "Infinity" } else { "-Infinity" }.into();
    }
    let sci = format!("{:e}", f.abs());
    let (mantissa, exp) = sci.split_once('e').unwrap_or((&sci, "0"));
    let exp: i32 = exp.parse().unwrap_or(0);
    let mut digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
    // Where the value lies exactly half way between two shortest forms, Rust's digits go up and Python's go to the even one
    // (642036133561539.25 is `...539.3` here and `...539.2` there). Only 16 and 17 digit forms can be such a tie.
    let last = digits.as_bytes()[digits.len() - 1];
    if digits.len() >= 16 && last % 2 == 1 {
        let exact: String = format!("{:.800e}", f.abs()).chars().take_while(|c| *c != 'e').filter(char::is_ascii_digit).collect();
        let mut lower = digits.clone().into_bytes();
        *lower.last_mut().unwrap() = last - 1;
        let (head, tail) = exact.split_at(digits.len());
        if head.as_bytes() == &lower[..] && tail.starts_with('5') && tail[1..].bytes().all(|b| b == b'0') {
            digits = String::from_utf8(lower).unwrap_or(digits);
        }
    }
    let sign = if f.is_sign_negative() { "-" } else { "" };
    let n = digits.len() as i32;
    if exp >= 16 || exp < -4 {
        let frac = digits[1..].trim_end_matches('0');
        format!("{sign}{}{}{frac}e{}{:02}", &digits[..1], if frac.is_empty() { "" } else { "." }, if exp < 0 { '-' } else { '+' }, exp.abs())
    } else if exp < 0 {
        format!("{sign}0.{}{digits}", "0".repeat((-exp - 1) as usize))
    } else if n <= exp + 1 {
        format!("{sign}{digits}{}.0", "0".repeat((exp + 1 - n) as usize))
    } else {
        format!("{sign}{}.{}", &digits[..(exp + 1) as usize], &digits[(exp + 1) as usize..])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::Deserialize;

    const TEMPLATE: &str = include_str!("../tests/data/qwen4-chat-template.jinja");
    const CASES: &str = include_str!("../tests/data/qwen4_chat_cases.json");

    #[derive(Deserialize)]
    struct Req {
        messages: Vec<Value>,
        tools: Option<Value>,
        tool_choice: Option<Json>,
        enable_thinking: bool,
    }

    #[derive(Deserialize)]
    struct Case {
        name: String,
        request: Req,
        expected: Option<String>,
        error: Option<String>,
    }

    fn check(cases: &str) -> usize {
        let t = ChatTemplate::new(TEMPLATE).unwrap();
        let cases: Vec<Case> = serde_json::from_str(cases).unwrap();
        for c in &cases {
            let got = t.chat_prompt(&c.request.messages, c.request.tools.as_ref(), c.request.tool_choice.as_ref(), c.request.enable_thinking);
            match (&c.expected, &c.error) {
                (Some(want), _) => assert_eq!(got.as_ref().map(|p| p.text.as_str()), Ok(want.as_str()), "case {}", c.name),
                (None, Some(why)) => assert_eq!(got.as_ref().map(|p| p.text.as_str()), Err(why), "case {}", c.name),
                (None, None) => panic!("case {} has neither a prompt nor an error", c.name),
            }
        }
        cases.len()
    }

    /// Every case of `scripts/qwen4/chat_cases.py`: the prompt is the jinja2 render, byte for byte, and what jinja2 refuses is refused
    /// with the template's message.
    #[test]
    fn prompts_match_the_jinja2_renders() {
        assert_eq!(check(CASES), 31);
    }

    /// More cases of the same form from a file outside the repository (`LB_CHAT_CASES=<file>`, for one written by
    /// `scripts/qwen4/chat_fuzz.py`); nothing to do without it.
    #[test]
    fn prompts_match_extra_cases() {
        if let Ok(p) = std::env::var("LB_CHAT_CASES") {
            let n = check(&std::fs::read_to_string(&p).unwrap());
            eprintln!("{n} cases of {p} match");
        }
    }

    #[test]
    fn tojson_writes_what_python_writes() {
        let v: Value = serde_json::from_str(r#"{"b": [1, 2.5, -0.0, 1e16, 1e-5, 123456.789, 1.5e300, 0.0001, 1e15], "a": {"x": null, "y": true, "é": "q\"\n\u0001<&'>\u007f"}, "e": [], "o": {}}"#).unwrap();
        assert_eq!(to_json(&v).unwrap(), "{\"b\": [1, 2.5, -0.0, 1e+16, 1e-05, 123456.789, 1.5e+300, 0.0001, 1000000000000000.0], \"a\": {\"x\": null, \"y\": true, \"é\": \"q\\\"\\n\\u0001<&'>\u{7f}\"}, \"e\": [], \"o\": {}}");
        let env = ChatTemplate::new("{{ v | tojson(indent=2) }}").unwrap().env;
        let got = env.get_template("chat").unwrap().render(context! { v => v }).unwrap();
        assert_eq!(got, "{\n  \"b\": [\n    1,\n    2.5,\n    -0.0,\n    1e+16,\n    1e-05,\n    123456.789,\n    1.5e+300,\n    0.0001,\n    1000000000000000.0\n  ],\n  \"a\": {\n    \"x\": null,\n    \"y\": true,\n    \"é\": \"q\\\"\\n\\u0001<&'>\u{7f}\"\n  },\n  \"e\": [],\n  \"o\": {}\n}");
    }

    /// Values with their Python `repr` (each line checked with python3): notation switch points, 17-digit forms, and ties
    /// between two shortest forms, where Python takes the even digit.
    #[test]
    fn floats_are_written_as_python_writes_them() {
        for (f, want) in [
            (0.0, "0.0"), (-0.0, "-0.0"), (1.0, "1.0"), (-2.5, "-2.5"), (100.0, "100.0"), (0.1, "0.1"), (0.30000000000000004, "0.30000000000000004"),
            (1e15, "1000000000000000.0"), (9999999999999998.0, "9999999999999998.0"), (1e16, "1e+16"), (1.5e16, "1.5e+16"), (1e22, "1e+22"),
            (0.0001, "0.0001"), (0.00012345, "0.00012345"), (1e-5, "1e-05"), (1.5e-7, "1.5e-07"), (5e-324, "5e-324"), (1.7976931348623157e308, "1.7976931348623157e+308"),
            (123456789.12345679, "123456789.12345679"), (96783426.79409721, "96783426.79409721"), (0.9258128470566863, "0.9258128470566863"),
            (642036133561539.25, "642036133561539.2"), (-642036133561539.25, "-642036133561539.2"), (642036133561539.75, "642036133561539.8"),
            (9007199254740993.0, "9007199254740992.0"), (4503599627370497.5, "4503599627370498.0"), (1.2345678901234567e-5, "1.2345678901234568e-05"),
        ] {
            assert_eq!(py_float(f), want, "{f:e}");
        }
    }

    /// `trim` and `.strip()` take off what Python takes off (the expected text is jinja2's).
    #[test]
    fn trimming_is_pythons() {
        let t = ChatTemplate::new("[{{ x | trim }}][{{ x.strip() }}][{{ x.lstrip() }}][{{ x.rstrip() }}][{{ x | trim('ab') }}][{{ x.strip('a ') }}]").unwrap();
        let x = "a\u{1c} \n\u{a0}b c\u{3000}\u{1f}\u{85}\tb";
        let got = t.env.get_template("chat").unwrap().render(context! { x => x }).unwrap();
        assert_eq!(got, "[a\u{1c} \n\u{a0}b c\u{3000}\u{1f}\u{85}\tb][a\u{1c} \n\u{a0}b c\u{3000}\u{1f}\u{85}\tb][a\u{1c} \n\u{a0}b c\u{3000}\u{1f}\u{85}\tb][a\u{1c} \n\u{a0}b c\u{3000}\u{1f}\u{85}\tb][\u{1c} \n\u{a0}b c\u{3000}\u{1f}\u{85}\t][\u{1c} \n\u{a0}b c\u{3000}\u{1f}\u{85}\tb]");
        let y = "\u{1c} \n\u{a0}b c\u{3000}\u{1f}\u{85}\t";
        let got = t.env.get_template("chat").unwrap().render(context! { x => y }).unwrap();
        assert_eq!(got, "[b c][b c][b c\u{3000}\u{1f}\u{85}\t][\u{1c} \n\u{a0}b c][\u{1c} \n\u{a0}b c\u{3000}\u{1f}\u{85}\t][\u{1c} \n\u{a0}b c\u{3000}\u{1f}\u{85}\t]");
    }

    #[test]
    fn generation_tags_become_plain_blocks() {
        assert_eq!(pass_generation_tags("a{%- generation -%}b{% endgeneration %}c{%generation+%}{% if add_generation_prompt %}"), "a{%- if true -%}b{% endif %}c{% if true +%}{% if add_generation_prompt %}");
        let t = ChatTemplate::new("x\n{% generation %}\n  body\n{% endgeneration %}\ny\n").unwrap();
        assert_eq!(t.render(&[], None, false).unwrap(), "x\n  body\ny");
    }

    #[test]
    fn tool_choice_and_tools_are_checked() {
        let t = ChatTemplate::new(TEMPLATE).unwrap();
        let msgs: Vec<Value> = serde_json::from_str(r#"[{"role": "user", "content": "hi"}]"#).unwrap();
        let tools: Value = serde_json::from_str(r#"[{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {}}}}]"#).unwrap();
        let ask = |tools: Option<&Value>, choice: Json, think: bool| t.chat_prompt(&msgs, tools, Some(&choice), think);
        let j = |s: &str| serde_json::from_str::<Json>(s).unwrap();
        // auto and none; none leaves the tools out
        let auto = ask(Some(&tools), j("\"auto\""), true).unwrap();
        assert!(auto.tools_on && auto.forced.is_none() && auto.text.contains("<tools>"));
        let none = ask(Some(&tools), j("\"none\""), true).unwrap();
        assert!(!none.tools_on && none.forced.is_none() && !none.text.contains("<tools>"));
        assert_eq!(none.text, t.chat_prompt(&msgs, None, None, true).unwrap().text);
        // required and named: the call is opened in the prompt, thinking off only
        assert_eq!(ask(Some(&tools), j("\"required\""), false).unwrap().forced.as_deref(), Some("<tool_call>\n<function"));
        let named = ask(Some(&tools), j(r#"{"type": "function", "function": {"name": "f"}}"#), false).unwrap();
        assert!(named.text.ends_with("<think></think><tool_call>\n<function=f>\n") && named.tools_on);
        assert!(ask(Some(&tools), j("\"required\""), true).unwrap_err().contains("thinking off"));
        assert!(ask(Some(&tools), j(r#"{"type": "function", "function": {"name": "g"}}"#), false).unwrap_err().contains("not in tools"));
        assert!(ask(None, j("\"required\""), false).unwrap_err().contains("no tools"));
        assert!(ask(Some(&tools), j("\"sometimes\""), false).unwrap_err().contains("not supported"));
        assert!(ask(Some(&tools), j(r#"{"type": "allowed_tools"}"#), false).unwrap_err().contains("not supported"));
        // tools that are not function tools
        let bad = |s: &str| t.chat_prompt(&msgs, Some(&serde_json::from_str::<Value>(s).unwrap()), None, false).unwrap_err();
        assert!(bad(r#"{"type": "function"}"#).contains("must be an array"));
        assert!(bad(r#"[{"type": "web_search"}]"#).contains("only function tools"));
        assert!(bad(r#"[{"type": "function", "function": {}}]"#).contains("names no function"));
        assert!(bad(r#"["f"]"#).contains("must be an object"));
        // an empty list is no tools
        assert!(!t.chat_prompt(&msgs, Some(&serde_json::from_str::<Value>("[]").unwrap()), None, false).unwrap().tools_on);
    }

    #[test]
    fn arguments_that_are_not_an_object_are_refused() {
        let t = ChatTemplate::new(TEMPLATE).unwrap();
        let msgs = |args: &str| -> Vec<Value> {
            serde_json::from_str(&format!(r#"[{{"role": "user", "content": "hi"}}, {{"role": "assistant", "content": "", "tool_calls": [{{"id": "a", "type": "function", "function": {{"name": "f", "arguments": {args}}}}}]}}]"#)).unwrap()
        };
        assert!(t.chat_prompt(&msgs(r#""{\"a\": 1}""#), None, None, false).unwrap().text.contains("<parameter=a>\n1\n</parameter>"));
        assert!(t.chat_prompt(&msgs(r#""[1, 2]""#), None, None, false).unwrap_err().contains("must hold a JSON object"));
        assert!(t.chat_prompt(&msgs(r#""{not json""#), None, None, false).unwrap_err().contains("is not JSON"));
        // a list sent directly reaches the template, which refuses it
        assert_eq!(t.chat_prompt(&msgs("[1, 2]"), None, None, false).unwrap_err(), "Unexpected argument types. Expected dict.");
    }

    /// Every case of `scripts/glimmer/chat_cases.py`, Muse Glimmer's template: byte for byte what jinja2 writes, and refused where it refuses.
    #[test]
    fn glimmer_prompts_match_the_jinja2_renders() {
        #[derive(Deserialize)]
        struct Req {
            messages: Vec<Value>,
            tools: Option<Value>,
            effort: String,
        }
        #[derive(Deserialize)]
        struct Case {
            name: String,
            request: Req,
            expected: Option<String>,
            error: Option<String>,
        }
        let t = ChatTemplate::new(include_str!("../tests/data/glimmer-chat-template.jinja")).unwrap();
        let cases: Vec<Case> = serde_json::from_str(include_str!("../tests/data/glimmer_chat_cases.json")).unwrap();
        assert!(cases.len() >= 15);
        for c in &cases {
            let more = context! { bos_token => "<|begin_of_text|>", reasoning_effort => c.request.effort.as_str(), current_date => "2026-12-29" };
            let got = t.render_with(&template_messages(&c.request.messages).unwrap(), c.request.tools.as_ref(), more);
            match (&c.expected, &c.error) {
                (Some(want), _) => assert_eq!(got.as_deref(), Ok(want.as_str()), "case {}", c.name),
                (None, why) => assert_eq!(got.as_ref().err(), why.as_ref(), "case {}", c.name),
            }
        }
        // no date given: today's, by the clock
        let got = t.render_with(&[context! { role => "user", content => "x" }], None, context! { bos_token => "" }).unwrap();
        let day = got.split_once("Current date: ").unwrap().1.split_once('.').unwrap().0;
        assert!(day.len() == 10 && day.starts_with("20") && day.as_bytes()[4] == b'-', "{day}");
    }
}

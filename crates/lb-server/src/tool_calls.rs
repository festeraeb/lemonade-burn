//! Tool calls in a reply. The Qwen4 template (`tokenizer.chat_template` of the GGUF) has the model write a call as
//!
//! ```text
//! <tool_call>
//! <function=NAME>
//! <parameter=KEY>
//! VALUE
//! </parameter>
//! </function>
//! </tool_call>
//! ```
//!
//! with a text value written as it is and any other value as JSON. [`ToolSplit`] takes the calls out of the reply text and gives
//! them as OpenAI function calls (`arguments` as the text of one JSON object); the rest stays content. A value is text when the
//! tool's schema says its parameter is a string, else it is read as JSON when it parses as JSON and as text when it does not.
//! A `<tool_call>` block holding JSON objects `{"name": .., "arguments": {..}}` (the older Qwen form; Inkling 2 with `args`) is read too.
//! A block that is not a call is given back as content, unchanged. Text arrives in chunks: nothing of a block, or of what may be
//! the start of one, is sent as content before it is known what it is.
//!
//! Mistral v15 ([`ToolSplit::mistral`]) writes `[TOOL_CALLS]NAME[ARGS]{..}` (an optional `[CALL_ID]ID` before `[ARGS]`), one after the
//! other, with no closing tag: a call ends with the brace that closes its JSON object. The arguments stay as the model wrote them.

use minijinja::value::ValueKind;
use serde_json::Value as Json;
use std::collections::{HashMap, HashSet};

const OPEN: &str = "<tool_call>";
const CLOSE: &str = "</tool_call>";

#[derive(Debug, Clone, PartialEq)]
pub struct ToolCall {
    pub name: String,
    /// The arguments: the text of one JSON object, keys in the order the model wrote them.
    pub arguments: String,
}

pub struct ToolSplit {
    /// function name -> its parameters that the schema declares as strings
    text_params: HashMap<String, HashSet<String>>,
    buf: String,
    /// `buf` starts with `<tool_call>` and its end has not arrived
    in_block: bool,
    /// how far into `buf` the closing tag was already looked for (a long block is not searched again from its start)
    searched: usize,
    /// whitespace between the text and that block: dropped before a call, content before a block that is none
    gap: String,
    /// whitespace right after a call is dropped, also when it arrives in a later chunk
    after_call: bool,
    /// Mistral's form instead of the tags above
    mistral: bool,
    /// Mistral: how far the JSON object of the call in `buf` was read
    json: Braces,
}

const M_OPEN: &str = "[TOOL_CALLS]";
const M_ARGS: &str = "[ARGS]";
const M_ID: &str = "[CALL_ID]";

/// Finds the end of a JSON object that arrives in pieces: how many bytes were looked at, the open braces, whether inside a string.
#[derive(Default)]
struct Braces {
    at: usize,
    depth: usize,
    text: bool,
    escaped: bool,
}

impl Braces {
    /// The byte after the brace that closes the object `s` starts with; `None`: not there yet (the next call goes on where this one ended).
    fn end(&mut self, s: &str) -> Option<usize> {
        for (i, b) in s.bytes().enumerate().skip(self.at) {
            self.at = i + 1;
            match (self.text, b) {
                (true, _) if self.escaped => self.escaped = false,
                (true, b'\\') => self.escaped = true,
                (_, b'"') => self.text = !self.text,
                (false, b'{') => self.depth += 1,
                (false, b'}') => {
                    self.depth = self.depth.saturating_sub(1);
                    if self.depth == 0 {
                        return Some(i + 1);
                    }
                }
                _ => {}
            }
        }
        None
    }
}

/// Function name -> its parameters that the schema declares as strings.
pub fn text_params(tools: Option<&Json>) -> HashMap<String, HashSet<String>> {
    let mut all = HashMap::new();
    for t in tools.and_then(Json::as_array).into_iter().flatten() {
        let f = t.get("function").filter(|f| f.is_object()).unwrap_or(t);
        let Some(name) = f.get("name").and_then(Json::as_str) else { continue };
        let props = f.pointer("/parameters/properties").and_then(Json::as_object);
        let text: HashSet<String> = props.into_iter().flatten().filter(|(_, schema)| only_string(schema)).map(|(k, _)| k.clone()).collect();
        all.insert(name.to_string(), text);
    }
    all
}

/// Length of the longest suffix of `s` that is a proper prefix of `tag`.
pub fn tag_prefix_len(s: &str, tag: &str) -> usize {
    (1..tag.len()).rev().find(|&n| s.len() >= n && s.is_char_boundary(s.len() - n) && tag.starts_with(&s[s.len() - n..])).unwrap_or(0)
}

impl ToolSplit {
    /// `tools`: the request's `tools` array (function tools, or bare function objects); only the parameter types are read.
    pub fn new(tools: Option<&Json>) -> Self {
        Self { text_params: text_params(tools), buf: String::new(), in_block: false, searched: 0, gap: String::new(), after_call: false, mistral: false, json: Braces::default() }
    }

    /// The reader of `[TOOL_CALLS]NAME[ARGS]{..}`.
    pub fn mistral() -> Self {
        Self { mistral: true, ..Self::new(None) }
    }

    /// The call `buf` starts with: its name, the start of its arguments and its end. `Ok(None)`: more text is needed; `Err(n)`: no call, the
    /// first `n` bytes are plain text.
    fn mistral_call(&mut self, last: bool) -> Result<Option<(ToolCall, usize)>, usize> {
        let head = M_OPEN.len();
        let Some(a) = self.buf[head..].find(M_ARGS).map(|i| head + i) else {
            // a name is one short line: anything else is text that holds the tag
            let odd = self.buf[head..].contains('\n') || self.buf[head..].contains(M_OPEN);
            return if last || odd { Err(head) } else { Ok(None) };
        };
        let name = self.buf[head..a].split(M_ID).next().unwrap_or("").trim().to_string();
        if name.is_empty() || name.contains(['\n', '[', '{']) {
            return Err(a + M_ARGS.len());
        }
        let body = &self.buf[a + M_ARGS.len()..];
        let lead = body.len() - body.trim_start().len();
        let from = a + M_ARGS.len() + lead;
        match body[lead..].chars().next() {
            None => return if last { Err(self.buf.len()) } else { Ok(None) },
            Some('{') => {}
            Some(_) => return Err(from),
        }
        match self.json.end(&self.buf[from..]) {
            None => {
                if last {
                    Err(self.buf.len())
                } else {
                    Ok(None)
                }
            }
            Some(n) => {
                let arguments = self.buf[from..from + n].to_string();
                if serde_json::from_str::<serde::de::IgnoredAny>(&arguments).is_err() {
                    return Err(from + n);
                }
                Ok(Some((ToolCall { name, arguments }, from + n)))
            }
        }
    }

    fn push_mistral(&mut self, t: &str, last: bool) -> (String, Vec<ToolCall>) {
        self.buf.push_str(t);
        let (mut out, mut calls) = (String::new(), Vec::new());
        loop {
            if self.in_block {
                match self.mistral_call(last) {
                    Ok(None) => break,
                    Ok(Some((c, end))) => {
                        calls.push(c);
                        self.gap.clear();
                        self.buf.drain(..end);
                        self.after_call = true;
                    }
                    Err(n) => {
                        out.push_str(&std::mem::take(&mut self.gap));
                        out.extend(self.buf.drain(..n));
                    }
                }
                self.json = Braces::default();
                self.in_block = false;
                continue;
            }
            if self.after_call {
                let lead = self.buf.len() - self.buf.trim_start().len();
                self.buf.drain(..lead);
                self.after_call = self.buf.is_empty();
            }
            if let Some(i) = self.buf.find(M_OPEN) {
                let text = self.buf[..i].trim_end().len();
                out.push_str(&self.buf[..text]);
                self.gap = self.buf[text..i].to_string();
                self.buf.drain(..i);
                self.in_block = true;
                continue;
            }
            let n = if last { self.buf.len() } else { self.buf[..self.buf.len() - tag_prefix_len(&self.buf, M_OPEN)].trim_end().len() };
            out.extend(self.buf.drain(..n));
            break;
        }
        (out, calls)
    }

    /// Feed reply text (reasoning already taken out); returns the content ready to send and the calls completed by it.
    /// `last` ends the reply: what was held back is resolved.
    pub fn push(&mut self, t: &str, last: bool) -> (String, Vec<ToolCall>) {
        if self.mistral {
            return self.push_mistral(t, last);
        }
        self.buf.push_str(t);
        let (mut out, mut calls) = (String::new(), Vec::new());
        loop {
            if self.in_block {
                let from = self.searched.max(OPEN.len());
                let (end, closed) = match self.buf[from..].find(CLOSE) {
                    Some(i) => (from + i, true),
                    // the reply ended inside a block: still a call when everything but the closing tag is there
                    None if last => (self.buf.len(), false),
                    None => {
                        // the tag may have begun: go back by less than its length, to a character boundary
                        self.searched = self.buf.len().saturating_sub(CLOSE.len() - 1).max(from);
                        while !self.buf.is_char_boundary(self.searched) {
                            self.searched -= 1;
                        }
                        break;
                    }
                };
                self.searched = 0;
                let block: String = self.buf.drain(..end + if closed { CLOSE.len() } else { 0 }).collect();
                let gap = std::mem::take(&mut self.gap);
                match self.parse_block(&block[OPEN.len()..end]) {
                    Some(mut c) => {
                        calls.append(&mut c);
                        self.after_call = true;
                    }
                    None => {
                        out.push_str(&gap);
                        out.push_str(&block);
                    }
                }
                self.in_block = false;
                continue;
            }
            if self.after_call {
                let rest = self.buf.trim_start().to_string();
                self.buf = rest;
                if !self.buf.is_empty() {
                    self.after_call = false;
                }
            }
            if let Some(i) = self.buf.find(OPEN) {
                let text = self.buf[..i].trim_end().len();
                out.push_str(&self.buf[..text]);
                self.gap = self.buf[text..i].to_string();
                self.buf.drain(..i);
                self.in_block = true;
                continue;
            }
            // no block in sight: hold back what may be the start of one, and the whitespace before it
            let n = if last { self.buf.len() } else { self.buf[..self.buf.len() - tag_prefix_len(&self.buf, OPEN)].trim_end().len() };
            out.push_str(&self.buf[..n]);
            self.buf.drain(..n);
            break;
        }
        (out, calls)
    }

    /// The calls of one block (the text between the tags), or `None` when it is not a well-formed call.
    fn parse_block(&self, body: &str) -> Option<Vec<ToolCall>> {
        let mut rest = body.trim();
        // The model sometimes writes the opening tag twice ("...for you.<tool_call><tool_call>\n<function=..."; Qwen4 on
        // c1, 2026-12-22, 3 of 3 runs of one prompt): the block then starts with a second tag. It is still one call.
        while let Some(inner) = rest.strip_prefix(OPEN) {
            rest = inner.trim_start();
        }
        if rest.starts_with('{') {
            return json_calls(rest);
        }
        let mut calls = Vec::new();
        while !rest.is_empty() {
            let (name, mut r) = rest.strip_prefix("<function=")?.split_once('>')?;
            let name = tag_name(name)?;
            let text = self.text_params.get(name);
            let mut args: Vec<(&str, String)> = Vec::new();
            r = r.trim_start();
            while let Some(p) = r.strip_prefix("<parameter=") {
                let (key, p) = p.split_once('>')?;
                let (raw, p) = p.split_once("</parameter>")?;
                let key = tag_name(key)?;
                let value = value_json(raw, text.is_some_and(|t| t.contains(key)));
                // a key written twice: the later value, at the first place
                match args.iter_mut().find(|(k, _)| *k == key) {
                    Some(a) => a.1 = value,
                    None => args.push((key, value)),
                }
                r = p.trim_start();
            }
            // `</function>` may be missing only at the very end of the block
            rest = match r.strip_prefix("</function>") {
                Some(x) => x.trim_start(),
                None if r.is_empty() => r,
                None => return None,
            };
            let fields: Vec<String> = args.iter().map(|(k, v)| format!("{}: {v}", crate::chat_template::json_str(k))).collect();
            calls.push(ToolCall { name: name.to_string(), arguments: format!("{{{}}}", fields.join(", ")) });
        }
        (!calls.is_empty()).then_some(calls)
    }
}

/// A function or parameter name out of a tag: not empty, on one line, no tag inside.
fn tag_name(s: &str) -> Option<&str> {
    let s = s.trim();
    (!s.is_empty() && !s.contains(['<', '\n'])).then_some(s)
}

/// A parameter's value as JSON text. The template writes `<parameter=K>\n`, the value, `\n</parameter>`: one newline on each side
/// belongs to the format, anything more to the value. A text parameter becomes a JSON string. Any other is kept as the model wrote
/// it when that is JSON (Python's `True`, `False`, `None` are read as well), and becomes a JSON string when it is not.
fn value_json(raw: &str, text: bool) -> String {
    let v = raw.strip_prefix('\n').unwrap_or(raw);
    plain_value(v.strip_suffix('\n').unwrap_or(v), text)
}

/// [`value_json`] for a format that puts nothing around the value.
pub fn plain_value(v: &str, text: bool) -> String {
    if !text {
        let t = v.trim();
        if serde_json::from_str::<serde::de::IgnoredAny>(t).is_ok() {
            return t.to_string();
        }
        match t {
            "True" => return "true".into(),
            "False" => return "false".into(),
            "None" => return "null".into(),
            _ => {}
        }
    }
    crate::chat_template::json_str(v)
}

/// Whether a parameter's schema allows nothing but a string.
pub fn only_string(schema: &Json) -> bool {
    let all = |v: Option<&Json>, f: &dyn Fn(&Json) -> bool| v.and_then(Json::as_array).is_some_and(|a| !a.is_empty() && a.iter().all(f));
    match schema.get("type") {
        Some(Json::String(t)) => t == "string",
        Some(types) => all(Some(types), &|t| t == "string"),
        None => {
            schema.get("const").is_some_and(Json::is_string)
                || all(schema.get("enum"), &Json::is_string)
                || all(schema.get("anyOf"), &only_string)
                || all(schema.get("oneOf"), &only_string)
        }
    }
}

/// The calls of a block written as JSON: one object or several. A call the prompt opened has no closing tag of its own, so the next call's
/// opening tag may stand between two of them. Anything else beside the objects: no call.
fn json_calls(body: &str) -> Option<Vec<ToolCall>> {
    let mut rest = body;
    let mut calls = Vec::new();
    while !rest.is_empty() {
        let mut objects = serde_json::Deserializer::from_str(rest).into_iter::<minijinja::Value>();
        calls.push(json_call(&objects.next()?.ok()?)?);
        rest = rest[objects.byte_offset()..].trim_start();
        rest = rest.strip_prefix(OPEN).unwrap_or(rest).trim_start();
    }
    Some(calls)
}

/// `{"name": .., "arguments": {..}}`; Inkling 2 writes `args`. They may also be a string holding the object, or be left out.
fn json_call(v: &minijinja::Value) -> Option<ToolCall> {
    let name = v.get_attr("name").ok()?.as_str().filter(|n| !n.is_empty())?.to_string();
    let args = match v.get_attr("arguments").ok()? {
        a if a.is_undefined() => v.get_attr("args").ok()?,
        a => a,
    };
    let args = match args.as_str() {
        Some(s) => serde_json::from_str::<minijinja::Value>(s).ok()?,
        None => args,
    };
    let arguments = match args.kind() {
        ValueKind::Undefined | ValueKind::None => "{}".to_string(),
        ValueKind::Map => crate::chat_template::to_json(&args).ok()?,
        _ => return None,
    };
    Some(ToolCall { name, arguments })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn tools() -> Json {
        json!([
            {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "day": {"type": "string"}}}}},
            {"type": "function", "function": {"name": "find_files", "parameters": {"type": "object", "properties": {"folder": {"type": "string"}, "pattern": {"type": "string"}, "limit": {"type": "integer"}}}}},
            {"type": "function", "function": {"name": "set_valve", "parameters": {"type": "object", "properties": {
                "id": {"type": "integer"}, "open": {"type": "boolean"}, "ratio": {"type": "number"}, "tags": {"type": "array"}, "options": {"type": "object"},
                "note": {"type": ["string", "null"]}, "mode": {"enum": ["slow", "fast"]}, "code": {"anyOf": [{"type": "string"}, {"const": "x"}]}}}}},
            {"name": "bare", "parameters": {"type": "object", "properties": {"text": {"type": "string"}}}}
        ])
    }

    /// The whole reply in the given chunks: `(content, calls)`. Content sent before the end never stops inside a tag and never holds
    /// half a block (a whole block that is no call may be content).
    fn run(chunks: &[&str]) -> (String, Vec<ToolCall>) {
        let mut sp = ToolSplit::new(Some(&tools()));
        let (mut content, mut calls) = (String::new(), Vec::new());
        for (i, ch) in chunks.iter().enumerate() {
            let (c, mut k) = sp.push(ch, false);
            assert_eq!(tag_prefix_len(&c, OPEN), 0, "chunk {i} sent the start of a tag: {c:?}");
            assert_eq!(c.matches(OPEN).count(), c.matches(CLOSE).count(), "chunk {i} sent half a block: {c:?}");
            content += &c;
            calls.append(&mut k);
        }
        let (c, mut k) = sp.push("", true);
        content += &c;
        calls.append(&mut k);
        (content, calls)
    }

    fn call(name: &str, arguments: &str) -> ToolCall {
        ToolCall { name: name.into(), arguments: arguments.into() }
    }

    const ONE: &str = "<tool_call>\n<function=get_weather>\n<parameter=city>\nOslo\n</parameter>\n<parameter=day>\n2026-12-24\n</parameter>\n</function>\n</tool_call>";

    #[test]
    fn one_call() {
        assert_eq!(run(&[ONE]), (String::new(), vec![call("get_weather", r#"{"city": "Oslo", "day": "2026-12-24"}"#)]));
    }

    /// Inkling 2 names the arguments `args`; its calls reach this reader as blocks with one JSON object (`lb_model::text`).
    #[test]
    fn json_calls_with_args() {
        let one = r#"<tool_call>{"name":"get_weather","args":{"day":"2026-12-24","city":"Oslo"}}</tool_call>"#;
        assert_eq!(run(&[one]), (String::new(), vec![call("get_weather", r#"{"day": "2026-12-24", "city": "Oslo"}"#)]));
        assert_eq!(run(&["I will check.<tool", r#"_call>{"name":"find_files","ar"#, r#"gs":{"limit":20,"deep":{"b":1.5,"a":[true,null]}}}</tool_"#, "call>"]), ("I will check.".into(), vec![call("find_files", r#"{"limit": 20, "deep": {"b": 1.5, "a": [true, null]}}"#)]));
        // no arguments at all
        assert_eq!(run(&[r#"<tool_call>{"name":"bare","args":{}}</tool_call><tool_call>{"name":"bare"}</tool_call>"#]), (String::new(), vec![call("bare", "{}"), call("bare", "{}")]));
        // a call the prompt opened has no closing tag of its own: another one may follow it
        assert_eq!(run(&[r#"<tool_call>{"name":"bare","args":"#, r#"{"text":"a"}}"#]), (String::new(), vec![call("bare", r#"{"text": "a"}"#)]));
        assert_eq!(run(&[r#"<tool_call>{"name":"bare","args":"#, r#"{"text":"a"}}<tool_call>{"name":"get_weather","args":{"city":"Oslo"}}</tool_call>"#]), (String::new(), vec![call("bare", r#"{"text": "a"}"#), call("get_weather", r#"{"city": "Oslo"}"#)]));
        // broken JSON, or something after the object that is no call: the text stays as it is
        for bad in [r#"<tool_call>{"name":"bare","args":{"text":}}</tool_call>"#, r#"<tool_call>{"name":"bare","args":{}} and more</tool_call>"#, r#"<tool_call>{"args":{}}</tool_call>"#] {
            assert_eq!(run(&[bad]), (bad.to_string(), vec![]));
        }
    }

    #[test]
    fn two_calls() {
        let second = "<tool_call>\n<function=find_files>\n<parameter=folder>\n/srv/logs\n</parameter>\n<parameter=pattern>\n*.log\n</parameter>\n<parameter=limit>\n20\n</parameter>\n</function>\n</tool_call>";
        let want = vec![call("get_weather", r#"{"city": "Oslo", "day": "2026-12-24"}"#), call("find_files", r#"{"folder": "/srv/logs", "pattern": "*.log", "limit": 20}"#)];
        // as the template writes them (nothing between the blocks), and with a line break between
        assert_eq!(run(&[ONE, second]), (String::new(), want.clone()));
        assert_eq!(run(&[ONE, "\n", second, "\n"]), (String::new(), want.clone()));
        // two functions inside one block are two calls
        let both = format!("{}{}", &ONE[..ONE.len() - CLOSE.len()], &second[OPEN.len()..]);
        assert_eq!(run(&[&both]), (String::new(), want));
    }

    #[test]
    fn text_before_and_after_a_call() {
        let (content, calls) = run(&["I will look it up.\n\n", ONE]);
        assert_eq!((content.as_str(), calls.len()), ("I will look it up.", 1));
        let (content, calls) = run(&["Before. ", ONE, "\nAfter."]);
        assert_eq!((content.as_str(), calls.len()), ("Before.After.", 1));
        // no call: the text is untouched, trailing whitespace and angle brackets included
        assert_eq!(run(&["a < b and <tool is not a tag \n", " \n"]), ("a < b and <tool is not a tag \n \n".to_string(), vec![]));
    }

    #[test]
    fn an_opening_tag_written_twice_is_still_one_call() {
        // The reply c1 returned as plain text on 2026-12-22.
        let reply = "I'll check the current weather in Marquette for you.<tool_call><tool_call>\n<function=get_weather>\n<parameter=place>\nMarquette\n</parameter>\n</function>\n</tool_call>";
        let (content, calls) = run(&[reply]);
        assert_eq!(content, "I'll check the current weather in Marquette for you.");
        assert_eq!(calls, vec![call("get_weather", r#"{"place": "Marquette"}"#)]);
        // The same in pieces, as a stream delivers it, and with three tags.
        assert_eq!(run(&["ok <tool_", "call><tool_call>\n<function=ping>\n</func", "tion>\n</tool_call>"]).1, vec![call("ping", "{}")]);
        assert_eq!(run(&["<tool_call><tool_call> <tool_call><function=ping></function></tool_call>"]).1, vec![call("ping", "{}")]);
    }

    #[test]
    fn values_follow_the_schema() {
        let reply = "<tool_call>\n<function=set_valve>\n<parameter=id>\n7\n</parameter>\n<parameter=open>\ntrue\n</parameter>\n<parameter=ratio>\n0.25\n</parameter>\n\
            <parameter=tags>\n[\"a b\", \"éè 温度\", \"<x> & 'y' \\\"z\\\"\"]\n</parameter>\n<parameter=options>\n{\"mode\": \"slow\", \"steps\": [1, 2.5, null, false], \"deep\": {\"k\": \"v\"}}\n</parameter>\n\
            <parameter=note>\nnull\n</parameter>\n<parameter=mode>\nfast\n</parameter>\n<parameter=code>\n12\n</parameter>\n<parameter=extra>\n12\n</parameter>\n</function>\n</tool_call>";
        let (content, calls) = run(&[reply]);
        assert_eq!(content, "");
        assert_eq!(calls.len(), 1);
        // the model's own text of each JSON value is kept, in the order written
        assert_eq!(
            calls[0].arguments,
            "{\"id\": 7, \"open\": true, \"ratio\": 0.25, \"tags\": [\"a b\", \"éè 温度\", \"<x> & 'y' \\\"z\\\"\"], \"options\": {\"mode\": \"slow\", \"steps\": [1, 2.5, null, false], \"deep\": {\"k\": \"v\"}}, \"note\": null, \"mode\": \"fast\", \"code\": \"12\", \"extra\": 12}"
        );
        let v: Json = serde_json::from_str(&calls[0].arguments).unwrap();
        assert_eq!(v, json!({"id": 7, "open": true, "ratio": 0.25, "tags": ["a b", "éè 温度", "<x> & 'y' \"z\""], "options": {"mode": "slow", "steps": [1, 2.5, null, false], "deep": {"k": "v"}}, "note": null, "mode": "fast", "code": "12", "extra": 12}));
    }

    #[test]
    fn text_values_keep_their_own_whitespace_and_digits() {
        // a string parameter that looks like a number, JSON or a keyword stays text; only the format's two newlines go
        let reply = "<tool_call>\n<function=find_files>\n<parameter=folder>\nline one\nline two\n\n</parameter>\n<parameter=pattern>\n  0042  \n</parameter>\n</function>\n</tool_call>\
            <tool_call>\n<function=get_weather>\n<parameter=city>\n\n</parameter>\n<parameter=day>\n{\"a\": 1}\n</parameter>\n</function>\n</tool_call>\
            <tool_call>\n<function=bare>\n<parameter=text>true</parameter>\n</function>\n</tool_call>";
        let (_, calls) = run(&[reply]);
        assert_eq!(calls, vec![
            call("find_files", r#"{"folder": "line one\nline two\n", "pattern": "  0042  "}"#),
            call("get_weather", r#"{"city": "", "day": "{\"a\": 1}"}"#),
            call("bare", r#"{"text": "true"}"#),
        ]);
    }

    #[test]
    fn values_without_a_schema_are_json_when_they_parse() {
        let reply = "<tool_call>\n<function=unknown_tool>\n<parameter=n>\n20\n</parameter>\n<parameter=s>\ntwenty files\n</parameter>\n<parameter=b>\nTrue\n</parameter>\n<parameter=o>\n{\"k\": [1]}\n</parameter>\n<parameter=q>\n\"quoted\"\n</parameter>\n<parameter=e>\n\n</parameter>\n</function>\n</tool_call>";
        let (_, calls) = run(&[reply]);
        assert_eq!(calls, vec![call("unknown_tool", r#"{"n": 20, "s": "twenty files", "b": true, "o": {"k": [1]}, "q": "quoted", "e": ""}"#)]);
        // a typed parameter whose value is not JSON is passed as text, not dropped
        let (_, calls) = run(&["<tool_call>\n<function=find_files>\n<parameter=limit>\ntwenty\n</parameter>\n</function>\n</tool_call>"]);
        assert_eq!(calls, vec![call("find_files", r#"{"limit": "twenty"}"#)]);
    }

    #[test]
    fn no_arguments_repeated_keys_and_loose_spacing() {
        assert_eq!(run(&["<tool_call>\n<function=ping>\n</function>\n</tool_call>"]).1, vec![call("ping", "{}")]);
        assert_eq!(run(&["<tool_call><function=ping></function></tool_call>"]).1, vec![call("ping", "{}")]);
        assert_eq!(run(&["<tool_call>\n<function=get_weather>\n<parameter=city>\nOslo\n</parameter>\n<parameter=day>\nd\n</parameter>\n<parameter=city>\nLima\n</parameter>\n</function>\n</tool_call>"]).1, vec![call("get_weather", r#"{"city": "Lima", "day": "d"}"#)]);
        assert_eq!(run(&["<tool_call>  <function=get_weather><parameter=city>Oslo</parameter>  </function>  </tool_call>"]).1, vec![call("get_weather", r#"{"city": "Oslo"}"#)]);
    }

    #[test]
    fn a_json_object_in_the_block_is_a_call_too() {
        let (content, calls) = run(&["<tool_call>\n{\"name\": \"find_files\", \"arguments\": {\"pattern\": \"*.log\", \"folder\": \"/srv\", \"deep\": {\"b\": 1, \"a\": \"é\"}}}\n</tool_call>"]);
        assert_eq!((content.as_str(), calls), ("", vec![call("find_files", r#"{"pattern": "*.log", "folder": "/srv", "deep": {"b": 1, "a": "é"}}"#)]));
        assert_eq!(run(&["<tool_call>{\"name\": \"ping\"}</tool_call>"]).1, vec![call("ping", "{}")]);
        assert_eq!(run(&["<tool_call>{\"name\": \"f\", \"arguments\": \"{\\\"a\\\": 1}\"}</tool_call>"]).1, vec![call("f", r#"{"a": 1}"#)]);
    }

    #[test]
    fn a_block_that_is_not_a_call_stays_content() {
        for bad in [
            "<tool_call>\n{\"name\": \"f\", \"arguments\": {\"a\": 1}\n</tool_call>",               // JSON cut short
            "<tool_call>\n{\"arguments\": {\"a\": 1}}\n</tool_call>",                                 // no name
            "<tool_call>\n{\"name\": \"f\", \"arguments\": [1]}\n</tool_call>",                       // arguments not an object
            "<tool_call>\nget_weather(city=Oslo)\n</tool_call>",                                      // not the format
            "<tool_call>\n<function=>\n</function>\n</tool_call>",                                    // no name
            "<tool_call>\n<function=f>\n<parameter=a>\n1\n</function>\n</tool_call>",                 // parameter not closed
            "<tool_call>\n<function=f>\n</function>\ntrailing words\n</tool_call>",                   // text after the function
            "<tool_call>\n<function=f>\nwords\n<parameter=a>\n1\n</parameter>\n</function>\n</tool_call>", // text between the tags
            "<tool_call></tool_call>",
        ] {
            assert_eq!(run(&[bad]), (bad.to_string(), vec![]), "{bad}");
            // around it, text and a good call are still read
            let (content, calls) = run(&["x \n", bad, " y\n", ONE]);
            assert_eq!((content, calls.len()), (format!("x \n{bad} y"), 1), "{bad}");
        }
    }

    #[test]
    fn a_reply_that_ends_inside_a_block() {
        // everything but the closing tag: a call
        assert_eq!(run(&[&ONE[..ONE.len() - CLOSE.len()]]).1.len(), 1);
        assert_eq!(run(&[&ONE[..ONE.len() - CLOSE.len() - "</function>\n".len()]]).1.len(), 1);
        // cut inside a parameter (max_tokens): no call, the text is given back as it came
        let cut = &ONE[..60];
        assert_eq!(run(&["On it. ", cut]), (format!("On it. {cut}"), vec![]));
        assert_eq!(run(&["<tool_call>"]), ("<tool_call>".to_string(), vec![]));
        assert_eq!(run(&["text <tool_ca"]), ("text <tool_ca".to_string(), vec![]));
    }

    /// The same reply cut into chunks at every place gives the same content and calls, and no chunk's content holds tag text.
    #[test]
    fn tags_split_at_every_boundary() {
        let reply = format!("Zwei Städte, 温度 — two calls. \n{ONE}\n<tool_call>\n<function=set_valve>\n<parameter=id>\n7\n</parameter>\n<parameter=options>\n{{\"näme\": \"<tool_call> é\"}}\n</parameter>\n</function>\n</tool_call>\n<tool_call>not a call</tool_call> end <tool");
        let whole = run(&[&reply]);
        assert_eq!(whole.0, "Zwei Städte, 温度 — two calls.<tool_call>not a call</tool_call> end <tool");
        assert_eq!(run(&["a \n", "<tool_call>not a call</tool_call>"]).0, "a \n<tool_call>not a call</tool_call>");
        assert_eq!(whole.1, vec![call("get_weather", r#"{"city": "Oslo", "day": "2026-12-24"}"#), call("set_valve", r#"{"id": 7, "options": {"näme": "<tool_call> é"}}"#)]);
        let cuts: Vec<usize> = (1..reply.len()).filter(|&i| reply.is_char_boundary(i)).collect();
        for &a in &cuts {
            assert_eq!(run(&[&reply[..a], &reply[a..]]), whole, "cut at {a}");
        }
        // three chunks: every pair of cuts around the first block's tags, and every cut with one near the end
        for &a in cuts.iter().filter(|&&a| a < 60) {
            for &b in cuts.iter().filter(|&&b| b > a && (b < 70 || b > reply.len() - 70)) {
                assert_eq!(run(&[&reply[..a], &reply[a..b], &reply[b..]]), whole, "cuts at {a}, {b}");
            }
        }
        // one character at a time
        let chars: Vec<String> = reply.chars().map(String::from).collect();
        assert_eq!(run(&chars.iter().map(String::as_str).collect::<Vec<_>>()), whole);
    }

    /// What the template writes for an earlier call is the form the model writes a new one in: every assistant turn of the jinja2
    /// renders (`tests/data/qwen4_chat_cases.json`) reads back as the content and the calls it was written from.
    #[test]
    fn calls_written_by_the_template_read_back() {
        let cases: Json = serde_json::from_str(include_str!("../tests/data/qwen4_chat_cases.json")).unwrap();
        let mut n_calls = 0;
        for c in cases.as_array().unwrap() {
            let Some(prompt) = c["expected"].as_str() else { continue };
            let turns: Vec<&str> = prompt.split("<|im_start|>assistant\n").skip(1).filter_map(|t| t.split_once("<|im_end|>").map(|x| x.0)).collect();
            let sent: Vec<&Json> = c["request"]["messages"].as_array().unwrap().iter().filter(|m| m["role"] == "assistant").collect();
            assert_eq!(turns.len(), sent.len(), "{}", c["name"]);
            for (turn, msg) in turns.iter().zip(sent) {
                let mut sp = ToolSplit::new(c["request"].get("tools"));
                let (content, calls) = sp.push(turn.split_once("</think>").unwrap().1, true);
                let got: Vec<(&str, Json)> = calls.iter().map(|k| (k.name.as_str(), serde_json::from_str(&k.arguments).unwrap())).collect();
                let want: Vec<(&str, Json)> = (msg["tool_calls"].as_array().into_iter().flatten())
                    .map(|k| {
                        let args = match &k["function"]["arguments"] {
                            Json::String(s) if s.trim().is_empty() => json!({}),
                            Json::String(s) => serde_json::from_str(s).unwrap(),
                            object => object.clone(),
                        };
                        (k["function"]["name"].as_str().unwrap(), args)
                    })
                    .collect();
                assert_eq!(got, want, "{}", c["name"]);
                let text = match &msg["content"] {
                    Json::String(s) => s.clone(),
                    Json::Array(parts) => parts.iter().filter_map(|p| p["text"].as_str()).collect(),
                    _ => String::new(),
                };
                assert_eq!(content, text.trim(), "{}", c["name"]);
                n_calls += got.len();
            }
        }
        assert_eq!(n_calls, 24);
    }

    /// With `LB_CHAT_CASES=<file>` (cases as `scripts/qwen4/chat_cases.py` or `chat_fuzz.py` write them; nothing to do without
    /// it): every assistant turn of the prompts, whatever text it holds, reads the same whole, cut in two at every character
    /// and one character at a time, and every call's arguments are a JSON object.
    #[test]
    fn extra_cases_read_the_same_at_every_cut() {
        let Ok(path) = std::env::var("LB_CHAT_CASES") else { return };
        let cases: Json = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let read = |tools: Option<&Json>, chunks: &[&str]| {
            let mut sp = ToolSplit::new(tools);
            let (mut content, mut calls) = (String::new(), Vec::new());
            for (i, ch) in chunks.iter().enumerate() {
                let (c, mut k) = sp.push(ch, i + 1 == chunks.len());
                content += &c;
                calls.append(&mut k);
            }
            (content, calls)
        };
        let (mut turns, mut n_calls, mut cuts) = (0, 0, 0usize);
        for c in cases.as_array().unwrap() {
            let (tools, prompt) = (c["request"].get("tools"), c["expected"].as_str().unwrap_or(""));
            for turn in prompt.split("<|im_start|>assistant\n").skip(1).filter_map(|t| t.split_once("<|im_end|>").map(|x| x.0)) {
                let body = turn.split_once("</think>").map_or(turn, |x| x.1);
                let whole = read(tools, &[body]);
                for k in &whole.1 {
                    assert!(serde_json::from_str::<Json>(&k.arguments).is_ok_and(|v| v.is_object()), "{}: {}", c["name"], k.arguments);
                }
                for a in (1..body.len()).filter(|&a| body.is_char_boundary(a)) {
                    assert_eq!(read(tools, &[&body[..a], &body[a..]]), whole, "{} cut at {a}", c["name"]);
                    cuts += 1;
                }
                let chars: Vec<String> = body.chars().map(String::from).collect();
                assert_eq!(read(tools, &chars.iter().map(String::as_str).collect::<Vec<_>>()), whole, "{} by characters", c["name"]);
                turns += 1;
                n_calls += whole.1.len();
            }
        }
        eprintln!("{path}: {turns} assistant turns, {n_calls} calls, {cuts} cuts read the same as the whole");
    }

    #[test]
    fn string_only_schemas() {
        for (schema, want) in [
            (json!({"type": "string"}), true),
            (json!({"type": ["string"]}), true),
            (json!({"type": ["string", "null"]}), false),
            (json!({"type": "integer"}), false),
            (json!({"enum": ["a", "b"]}), true),
            (json!({"enum": ["a", 1]}), false),
            (json!({"const": "a"}), true),
            (json!({"anyOf": [{"type": "string"}, {"enum": ["x"]}]}), true),
            (json!({"anyOf": [{"type": "string"}, {"type": "number"}]}), false),
            (json!({}), false),
            (json!({"type": []}), false),
        ] {
            assert_eq!(only_string(&schema), want, "{schema}");
        }
    }

    /// A reply in the given chunks through the Mistral reader. Content sent on the way never holds the start of a tag.
    fn run_mistral(chunks: &[&str]) -> (String, Vec<ToolCall>) {
        let mut sp = ToolSplit::mistral();
        let (mut content, mut calls) = (String::new(), Vec::new());
        for ch in chunks {
            let (c, mut k) = sp.push(ch, false);
            assert_eq!(tag_prefix_len(&c, M_OPEN), 0, "the start of a tag was sent: {c:?}");
            content += &c;
            calls.append(&mut k);
        }
        let (c, mut k) = sp.push("", true);
        content += &c;
        calls.append(&mut k);
        (content, calls)
    }

    #[test]
    fn mistral_calls_at_every_cut() {
        let args = [r#"{"city": "Oslo", "day": "2026-12-24"}"#, r#"{"folder": "/srv/{a}", "pattern": "\"}\\", "limit": 20, "o": {"x": [{}]}}"#, "{}"];
        let reply = format!("On it.\n[TOOL_CALLS]get_weather[ARGS]{}[TOOL_CALLS]find_files[CALL_ID]a1b2c3d4e[ARGS]{}\n[TOOL_CALLS]now[ARGS] {}", args[0], args[1], args[2]);
        let want = ("On it.".to_string(), vec![call("get_weather", args[0]), call("find_files", args[1]), call("now", args[2])]);
        assert_eq!(run_mistral(&[&reply]), want);
        for a in 1..reply.len() {
            assert_eq!(run_mistral(&[&reply[..a], &reply[a..]]), want, "cut at {a}");
        }
        let chars: Vec<String> = reply.chars().map(String::from).collect();
        assert_eq!(run_mistral(&chars.iter().map(String::as_str).collect::<Vec<_>>()), want);
        // a call is given out with its last brace, before the reply ends
        let mut sp = ToolSplit::mistral();
        assert_eq!(sp.push(&reply[..reply.find("[TOOL_CALLS]find").unwrap()], false).1, want.1[..1]);
    }

    #[test]
    fn mistral_text_that_is_no_call_stays() {
        for t in [
            "It is 144. No tool needed.\n",
            "a [TOOL",
            "[TOOL_CALLS]",
            "[TOOL_CALLS]get_weather",
            "[TOOL_CALLS]get_weather[ARGS]",
            "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Os",
            "[TOOL_CALLS]get_weather[ARGS]{city: Oslo}",
            "[TOOL_CALLS]get_weather[ARGS]Oslo",
            "the tag [TOOL_CALLS] opens a call\nand [ARGS] its arguments",
        ] {
            assert_eq!(run_mistral(&[t]), (t.to_string(), vec![]), "{t:?}");
            for a in (1..t.len()).filter(|&a| t.is_char_boundary(a)) {
                assert_eq!(run_mistral(&[&t[..a], &t[a..]]), (t.to_string(), vec![]), "{t:?} cut at {a}");
            }
        }
        // a call the prompt opened (`tool_choice`)
        let mut sp = ToolSplit::mistral();
        assert_eq!(sp.push("[TOOL_CALLS]now[ARGS]", false), (String::new(), vec![]));
        assert_eq!(sp.push("{\"a\": 1}", false), (String::new(), vec![call("now", "{\"a\": 1}")]));
    }
}

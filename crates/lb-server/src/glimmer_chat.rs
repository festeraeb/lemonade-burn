//! Muse Glimmer's chat format: the prompt (the file's own template writes it), what a reply may look like, and how it is read.
//!
//! A turn is one message or several, each `<|start|>assistant to=RECIPIENT<|message|>TEXT`, ended by `<|eom|>` (another message follows) or
//! `<|eot|>` (end of the turn). The recipient says what the text is: `self` = reasoning, `user` = the answer, `commentary` = a word to the user
//! between tool calls, a function's name = a call of it, whose text is
//!
//! ```text
//! <atem:function_calls>
//! <atem:invoke name="NAME">
//! <atem:parameter name="KEY">VALUE</atem:parameter>
//! </atem:invoke>
//! </atem:function_calls>
//! ```
//!
//! with a text value written as it is (nothing around it) and lists and objects as JSON.
//!
//! The prompt ends `<|start|>assistant`: the model names the recipient itself. [`Guide`] lets it choose only among those that exist: `self` only
//! with thinking on, a function only when it is in `tools`, nothing but functions for `tool_choice` "required". llama.cpp does the same with a
//! grammar. What has only one way to go on is written without asking the model. The format has no switch for thinking: off means that an empty
//! message to `self` is already there ([`empty_notes`]).
//! [`Reader`] takes the reply apart again while it arrives.

use crate::chat_template::{json_str, parse_tool_choice, template_messages, tool_names, ChatTemplate, ToolChoice};
use crate::tool_calls::{plain_value, tag_prefix_len, text_params, ToolCall};
use lb_model::text::TextCodec;
use minijinja::{context, Value};
use serde_json::Value as Json;
use std::collections::{HashMap, HashSet};

const START: &str = "<|start|>";
const MESSAGE: &str = "<|message|>";
const EOM: &str = "<|eom|>";
const EOT: &str = "<|eot|>";
const CALLS: &str = "<atem:function_calls>";
const CALLS_END: &str = "</atem:function_calls>";
const INVOKE: &str = "<atem:invoke name=\"";
const INVOKE_END: &str = "</atem:invoke>";
const PARAM: &str = "<atem:parameter name=\"";
const PARAM_END: &str = "</atem:parameter>";

/// A chat request as sent.
pub struct Ask<'a> {
    pub messages: &'a [Value],
    pub tools: Option<&'a Value>,
    pub tool_choice: Option<&'a Json>,
    /// more than one call in a turn (OpenAI's default: yes)
    pub parallel: bool,
    pub think: bool,
    /// `reasoning_effort` of the request
    pub effort: Option<&'a str>,
}

/// A request ready to run.
pub struct Ready {
    pub prompt: Vec<u32>,
    pub guide: Guide,
    pub reader: Reader,
}

/// The template knows low, medium, high and xhigh (its default); other clients' words are read as the nearest. With thinking off the prompt says
/// low: the template has no word for none.
fn effort(think: bool, asked: Option<&str>) -> Result<&'static str, String> {
    if !think {
        return Ok("low");
    }
    match asked.map(str::to_ascii_lowercase).as_deref() {
        None | Some("xhigh" | "max") => Ok("xhigh"),
        Some("minimal" | "low") => Ok("low"),
        Some("medium" | "on" | "auto") => Ok("medium"),
        Some("high") => Ok("high"),
        Some(e) => Err(format!("reasoning_effort {e:?} is not supported (none, low, medium, high, xhigh)")),
    }
}

/// Thinking off: every turn of the model begins with an empty message to itself. The format has no other word for it, and the model begins each
/// turn with such a message, so without one it is off its track: asked for the weather with a tool for it at hand it answered that it could not
/// look (2026-12-29; with the empty message it called the tool, as it does left alone). The earlier turns get one too, so that the next request
/// repeats what is on the cards to the token.
fn empty_notes(text: &str) -> String {
    let turn = format!("{EOT}{START}assistant");
    let own = format!(" to=self{MESSAGE}");
    let (mut out, mut r) = (String::with_capacity(text.len() + 256), text);
    while let Some(i) = r.find(&turn) {
        let (upto, rest) = r.split_at(i + turn.len());
        out.push_str(upto);
        if !rest.starts_with(&own) {
            out.push_str(&format!("{own}{EOM}{START}assistant"));
        }
        r = rest;
    }
    out.push_str(r);
    out
}

/// The prompt of a request, up to where the model has a choice.
pub fn ready(tmpl: &ChatTemplate, codec: &TextCodec, ask: &Ask) -> Result<Ready, String> {
    let choice = parse_tool_choice(ask.tool_choice)?;
    let names = tool_names(ask.tools)?;
    let listed = !names.is_empty() && choice != ToolChoice::None;
    let bos = codec.tok.id_to_token(codec.bos).unwrap_or_default();
    let more = context! { bos_token => bos, reasoning_effort => effort(ask.think, ask.effort)? };
    let mut text = tmpl.render_with(&template_messages(ask.messages)?, ask.tools.filter(|_| listed), more)?;
    if !ask.think {
        text = empty_notes(&text);
    }
    let encode = |s: &str| codec.tok.encode(s, false).map(|e| e.get_ids().to_vec()).map_err(|e| format!("encode: {e}"));
    let mut prompt = encode(&text)?;
    let eom = codec.tok.token_to_id(EOM).ok_or("the tokenizer has no <|eom|>")?;
    let mut guide = Guide::new(&encode, eom, if listed { &names } else { &[] }, &choice, ask.think, ask.parallel)?;
    let given = guide.write_fixed();
    let mut reader = Reader::new(ask.tools.filter(|_| listed).and_then(|t| serde_json::to_value(t).ok()).as_ref());
    reader.push(&codec.tok.decode(&given, false).map_err(|e| format!("decode: {e}"))?, false);
    prompt.extend(given);
    Ok(Ready { prompt, guide, reader })
}

/// Who a message goes to.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum To {
    /// `self`
    Own,
    /// `commentary`
    Note,
    User,
    Call,
}

#[derive(Clone, PartialEq, Debug)]
enum Place {
    /// in the opening of a message, with what was written of it
    Opening(Vec<u32>),
    Text(To),
    Over,
}

/// Which tokens may come next in a reply. It follows the reply token by token ([`took`](Self::took)).
#[derive(Clone)]
pub struct Guide {
    /// the ways to open a message, after `<|start|>assistant`: in the tokens the tokenizer writes them with, as in the template's own history
    openings: Vec<(Vec<u32>, To)>,
    /// `<|start|>assistant`
    start: Vec<u32>,
    eom: u32,
    parallel: bool,
    place: Place,
    /// whom the message before this one went to
    after: Option<To>,
}

impl Guide {
    fn new(encode: &dyn Fn(&str) -> Result<Vec<u32>, String>, eom: u32, tools: &[String], choice: &ToolChoice, think: bool, parallel: bool) -> Result<Self, String> {
        let only: Option<&[String]> = match choice {
            ToolChoice::Auto | ToolChoice::None => None,
            _ if tools.is_empty() => return Err("tool_choice asks for a tool call, but the request has no tools".into()),
            ToolChoice::Required => Some(tools),
            ToolChoice::Named(n) => match tools.iter().position(|t| t == n) {
                Some(i) => Some(&tools[i..i + 1]),
                None => return Err(format!("tool_choice names the function {n:?}, which is not in tools")),
            },
        };
        let mut openings = Vec::new();
        let mut plain = |name: &str, to: To| -> Result<(), String> {
            openings.push((encode(&format!(" to={name}{MESSAGE}"))?, to));
            Ok(())
        };
        if think {
            plain("self", To::Own)?;
        }
        if only.is_none() {
            if !tools.is_empty() {
                plain("commentary", To::Note)?;
            }
            plain("user", To::User)?;
        }
        for n in only.unwrap_or(tools) {
            let o = encode(&format!(" to={}{MESSAGE}{CALLS}\n{INVOKE}{}\">\n", header(n), attribute(n)))?;
            if !openings.iter().any(|(ids, _)| *ids == o) {
                openings.push((o, To::Call));
            }
        }
        Ok(Self { openings, start: encode(&format!("{START}assistant"))?, eom, parallel, place: Place::Opening(Vec::new()), after: None })
    }

    fn may(&self, to: To) -> bool {
        match self.after {
            None | Some(To::Own | To::Note) => true,
            // the answer is the end of a turn: what follows one is a call, or nothing
            Some(To::User) => to == To::Call,
            Some(To::Call) => self.parallel && matches!(to, To::Call | To::Note),
        }
    }

    /// The openings that go on from `done`, each with its remaining tokens' first one (`None`: `done` is all of it).
    fn on(&self, done: &[u32]) -> Vec<(Option<u32>, To)> {
        // the prompt ends with the first message's `<|start|>assistant`; the messages after it bring their own
        let start: &[u32] = if self.after.is_some() { &self.start } else { &[] };
        let at = |o: &[u32], i: usize| start.get(i).or_else(|| o.get(i.wrapping_sub(start.len()))).copied();
        self.openings.iter().filter(|(o, to)| self.may(*to) && done.len() <= start.len() + o.len() && (0..done.len()).all(|i| at(o, i) == Some(done[i]))).map(|(o, to)| (at(o, done.len()), *to)).collect()
    }

    fn next_ids(&self) -> Option<Vec<u32>> {
        let Place::Opening(done) = &self.place else { return None };
        let mut ids: Vec<u32> = Vec::new();
        for t in self.on(done).into_iter().filter_map(|(t, _)| t) {
            if !ids.contains(&t) {
                ids.push(t);
            }
        }
        (!ids.is_empty()).then_some(ids)
    }

    /// The next token, where only one can follow.
    pub fn fixed(&self) -> Option<u32> {
        self.next_ids().filter(|v| v.len() == 1).map(|v| v[0])
    }

    /// The tokens to choose from, where not every one may follow.
    pub fn choices(&self) -> Option<Vec<u32>> {
        self.next_ids()
    }

    /// `id` is the reply's next token.
    pub fn took(&mut self, id: u32) {
        match &mut self.place {
            Place::Opening(done) => {
                done.push(id);
                let done = std::mem::take(done);
                let on = self.on(&done);
                self.place = match on.iter().find(|(next, _)| next.is_none()) {
                    Some((_, to)) => Place::Text(*to),
                    None if on.is_empty() => Place::Text(To::User),
                    None => Place::Opening(done),
                };
            }
            Place::Text(to) if id == self.eom => {
                self.after = Some(*to);
                self.place = Place::Opening(Vec::new());
                if self.next_ids().is_none() {
                    self.place = Place::Over;
                }
            }
            Place::Text(_) | Place::Over => {}
        }
    }

    /// The turn is over, though no end token was written.
    pub fn over(&self) -> bool {
        self.place == Place::Over
    }

    /// The tokens from here on that need no choice, taken.
    fn write_fixed(&mut self) -> Vec<u32> {
        let mut v = Vec::new();
        while let Some(t) = self.fixed() {
            self.took(t);
            v.push(t);
        }
        v
    }
}

/// The template's `esc_header`: a name inside a message's opening.
fn header(name: &str) -> String {
    name.replace("<|", "< |").replace("<image>", "< image>").replace("<video>", "< video>").replace(['\r', '\n'], " ")
}

/// The template's `esc_attr`: a name inside quotes.
fn attribute(name: &str) -> String {
    header(name).replace('&', "&amp;").replace('"', "&quot;").replace('\'', "&#39;").replace('<', "&lt;").replace('>', "&gt;")
}

fn plain_name(attribute: &str) -> String {
    attribute.replace("&quot;", "\"").replace("&#39;", "'").replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")
}

enum Now {
    /// in the opening of a message
    Opening,
    Own,
    /// to the user or a commentary
    Said,
    Call,
}

/// Takes a reply apart: reasoning, content and tool calls. The text arrives in pieces; nothing of a marker or of an unfinished call is given out
/// as content.
pub struct Reader {
    /// function -> its parameters that are declared as strings
    text: HashMap<String, HashSet<String>>,
    buf: String,
    now: Now,
    /// how far into `buf` a marker was already looked for
    searched: usize,
    /// some content was given out
    said: bool,
    /// the next content begins a second message to the user
    gap: bool,
}

impl Reader {
    pub fn new(tools: Option<&Json>) -> Self {
        Self { text: text_params(tools), buf: String::new(), now: Now::Opening, searched: 0, said: false, gap: false }
    }

    fn say(&mut self, out: &mut String, t: &str) {
        if t.is_empty() {
            return;
        }
        if std::mem::take(&mut self.gap) {
            out.push_str("\n\n");
        }
        out.push_str(t);
        self.said = true;
    }

    /// More of the reply; `last` ends it. Returns reasoning and content ready to send, and the calls completed by it.
    pub fn push(&mut self, t: &str, last: bool) -> (String, String, Vec<ToolCall>) {
        self.buf.push_str(t);
        let (mut own, mut said, mut calls) = (String::new(), String::new(), Vec::new());
        loop {
            if let Now::Opening = self.now {
                let Some(i) = self.buf.find(MESSAGE) else {
                    if last {
                        // the reply ended inside an opening; text that is none is not lost
                        let rest = std::mem::take(&mut self.buf);
                        if !rest.starts_with(START) && !rest.trim_start().starts_with("to=") {
                            self.say(&mut said, &rest);
                        }
                    }
                    break;
                };
                let head: String = self.buf.drain(..i + MESSAGE.len()).collect();
                self.now = match head[..i].split_once("to=").map_or("user", |(_, n)| n.trim()) {
                    "self" => Now::Own,
                    "user" | "commentary" | "" => {
                        self.gap = self.said;
                        Now::Said
                    }
                    _ => Now::Call,
                };
                self.searched = 0;
                continue;
            }
            // the message ends with `<|eom|>`, or where another one starts without it
            let from = self.searched;
            let end = [EOM, START].iter().filter_map(|tag| self.buf[from..].find(tag).map(|i| (from + i, *tag))).min();
            let (upto, done) = match end {
                Some((i, _)) => (i, true),
                None if last => (self.buf.len(), true),
                None => (self.buf.len() - tag_prefix_len(&self.buf, EOM).max(tag_prefix_len(&self.buf, START)), false),
            };
            if let Now::Call = self.now {
                if !done {
                    self.searched = upto;
                    break;
                }
                let body: String = self.buf.drain(..upto).collect();
                match calls_of(&body, &self.text) {
                    Some(mut c) => calls.append(&mut c),
                    // not a call, or cut short: given back as it came
                    None => {
                        self.gap = self.said;
                        self.say(&mut said, &body);
                    }
                }
            } else {
                let t: String = self.buf.drain(..upto).collect();
                match self.now {
                    Now::Own => own.push_str(&t),
                    _ => self.say(&mut said, &t),
                }
            }
            self.searched = 0;
            let Some((_, tag)) = end else { break };
            if tag == EOM {
                self.buf.drain(..EOM.len());
            }
            self.now = Now::Opening;
        }
        (own, said, calls)
    }
}

/// The calls in the text of a message to a function; `None` when it is not one, or not all of one.
fn calls_of(body: &str, text: &HashMap<String, HashSet<String>>) -> Option<Vec<ToolCall>> {
    let mut r = body.trim().strip_prefix(CALLS)?.trim_start();
    let mut calls = Vec::new();
    while let Some(x) = r.strip_prefix(INVOKE) {
        let (name, mut x) = x.split_once("\">")?;
        let name = plain_name(name);
        let texts = text.get(&name);
        let mut args: Vec<(String, String)> = Vec::new();
        x = x.trim_start();
        while let Some(p) = x.strip_prefix(PARAM) {
            let (key, p) = p.split_once("\">")?;
            let (raw, p) = p.split_once(PARAM_END)?;
            let key = plain_name(key);
            let value = plain_value(raw, texts.is_some_and(|t| t.contains(&key)));
            // a key written twice: the later value, at the first place
            match args.iter_mut().find(|(k, _)| *k == key) {
                Some(a) => a.1 = value,
                None => args.push((key, value)),
            }
            x = p.trim_start();
        }
        r = x.strip_prefix(INVOKE_END)?.trim_start();
        let fields: Vec<String> = args.iter().map(|(k, v)| format!("{}: {v}", json_str(k))).collect();
        calls.push(ToolCall { name, arguments: format!("{{{}}}", fields.join(", ")) });
    }
    // the last tag may be missing at the very end
    (r.strip_prefix(CALLS_END).unwrap_or(r).trim().is_empty() && !calls.is_empty()).then_some(calls)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const TAGS: [&str; 4] = [START, MESSAGE, EOM, EOT];

    /// A toy tokenizer: a marker is one token, `=` and a word after it are one, any other byte is one.
    fn enc(s: &str) -> Result<Vec<u32>, String> {
        let (mut v, mut r) = (Vec::new(), s);
        while !r.is_empty() {
            if let Some(i) = TAGS.iter().position(|t| r.starts_with(t)) {
                v.push(1000 + i as u32);
                r = &r[TAGS[i].len()..];
            } else if r.starts_with("=user") {
                v.push(2000);
                r = &r[5..];
            } else if r.starts_with("=self") {
                v.push(2001);
                r = &r[5..];
            } else {
                v.push(r.as_bytes()[0] as u32);
                r = &r[1..];
            }
        }
        Ok(v)
    }

    fn guide(tools: &[&str], choice: ToolChoice, think: bool, parallel: bool) -> Guide {
        let t: Vec<String> = tools.iter().map(|s| s.to_string()).collect();
        Guide::new(&enc, 1002, &t, &choice, think, parallel).unwrap()
    }

    /// Follows `text` through the guide: every token must be one of the choices where there are any.
    fn follow(g: &mut Guide, text: &str) -> Result<(), String> {
        for (i, id) in enc(text)?.into_iter().enumerate() {
            if let Some(c) = g.choices() {
                if !c.contains(&id) {
                    return Err(format!("token {i} ({id}) is not among {c:?}"));
                }
            }
            g.took(id);
        }
        Ok(())
    }

    #[test]
    fn without_tools_and_thinking_the_answer_is_opened_in_the_prompt() {
        let mut g = guide(&[], ToolChoice::Auto, false, true);
        assert_eq!(g.write_fixed(), enc(" to=user<|message|>").unwrap());
        assert_eq!((g.fixed(), g.choices(), g.over()), (None, None, false));
        follow(&mut g, "Hello<|eom|>").unwrap();
        assert!(g.over(), "a second message after the answer has nowhere to go");
    }

    #[test]
    fn thinking_opens_the_way_to_self_and_only_then() {
        let mut g = guide(&[], ToolChoice::Auto, true, true);
        assert_eq!(g.write_fixed(), enc(" to").unwrap());
        assert_eq!(g.choices(), Some(vec![2001, 2000]));
        follow(&mut g, "=self<|message|>hm<|eom|><|start|>assistant to=user<|message|>yes").unwrap();
        let mut g = guide(&["f"], ToolChoice::Auto, false, true);
        assert!(follow(&mut g, " to=self<|message|>").is_err());
    }

    #[test]
    fn a_tool_is_picked_by_name_and_its_block_opened() {
        let mut g = guide(&["get_weather", "get_time"], ToolChoice::Auto, false, true);
        assert_eq!(g.write_fixed(), enc(" to").unwrap());
        // "=" (commentary, get_..) or "=user"
        assert_eq!(g.choices(), Some(vec!['=' as u32, 2000]));
        for id in enc("=get_w").unwrap() {
            assert!(g.choices().unwrap().contains(&id));
            g.took(id);
        }
        assert_eq!(g.write_fixed(), enc("eather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n").unwrap());
        assert_eq!(g.choices(), None);
        // a second call, a word to the user between, and no answer after a call
        follow(&mut g, "x<|eom|><|start|>assistant to=commentary<|message|>and<|eom|><|start|>assistant to=get_time<|message|>").unwrap();
        follow(&mut g, "<atem:function_calls>\n<atem:invoke name=\"get_time\">\n").unwrap();
        follow(&mut g, "</atem:invoke>\n</atem:function_calls><|eom|><|start|>assistant to").unwrap();
        assert_eq!(g.choices(), Some(vec!['=' as u32]));
        assert!(follow(&mut g, "=user").is_err());
        // after an answer: a call or nothing
        let mut g = guide(&["f"], ToolChoice::Auto, false, true);
        follow(&mut g, " to=user<|message|>done<|eom|>").unwrap();
        assert_eq!(g.write_fixed(), enc("<|start|>assistant to=f<|message|><atem:function_calls>\n<atem:invoke name=\"f\">\n").unwrap());
        // one call a turn where the client asks for that
        let mut g = guide(&["f"], ToolChoice::Auto, false, false);
        follow(&mut g, " to=f<|message|><atem:function_calls>\n<atem:invoke name=\"f\">\n</atem:invoke>\n</atem:function_calls><|eom|>").unwrap();
        assert!(g.over());
    }

    #[test]
    fn tool_choice() {
        let mut g = guide(&["a", "b"], ToolChoice::Required, false, true);
        assert_eq!(g.write_fixed(), enc(" to=").unwrap());
        assert_eq!(g.choices(), Some(vec!['a' as u32, 'b' as u32]));
        let mut g = guide(&["a", "b"], ToolChoice::Named("b".into()), false, true);
        assert_eq!(g.write_fixed(), enc(" to=b<|message|><atem:function_calls>\n<atem:invoke name=\"b\">\n").unwrap());
        assert!(Guide::new(&enc, 1002, &["a".into()], &ToolChoice::Named("c".into()), false, true).is_err());
        assert!(Guide::new(&enc, 1002, &[], &ToolChoice::Required, false, true).is_err());
        // one name the start of another
        let mut g = guide(&["read", "read_all"], ToolChoice::Required, false, true);
        assert_eq!(g.write_fixed(), enc(" to=read").unwrap());
        assert_eq!(g.choices(), Some(vec![1001, '_' as u32]));
    }

    fn tools() -> Json {
        json!([{"type": "function", "function": {"name": "write_file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "text": {"type": "string"}, "mode": {"type": "integer"}, "tags": {"type": "array"}, "force": {"type": "boolean"}}}}}])
    }

    fn read(chunks: &[&str]) -> (String, String, Vec<ToolCall>) {
        let mut r = Reader::new(Some(&tools()));
        let (mut own, mut said, mut calls) = (String::new(), String::new(), Vec::new());
        for (i, c) in chunks.iter().chain([&""]).enumerate() {
            let (a, b, mut k) = r.push(c, i == chunks.len());
            own += &a;
            said += &b;
            calls.append(&mut k);
        }
        (own, said, calls)
    }

    const CALL: &str = "<atem:function_calls>\n<atem:invoke name=\"write_file\">\n<atem:parameter name=\"path\">/srv/a b.txt</atem:parameter>\n<atem:parameter name=\"text\">\nline 1\n  \"line\" 2 <b>\n</atem:parameter>\n<atem:parameter name=\"mode\">420</atem:parameter>\n<atem:parameter name=\"tags\">[\"x\", {\"y\": 1}]</atem:parameter>\n<atem:parameter name=\"force\">true</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";

    fn call() -> ToolCall {
        ToolCall { name: "write_file".into(), arguments: r#"{"path": "/srv/a b.txt", "text": "\nline 1\n  \"line\" 2 <b>\n", "mode": 420, "tags": ["x", {"y": 1}], "force": true}"#.into() }
    }

    #[test]
    fn a_reply_is_taken_apart() {
        let s = String::new;
        assert_eq!(read(&[" to=user<|message|>Hello."]), (s(), "Hello.".into(), vec![]));
        assert_eq!(read(&[" to=self<|message|>Let me see.<|eom|><|start|>assistant to=user<|message|>Hello."]), ("Let me see.".into(), "Hello.".into(), vec![]));
        let turn = format!(" to=commentary<|message|>I write it.<|eom|><|start|>assistant to=write_file<|message|>{CALL}<|eom|><|start|>assistant to=write_file<|message|>{CALL}");
        assert_eq!(read(&[&turn]), (s(), "I write it.".into(), vec![call(), call()]));
        // two messages to the user are two paragraphs
        assert_eq!(read(&[" to=commentary<|message|>One.<|eom|><|start|>assistant to=user<|message|>Two."]).1, "One.\n\nTwo.");
        // a message that is not ended before the next starts
        assert_eq!(read(&[" to=self<|message|>a<|start|>assistant to=user<|message|>b"]), ("a".into(), "b".into(), vec![]));
        // no opening at all: the text is not lost; an opening cut short says nothing
        assert_eq!(read(&["just text"]).1, "just text");
        assert_eq!(read(&[" to=us"]).1, "");
    }

    #[test]
    fn a_call_that_is_none_or_is_cut_short_comes_back_as_text() {
        for n in [30, CALL.len() - CALLS_END.len() - 1 - INVOKE_END.len(), CALL.len() - 200] {
            let (_, said, calls) = read(&[" to=write_file<|message|>", &CALL[..n]]);
            assert_eq!((said.as_str(), calls.len()), (&CALL[..n], 0));
        }
        // only the last tag is missing
        assert_eq!(read(&[" to=write_file<|message|>", &CALL[..CALL.len() - CALLS_END.len()]]).2, vec![call()]);
        assert_eq!(read(&[" to=write_file<|message|>{\"path\": 1}"]).1, "{\"path\": 1}");
        // no parameters
        let none = "<atem:function_calls>\n<atem:invoke name=\"now\">\n</atem:invoke>\n</atem:function_calls>";
        assert_eq!(read(&[" to=now<|message|>", none]).2, vec![ToolCall { name: "now".into(), arguments: "{}".into() }]);
    }

    /// Cut at every place, the pieces give the same.
    #[test]
    fn a_reply_in_pieces() {
        let turn = format!(" to=self<|message|>é < b <|eom|><|start|>assistant to=commentary<|message|>I write <|x it.<|eom|><|start|>assistant to=write_file<|message|>{CALL}<|eom|><|start|>assistant to=user<|message|>Fertig, 温度.");
        let whole = read(&[&turn]);
        assert_eq!(whole, ("é < b ".into(), "I write <|x it.\n\nFertig, 温度.".into(), vec![call()]));
        for i in (1..turn.len()).filter(|&i| turn.is_char_boundary(i)) {
            assert_eq!(read(&[&turn[..i], &turn[i..]]), whole, "cut at {i}");
        }
        let chars: Vec<String> = turn.chars().map(String::from).collect();
        assert_eq!(read(&chars.iter().map(String::as_str).collect::<Vec<_>>()), whole);
    }

    #[test]
    fn names_with_marks_in_them() {
        assert_eq!(attribute("a<b>\"c\"&'d'\n"), "a&lt;b&gt;&quot;c&quot;&amp;&#39;d&#39; ");
        assert_eq!(plain_name("a&lt;b&gt;&quot;c&quot;&amp;&#39;d&#39;"), "a<b>\"c\"&'d'");
        assert_eq!(plain_name(&attribute("&lt;")), "&lt;");
    }

    #[test]
    fn thinking_off_is_an_empty_note_in_every_turn() {
        let turn = "<|start|>system<|message|>S<|eot|><|start|>user<|message|>A<|eot|><|start|>assistant to=f<|message|>x<|eom|><|start|>assistant to=f<|message|>y<|eot|><|start|>tool f<|message|>1<|eot|><|start|>assistant to=self<|message|>hm<|eom|><|start|>assistant to=user<|message|>B<|eot|><|start|>user<|message|>C<|eot|><|start|>assistant";
        let want = "<|start|>system<|message|>S<|eot|><|start|>user<|message|>A<|eot|><|start|>assistant to=self<|message|><|eom|><|start|>assistant to=f<|message|>x<|eom|><|start|>assistant to=f<|message|>y<|eot|><|start|>tool f<|message|>1<|eot|><|start|>assistant to=self<|message|>hm<|eom|><|start|>assistant to=user<|message|>B<|eot|><|start|>user<|message|>C<|eot|><|start|>assistant to=self<|message|><|eom|><|start|>assistant";
        assert_eq!(empty_notes(turn), want);
        assert_eq!(empty_notes(want), want, "a turn that has one gets no second");
    }

    #[test]
    fn effort_words() {
        assert_eq!(effort(false, Some("high")), Ok("low"));
        assert_eq!(effort(true, None), Ok("xhigh"));
        assert_eq!(effort(true, Some("High")), Ok("high"));
        assert!(effort(true, Some("lots")).is_err());
    }
}

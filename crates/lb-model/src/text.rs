//! Tokenizer and chat template for BitNet b1.58 2B4T.
//!
//! The model's `tokenizer_config.json` template renders each message as
//! `Role: content.trim()<|eot_id|>` and appends `Assistant: `; the BOS token
//! `<|begin_of_text|>` is prepended (the template itself does not emit it).

use anyhow::{anyhow, Result};
use std::path::Path;

pub const EOT: u32 = 128009; // <|eot_id|>
pub const EOS: u32 = 128001; // <|end_of_text|>

/// How chat messages are rendered to text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChatStyle {
    /// BitNet 2B4T: `Role: content<|eot_id|>` ... `Assistant: `.
    BitNet,
    /// ChatML (LFM2): `<|im_start|>role\ncontent<|im_end|>\n` ... `<|im_start|>assistant\n`.
    ChatMl,
    /// Qwen3.5/3.6 (`qwen35moe`): ChatML, no BOS token, generation prompt `<think>\n` (or `<think>\n\n</think>\n\n` when the
    /// caller asks for no thinking via the `<think></think>` suffix).
    Qwen35,
    /// Qwen4 (`qwen4exp`), the GGUF's own template: a first system turn `Reasoning effort is set to <effort>.`, messages as ChatML
    /// (assistant history `<think>reasoning</think>content`), generation prompt `<think>` (effort high) or `<think></think>` (off).
    Qwen4,
    /// Inkling 2 (`inkling2_loop`): `<|message_role|><|content_text|>text<|end_message|>`, an effort line before the first message that
    /// is not a system one, no BOS and no generation prompt (the model opens its own turn). Its reasoning is decoded as `<think>..</think>` and
    /// its tool calls as `<tool_call>..</tool_call>`, so the rest of the server needs no second rule.
    Inkling2,
    /// Muse Glimmer (`muse-glimmer`): a turn is one message or several, `<|start|>assistant to=RECIPIENT<|message|>text`, ended by `<|eom|>`
    /// (another message follows) or `<|eot|>` (end of turn). The prompt is written by the file's own template (lb-server `glimmer_chat.rs`),
    /// and the markers stay in the decoded text: they say what is reasoning, answer and tool call.
    Glimmer,
    /// Mistral's v15 format (`nemochonk`): the prompt is always written by the model file's own template (`lb-server`,
    /// `chat_template.rs`); the text codec only reads replies: the control tokens `[THINK]` and `[/THINK]` become `<think>` and
    /// `</think>`. The tokenizer does not add the BOS, the template writes it.
    MistralV15,
}

/// Control tokens of [`ChatStyle::MistralV15`] around the reasoning (ids of the tekken v15 vocabulary).
const MISTRAL_THINK: u32 = 34;
const MISTRAL_END_THINK: u32 = 35;

/// Marker tokens of [`ChatStyle::Inkling2`] that shape the decoded text.
const INK_MODEL: u32 = 200001;
const INK_TEXT: u32 = 200004;
const INK_THINKING: u32 = 200008;
const INK_END_MESSAGE: u32 = 200010;
const INK_CALL: u32 = 200049;

pub struct TextCodec {
    pub tok: tokenizers::Tokenizer,
    pub bos: u32,
    pub style: ChatStyle,
    /// Token ids that end a generation.
    pub stops: Vec<u32>,
}

#[derive(Debug, Clone)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

impl TextCodec {
    /// BitNet codec: `dir/tokenizer.json`, BitNet chat style and stop ids.
    pub fn load(dir: &Path, bos: u32) -> Result<Self> {
        Self::load_with(&dir.join("tokenizer.json"), bos, ChatStyle::BitNet, vec![EOT, EOS])
    }

    /// Any HF `tokenizer.json` with an explicit chat style and stop ids.
    pub fn load_with(tokenizer_json: &Path, bos: u32, style: ChatStyle, stops: Vec<u32>) -> Result<Self> {
        let tok = tokenizers::Tokenizer::from_file(tokenizer_json).map_err(|e| anyhow!("tokenizer {}: {e}", tokenizer_json.display()))?;
        Ok(Self { tok, bos, style, stops })
    }

    /// Plain-text prompt; BOS is added like `tokenizer(text)` does.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let enc = self.tok.encode(text, true).map_err(|e| anyhow!("encode: {e}"))?;
        let mut ids = enc.get_ids().to_vec();
        if self.style != ChatStyle::Inkling2 && ids.first() != Some(&self.bos) {
            ids.insert(0, self.bos);
        }
        Ok(ids)
    }

    /// The Qwen4 template (`tokenizer.chat_template` of the qwen4exp GGUFs) for `messages`; `think` = the generation prompt opens
    /// the reasoning block (effort `high`), else it is closed (effort `off`). Message text is not trimmed, as in the template,
    /// except assistant content.
    pub fn render_qwen4(messages: &[ChatMessage], think: bool) -> String {
        let mut s = format!("<|im_start|>system\nReasoning effort is set to {}.<|im_end|>\n", if think { "high" } else { "off" });
        for m in messages {
            match m.role.as_str() {
                "assistant" => s.push_str(&format!("<|im_start|>assistant\n<think></think>{}<|im_end|>\n", m.content.trim())),
                "developer" => s.push_str(&format!("<|im_start|>system\n{}<|im_end|>\n", m.content)),
                "tool" => s.push_str(&format!("<|im_start|>tool\n{}\n<|im_end|>\n", m.content)),
                r => s.push_str(&format!("<|im_start|>{r}\n{}<|im_end|>\n", m.content)),
            }
        }
        s.push_str(if think { "<|im_start|>assistant\n<think>" } else { "<|im_start|>assistant\n<think></think>" });
        s
    }

    /// The plain-text part of Inkling 2's template (`lb_inkling2::chat::render` is the whole of it and is what this is tested against in
    /// lb-server); `think` = effort `high`, else effort `none` with the answer block already opened.
    pub fn render_inkling2(messages: &[ChatMessage], think: bool) -> String {
        let effort = format!("<|message_system|><|content_text|>Thinking effort level: {}<|end_message|>", if think { "0.9" } else { "0" });
        let mut s = String::new();
        let mut done = false;
        for m in messages {
            let system = matches!(m.role.as_str(), "system" | "developer");
            if !done && !system {
                s.push_str(&effort);
                done = true;
            }
            let tok = match m.role.as_str() {
                "assistant" => "<|message_model|>",
                "tool" => "<|message_tool|>",
                _ if system => "<|message_system|>",
                _ => "<|message_user|>",
            };
            s.push_str(&format!("{tok}<|content_text|>{}<|end_message|>", m.content));
            if m.role == "assistant" {
                s.push_str("<|content_model_end_sampling|>");
            }
        }
        if !done {
            s.push_str(&effort);
        }
        if !think {
            s.push_str("<|message_model|><|content_text|>");
        }
        s
    }

    pub fn render_chat(&self, messages: &[ChatMessage]) -> String {
        if self.style == ChatStyle::Inkling2 {
            return Self::render_inkling2(messages, true);
        }
        if self.style == ChatStyle::Qwen4 {
            return Self::render_qwen4(messages, true);
        }
        if self.style == ChatStyle::ChatMl || self.style == ChatStyle::Qwen35 {
            let mut s = String::new();
            for m in messages {
                s.push_str(&format!("<|im_start|>{}\n{}<|im_end|>\n", m.role, m.content.trim()));
            }
            s.push_str("<|im_start|>assistant\n");
            return s;
        }
        let mut s = String::new();
        for m in messages {
            let mut role = m.role.clone();
            if let Some(f) = role.get_mut(0..1) {
                f.make_ascii_uppercase();
            }
            // jinja `capitalize` also lowercases the rest
            let role = format!("{}{}", &role[..role.len().min(1)], role.get(1..).unwrap_or("").to_lowercase());
            s.push_str(&format!("{role}: {}<|eot_id|>", m.content.trim()));
        }
        s.push_str("Assistant: ");
        s
    }

    /// The tokens that end a thought in the middle and open the answer: a short last sentence, then the family's own marker. `None`: this
    /// family's replies have no thought the server could end.
    pub fn end_thought(&self) -> Option<Vec<u32>> {
        const LAST: &str = "\n\nI have thought long enough and answer now.";
        let ids = |s: String| self.tok.encode(s, false).ok().map(|e| e.get_ids().to_vec());
        match self.style {
            ChatStyle::Qwen35 => ids(format!("{LAST}\n</think>\n\n")),
            ChatStyle::Qwen4 => ids(format!("{LAST}</think>")),
            ChatStyle::Inkling2 => ids(format!("{LAST}<|end_message|><|message_model|><|content_text|>")),
            ChatStyle::MistralV15 => ids(LAST.into()).map(|mut v| {
                v.push(MISTRAL_END_THINK);
                v
            }),
            _ => None,
        }
    }

    pub fn encode_chat(&self, messages: &[ChatMessage]) -> Result<Vec<u32>> {
        self.encode_chat_suffix(messages, "")
    }

    /// `encode_chat` with `suffix` appended after the assistant header (e.g. an empty
    /// `<think></think>` to answer without reasoning).
    pub fn encode_chat_suffix(&self, messages: &[ChatMessage], suffix: &str) -> Result<Vec<u32>> {
        if self.style == ChatStyle::Glimmer {
            return Err(anyhow!("a Muse Glimmer prompt is written by the model file's own chat template"));
        }
        if self.style == ChatStyle::Inkling2 {
            let text = match suffix {
                "<think></think>" => Self::render_inkling2(messages, false),
                other => format!("{}{other}", Self::render_inkling2(messages, true)),
            };
            return Ok(self.tok.encode(text.as_str(), false).map_err(|e| anyhow!("encode: {e}"))?.get_ids().to_vec());
        }
        if self.style == ChatStyle::Qwen4 {
            // "" = thinking on (the template's default effort), "<think></think>" = off; anything else is appended after the thinking-on prompt
            let text = match suffix {
                "<think></think>" => Self::render_qwen4(messages, false),
                "" => Self::render_qwen4(messages, true),
                other => format!("{}{other}", Self::render_qwen4(messages, true)),
            };
            let enc = self.tok.encode(text.as_str(), false).map_err(|e| anyhow!("encode: {e}"))?;
            return Ok(enc.get_ids().to_vec());
        }
        let mut text = self.render_chat(messages);
        if self.style == ChatStyle::Qwen35 {
            text.push_str(match suffix {
                "" => "<think>\n",
                "<think></think>" => "<think>\n\n</think>\n\n",
                other => other,
            });
            let enc = self.tok.encode(text.as_str(), false).map_err(|e| anyhow!("encode: {e}"))?;
            return Ok(enc.get_ids().to_vec());
        }
        text.push_str(suffix);
        let enc = self.tok.encode(text.as_str(), false).map_err(|e| anyhow!("encode: {e}"))?;
        let mut ids = vec![self.bos];
        ids.extend_from_slice(enc.get_ids());
        Ok(ids)
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        if self.style == ChatStyle::Inkling2 {
            return self.decode_inkling2(ids);
        }
        if self.style == ChatStyle::MistralV15 {
            // the text between a thinking marker and its end becomes a <think> block; every other marker is dropped (the tokenizer keeps
            // those the reader of a reply needs, such as Mistral's `[TOOL_CALLS]`)
            let (open, close) = (MISTRAL_THINK, MISTRAL_END_THINK);
            let mut out = String::new();
            let (mut from, mut thinking) = (0usize, false);
            for (i, &id) in ids.iter().enumerate() {
                let tag = match id {
                    _ if id == open && !thinking => "<think>",
                    _ if id == close && thinking => "</think>",
                    _ => continue,
                };
                out.push_str(&self.tok.decode(&ids[from..i], true).map_err(|e| anyhow!("decode: {e}"))?);
                out.push_str(tag);
                thinking = !thinking;
                from = i + 1;
            }
            out.push_str(&self.tok.decode(&ids[from..], true).map_err(|e| anyhow!("decode: {e}"))?);
            return Ok(out);
        }
        self.tok.decode(ids, self.style != ChatStyle::Glimmer).map_err(|e| anyhow!("decode: {e}"))
    }

    /// A reply of Inkling 2 is a row of messages, `<|message_model|>HEADER<|content_KIND|>BODY<|end_message|>`. Thinking comes out as
    /// `<think>BODY</think>`, a tool call as `<tool_call>BODY</tool_call>` (its body is `{"name":..,"args":{..}}`), text as it is, so the rest
    /// of the server needs no rule of its own. The header is the name of the called tool, which the body repeats: it is left out. What is
    /// given out only ever grows with more tokens, so a stream can send it as it comes.
    fn decode_inkling2(&self, ids: &[u32]) -> Result<String> {
        #[derive(PartialEq)]
        enum In {
            Header,
            Text,
            Thinking,
            Call,
        }
        let plain = |a: usize, b: usize| self.tok.decode(&ids[a..b], true).map_err(|e| anyhow!("decode: {e}"));
        let mut out = String::new();
        // a reply may go on inside a text the prompt opened
        let (mut from, mut at) = (0usize, In::Text);
        for (i, &id) in ids.iter().enumerate() {
            if !matches!(id, INK_MODEL | INK_TEXT | INK_THINKING | INK_END_MESSAGE | INK_CALL) {
                continue;
            }
            // a message that ends without saying what it is was text
            if at != In::Header || id == INK_END_MESSAGE {
                out.push_str(&plain(from, i)?);
            }
            from = i + 1;
            if at == In::Thinking && id != INK_THINKING {
                out.push_str("</think>");
            } else if at == In::Call {
                out.push_str("</tool_call>");
            }
            at = match id {
                INK_MODEL => In::Header,
                INK_THINKING => {
                    if at != In::Thinking {
                        out.push_str("<think>");
                    }
                    In::Thinking
                }
                INK_CALL => {
                    out.push_str("<tool_call>");
                    In::Call
                }
                _ => In::Text,
            };
        }
        if at != In::Header {
            out.push_str(&plain(from, ids.len())?);
        }
        Ok(out)
    }

    pub fn is_stop(&self, id: u32) -> bool {
        self.stops.contains(&id)
    }
}

/// Incremental detokenizer: emits only text that is stable (no partial UTF-8).
pub struct StreamDecoder {
    ids: Vec<u32>,
    emitted: usize,
}

impl StreamDecoder {
    pub fn new() -> Self {
        Self { ids: Vec::new(), emitted: 0 }
    }
    pub fn push(&mut self, codec: &TextCodec, id: u32) -> Result<String> {
        self.ids.push(id);
        let text = codec.decode(&self.ids)?;
        if text.ends_with('\u{FFFD}') {
            return Ok(String::new());
        }
        let new = text.get(self.emitted..).unwrap_or("").to_string();
        self.emitted = text.len();
        Ok(new)
    }
}

impl Default for StreamDecoder {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod qwen4_tests {
    use super::*;
    /// Expected strings: the GGUF's own `tokenizer.chat_template` rendered with jinja2 (3.1.2, `generation` tags removed).
    #[test]
    fn qwen4_template_matches_jinja() {
        let m = |r: &str, c: &str| ChatMessage { role: r.into(), content: c.into() };
        let msgs = vec![m("system", "Be brief."), m("user", "Hi  there\n"), m("assistant", " Hello! \n"), m("user", "Name a lake.")];
        let off = "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi  there\n<|im_end|>\n<|im_start|>assistant\n<think></think>Hello!<|im_end|>\n<|im_start|>user\nName a lake.<|im_end|>\n<|im_start|>assistant\n<think></think>";
        let on = "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi  there\n<|im_end|>\n<|im_start|>assistant\n<think></think>Hello!<|im_end|>\n<|im_start|>user\nName a lake.<|im_end|>\n<|im_start|>assistant\n<think>";
        assert_eq!(TextCodec::render_qwen4(&msgs, false), off);
        assert_eq!(TextCodec::render_qwen4(&msgs, true), on);
    }
}

#[cfg(test)]
mod inkling2_tests {
    use super::*;

    /// A made-up vocabulary: the real marker tokens with their real ids, and a few pieces of text.
    fn codec() -> TextCodec {
        let marks = [(200001, "<|message_model|>"), (200004, "<|content_text|>"), (200006, "<|content_model_end_sampling|>"), (200008, "<|content_thinking|>"), (200010, "<|end_message|>"), (200049, "<|content_invoke_tool_json|>"), (200057, "<|content_invoke_tool_text|>")];
        let words = ["Need the weather.", "I will check.", "get", "_weather", "{\"name\":\"get_weather\",", "\"args\":{\"city\":\"Oslo\"}}", "find_files", "{\"name\":\"find_files\",\"args\":{}}", " Done."];
        let mut vocab: Vec<String> = words.iter().enumerate().map(|(i, w)| format!("{}:{i}", quoted(w))).collect();
        vocab.extend(marks.iter().map(|(i, m)| format!("{}:{i}", quoted(m))));
        let added: Vec<String> = marks.iter().map(|(i, m)| format!(r#"{{"id":{i},"content":{},"single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}}"#, quoted(m))).collect();
        let json = format!(
            r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[{}],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":{{"type":"Fuse"}},"model":{{"type":"WordLevel","vocab":{{{}}},"unk_token":"get"}}}}"#,
            added.join(","), vocab.join(",")
        );
        TextCodec { tok: json.parse().unwrap(), bos: 200006, style: ChatStyle::Inkling2, stops: vec![200006] }
    }
    fn quoted(s: &str) -> String {
        format!("\"{}\"", s.replace('"', "\\\""))
    }
    const MODEL: u32 = 200001;
    const TEXT: u32 = 200004;
    const THINK: u32 = 200008;
    const END: u32 = 200010;
    const CALL: u32 = 200049;

    /// The whole reply at once, and token by token: the stream must give the same text and never take back what it sent.
    fn read(ids: &[u32]) -> String {
        let c = codec();
        let whole = c.decode(ids).unwrap();
        let mut d = StreamDecoder::new();
        let mut sent = String::new();
        for &id in ids {
            sent.push_str(&d.push(&c, id).unwrap());
            assert!(whole.starts_with(&sent), "sent {sent:?} of {whole:?}");
        }
        assert_eq!(sent, whole);
        whole
    }

    #[test]
    fn thinking_and_answer_read_as_before() {
        assert_eq!(read(&[MODEL, THINK, 0, END, MODEL, TEXT, 1, END]), "<think>Need the weather.</think>I will check.");
        // thinking off: the prompt already opened the answer
        assert_eq!(read(&[1, 8, END]), "I will check. Done.");
    }

    #[test]
    fn a_call_becomes_a_tool_call_block() {
        // the name before the marker is the header of the message, not content: it is in the JSON again
        assert_eq!(read(&[MODEL, 2, 3, CALL, 4, 5, END]), r#"<tool_call>{"name":"get_weather","args":{"city":"Oslo"}}</tool_call>"#);
        assert_eq!(
            read(&[MODEL, THINK, 0, END, MODEL, TEXT, 1, END, MODEL, 2, 3, CALL, 4, 5, END, MODEL, 6, CALL, 7, END]),
            concat!("<think>Need the weather.</think>I will check.", r#"<tool_call>{"name":"get_weather","args":{"city":"Oslo"}}</tool_call>"#, r#"<tool_call>{"name":"find_files","args":{}}</tool_call>"#)
        );
        // cut off inside the call: the block stays open, its reader decides
        assert_eq!(read(&[MODEL, 2, 3, CALL, 4]), r#"<tool_call>{"name":"get_weather","#);
    }

    #[test]
    fn a_message_without_a_content_marker_is_still_text() {
        assert_eq!(read(&[MODEL, 1, END]), "I will check.");
    }
}

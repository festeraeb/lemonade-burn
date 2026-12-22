#!/usr/bin/env python3
# p4-ok: jinja2 is the reference implementation of the template language; this is the independent check the Rust render is pinned to
"""Expected prompts for the server's tool-call tests: the Qwen4 GGUF chat template (`tokenizer.chat_template`) rendered
with jinja2 the way transformers does (sandboxed, trim_blocks, lstrip_blocks, HF's tojson, raise_exception,
strftime_now, a pass-through {% generation %} tag).

  chat_cases.py <chat_template.jinja> <out.json>

Each case is an OpenAI-style chat request. Before rendering, the request is brought to what the template reads, by the
same rules the server follows (written here a second time, on purpose):
  * `tool_calls[].function.arguments` given as a JSON string becomes the object it holds (a blank string: no arguments)
  * content parts that are not text are left out (the server reads text only)
  * `tool_choice: "none"`: the tools are not written into the prompt
  * `tool_choice: "required"` or a named function: the prompt goes on with the start of a call (`<tool_call>\n<function`,
    or `<tool_call>\n<function=NAME>\n`)
  * `enable_thinking` is passed as it is; every case sets it
The output holds, per case, the request as written here and the prompt (`expected`), or `error` when the template
refuses the request. Run with `python3 -I`. Needs jinja2 (>= 3).
"""
import datetime
import json
import sys

import jinja2
from jinja2.ext import Extension
from jinja2.sandbox import ImmutableSandboxedEnvironment


class GenerationExt(Extension):
    """{% generation %}...{% endgeneration %}: HF tracks assistant spans with it; rendering is a pass-through."""
    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return jinja2.nodes.CallBlock(self.call_method("_pass", []), [], [], body).set_lineno(lineno)

    def _pass(self, caller):
        return caller()


def make_env():
    def raise_exception(msg):
        raise jinja2.exceptions.TemplateError(msg)

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    def strftime_now(fmt):
        return datetime.datetime.now().strftime(fmt)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[GenerationExt, "jinja2.ext.loopcontrols"])
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    env.globals["strftime_now"] = strftime_now
    return env


def prompt_of(tmpl, req):
    messages = json.loads(json.dumps(req["messages"]))  # a copy: the request itself is written out unchanged
    for m in messages:
        if isinstance(m.get("content"), list):
            m["content"] = [p for p in m["content"] if isinstance(p, str) or p.get("type") == "text"]
        for call in m.get("tool_calls") or []:
            f = call.get("function")
            if isinstance(f, dict) and isinstance(f.get("arguments"), str):
                f["arguments"] = json.loads(f["arguments"]) if f["arguments"].strip() else {}
    choice = req.get("tool_choice", "auto")
    tools = req.get("tools") or None
    if choice == "none":
        tools = None
    kw = dict(messages=messages, add_generation_prompt=True, enable_thinking=req["enable_thinking"])
    if tools is not None:
        kw["tools"] = tools
    text = tmpl.render(**kw)
    if tools is not None and choice == "required":
        text += "<tool_call>\n<function"
    elif tools is not None and isinstance(choice, dict):
        text += "<tool_call>\n<function=" + choice["function"]["name"] + ">\n"
    return text


def fn(name, description, properties, required):
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {"type": "object", "properties": properties, "required": required}}}


WEATHER = fn("get_weather", "Weather in a city for one day.", {"city": {"type": "string"}, "day": {"type": "string", "description": "YYYY-MM-DD"}}, ["city", "day"])
FIND = fn("find_files", "Find files by name pattern under a folder.", {"folder": {"type": "string"}, "pattern": {"type": "string"}, "limit": {"type": "integer"}}, ["folder", "pattern"])
VALVE = fn(
    "set_valve",
    "Set a valve. Use <id> & 'ratio' as \"given\" \u2014 gr\u00f6\u00dfe \u6e29\u5ea6.",
    {
        "id": {"type": "integer", "minimum": 1},
        "open": {"type": "boolean"},
        "ratio": {"type": "number", "minimum": 0.0, "maximum": 1.0, "multipleOf": 1e-05},
        "tags": {"type": "array", "items": {"type": "string"}},
        "options": {"type": "object"},
        "note": {"type": ["string", "null"]},
        "limit": {"type": "number", "maximum": 1e16, "minimum": -2.5e-07, "default": 12345678901234567890},
    },
    ["id", "open"],
)
TOOLS = [WEATHER, FIND, VALVE]


def call(cid, name, arguments):
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": arguments}}


def user(text):
    return {"role": "user", "content": text}


CASES = []


def case(name, messages, tools=None, think=False, **extra):
    req = {"messages": messages}
    if tools is not None:
        req["tools"] = tools
    req["enable_thinking"] = think
    req.update(extra)
    CASES.append({"name": name, "request": req})


def both(name, messages, tools=None, **extra):
    case(name + "_off", messages, tools, False, **extra)
    case(name + "_on", messages, tools, True, **extra)


# no tools: what the server wrote before tool calls existed
both("plain", [user("Hello there")])
both("system_history", [{"role": "system", "content": "Be brief."}, user("Hi  there\n"), {"role": "assistant", "content": " Hello! \n"}, user("Name a lake.")])

# tools and one user turn
both("tools_user", [user("What is the weather in Oslo on 2026-12-24?")], TOOLS)
both("system_tools_user", [{"role": "system", "content": "You are a helper with tools. Call a tool when it is needed."}, user("List at most 20 files ending in .log in /srv/logs.")], TOOLS)
case("developer_tools_user", [{"role": "developer", "content": "Answer in one line."}, user("Weather in Lima tomorrow?")], [WEATHER])

# an earlier call, its result, and what follows
CHAIN = [
    user("Find the engine log under /srv/logs and show me its lines 100 to 140."),
    {"role": "assistant", "content": "", "tool_calls": [call("c1", "find_files", "{\"folder\": \"/srv/logs\", \"pattern\": \"*engine*\"}")]},
    {"role": "tool", "tool_call_id": "c1", "content": "[\"/srv/logs/engine-1.log\",\"/srv/logs/engine-2.log\"]"},
]
both("call_result", CHAIN, TOOLS)
both("call_result_user", CHAIN + [user("The second one, please.")], TOOLS)
case("call_result_no_tools_field", CHAIN, None)
case("call_content_null", [user("Weather in Oslo today?"), {"role": "assistant", "content": None, "tool_calls": [call("a", "get_weather", "{\"city\": \"Oslo\", \"day\": \"2026-12-22\"}")]}, {"role": "tool", "tool_call_id": "a", "content": "{\"temp_c\": -3.5, \"sky\": \"snow\"}"}], [WEATHER])

# two calls in one turn with text and reasoning before them; the results arrive in the other order
TWO = [
    {"role": "system", "content": "Use the tools."},
    user("Compare the weather in Oslo and Lima on 2026-12-24."),
    {
        "role": "assistant",
        "reasoning_content": "\nTwo cities, so two calls.\n",
        "content": "I will look both up.\n",
        "tool_calls": [call("call_a", "get_weather", "{\"city\": \"Oslo\", \"day\": \"2026-12-24\"}"), call("call_b", "get_weather", "{\"day\": \"2026-12-24\", \"city\": \"Lima\"}")],
    },
    {"role": "tool", "tool_call_id": "call_b", "content": "{\"temp_c\": 24}"},
    {"role": "tool", "tool_call_id": "call_a", "content": "{\"temp_c\": -6}"},
]
both("two_calls_results_swapped", TWO, TOOLS)
case("two_calls_then_user", TWO + [{"role": "assistant", "content": "Oslo is 30 degrees colder."}, user("And Cairo?")], TOOLS, True)
# a result whose id names no call: the template keeps the order as sent
case(
    "result_ids_unknown",
    [user("Both, please."), {"role": "assistant", "content": "", "tool_calls": [call("x1", "get_weather", "{\"city\": \"A\", \"day\": \"d\"}"), call("x2", "get_weather", "{\"city\": \"B\", \"day\": \"d\"}")]}, {"role": "tool", "tool_call_id": "x2", "content": "second"}, {"role": "tool", "tool_call_id": "nope", "content": "first"}],
    [WEATHER],
)
# two results for the same call: both kept, in the order sent
case(
    "result_id_twice",
    [user("Both, please."), {"role": "assistant", "content": "", "tool_calls": [call("x1", "get_weather", "{\"city\": \"A\", \"day\": \"d\"}"), call("x2", "get_weather", "{\"city\": \"B\", \"day\": \"d\"}")]}, {"role": "tool", "tool_call_id": "x2", "content": "r1"}, {"role": "tool", "tool_call_id": "x1", "content": "r2"}, {"role": "tool", "tool_call_id": "x2", "content": "r3"}, {"role": "tool", "tool_call_id": "x1", "content": "r4"}],
    [WEATHER],
)

# argument types: text is written as it is, everything else as JSON; key order as sent
ARGS = "{\"open\": true, \"id\": 7, \"ratio\": 0.25, \"tags\": [\"a b\", \"\u00e9\u00e8 \u6e29\u5ea6\", \"<x> & 'y' \\\"z\\\"\"], \"options\": {\"mode\": \"slow\", \"steps\": [1, 2.5, null, false], \"deep\": {\"k\": \"v\"}}, \"note\": null, \"limit\": 1e-07}"
case(
    "argument_types",
    [user("Open valve 7 a quarter."), {"role": "assistant", "content": "", "tool_calls": [call("v1", "set_valve", ARGS)]}, {"role": "tool", "tool_call_id": "v1", "content": "ok"}],
    [VALVE],
)
case(
    "argument_text_shapes",
    [
        user("Write the note."),
        {"role": "assistant", "content": "", "tool_calls": [call("n1", "find_files", "{\"folder\": \"line one\\nline two\\n\", \"pattern\": \"  spaced  \", \"limit\": 20}"), call("n2", "find_files", "{\"folder\": \"\", \"pattern\": \"12\"}")]},
        {"role": "tool", "tool_call_id": "n1", "content": "done"},
        {"role": "tool", "tool_call_id": "n2", "content": ""},
    ],
    [FIND],
)
# arguments sent as an object (not the OpenAI form, but what the template itself reads), and calls with no arguments
case(
    "arguments_object_and_empty",
    [
        user("Go."),
        {"role": "assistant", "content": "", "tool_calls": [{"id": "o1", "type": "function", "function": {"name": "get_weather", "arguments": {"day": "2026-12-24", "city": "Oslo"}}}, call("o2", "ping", "{}"), call("o3", "ping", "")]},
        {"role": "tool", "tool_call_id": "o1", "content": "cold"},
        {"role": "tool", "tool_call_id": "o2", "content": "pong"},
        {"role": "tool", "tool_call_id": "o3", "content": "pong"},
    ],
    [WEATHER, {"type": "function", "function": {"name": "ping", "description": "No arguments."}}],
)
# content given as parts
case(
    "content_parts",
    [
        {"role": "user", "content": [{"type": "text", "text": "Weather in "}, {"type": "text", "text": "Oslo today?"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "Looking."}], "tool_calls": [call("p1", "get_weather", "{\"city\": \"Oslo\", \"day\": \"2026-12-22\"}")]},
        {"role": "tool", "tool_call_id": "p1", "content": [{"type": "text", "text": "snow, "}, {"type": "text", "text": "-3"}]},
    ],
    [WEATHER],
)
# parts that are not text are left out, as in a request without tools
case(
    "media_parts_left_out",
    [
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}, {"type": "text", "text": "What is in the picture? "}, "Use a tool.", {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}}]},
        {"role": "assistant", "content": "", "tool_calls": [call("m1", "find_files", "{\"folder\": \"/srv\", \"pattern\": \"*.png\"}")]},
        {"role": "tool", "tool_call_id": "m1", "content": [{"type": "image", "image": "x"}]},
    ],
    [FIND],
)
# a tool given as the bare function (no {"type": "function"} around it): the template wraps it
case("bare_function_tool", [user("Weather in Oslo today?")], [WEATHER["function"], {"function": FIND["function"]}])

# tool_choice
case("choice_none", [user("What is 12 times 12?")], TOOLS, False, tool_choice="none")
case("choice_auto", [user("What is 12 times 12?")], [WEATHER], False, tool_choice="auto")
case("choice_required", [user("Weather in Oslo today?")], [WEATHER, FIND], False, tool_choice="required")
case("choice_named", [user("Weather in Oslo today?")], [WEATHER, FIND], False, tool_choice={"type": "function", "function": {"name": "find_files"}})

# what the template refuses
case("refused_role", [{"role": "narrator", "content": "x"}], [WEATHER])


def main():
    tmpl_path, out_path = sys.argv[1], sys.argv[2]
    tmpl = make_env().from_string(open(tmpl_path, encoding="utf-8", newline="").read())
    names = set()
    for c in CASES:
        assert c["name"] not in names, c["name"]
        names.add(c["name"])
        try:
            c["expected"] = prompt_of(tmpl, c["request"])
        except jinja2.exceptions.TemplateError as e:
            c["error"] = str(e)
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        json.dump(CASES, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print(f"{len(CASES)} cases written to {out_path} ({sum('error' in c for c in CASES)} refused by the template)")


if __name__ == "__main__":
    main()

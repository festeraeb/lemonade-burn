# Muse Glimmer 1.5 30B: start it on cesarops1

It runs on two cards at once: the Tesla P100 (the first 27 or 28 layers) and the RTX 2060 (the other layers and the output matrix). The Tesla T10 of the
same machine serves another model and stays out of it. How the model works and what is proven: [GLIMMER.md](GLIMMER.md).

## Start

1. Ask for both cards, on t440. Both answers have to say GO:

```sh
python3 /codebase/repos/cesaropsserver/scripts/fleet_rules.py preflight use-gpu cesarops1 1   # P100
python3 /codebase/repos/cesaropsserver/scripts/fleet_rules.py preflight use-gpu cesarops1 0   # RTX 2060
```

2. On cesarops1 (`ssh 10.44.0.11`):

```sh
cd /mnt/models/burn-glimmer-1229
CUDA_VISIBLE_DEVICES=GPU-72784f3e-9536-8d2b-cc49-3081a131de54,GPU-560cc467-2cb5-dc80-479a-e3f891fb1929 \
CUDA_PATH=$PWD/cuda-path LD_LIBRARY_PATH=$PWD/lib TMPDIR=$PWD/tmp \
setsid nohup ./bin/glimmer-server --model /mnt/models/muse-glimmer-1.5-30b/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf \
  --model-id muse-glimmer-1.5-30b --host 0.0.0.0 --port 18431 --ctx 32768 > logs/server.log 2>&1 < /dev/null &
```

3. It loads for about 60 seconds. The port opens before the warm-up is over: wait until `/health` says `"status":"ok"`.

```sh
curl -s http://10.44.0.11:18431/health
```

`bin/glimmer-server` is a link to the newest build that passed the checks. To stop it: `kill` with the pid of that process, never by name.

## Use

`http://10.44.0.11:18431`, model `muse-glimmer-1.5-30b`: `/v1/chat/completions` (streamed or not, with tools), `/v1/completions`, `/v1/models`,
`/health`. One request at a time; others wait their turn.

| in the request | what it does |
|---|---|
| `max_tokens` | default 512. An agent that writes files needs more |
| `temperature` | 0 is greedy |
| `tools`, `tool_choice` | `auto`, `none`, `required` or one function by name. Only functions of the request can be called |
| `parallel_tool_calls: false` | one call a turn |
| `enable_thinking: true` or `reasoning_effort` (`low`, `medium`, `high`, `xhigh`) | thinking, returned as `reasoning_content`. Off by default |

| setting (environment) | default | what it does |
|---|---|---|
| `LB_GLIMMER_SPLIT=28,24` | measured at the start | layers a card, in the order of `CUDA_VISIBLE_DEVICES` |
| `LB_GLIMMER_BATCH` | 512 | the most tokens of a prompt that go through together. Prompts of up to 512 new tokens go in pieces of 64, up to 3000 in pieces of 128, so that both cards work at the same time |
| `LB_GLIMMER_READ=full` | half | read prompts in single precision; slower, for comparison |
| `LB_GLIMMER_WRITE=full` | half | write tokens in single precision; slower, for comparison. Switches the drafts off too |
| `LB_GLIMMER_COPY=0` | on | no drafts. A draft is what followed the reply's last tokens where they stood in the conversation before; the cards check several at once, and the text is the same with and without |
| `LB_THINKING=on` | off | thinking for requests that say nothing about it |
| `LB_PROMPT_CACHE=0` | on | read every prompt from its first token |
| `LB_WARMUP` | 96 | tokens of the warm-up; 0 = none |
| `LB_TRACE_REQ=1` | off | a line in the log for each request |
| `--ctx` | 16384 | the longest conversation in tokens. The lists for it take 32 MiB a layer at 32768 |
| `--default-max-tokens` | 512 | for requests without `max_tokens` |

## The next request

The cards keep the last conversation with the keys and values of all its tokens. The next request goes on from the very token where it parts from
it: an agent that sends its whole conversation again waits only for what is new. There is one such conversation: two agents that take turns read
their prompts from where the two part.

## As a seat in Lemonade

Not set up. What an entry needs, all measured on cesarops1 on 2026-12-29 unless it says otherwise:

| | |
|---|---|
| model file | `/mnt/models/muse-glimmer-1.5-30b/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` (15,686,273,120 bytes), the only file it reads. No pictures |
| engine | this branch's `lemonade-burn-server`, built with `--features glimmer-cuda`. It runs from `/mnt/models/burn-glimmer-1229`: `bin/glimmer-server`, `lib` (NVRTC 12.8), `cuda-path` (nvvm). For a seat, copy the three into a folder under `/mnt/models/engines/lemonade-burn/` |
| cards | both, in this order: Tesla P100 `GPU-72784f3e-9536-8d2b-cc49-3081a131de54`, RTX 2060 `GPU-560cc467-2cb5-dc80-479a-e3f891fb1929`. The model does not fit one of them |
| memory at a context of 32,768 | P100 8,749 MiB, RTX 2060 8,136 MiB by `nvidia-smi` with 28 and 24 layers (some 290 MiB move with a layer), all taken at the start; it does not grow with the conversation |
| main memory | 0.6 GB of its own; the model file (15.7 GB) is mapped and stays in the page cache, which other programs can take back |
| context | 32,768 as started here; the keys and values take 32 MiB a layer for it, and in proportion for another |
| port, address | `--host 127.0.0.1 --port {port}`; by hand 18431 |
| health | `GET /health`: `"status":"ok"` with 200 once it can answer. The port opens a few seconds earlier and says `"loading"` with 503, and `"error"` when a card failed |
| load time | 58 to 70 s from the start to `ok`, with the file in the page cache of the machine or not far from it; the first start of the day was not timed |
| requests at once | 1; others wait in line |
| default `max_tokens` | 512 (`--default-max-tokens`) |
| tools | `tools` and `tool_choice` as in the OpenAI API; nothing to switch on |
| thinking | off. On for one request with `"enable_thinking": true` or `"reasoning_effort": "low"` to `"xhigh"`, also inside `chat_template_kwargs`; on for all with `LB_THINKING=on` |
| `owned_by` in `/v1/models` | `lemonade-burn` |

An adapter file in the form of the other seats on this machine (written from theirs, never loaded; no processor pin, because the P100 sits on
processor 1 and the RTX 2060 on processor 0):

```json
{
 "spec_version": 1,
 "display_name": "c1 lemonade-burn: Muse Glimmer 1.5 30B on the P100 and the RTX 2060, 32K context",
 "binary": "ENGINE/bin/lemonade-burn-server",
 "args": ["--model", "{model_path}", "--model-id", "muse-glimmer-1.5-30b", "--ctx", "32768", "--host", "127.0.0.1", "--port", "{port}"],
 "env": {
  "CUDA_VISIBLE_DEVICES": "GPU-72784f3e-9536-8d2b-cc49-3081a131de54,GPU-560cc467-2cb5-dc80-479a-e3f891fb1929",
  "CUDA_PATH": "ENGINE/cuda-path",
  "LD_LIBRARY_PATH": "ENGINE/lib"
 },
 "ready": {"path": "/health", "timeout_s": 300, "json_field": "status", "ready_values": ["ok"], "loading_values": ["loading"], "error_values": ["error"]},
 "identity": {"owned_by": "lemonade-burn"},
 "completion": true
}
```

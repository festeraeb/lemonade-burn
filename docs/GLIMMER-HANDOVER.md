# Muse Glimmer 1.5 30B: start it on cesarops1

It runs on two cards at once: the Tesla P100 (layers 0 to 27) and the RTX 2060 (layers 28 to 51 and the output matrix). The Tesla T10 of the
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
| `LB_GLIMMER_BATCH` | 512 | tokens of a prompt that go through together |
| `LB_GLIMMER_READ=full` | half | read prompts in single precision; slower, for comparison |
| `LB_THINKING=on` | off | thinking for requests that say nothing about it |
| `LB_PROMPT_CACHE=0` | on | read every prompt from its first token |
| `LB_WARMUP` | 96 | tokens of the warm-up; 0 = none |
| `LB_TRACE_REQ=1` | off | a line in the log for each request |
| `--ctx` | 16384 | the longest conversation in tokens. The lists for it take 64 MiB a layer at 32768 |
| `--default-max-tokens` | 512 | for requests without `max_tokens` |

## The next request

The cards keep the last conversation with the keys and values of all its tokens. The next request goes on from the very token where it parts from
it: an agent that sends its whole conversation again waits only for what is new. There is one such conversation: two agents that take turns read
their prompts from where the two part.

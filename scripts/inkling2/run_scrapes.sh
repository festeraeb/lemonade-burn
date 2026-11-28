#!/usr/bin/env bash
# Capture fresh Inkling-2-Mini routing scrapes: start llama-server from the scrape build, send the 200 requests of
# scrape_prompts.jsonl one at a time, record which scrape files each request produced, stop the server.
#
#   run_scrapes.sh <gpu-uuid | cpu> <outdir> [port]
#
#   gpu-uuid  GPU-xxxxxxxx-... of ONE card (nvidia-smi -L); refuses a card that already has a compute process
#             (FORCE_BUSY_GPU=1 overrides). "cpu" runs with -ngl 0 and no GPU visible.
#   outdir    e.g. /mnt/raid0/nautiburn-scrapes/inkling2-q4kxl-2026-11   (raw/ , manifest.json, server.log inside)
#   port      default 8199; the script refuses to start if something already listens there
#
# Environment overrides (all optional): SCRAPE_BUILD, SCRAPE_MODEL, SCRAPE_PROMPTS, SCRAPE_LIMIT=<first N requests,
# for a smoke test>, RESUME=1 (continue an interrupted run in the same outdir: skips requests the manifest has as ok),
# HEALTH_TIMEOUT=<seconds to wait for the model to load, default 3600>, MAX_TOKENS (256), FORCE_BUSY_GPU=1.
#
# Scraping is switched on by NAUTIBURN_SCRAPE_DIR=<outdir>/raw; the server writes run-<epoch>-<n>.json files there
# (see split_scrapes.py for the schema). NAUTIBURN_CLASS_ID is per server process, so the request class (chat / code /
# tool / long) cannot be set per request: the client records request -> class -> files in <outdir>/manifest.json, which
# split_scrapes.py uses to pair files with requests and to stratify the split.
# Requests use cache_prompt=false (and the server starts with --no-cache-prompt --cache-ram 0) so every prompt is
# prefilled in full from position 0, and a per-request seed (20261128 + index) with temperature 1.0.
# Launch flags kept deliberately: --no-cache-prompt and --cache-ram 0 (a cached prefix would skip prefill and so skip scraping those
# tokens). No --reasoning-effort: the scrape measures the model's default behaviour.
#
# The server is started under `nice -n 10`; it is the only process this script ever signals (by the PID it started,
# re-checked against /proc/<pid>/cmdline), on every exit path.
set -u -o pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD="${SCRAPE_BUILD:-/mnt/raid0/engines/llama.cpp/20261124-mainline-scrape-f2a6aa2b6-cuda12.8-sm60_61_75-avx}"
MODEL="${SCRAPE_MODEL:-/mnt/raid0/models/inkling-2-mini/Mainline_Support/Inkling-2-Mini-UD-Q4_K_XL.gguf}"
PROMPTS="${SCRAPE_PROMPTS:-$HERE/scrape_prompts.jsonl}"
MODEL_ID="inkling-2-mini-q4kxl"
CLASS_ID="inkling2-scrape-2026-11"
MAX_TOKENS="${MAX_TOKENS:-256}"
HEALTH_TIMEOUT="${HEALTH_TIMEOUT:-3600}"

die() { echo "run_scrapes: $*" >&2; exit 2; }

[ $# -ge 2 ] && [ $# -le 3 ] || die "usage: run_scrapes.sh <gpu-uuid|cpu> <outdir> [port]"
DEV="$1"; OUT="$2"; PORT="${3:-8199}"
case "$PORT" in ''|*[!0-9]*) die "bad port: $PORT";; esac

for c in curl python3 nice; do command -v "$c" >/dev/null || die "missing command: $c"; done
[ -x "$BUILD/bin/llama-server" ] || die "no llama-server in $BUILD/bin"
[ -r "$MODEL" ] || die "model not readable (still downloading?): $MODEL"
[ -r "$PROMPTS" ] || die "prompts not readable: $PROMPTS"

# device
if [ "$DEV" = "cpu" ]; then
    CVD=""; NGL=0
else
    case "$DEV" in GPU-*|MIG-*) ;; *) die "device must be a GPU-/MIG- uuid or 'cpu': $DEV";; esac
    CVD="$DEV"; NGL=99
    command -v nvidia-smi >/dev/null || die "nvidia-smi not found: cannot check that $DEV exists and is idle"
    nvidia-smi -L | grep -q -- "$DEV" || die "no such GPU: $DEV"
    if [ "${FORCE_BUSY_GPU:-0}" != 1 ] && nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null | grep -q -- "$DEV"; then
        die "GPU $DEV already has a compute process (FORCE_BUSY_GPU=1 to override)"
    fi
fi

# the port must be free (nothing listening, nothing answering)
port_in_use() {
    (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null && return 0
    if command -v ss >/dev/null && [ -n "$(ss -ltnH "( sport = :$1 )" 2>/dev/null)" ]; then return 0; fi
    return 1
}
port_in_use "$PORT" && die "port $PORT is in use; pick another (not touching whatever listens there)"

RAW="$OUT/raw"
mkdir -p "$RAW" || die "cannot create $RAW"
if [ "${RESUME:-0}" != 1 ] && ls "$RAW"/run-*.json >/dev/null 2>&1; then
    die "$RAW already holds scrape files; use a fresh outdir (or RESUME=1 to continue a run)"
fi
if [ "${RESUME:-0}" != 1 ] && [ -e "$OUT/manifest.json" ]; then
    die "$OUT/manifest.json exists; use a fresh outdir (or RESUME=1)"
fi

SERVER_PID=""
stop_server() {
    local pid="$SERVER_PID"
    [ -n "$pid" ] || return 0
    SERVER_PID=""
    # only the process we started: it must still be alive and still be our llama-server on our port
    if kill -0 "$pid" 2>/dev/null && tr '\0' ' ' <"/proc/$pid/cmdline" 2>/dev/null | grep -q -- "llama-server .*--port $PORT "; then
        echo "run_scrapes: stopping llama-server pid $pid"
        kill -TERM "$pid" 2>/dev/null
        for _ in $(seq 1 90); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
        if kill -0 "$pid" 2>/dev/null; then kill -KILL "$pid" 2>/dev/null; fi
    fi
    wait "$pid" 2>/dev/null
    return 0
}
CLIENT_PID=""
stop_client() {
    local pid="$CLIENT_PID"
    [ -n "$pid" ] || return 0
    CLIENT_PID=""
    if kill -0 "$pid" 2>/dev/null && tr '\0' ' ' <"/proc/$pid/cmdline" 2>/dev/null | grep -q -- "$OUT/client.py"; then
        kill -TERM "$pid" 2>/dev/null
        for _ in $(seq 1 10); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
        if kill -0 "$pid" 2>/dev/null; then kill -KILL "$pid" 2>/dev/null; fi
    fi
    wait "$pid" 2>/dev/null
    return 0
}
# The client runs in the background and is waited for: `wait` is interrupted by a trapped signal, a foreground
# command is not. TERM, INT and HUP (a dropped ssh/tmux session) all end in the EXIT trap: client, then server.
trap 'rc=$?; stop_client; stop_server; exit $rc' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

echo "run_scrapes: build=$BUILD"
echo "run_scrapes: model=$MODEL device=$DEV port=$PORT out=$OUT"
nice -n 10 env \
    LD_LIBRARY_PATH="$BUILD/bin:$BUILD/cuda12-libs" \
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$CVD" \
    NAUTIBURN_SCRAPE_DIR="$RAW" NAUTIBURN_MODEL_ID="$MODEL_ID" NAUTIBURN_CLASS_ID="$CLASS_ID" NAUTIBURN_DTYPE=gguf \
    "$BUILD/bin/llama-server" -m "$MODEL" \
        -ngl "$NGL" --cpu-moe -fa on --no-op-offload -c 16384 --jinja -np 1 -t 8 \
        --no-cache-prompt --cache-ram 0 -to 1800 \
        --host 127.0.0.1 --port "$PORT" \
    >>"$OUT/server.log" 2>&1 &
SERVER_PID=$!
echo "run_scrapes: llama-server pid $SERVER_PID, log $OUT/server.log"

# wait for the model to load
waited=0
until curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "run_scrapes: llama-server exited during startup; last log lines:" >&2
        tail -n 20 "$OUT/server.log" >&2
        SERVER_PID=""
        exit 3
    fi
    if [ "$waited" -ge "$HEALTH_TIMEOUT" ]; then
        echo "run_scrapes: no /health after ${HEALTH_TIMEOUT}s" >&2
        exit 3
    fi
    sleep 5; waited=$((waited + 5))
done
echo "run_scrapes: server healthy after ~${waited}s"
grep -m1 "nautiburn scrape: enabled" "$OUT/server.log" || {
    echo "run_scrapes: server log has no 'nautiburn scrape: enabled' line; scraping is not on" >&2
    exit 4
}

# the client: sends the requests one at a time and records the scrape files each one produced
cat >"$OUT/client.py" <<'PY'
import argparse, json, os, re, sys, time, urllib.request, urllib.error

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, required=True)
ap.add_argument("--prompts", required=True)
ap.add_argument("--raw", required=True)
ap.add_argument("--manifest", required=True)
ap.add_argument("--max-tokens", type=int, default=256)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--resume", action="store_true")
ap.add_argument("--meta", action="append", default=[])
ap.add_argument("--pid", type=int, required=True)
a = ap.parse_args()

SEED = 20261128
RUN = re.compile(r"^run-\d+-\d+(-decode)?\.json$")
PH = re.compile(r'"phase":\s*"(\w+)"')


def listing():
    return {n for n in os.listdir(a.raw) if RUN.match(n)}


def seqkey(n):
    m = re.match(r"^run-(\d+)-(\d+)(-decode)?\.json$", n)
    return (int(m.group(2)), 1 if m.group(3) else 0)


def phase_of(n):
    with open(os.path.join(a.raw, n), "r", encoding="utf-8") as f:
        m = PH.search(f.read(2048))
    return m.group(1) if m else "?"


def alive():
    try:
        os.kill(a.pid, 0)
        return True
    except OSError:
        return False


def settle(before):
    """Wait for the request's files to appear: the count stops growing and a decode file is among them."""
    stable, last, t0, got_decode = 0, -1, time.time(), False
    while time.time() - t0 < 90:
        now = listing() - before
        if len(now) == last:
            stable += 1
        else:
            stable, last = 0, len(now)
        if now and not got_decode:
            got_decode = any(phase_of(n) == "decode" for n in now)
        if stable >= 3 and got_decode:
            break
        if stable >= 120:      # 60 s with nothing new and no decode file: give up waiting
            break
        time.sleep(0.5)
    return sorted(listing() - before, key=seqkey)


def write_manifest(man):
    tmp = a.manifest + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(man, f, indent=1)
    os.replace(tmp, a.manifest)


def move_leading_decode(reqs):
    """A decode file seen only after the next request started belongs to the previous request."""
    for i in range(1, len(reqs)):
        f = reqs[i]["files"]
        while f and phase_of(f[0]) == "decode":
            if reqs[i - 1]["status"] == "ok":
                reqs[i - 1]["files"].append(f.pop(0))
                reqs[i - 1].setdefault("note", "decode file attached after the fact")
            else:
                break


prompts = [json.loads(l) for l in open(a.prompts, encoding="utf-8") if l.strip()]
if a.limit:
    prompts = prompts[:a.limit]
man = {"meta": dict(kv.split("=", 1) for kv in a.meta), "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
       "n_prompts": len(prompts), "max_tokens": a.max_tokens, "requests": []}
done = {}
if a.resume and os.path.exists(a.manifest):
    old = json.load(open(a.manifest, encoding="utf-8"))
    man["requests"] = [r for r in old.get("requests", []) if r.get("status") == "ok"]
    done = {r["id"] for r in man["requests"]}
    man["resumed"] = True
url = "http://127.0.0.1:%d/v1/chat/completions" % a.port
fails_in_row = 0
for idx, p in enumerate(prompts):
    if p["id"] in done:
        continue
    body = {"messages": p["messages"], "max_tokens": a.max_tokens, "temperature": 1.0, "seed": SEED + idx,
            "stream": False, "cache_prompt": False}
    if p.get("tools"):
        body["tools"] = p["tools"]
    before = listing()
    ent = {"index": idx, "id": p["id"], "class": p["class"], "seed": SEED + idx, "status": "error", "files": []}
    t0 = time.time()
    try:
        req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=1800) as r:
            resp = json.loads(r.read().decode())
        ch = resp["choices"][0]
        ent.update(status="ok", http=200, finish_reason=ch.get("finish_reason"),
                   prompt_tokens=resp.get("usage", {}).get("prompt_tokens"),
                   completion_tokens=resp.get("usage", {}).get("completion_tokens"))
    except urllib.error.HTTPError as e:
        ent.update(http=e.code, error=e.read().decode(errors="replace")[:300])
    except Exception as e:
        ent.update(error="%s: %s" % (type(e).__name__, e))
    ent["seconds"] = round(time.time() - t0, 1)
    ent["files"] = settle(before)
    if ent["status"] == "ok" and not any(phase_of(n) == "decode" for n in ent["files"]):
        ent["warning"] = "no decode file seen for this request"
    man["requests"].append(ent)
    move_leading_decode(man["requests"])
    write_manifest(man)
    fails_in_row = 0 if ent["status"] == "ok" else fails_in_row + 1
    print("[%3d/%d] %s %-5s %s tok in %.0fs, %d files%s" % (
        idx + 1, len(prompts), p["id"], p["class"], ent.get("completion_tokens"), ent["seconds"], len(ent["files"]),
        "" if ent["status"] == "ok" else "  ERROR " + str(ent.get("error"))[:120]), flush=True)
    if not alive():
        print("llama-server died; stopping", file=sys.stderr)
        sys.exit(3)
    if fails_in_row >= 5:
        print("5 failed requests in a row; stopping", file=sys.stderr)
        sys.exit(1)
man["requests"].sort(key=lambda r: r["index"])
move_leading_decode(man["requests"])
man["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
write_manifest(man)
bad = [r["id"] for r in man["requests"] if r["status"] != "ok"]
print("done: %d requests, %d failed %s" % (len(man["requests"]), len(bad), bad[:10]))
sys.exit(1 if bad else 0)
PY

CLIENT_ARGS=(--port "$PORT" --prompts "$PROMPTS" --raw "$RAW" --manifest "$OUT/manifest.json"
    --max-tokens "$MAX_TOKENS" --pid "$SERVER_PID"
    --meta "model_id=$MODEL_ID" --meta "class_id=$CLASS_ID" --meta "model=$MODEL" --meta "build=$BUILD"
    --meta "device=$DEV" --meta "host=$(hostname)" --meta "flags=-ngl $NGL --cpu-moe -fa on --no-op-offload -c 16384 --jinja -np 1 -t 8 --no-cache-prompt --cache-ram 0")
[ -n "${SCRAPE_LIMIT:-}" ] && CLIENT_ARGS+=(--limit "$SCRAPE_LIMIT")
[ "${RESUME:-0}" = 1 ] && CLIENT_ARGS+=(--resume)

python3 "$OUT/client.py" "${CLIENT_ARGS[@]}" &
CLIENT_PID=$!
wait "$CLIENT_PID"
rc=$?
CLIENT_PID=""
echo "run_scrapes: client finished with status $rc; files in $RAW: $(ls "$RAW" | grep -c '^run-')"
exit "$rc"

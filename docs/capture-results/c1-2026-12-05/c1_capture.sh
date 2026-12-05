#!/bin/bash
# lb-capture U4 on c1: capture hooks on the AMD cards through wgpu/Vulkan. Test runs only; no seat is started or changed.
V=/mnt/models/vk; R=$V/results/capture; mkdir -p $R; cd $R
OLD=/mnt/models/engines/lemonade-burn/20261115-vulkan-be1c36f; NEW=/mnt/models/engines/lemonade-burn/20261205-capture-c0388f6
M=/mnt/models/lfm25/LFM2.5-24B-A2B-QAD-Q4_0.gguf; TOK=/mnt/models/lfm25/tokenizer.json
ln -sfn $OLD/bin $V/bin-old-bundle; ln -sfn $NEW/bin $V/bin-capture
WGPU="CUBECL_WGPU_RING_MB=64 CUBECL_WGPU_RING_THREADS=4 CUBECL_WGPU_POLL_CALLER=1"
# temperature watch on the passive WX 9100 (23:00.0): log every 10 s, stop everything at 88 C edge
H=""; for h in /sys/class/hwmon/hwmon*; do [ "$(cat $h/name 2>/dev/null)" = amdgpu ] && readlink -f $h/device | grep -q 0000:23:00.0 && H=$h; done
( while true; do t=$(( $(cat $H/temp1_input 2>/dev/null || echo 0) / 1000 )); echo "$(date +%T) wx9100 edge ${t}C" >> $R/temps.log; if [ "$t" -ge 88 ]; then echo "STOP: wx9100 at ${t}C" >> $R/temps.log; pkill -f "$NEW/bin/" ; pkill -f "$OLD/bin/"; fi; sleep 10; done ) & WATCH=$!
trap 'kill $WATCH 2>/dev/null' EXIT

echo "== A tapcheck RX 6700 XT (decode on the card, MoE layers that do not fit run on the host)"
env LB_WGPU_DEVICE=bus:0000:0c:00.0 LB_THREADS=20 $WGPU numactl --cpunodebind=0 --membind=0 $NEW/bin/lfm2-tapcheck --model $M --tokenizer $TOK --layers 0,1,2,9,20,31,39 --host-moe --gpu-budget-mb 9000 --out $R/rx6700xt --report $R/rx6700xt.json > rx6700xt.log 2>&1; echo "rc=$?" >> rx6700xt.log
grep -E "worst residual|\[ok\]|\[FAIL\]|RESULT|rc=" rx6700xt.log | cut -c1-170

echo "== B teacher-forced agreement with the CUDA reference, WX 9100, old bundle vs new (first prompt, 322 positions)"
for b in bin-old-bundle bin-capture; do
  ( export NP=1 BIN=$b DEV=bus:0000:23:00.0 PFX="numactl --cpunodebind=0 --membind=0"; $V/c1_agree.sh cap-agree-$b 0 8192 $WGPU ) 2>&1 | grep -E "rc=|TOTAL|prompt 0" | cut -c1-170 | sed "s/^/$b: /"
done

echo "== C decode speed with nothing armed, WX 9100, old/new alternating x3 (c1_short.sh)"
for i in 1 2 3; do for b in bin-old-bundle bin-capture; do
  ( export BIN=$b DEV=bus:0000:23:00.0 PFX="numactl --cpunodebind=0 --membind=0"; $V/c1_short.sh cap-short-$b-$i 0 8192 $WGPU )
  echo "$b run $i: $(grep -E "tok/s" $V/results/cap-short-$b-$i.log | head -2 | tr '\n' ' ' | cut -c1-200) $(tail -1 $V/results/cap-short-$b-$i.log)"
done; done

echo "== D server in the two-card seat layout (RX 6700 XT trunk + WX 5100 layers 28-39) with captures, against a CPU-only server"
echo '{"version":1,"hosts":{"wx":{"addr":"gpu://bus:0000:04:00.0"}},"default":"local","layers":{"28-39":"wx"}}' > $R/placement-2card-now.json
REQ1='{"text":"The survey boat crossed the bay at first light, towing the side-scan sonar fish behind the stern.","capture":{"layers":[0,2,20,30,39],"taps":["l_out","ffn_inp","attn_out","ffn_out","ffn_moe_topk","ffn_moe_weights"],"positions":"all","scope":"prompt","tag":"u4-read"}}'
REQ2='{"messages":[{"role":"user","content":"Say hello."}],"max_tokens":6,"temperature":0,"capture":{"layers":[20,30,39],"taps":["l_out","ffn_moe_topk"],"positions":"all","scope":"all","tag":"u4-chat"}}'
run_srv() { # name, extra env, extra args
  local name=$1; shift; local envs=$1; shift
  rm -rf $R/srv-$name; mkdir -p $R/srv-$name
  env LB_CAPTURE_DIR=$R/srv-$name LB_THREADS=8 $envs numactl --cpunodebind=0 --membind=0 $NEW/bin/lemonade-burn-server --model $M "$@" --ctx 2048 --host 127.0.0.1 --port 18130 --model-id u4-$name > $R/srv-$name.log 2>&1 & local pid=$!
  for i in $(seq 1 150); do curl -s -m 2 127.0.0.1:18130/health | grep -q '"ok"' && break; sleep 2; done
  curl -s -m 5 127.0.0.1:18130/v1/models | cut -c1-200; echo
  curl -s -m 1200 127.0.0.1:18130/v1/capture -H 'Content-Type: application/json' -d "$REQ1" > $R/srv-$name/read.json; cut -c1-160 $R/srv-$name/read.json; echo
  curl -s -m 1200 127.0.0.1:18130/v1/chat/completions -H 'Content-Type: application/json' -d "$REQ2" > $R/srv-$name/chat.json; python3 -c "import json;d=json.load(open('$R/srv-$name/chat.json'));print('chat:',repr(d['choices'][0]['message']['content']),'decode tok/s %.2f'%d['timings']['predicted_per_second'],'capture' if 'lb_capture' in d else 'NO CAPTURE', d.get('lb_capture',{}).get('error',''))"
  curl -s -m 600 127.0.0.1:18130/v1/chat/completions -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"Say hello."}],"max_tokens":6,"temperature":0}' | python3 -c "import json,sys;d=json.load(sys.stdin);print('plain chat:',repr(d['choices'][0]['message']['content']),'decode tok/s %.2f'%d['timings']['predicted_per_second'])"
  grep -E "kernel|placement|w2w|in-box|uploaded" $R/srv-$name.log | cut -c1-200 | head -6
  kill $pid; wait $pid 2>/dev/null
}
echo "-- two-card"; run_srv gpu2 "LB_WGPU_DEVICE=bus:0000:0c:00.0 $WGPU" --gpu --whole-layers --gpu-budget-mb 9000 --gpu-dense-mb 900 --w2w-placement $R/placement-2card-now.json
echo "-- cpu only"; run_srv cpu "LB_WGPU_DEVICE=none"
echo "== temps (max)"; sort -t' ' -k4 -n $R/temps.log | tail -1; grep STOP $R/temps.log
echo "== done $(date -u +%T)Z"

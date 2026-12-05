#!/bin/bash
set -u
A=/var/lib/lemonade/adapters; NEW=/mnt/models/engines/lemonade-burn/20261205-capture-e420df2; OLDT=$(sudo -n readlink $A/engines/burn-vk)
echo "burn-vk was -> $OLDT"
sudo -n install -d -o lemonade -g lemonade -m 755 /var/lib/nautiburn/capture-lfm2
sudo -n cp -a $A/lemonade-burn-vk.json $A/lemonade-burn-vk.json.bak-20261205-capture
sudo -n -u lemonade python3 - <<'PY'
import json
p='/var/lib/lemonade/adapters/lemonade-burn-vk.json'
j=json.load(open(p))
j['env']['LB_CAPTURE_DIR']='/var/lib/nautiburn/capture-lfm2'
j['notes']=[n.replace('bundle 20261115-vulkan-be1c36f','bundle 20261205-capture-e420df2 (value captures: docs/CAPTURE.md; before 2026-12-05: 20261115-vulkan-be1c36f)') for n in j.get('notes',[])]
json.dump(j,open(p,'w'),indent=2); open(p,'a').write('\n')
print('spec env now:',j['env'])
PY
sudo -n -u lemonade ln -sfn $NEW $A/engines/burn-vk; echo "burn-vk now -> $(sudo -n readlink $A/engines/burn-vk)"
L=http://192.168.4.179:13305/api/v1
echo "== load through lemond"
t=$(date +%s); curl -s -m 1900 -X POST $L/load -H 'Content-Type: application/json' -d '{"model_name":"user.lfm25-burn-vk","pinned":true,"adapter_device":"1","adapter_args":"--model {model} --host 127.0.0.1 --port {port} --ctx 16384 --gpu --whole-layers --gpu-budget-mb 9000 --gpu-dense-mb 900 --w2w-placement {spec_dir}/placement-2card.json --model-id lfm2.5-24b-a2b-vk"}' | cut -c1-300; echo; echo "load took $(( $(date +%s) - t )) s"
curl -s -m 10 $L/health | python3 -c "import json,sys; d=json.load(sys.stdin); print('loaded:',[m.get('model_name') for m in d.get('all_models_loaded',[])])"
PIDL=$(pgrep -f "$NEW/bin/lemonade-burn-server" | head -1); echo "engine pid $PIDL binary $(sudo -n readlink /proc/$PIDL/exe)"
PORT=$(sudo -n ss -ltnp | grep "pid=$PIDL," | sed -E 's/.*127\.0\.0\.1:([0-9]+).*/\1/' | head -1); echo "engine port $PORT"
echo "== chat through lemond"
curl -s -m 600 $L/chat/completions -H 'Content-Type: application/json' -d '{"model":"user.lfm25-burn-vk","messages":[{"role":"user","content":"Say hello in five words."}],"max_tokens":24,"temperature":0}' | python3 -c "import json,sys; d=json.load(sys.stdin); m=d['choices'][0]['message']; print(repr((m.get('content') or '')[:120]), '| reasoning' if m.get('reasoning_content') else '', d.get('usage'))"
echo "== capture on the engine's own port"
curl -s -m 20 127.0.0.1:$PORT/v1/models | cut -c1-220; echo
curl -s -m 600 127.0.0.1:$PORT/v1/capture -H 'Content-Type: application/json' -d '{"text":"The survey boat crossed the bay at first light.","capture":{"layers":[20,30],"taps":["l_out","ffn_moe_topk"],"positions":"all","scope":"prompt","tag":"lemond-load-check"}}' | cut -c1-420; echo
sudo -n ls -la /var/lib/nautiburn/capture-lfm2 | tail -3
echo "== capture field on a chat through lemond (does the proxy pass it?)"
curl -s -m 600 $L/chat/completions -H 'Content-Type: application/json' -d '{"model":"user.lfm25-burn-vk","messages":[{"role":"user","content":"Say hello."}],"max_tokens":4,"temperature":0,"capture":{"layers":[20],"taps":["l_out"],"positions":{"last":1},"scope":"generated"}}' | python3 -c "import json,sys; d=json.load(sys.stdin); print('lb_capture in reply through lemond:', 'lb_capture' in d, str(d.get('lb_capture'))[:200])"
echo "== unload"
curl -s -m 120 -X POST $L/unload -H 'Content-Type: application/json' -d '{"model_name":"user.lfm25-burn-vk"}' | cut -c1-200; echo
sleep 3; curl -s -m 10 $L/health | python3 -c "import json,sys; d=json.load(sys.stdin); print('loaded after unload:',[m.get('model_name') for m in d.get('all_models_loaded',[])])"
pgrep -f "lemonade-burn-server" | wc -l

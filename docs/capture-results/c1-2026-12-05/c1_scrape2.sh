#!/bin/bash
V=/mnt/models/vk; R=$V/results/capture; cd $R
OLD=/mnt/models/engines/lemonade-burn/20261115-vulkan-be1c36f; NEW=$(readlink -f $V/bin-capture | sed 's#/bin$##')
M=/mnt/models/lfm25/LFM2.5-24B-A2B-QAD-Q4_0.gguf
REQ='{"messages":[{"role":"user","content":"Describe in two sentences what a side-scan sonar shows."}],"max_tokens":12,"temperature":0}'
for tag in old new; do
  [ $tag = old ] && B=$OLD || B=$NEW
  rm -rf $R/scr-$tag; mkdir -p $R/scr-$tag
  env NAUTIBURN_SCRAPE_DIR=$R/scr-$tag NAUTIBURN_MODEL_ID=lfm2.5-24b-a2b NAUTIBURN_CLASS_ID=u4-scrape-check LB_PROMPT_CACHE=0 LB_WGPU_DEVICE=bus:0000:0c:00.0 LB_THREADS=8 CUBECL_WGPU_RING_MB=64 CUBECL_WGPU_RING_THREADS=4 CUBECL_WGPU_POLL_CALLER=1 numactl --cpunodebind=0 --membind=0 $B/bin/lemonade-burn-server --model $M --gpu --whole-layers --gpu-budget-mb 9000 --gpu-dense-mb 900 --w2w-placement $R/placement-2card-now.json --ctx 2048 --host 127.0.0.1 --port 18130 --model-id scr-$tag > $R/scr-$tag.log 2>&1 & pid=$!
  for i in $(seq 1 150); do curl -s -m 2 127.0.0.1:18130/health | grep -q '"ok"' && break; sleep 2; done
  for n in 1 2; do curl -s -m 600 127.0.0.1:18130/v1/chat/completions -H 'Content-Type: application/json' -d "$REQ" | python3 -c "import json,sys;d=json.load(sys.stdin);print('$tag request $n:',repr(d['choices'][0]['message']['content'][:60]),'decode tok/s %.2f'%d['timings']['predicted_per_second'])"; done
  sleep 1; kill $pid; wait $pid 2>/dev/null
  echo "$tag: $(ls $R/scr-$tag | wc -l) scrape files, $(cat $R/scr-$tag/* | wc -c) bytes"
done
python3 - <<'PY'
import json,os
R='/mnt/models/vk/results/capture'
def load(d):
    out=[]
    for f in sorted(os.listdir(d), key=lambda n:int(n.split('-')[-1].split('.')[0])):
        raw=open(os.path.join(d,f)).read(); j=json.loads(raw); rid=j['request_id']
        out.append((raw.replace(rid,'RID'), j))
    return out
a=load(R+'/scr-old'); b=load(R+'/scr-new')
print('files',len(a),len(b))
same=[x[0]==y[0] for x,y in zip(a,b)]
print('byte-identical apart from the request id:',all(same) and len(a)==len(b), same)
for x,_ in zip(a,b):
    j=x[1]; print(' ',j['phase'],'n_tokens',j['n_tokens'],'rows',len(j['activations']),'layers',len({r['layer'] for r in j['activations']}),'keys',list(j.keys()))
zero=sum(1 for _,j in b for r in j['activations'] if r['layer']>=28 and set(r['expert_ids'])=={0})
print('rows of second-card layers (28-39) that are all zeros in the new build:',zero)
PY

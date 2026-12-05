#!/bin/bash
V=/mnt/models/vk; R=$V/results/capture; cd $R
WGPU="CUBECL_WGPU_RING_MB=64 CUBECL_WGPU_RING_THREADS=4 CUBECL_WGPU_POLL_CALLER=1"
for b in bin-old-bundle bin-capture; do
  rm -rf $R/scrape-$b; mkdir -p $R/scrape-$b
  ( export NP=1 BIN=$b DEV=bus:0000:23:00.0 PFX="numactl --cpunodebind=0 --membind=0"; $V/c1_agree.sh cap-scrape-$b 0 6500 $WGPU NAUTIBURN_SCRAPE_DIR=$R/scrape-$b NAUTIBURN_MODEL_ID=lfm2.5-24b-a2b NAUTIBURN_CLASS_ID=u4-scrape-check ) 2>&1 | grep -E "rc=|TOTAL" | cut -c1-150 | sed "s/^/$b: /"
  echo "$b: $(ls $R/scrape-$b | wc -l) scrape files, $(du -sb $R/scrape-$b | cut -f1) bytes"
done
python3 - <<'PY'
import json,os
R='/mnt/models/vk/results/capture'
def load(d):
    out=[]
    for f in sorted(os.listdir(d), key=lambda n:int(n.split('-')[-1].split('.')[0])):
        j=json.load(open(os.path.join(d,f))); j.pop('request_id'); out.append(json.dumps(j,sort_keys=False,separators=(',',':')))
    return out
a=load(R+'/scrape-bin-old-bundle'); b=load(R+'/scrape-bin-capture')
print('files',len(a),len(b),'| identical apart from request_id (epoch):',a==b)
if a!=b:
    for i,(x,y) in enumerate(zip(a,b)):
        if x!=y: print('first difference in file',i, x[:200], '|||', y[:200]); break
j=json.loads(a[0]); print('keys in order:',list(j.keys()),'| phase',j['phase'],'| activations',len(j['activations']),'| first',j['activations'][0])
PY

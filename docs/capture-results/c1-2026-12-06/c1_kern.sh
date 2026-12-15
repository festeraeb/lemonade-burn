#!/bin/bash
# Workstream C kernels (lb-kern-merge 234c773) on c1's AMD cards via wgpu/Vulkan. Synthetic + tall-grid tests only (no GGUF on c1).
D=/mnt/models/vk/kern-merge-234c773; cd $D
for bus in "$@"; do
  H=""; for h in /sys/class/hwmon/hwmon*; do [ "$(cat $h/name 2>/dev/null)" = amdgpu ] && readlink -f $h/device | grep -q $bus && H=$h; done
  ( while true; do t=$(( $(cat $H/temp2_input 2>/dev/null || cat $H/temp1_input 2>/dev/null || echo 0) / 1000 )); echo "$(date +%T) $bus ${t}C" >> temps.log; [ "$t" -ge 90 ] && { echo "STOP $bus ${t}C" >> temps.log; pkill -f "$D/"; }; sleep 2; done ) & W=$!
  echo "=== $bus"
  for t in lowq_matvec iq_matvec fp4_matvec; do
    LB_WGPU_DEVICE=bus:$bus RUST_LOG=warn timeout 300 ./$t --nocapture --test-threads 1 --skip real 2>&1 > $t-$bus.log; echo "rc=$?" >> $t-$bus.log
    echo "$t: $(grep -E 'test result' $t-$bus.log) $(grep -E 'tall' $t-$bus.log | grep -o 'sum|w x| [0-9.e-]*') worst=$(grep -o 'sum|w x| [0-9.e-]*' $t-$bus.log | awk '{print $3}' | sort -g | tail -1) $(grep -m1 -o 'lb-q4-gpu: [^[]*' $t-$bus.log)"
  done
  kill $W; echo "max temp $(grep $bus temps.log | awk '{print $3}' | sort -n | tail -1)"
done

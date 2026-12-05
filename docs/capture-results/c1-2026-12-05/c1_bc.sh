#!/bin/bash
V=/mnt/models/vk; R=$V/results/capture; cd $R
WGPU="CUBECL_WGPU_RING_MB=64 CUBECL_WGPU_RING_THREADS=4 CUBECL_WGPU_POLL_CALLER=1"
H=""; for h in /sys/class/hwmon/hwmon*; do [ "$(cat $h/name 2>/dev/null)" = amdgpu ] && readlink -f $h/device | grep -q 0000:23:00.0 && H=$h; done
echo "hwmon for wx9100: $H $(ls $H 2>/dev/null | grep -E 'temp._input' | tr '\n' ' ')"
( while true; do echo "$(date +%T) $(for f in temp1_input temp2_input temp3_input; do [ -f $H/$f ] && echo -n "$f=$(( $(cat $H/$f) / 1000 ))C "; done)" >> $R/temps-bc.log; sleep 10; done ) & WATCH=$!
trap 'kill $WATCH 2>/dev/null' EXIT
CMB=${CMB:-6500}
echo "== B teacher-forced agreement with the CUDA reference, WX 9100, cache $CMB MiB, old bundle vs new"
for b in bin-old-bundle bin-capture; do
  ( export NP=1 BIN=$b DEV=bus:0000:23:00.0 PFX="numactl --cpunodebind=0 --membind=0"; $V/c1_agree.sh cap-agree-$b 0 $CMB $WGPU ) 2>&1 | grep -E "rc=|TOTAL|prompt 0" | cut -c1-170 | sed "s/^/$b: /"
done
echo "== C decode speed with nothing armed, WX 9100, old/new alternating x3"
for i in 1 2 3; do for b in bin-old-bundle bin-capture; do
  ( export BIN=$b DEV=bus:0000:23:00.0 PFX="numactl --cpunodebind=0 --membind=0"; $V/c1_short.sh cap-short-$b-$i 0 $CMB $WGPU )
  echo "$b run $i: $(grep -E "tok/s" $V/results/cap-short-$b-$i.log | head -2 | tr '\n' ' ' | cut -c1-200) $(tail -1 $V/results/cap-short-$b-$i.log)"
done; done
echo "== temps max: $(sort -t= -k2 -n $R/temps-bc.log | tail -1)"

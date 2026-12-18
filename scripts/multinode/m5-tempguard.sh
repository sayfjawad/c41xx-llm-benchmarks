#!/usr/bin/env bash
# Runs on each node itself: GPU or CPU package >= 85 C twice in a row (15 s apart) -> remove only m5-server / m5-rpc.
D=docker; docker ps >/dev/null 2>&1 || D="sudo docker"; s=0; L=/data/bench-run/m5-results/temp.log
while true; do
  g=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits | sort -n | tail -1); c=0
  for f in /sys/class/hwmon/hwmon*/temp*_label; do grep -q '^Package' "$f" 2>/dev/null || continue
    v=$(( $(cat "${f%_label}_input") / 1000 )); [ $v -gt $c ] && c=$v; done
  echo "$(date -u +%FT%TZ) gpu=$g cpu=$c" >> $L
  if [ "$g" -ge 85 ] || [ "$c" -ge 85 ]; then s=$((s+1)); else s=0; fi
  [ $s -ge 2 ] && { echo "$(date -u +%FT%TZ) NOODSTOP" >> $L; $D rm -f m5-server m5-rpc; exit 3; }
  sleep 15
done

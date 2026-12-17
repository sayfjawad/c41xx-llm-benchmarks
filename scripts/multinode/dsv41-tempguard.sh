#!/usr/bin/env bash
# Run on hp-z8 during a DeepSeek-V4.1 llama.cpp test on c4140 + c4140-2 (2026-12-17).
# Every 30 s: GPU temps (nvidia-smi) and CPU package temps (/sys hwmon coretemp) on both nodes.
# Same limits as the testplan / mnserve: GPU >= 85 C -> stop. Expert offload loads the CPUs hard (ADR-014: the CPU is
# the risk), so CPU package >= 85 C twice in a row -> stop too. Warnings from 80 C.
# Stop = remove dsv41-server (c4140) and dsv41-rpc (c4140-2). Never touches anything else.
set -uo pipefail
LOG=${LOG:-$HOME/dsv41-tempguard.log}
GPU_MAX=85; CPU_MAX=85; WARN=80; streak=0
read_node() { ssh -o ConnectTimeout=8 -o BatchMode=yes "sayf@$1" '
  g=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits | sort -n | tail -1)
  c=0; for f in /sys/class/hwmon/hwmon*/temp*_label; do grep -q "^Package" "$f" 2>/dev/null || continue
    v=$(( $(cat "${f%_label}_input") / 1000 )); [ $v -gt $c ] && c=$v; done
  echo "$g $c"' </dev/null 2>/dev/null || echo "? ?"; }
stop_all() {
  ssh -o ConnectTimeout=8 sayf@100.64.0.28 'sudo docker rm -f dsv41-server' </dev/null
  ssh -o ConnectTimeout=8 sayf@100.64.0.31 'docker rm -f dsv41-rpc' </dev/null
}
echo "$(date -Is) START gpu_max=$GPU_MAX cpu_max=$CPU_MAX" >> "$LOG"
while true; do
  read g1 c1 < <(read_node 100.64.0.28); read g2 c2 < <(read_node 100.64.0.31)
  hi_g=$(printf '%s\n' "$g1" "$g2" | grep -E '^[0-9]+$' | sort -n | tail -1); hi_c=$(printf '%s\n' "$c1" "$c2" | grep -E '^[0-9]+$' | sort -n | tail -1)
  state=ok
  [ "${hi_g:-0}" -ge $WARN ] || [ "${hi_c:-0}" -ge $WARN ] && state=WARN
  if [ "${hi_g:-0}" -ge $GPU_MAX ] || [ "${hi_c:-0}" -ge $CPU_MAX ]; then streak=$((streak+1)); else streak=0; fi
  echo "$(date -Is) $state c4140 gpu=$g1 cpu=$c1 | c4140-2 gpu=$g2 cpu=$c2" >> "$LOG"
  if [ $streak -ge 2 ]; then echo "$(date -Is) NOODSTOP gpu=$hi_g cpu=$hi_c" >> "$LOG"; stop_all; exit 3; fi
  sleep 30
done

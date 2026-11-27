#!/bin/bash
# Nachtrun 2026-11-26: alle afgesproken tests na elkaar. Gaat door bij fouten. Draait op hp-z8.
set -u
cd ~/llm-nacht; mkdir -p results logs
O="-o BatchMode=yes -o IdentityAgent=none -o ConnectTimeout=10 -o ServerAliveInterval=30 -o ServerAliveCountMax=6 -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile=$HOME/llm-nacht/known_hosts"
A=<c4140-ip>; B=<user>@<c4130-2-ip>; R=c4140+c4130-2
a(){ ssh $O $A "$@"; }; b(){ ssh $O $B "$@"; }
log(){ echo "$(date '+%F %T') $*" | tee -a STATUS.log; }
fetch(){ a 'tar -C /tmp/tp -cf - results battery.log 2>/dev/null' | tar -C results -xf - 2>/dev/null; }
stop_all(){ a 'sudo docker logs dsv4 > /tmp/tp/last-server.log 2>&1; sudo docker rm -f dsv4 >/dev/null 2>&1'; b 'docker rm -f dsv4 >/dev/null 2>&1'; }
savelog(){ a 'sudo docker logs dsv4 2>&1' > logs/$1-c4140.log 2>&1; b 'docker logs dsv4 2>&1' > logs/$1-c4130-2.log 2>&1; }
healthy(){ for i in $(seq 1 ${1:-150}); do sleep 10
    a 'curl -sf -m 3 http://127.0.0.1:8090/health >/dev/null' && return 0
    a 'sudo docker ps -q -f name=dsv4 | grep -q .' || return 1
    a 'sudo docker logs dsv4 2>&1 | grep -qE "WorkerProc failed|Engine core initialization failed"' && return 1
  done; return 1; }
# start2 <label> <len> "<env>"
start2(){ local label=$1 len=$2 env=$3; stop_all
  b "$env bash /tmp/tp/model-node.sh 1 $len" >/dev/null 2>>logs/$label-start.log; a "$env bash /tmp/tp/model-node.sh 0 $len" >/dev/null 2>>logs/$label-start.log
  if healthy; then log "OK   server $label (len=$len): $(a 'sudo docker logs dsv4 2>&1 | grep -oE "GPU KV cache size: [0-9,]+ tokens" | tail -1')"; return 0
  else savelog $label; log "FOUT server $label (len=$len): $(grep -hE '(Error|Exception):' logs/$label-c4140.log | grep -vE 'WorkerProc|Engine core' | tail -1 | cut -c1-220)"; stop_all; return 1; fi; }
# bench <label> <timeout-s> <commando in scripts/>
bench(){ local label=$1 t=$2; shift 2; log "     start $label"
  a "cd /tmp/tp/scripts && OUT_DIR=/tmp/tp/results BENCH_MAX_TOKENS=8000 timeout $t $*" > logs/$label.log 2>&1; local rc=$?; fetch
  [ $rc = 0 ] && log "OK   $label" || log "FOUT $label rc=$rc"; }

# temperatuurbewaking
( while true; do sleep 45; t=$( (a 'nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader'; b 'nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader') 2>/dev/null | sort -n | tail -1)
    echo "$(date +%T) ${t:-?}" >> temps.log
    if [ -n "$t" ] && [ "$t" -ge 85 ]; then echo "$(date '+%F %T') NOODSTOP: GPU $t C" >> STATUS.log; stop_all; touch ABORT; fi
  done ) & GUARD=$!
trap 'kill $GUARD 2>/dev/null' EXIT
guard(){ [ -e ABORT ] && { log "afgebroken door temperatuurbewaking"; exit 1; }; }

log "== A: wachten op de lopende batterij (V4-Flash 262k)"
for i in $(seq 1 600); do a 'pgrep -f "[r]un_vllm_battery.sh" >/dev/null' || break; sleep 20; done
fetch; savelog v4-262k; log "A klaar: $(a 'grep -E "SCORE|status=|!! step failed|DONE" /tmp/tp/battery.log | cut -c1-120 | tr "\n" ";"' )"; guard

V4="--trust-remote-code --kv-cache-dtype fp8_e4m3 --enable-auto-tool-choice --tool-call-parser deepseek_v4 --reasoning-parser deepseek_v4"
M=/models/DeepSeek-V4-Flash-0731-NVFP4
spec(){ echo "$2" | a "cat > /tmp/tp/$1.json"; echo "$2" | b "cat > /tmp/tp/$1.json"; }
for k in 3 5; do spec dspark$k "{\"method\":\"dspark\",\"model\":\"$M\",\"num_speculative_tokens\":$k}"; done
spec fn-mtp4 '{"method":"mtp","num_speculative_tokens":4,"draft_sample_method":"greedy"}'
spec fn-dflash2 '{"method":"dflash","model":"/models/Qwen3.8-Flash-Next-DFlash2","num_speculative_tokens":7}'
# repo-corpus naar c4140
a 'mkdir -p /tmp/tp/repo' && scp $O corpus.txt questions.json $A:/tmp/tp/repo/ && scp $O bench_repo.py lossless.py $A:/tmp/tp/scripts/
try(){ local label=$1 name=$2 levels=$3   # standaardmetingen tegen de draaiende server
  bench $label-lossless 1800 "python3 lossless.py $name /tmp/tp/results/$label-lossless.json"
  bench $label-speed 5400 "env BENCH_URL=http://127.0.0.1:8090 python3 bench_vllm_speed.py $name /tmp/tp/results/$label-speed.json 4096,32768,131072"
  bench $label-conc 5400 "env BENCH_URL=http://127.0.0.1:8090 python3 bench_concurrency.py $name /tmp/tp/results/$label-concurrency.json $levels"; guard; }
repo(){ bench $1-repo 10800 "python3 bench_repo.py $2 /tmp/tp/results/$1-repo.json"; log "     $1 praktijktest: $(grep SCORE logs/$1-repo.log)"; guard; }

log "== B: V4-Flash met en zonder DSpark (262k)"
BEST=""
for v in off dspark3 dspark5; do
  SF=""; [ $v != off ] && SF="SPECFILE=/tmp/tp/$v.json"
  start2 v4-$v 262144 "MODEL=DeepSeek-V4-Flash-0731-NVFP4 NAME=deepseek-v4-flash SEQS=8 $SF EXTRA='$V4'" || continue
  try v4-$v deepseek-v4-flash 1,4,8
  [ $v != off ] && BEST=$v
  [ $v = off ] && repo v4-off deepseek-v4-flash
done
[ -n "$BEST" ] && { start2 v4-best 262144 "MODEL=DeepSeek-V4-Flash-0731-NVFP4 NAME=deepseek-v4-flash SEQS=2 SPECFILE=/tmp/tp/$BEST.json EXTRA='$V4'" && repo v4-$BEST deepseek-v4-flash; }

log "== C: V4-Flash 512k en 1M (speculatie: ${BEST:-uit})"
for cfg in "512k 524288 220000,440000" "1m 1048576 440000,860000"; do set -- $cfg
  ok=""; for v in ${BEST:-off} off; do SF=""; [ $v != off ] && SF="SPECFILE=/tmp/tp/$v.json"
    start2 v4-$1-$v $2 "MODEL=DeepSeek-V4-Flash-0731-NVFP4 NAME=deepseek-v4-flash SEQS=1 $SF EXTRA='$V4'" && { ok=$v; break; }; [ $v = off ] && break; done
  [ -n "$ok" ] && bench v4-$1-sweep 14400 "env -u FORCE_THINKING python3 bench_longctx_sweep.py 8090 deepseek-v4-flash --out-dir /tmp/tp/results/v4-$1 --sizes $3"; guard
done
stop_all

log "== D: Qwen3.8-Flash-Next op c4140: geen speculatie, MTP4, DFlash2"
D=Qwen3.8-Flash-Next-DFlash2
b "docker run --rm --network host -v /data/models:/models --entrypoint hf 1cat152-rdma:local download incoai/$D --local-dir /models/$D" > logs/fn-drafter-download.log 2>&1 \
  && b "tar -C /data/models --exclude=.cache -cf - $D" | a "sudo tar -C /data/models -xf -" && log "OK   drafter $D: $(a "du -sh /data/models/$D | cut -f1")" || log "FOUT download drafter: $(tail -1 logs/fn-drafter-download.log | cut -c1-200)"
single(){ local label=$1; shift; stop_all; a "bash /tmp/tp/$*" >/dev/null 2>>logs/$label-start.log
  if healthy 120; then log "OK   server $label"; return 0; else savelog $label; log "FOUT server $label: $(grep -hE '(Error|Exception):' logs/$label-c4140.log | grep -vE 'WorkerProc|Engine core' | tail -1 | cut -c1-220)"; return 1; fi; }
FN=""
for v in none fn-mtp4 fn-dflash2; do
  sf=none; [ $v != none ] && sf=/tmp/tp/$v.json; l=flashnext-${v#fn-}
  single $l flashnext-node.sh 262144 $sf || continue
  try $l flash-next 1,4,8; repo $l flash-next; [ $v != none ] && FN=$sf
done
for cfg in "512k 524288 220000,440000" "1m 1048576 440000,860000"; do set -- $cfg
  single flashnext-$1 flashnext-node.sh $2 ${FN:-none} && bench flashnext-$1-sweep 14400 "env -u FORCE_THINKING python3 bench_longctx_sweep.py 8090 flash-next --out-dir /tmp/tp/results/flashnext-$1 --sizes $3"; guard
done

log "== F: referentie Qwen3.8-27B (c4140): zonder drafter en DFlash2"
for n in 0 6; do single qwen27-n$n qwen-node.sh $n || continue; try qwen27-n$n qwen3.8-27b 1,4,16,64; repo qwen27-n$n qwen3.8-27b; done
stop_all

log "== lossless-controle"
python3 -I - <<'P' | tee -a STATUS.log
import json,os
def L(n):
    p=f"results/results/{n}-lossless.json"; return json.load(open(p)) if os.path.exists(p) else None
for ref,vs in (("v4-off",["v4-dspark3","v4-dspark5"]),("flashnext-none",["flashnext-mtp4","flashnext-dflash2"]),("qwen27-n0",["qwen27-n6"])):
    r=L(ref)
    for v in vs:
        x=L(v)
        if r and x: print(f"     {v} vs {ref}: {sum(a==b for a,b in zip(r,x))}/{len(r)} identiek")
P

log "== G: opruimen"
stop_all; fetch
a "rm -rf /tmp/tp/repo"
kubectl --context k3s-multicode uncordon c4140 c4130-2 >> STATUS.log 2>&1
log "KLAAR. GPU-geheugen: $( (a 'nvidia-smi --query-gpu=memory.used --format=csv,noheader'; b 'nvidia-smi --query-gpu=memory.used --format=csv,noheader') | tr '\n' ' ')"

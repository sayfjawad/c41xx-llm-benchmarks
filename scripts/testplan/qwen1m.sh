#!/bin/bash
# Qwen3.8-27B + DFlash2 op c4130-2 alleen (1Cat 1.5.4): A = productie-instellingen 262k, B = YaRN 4x, venster 1M.
# Wacht tot stap 1 (V4-Flash, beide nodes) klaar is. Gaat door bij fouten.
set -u
cd ~/llm-nacht; mkdir -p results logs
O="-o BatchMode=yes -o IdentityAgent=none -o ConnectTimeout=10 -o ServerAliveInterval=30 -o ServerAliveCountMax=6 -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile=$HOME/llm-nacht/known_hosts"
A=<c4140-ip>; B=<user>@<c4130-2-ip>; K="kubectl --context k3s-multicode"
a(){ ssh $O $A "$@"; }; b(){ ssh $O $B "$@"; }
log(){ echo "$(date '+%F %T') $*" | tee -a STATUS.log; }
fetch(){ b 'tar -C /tmp/tp -cf - results 2>/dev/null' | tar -C results -xf - 2>/dev/null; }
stop(){ b 'docker logs qwen1m > /tmp/tp/last-qwen.log 2>&1; docker rm -f qwen1m >/dev/null 2>&1'; }
healthy(){ for i in $(seq 1 120); do sleep 10
    b 'curl -sf -m 3 http://127.0.0.1:8090/health >/dev/null' && return 0
    b 'docker ps -q -f name=qwen1m | grep -q .' || return 1
  done; return 1; }
bench(){ local label=$1 t=$2; shift 2; log "     start $label"
  b "cd /tmp/tp/scripts && OUT_DIR=/tmp/tp/results BENCH_MAX_TOKENS=8000 timeout $t $*" > logs/$label.log 2>&1; local rc=$?; fetch
  [ $rc = 0 ] && log "OK   $label" || log "FOUT $label rc=$rc"; }
( while true; do sleep 45; t=$(b 'nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader' 2>/dev/null | sort -n | tail -1)
    echo "$(date +%T) ${t:-?}" >> temps.log
    if [ -n "$t" ] && [ "$t" -ge 85 ]; then echo "$(date '+%F %T') NOODSTOP: GPU $t C" >> STATUS.log; stop; touch ABORT; fi
  done ) & GUARD=$!
trap 'kill $GUARD 2>/dev/null; stop; $K uncordon c4130-2 >> STATUS.log 2>&1' EXIT
guard(){ [ -e ABORT ] && { log "afgebroken door temperatuurbewaking"; exit 1; }; }

while pgrep -f '^/bin/bash ./step1.sh' >/dev/null; do sleep 60; done
log "== M: Qwen3.8-27B + DFlash2 op c4130-2, 1Cat 1.5.4: productie 262k tegen YaRN 1M"
$K cordon c4130-2 >> STATUS.log 2>&1
b 'mkdir -p /tmp/tp/repo /tmp/tp/results && sudo -n mkdir -p /data/bench-run/vllm-cache-154 2>/dev/null; mkdir -p /data/bench-run/vllm-cache-154 2>/dev/null; true'
a 'tar -C /tmp/tp -cf - scripts' | b 'tar -C /tmp/tp -xf -'
scp -q $O corpus.txt questions.json java-corpus.txt java-questions.json $B:/tmp/tp/repo/ && scp -q $O bench_repo.py followup.py $B:/tmp/tp/scripts/ \
  && scp -q $O qwen-prd-node.sh $B:/tmp/tp/ && b 'test -f /tmp/tp/scripts/bench_concurrency.py -a -f /tmp/tp/repo/java-corpus.txt -a -d /data/models/Qwen3.8-27B-DFlash2-Yarn4x' \
  || { log "FOUT bestanden klaarzetten op c4130-2"; exit 1; }
for mode in 262k 1m; do
  l=q27-154-$mode; stop; b "bash /tmp/tp/qwen-prd-node.sh $mode" >/dev/null 2>logs/$l-start.log
  if ! healthy; then b 'docker logs qwen1m 2>&1' > logs/$l-server.log; log "FOUT server $l: $(grep -hE '(Error|Exception):' logs/$l-server.log | grep -vE 'WorkerProc|Engine core' | tail -1 | cut -c1-220)"; continue; fi
  log "OK   server $l: $(b 'docker logs qwen1m 2>&1 | grep -oE "GPU KV cache size: [0-9,]+ tokens" | tail -1')"
  bench $l-speed 5400 "env BENCH_URL=http://127.0.0.1:8090 python3 bench_vllm_speed.py qwen3.8-27b /tmp/tp/results/$l-speed.json 4096,32768,131072"
  bench $l-conc 5400 "env BENCH_URL=http://127.0.0.1:8090 python3 bench_concurrency.py qwen3.8-27b /tmp/tp/results/$l-concurrency.json 1,4,8,16"
  bench $l-repo 10800 "python3 bench_repo.py qwen3.8-27b /tmp/tp/results/$l-repo.json"; log "     $l praktijktest: $(grep SCORE logs/$l-repo.log | tr '\n' ' ')"
  guard
  if [ $mode = 1m ]; then
    bench $l-sweep 14400 "env -u FORCE_THINKING python3 bench_longctx_sweep.py 8090 qwen3.8-27b --out-dir /tmp/tp/results/$l-sweep --sizes 440000,860000"
    bench $l-followup 14400 "python3 followup.py qwen3.8-27b /tmp/tp/results/$l-followup.json 440000"; log "     $l vervolgvraag: $(tail -1 logs/$l-followup.log)"
  fi
  b 'docker logs qwen1m 2>&1' > logs/$l-server.log; stop; guard
done
fetch; log "KLAAR Qwen 1M-test"

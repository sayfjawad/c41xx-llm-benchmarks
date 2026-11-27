#!/bin/bash
# Stap 1 (2026-11-26 avond): officieel V4-Flash-0731 (FP8 + MXFP4), zonder speculatie en met probabilistische DSpark 5.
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
  if [ -n "$(echo "$env" | grep -o SPECFILE)" ] && ! a 'sudo docker inspect dsv4 --format "{{json .Args}}"' | grep -q speculative-config; then log "FOUT server $label: speculatie niet doorgegeven, gestopt"; stop_all; return 1; fi
  if healthy; then log "OK   server $label (len=$len): $(a 'sudo docker logs dsv4 2>&1 | grep -oE "GPU KV cache size: [0-9,]+ tokens" | tail -1')"; return 0
  else savelog $label; log "FOUT server $label (len=$len): $(grep -hE '(Error|Exception):' logs/$label-c4140.log logs/$label-c4130-2.log | grep -vE 'WorkerProc|Engine core' | tail -1 | cut -c1-220)"; stop_all; return 1; fi; }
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

V4="--trust-remote-code --kv-cache-dtype fp8_e4m3 --enable-auto-tool-choice --tool-call-parser deepseek_v4 --reasoning-parser deepseek_v4"
M=/models/DeepSeek-V4-Flash-0731-NVFP4
spec(){ echo "$2" | a "cat > /tmp/tp/$1.json"; echo "$2" | b "cat > /tmp/tp/$1.json"; }
for k in 3 5; do spec dspark$k "{\"method\":\"dspark\",\"model\":\"$M\",\"num_speculative_tokens\":$k}"; done
spec fn-mtp4 '{"method":"mtp","num_speculative_tokens":4,"draft_sample_method":"greedy"}'
spec fn-dflash2 '{"method":"dflash","model":"/models/Qwen3.8-Flash-Next-DFlash2","num_speculative_tokens":7}'
try(){ local label=$1 name=$2 levels=$3   # standaardmetingen tegen de draaiende server
  bench $label-lossless 1800 "python3 lossless.py $name /tmp/tp/results/$label-lossless.json"
  bench $label-speed 5400 "env BENCH_URL=http://127.0.0.1:8090 python3 bench_vllm_speed.py $name /tmp/tp/results/$label-speed.json 4096,32768,131072"
  bench $label-conc 5400 "env BENCH_URL=http://127.0.0.1:8090 python3 bench_concurrency.py $name /tmp/tp/results/$label-concurrency.json $levels"; guard; }

K="kubectl --context k3s-multicode"
trap 'kill $GUARD 2>/dev/null; kill $LOGF 2>/dev/null; stop_all; $K uncordon c4140 c4130-2 >> STATUS.log 2>&1' EXIT
LOGF=""
follow(){ a 'sudo docker logs -f dsv4 2>&1' > logs/$1-c4140-live.log 2>&1 & LOGF=$!; b 'docker logs -f dsv4 2>&1' > logs/$1-c4130-2-live.log 2>&1 & LOGF="$LOGF $!"; }
unfollow(){ kill $LOGF 2>/dev/null; LOGF=""; }
acc(){ grep -hE 'SpecDecoding metrics|acceptance' logs/$1-c4140-live.log | tail -${2:-3} | cut -c1-260; }
repo(){ bench $1-repo 10800 "python3 bench_repo.py $2 /tmp/tp/results/$1-repo.json"; log "     $1 praktijktest: $(grep SCORE logs/$1-repo.log | tr '\n' ' ')"; guard; }


log "== N: stap 1c: officieel V4-Flash-0731 met DSpark 5, 4 slots, CUDA-graphs tot 32 tokens"
$K cordon c4140 c4130-2 >> STATUS.log 2>&1
for h in $A $B; do scp -q $O model-node.sh $h:/tmp/tp/ || { log "FOUT model-node.sh kopieren"; exit 1; }; done
[ "$(a md5sum /tmp/tp/model-node.sh | cut -c1-32)" = "$(md5sum model-node.sh | cut -c1-32)" ] && [ "$(b md5sum /tmp/tp/model-node.sh | cut -c1-32)" = "$(md5sum model-node.sh | cut -c1-32)" ] || { log "FOUT model-node.sh verschilt op de nodes"; exit 1; }
echo '{"max_cudagraph_capture_size":32}' | a 'cat > /tmp/tp/comp32.json'; echo '{"max_cudagraph_capture_size":32}' | b 'cat > /tmp/tp/comp32.json'
a 'mkdir -p /tmp/tp/repo' && scp -q $O corpus.txt questions.json java-corpus.txt java-questions.json $A:/tmp/tp/repo/ && scp -q $O bench_repo.py lossless.py $A:/tmp/tp/scripts/ || { log "FOUT bestanden klaarzetten"; exit 1; }
M2=/models/DeepSeek-V4-Flash-0731
spec dspark5o "{\"method\":\"dspark\",\"model\":\"$M2\",\"num_speculative_tokens\":5,\"draft_sample_method\":\"probabilistic\",\"kv_cache_dtype\":\"fp8_e4m3\"}"
ENVO="MODEL=DeepSeek-V4-Flash-0731 NAME=deepseek-v4-flash"
for v in dsp5; do
  SF=""; [ $v = dsp5 ] && SF="SPECFILE=/tmp/tp/dspark5o.json"
  start2 v4o-$v-g32 262144 "$ENVO SEQS=4 $SF COMPFILE=/tmp/tp/comp32.json EXTRA='$V4'" || continue
  a 'sudo docker inspect dsv4 --format "{{json .Args}}"' | grep -q compilation-config || { log "FOUT compilation-config niet doorgegeven"; stop_all; continue; }
  follow v4o-$v-g32; sleep 3
  log "     speculatie in engine: $(grep -m1 -oE "speculative_config=[^,]*,[^,]*,[^,]*" logs/v4o-$v-g32-c4140-live.log)"
  try v4o-$v-g32 deepseek-v4-flash 1,4
  [ $v = dsp5 ] && { log "     acceptatie: $(acc v4o-$v-g32 2 | tr '\n' ' ')"; repo v4o-$v-g32 deepseek-v4-flash; }
  unfollow
  [ $v = dsp5 ] || true
done
stop_all; fetch; log "KLAAR stap 1c"

#!/usr/bin/env bash
# Runs ON c4140, detached. Nano and Qwen one after the other on the same 4 GPUs, 262144 window, same tests, 16000 tokens of room.
# Per model: first all quality tests (modes at the same time), then speed alone on the machine. Progress: m5-results/fair/progress.log
set -uo pipefail
B=/data/bench-run; F=$B/fair; O=$B/m5-results/fair; S=$B/c41xx/scripts; mkdir -p $O; L=$O/progress.log
log(){ echo "$(date -u +%T) $*" | tee -a $L; }
ready(){ for i in $(seq 240); do curl -fs -m 5 $1 >/dev/null && return 0; [ "$(sudo docker inspect -f '{{.State.Running}}' $2 2>/dev/null)" = true ] || return 1; sleep 3; done; return 1; }
guard(){ local s=0 g; while true; do g=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits | sort -n | tail -1); echo "$(date -u +%T) $g" >> $O/temp.log
  if [ "$g" -ge 85 ]; then s=$((s+1)); else s=0; fi; [ $s -ge 2 ] && { log "STOP: GPU $g C"; sudo docker rm -f m5-server qwen1m; exit 3; }; sleep 15; done; }
quality(){ local fam=$1 mode=$2 port=$3 m=$4 R=$O/$1-$2; mkdir -p $R
  python3 $F/fairproxy.py $port $fam $mode & local P=$!; sleep 1
  ( cd $S; BENCH_MAX_TOKENS=16000 OUT_DIR=$R ./run_vllm_battery.sh $m $port $fam-$mode --sizes 220000 --steps hard,longctx,notulen,tools,knowledge,math,sweep > $R/battery.log 2>&1 )
  ( cd $S; BENCH_URL=http://127.0.0.1:$port REPO_DIR=$B/repo-corpus python3 bench_repo.py $m $R/repo.json > $R/repo.log 2>&1 )
  kill $P; ( cd $S; python3 summarize_runs.py --results-dir $R $fam-$mode | tail -1 ) >> $L 2>&1; grep SCORE $R/repo.log | sed "s/^/$fam-$mode /" >> $L; log "quality $fam $mode done"; }
model(){ local fam=$1 m=$2 port=$3; shift 3; local ps=() p=$port; nvidia-smi --query-gpu=memory.used --format=csv,noheader | paste -sd' ' | sed "s/^/$fam vram /" >> $L
  python3 - $fam "$@" <<P >> $L 2>&1 || { log "STOP: $fam mode check failed"; return 1; }
import sys; sys.path.insert(0,"$F"); from fairgen import gen
for mode in sys.argv[2:]:
    o=gen(sys.argv[1],mode,[{"role":"user","content":"Hoeveel is 17*23? Antwoord met alleen het getal."}],4000,0); print("check",sys.argv[1],mode,"thinking chars",len(o["reasoning"]),"answer",repr(o["content"][:60]))
    assert "391" in o["content"] and (mode!="off" or not o["reasoning"]) and "THINK]" not in o["content"] and "think>" not in o["content"]
P
  for mode in "$@"; do quality $fam $mode $p $m & ps+=($!); p=$((p+1)); done; wait "${ps[@]}"
  log "speed $fam"; python3 $F/fairspeed.py $fam $O/$fam-speed.json long "$@" 2>&1 | sed "s/^/$fam /" | tee -a $L; }
guard & G=$!
log "start nano"; $B/m5-onecat-serve.sh --max-context 262144 > $O/serve-nano.txt 2>&1
if ready http://127.0.0.1:8093/ready m5-server; then model nano mistral-5-nano 8101 off cap500 low high; else log "STOP: nano not ready"; fi
sudo docker logs m5-server > $O/server-nano.log 2>&1; sudo docker rm -f m5-server >/dev/null; sleep 5
log "start qwen"; sudo bash $S/testplan/qwen-prd-node.sh 262k > $O/serve-qwen.txt 2>&1
if ready http://127.0.0.1:8090/health qwen1m; then model qwen qwen3.8-27b 8111 off cap500 on; else log "STOP: qwen not ready"; fi
sudo docker logs qwen1m > $O/server-qwen.log 2>&1; sudo docker rm -f qwen1m >/dev/null; sleep 5
$B/m5-onecat-serve.sh --max-context 262144 > $O/serve-nano2.txt 2>&1; log "peak GPU $(awk '{print $2}' $O/temp.log | sort -n | tail -1) C"; kill $G; log "DONE (Nano running again)"

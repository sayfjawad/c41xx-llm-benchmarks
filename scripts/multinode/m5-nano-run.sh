#!/usr/bin/env bash
# Runs ON c4140, detached: waits for image + weights, then tests Mistral 5 Nano on 1Cat step by step.
# Gates: server ready, sane answer, MTP really drafting. Progress: m5-results/nano/progress.log
set -uo pipefail
B=/data/bench-run; R=$B/m5-results; O=$R/nano; U=http://127.0.0.1:8093; M=mistral-5-nano; mkdir -p $O; cd $B
log(){ echo "$(date -u +%FT%TZ) $*" | tee -a $O/progress.log; }
stop(){ log "STOP: $*"; sudo docker logs m5-server > $O/server.log 2>&1; exit 1; }
log "wait for image and weights"
until grep -qE '^BUILD-(KLAAR|MISLUKT)' $R/build-onecat.log && grep -qE '^DOWNLOAD-(KLAAR|MISLUKT)' $R/dl-nano-official.log; do sleep 5; done
grep -q '^BUILD-KLAAR' $R/build-onecat.log || stop "image build failed"
grep -q '^DOWNLOAD-KLAAR' $R/dl-nano-official.log || stop "weights download failed"
[ "$(systemctl is-active mnserve)" = active ] && stop "mnserve is active, GPUs not free"
pgrep -f '[m]5-tempguard.sh' >/dev/null || setsid nohup ./m5-tempguard.sh >/dev/null 2>&1 </dev/null &
D="sudo docker run --rm --gpus all --user 0:0 -v /data/models:/models:ro -v /data/onecat-cache:/var/cache/onecat 1catrt:main-c961b11"
$D doctor > $O/doctor.txt 2>&1; log "doctor exit $?"
$D plan --model /models/NemoChonk-Nano-95B-A7B-Preview --tp 4 --kv-codec fp8 --mtp-steps 3 > $O/plan.txt 2>&1 || stop "plan failed"; log "plan ok"
./m5-onecat-serve.sh >> $O/serve.txt 2>&1 || stop "container did not start"
until curl -fs -m 5 $U/ready | grep -q '"ready": *true'; do
  [ "$(sudo docker inspect -f '{{.State.Running}}' m5-server 2>/dev/null)" = true ] || stop "server exited while loading"; sleep 3; done
log "server ready"; curl -s $U/v1/models > $O/models.json; nvidia-smi --query-gpu=index,memory.used --format=csv,noheader > $O/vram.txt
ask(){ curl -s -m 300 $U/v1/chat/completions -H 'Content-Type: application/json' -d "$1"; }
ask '{"model":"'$M'","temperature":0,"max_tokens":400,"chat_template_kwargs":{"enable_thinking":false},"messages":[{"role":"user","content":"Wat is de hoofdstad van Nederland, en waar zit de regering? Antwoord in 3 zinnen."}]}' > $O/smoke-nl.json
ask '{"model":"'$M'","temperature":0,"max_tokens":3000,"reasoning_effort":"high","messages":[{"role":"user","content":"Hoeveel is 17*23? Geef alleen het getal."}]}' > $O/smoke-think.json
ask '{"model":"'$M'","temperature":0,"max_tokens":500,"messages":[{"role":"user","content":"Hoe warm is het in Utrecht? Gebruik de tool."}],"tools":[{"type":"function","function":{"name":"get_weather","description":"temperatuur per stad","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]}' > $O/smoke-tool.json
python3 - $O <<'P' | tee -a $O/progress.log
import json,sys
for n in ("nl","think","tool"):
    try: m=json.load(open(f"{sys.argv[1]}/smoke-{n}.json"))["choices"][0]["message"]; print("smoke",n,"|",(m.get("content") or "")[:400].replace("\n"," "),"|",json.dumps(m.get("tool_calls"))[:200])
    except Exception as e: print("smoke",n,"FAILED",e)
P
grep -qi amsterdam $O/smoke-nl.json || stop "smoke test answer is wrong"
BENCH_URL=$U python3 m5-nlcode.py $M $O/nlcode.json 2>&1 | tee -a $O/progress.log
curl -s $U/metrics > $O/metrics-after-speed.txt
grep -iE '^[^#].*(draft|accept|spec)' $O/metrics-after-speed.txt | tee -a $O/progress.log
grep -iE '^[^#].*(draft|accept)' $O/metrics-after-speed.txt | awk '$NF+0>0{f=1} END{exit !f}' || stop "MTP is not drafting"
cd $B/c41xx/scripts
log "battery"; BENCH_MAX_TOKENS=8000 OUT_DIR=$O ./run_vllm_battery.sh $M 8093 c4140-mistral5-nano-1cat --steps hard,longctx,notulen,tools,knowledge,math,speed --speed-sizes 4096,32768,131072 > $O/battery.log 2>&1
python3 summarize_runs.py --results-dir $O c4140-mistral5-nano-1cat 2>&1 | tee -a $O/progress.log
log "repo test"; BENCH_URL=$U REPO_DIR=$B/repo-corpus python3 bench_repo.py $M $O/repo.json 2>&1 | tee -a $O/progress.log
log "context sweep"; python3 bench_longctx_sweep.py 8093 $M --out-dir $O --sizes 32768,131072,220000,440000,860000 2>&1 | tee $O/sweep.log | tail -25 | tee -a $O/progress.log
sudo docker logs m5-server > $O/server.log 2>&1; log "DONE (server stays up)"

#!/usr/bin/env bash
# Run 7: official 8-bit Qwen4 (Qwen/Qwen4-35B-A3B-FP8) on c4140-2. Does it also put Chinese characters in Dutch answers?
# Same 48 Dutch prompts with three settings (ask.py from run 6b). Only if at most 2 of 144 answers are broken: the full fair test as well.
# Each setting makes its own pack in RAM, so the previous one is removed first.
set -uo pipefail
B=/data/bench-run; F=$B/fair; OLD=$B/m5-results/fair2; O=$OLD; S=$B/c41xx/scripts; L=$O/progress.log; M=/dev/shm/m5fair
mkdir -p $O; touch $L
eval "$(sed -n '/^log()/p;/^ready()/p;/^guard()/,/^  if \[/p;/^quality()/,/^model()/{/^model()/!p};/^model()/,/^guard & G/{/^guard & G/!p}' $F/fair-run.sh)"
grep -q "STOP: GPU" $L && { log "PART5-DONE not started: earlier temperature stop"; exit 3; }
get(){ local r=$1 d=$2 i; export HF_XET_HIGH_PERFORMANCE=1; log "download $r"
  for i in 1 2 3 4; do sudo docker run --rm -e HF_XET_HIGH_PERFORMANCE=1 -v $M:$M --entrypoint hf 1cat154-rdma:local download $r --local-dir $d >> $OLD/dl-part4.log 2>&1 && break; sleep 10; done
  python3 - $r $d <<'PY' >> $L 2>&1
import hashlib,json,sys,urllib.request
from concurrent.futures import ThreadPoolExecutor
r,d=sys.argv[1:]; T=[f for f in json.load(urllib.request.urlopen(f"https://huggingface.co/api/models/{r}/tree/main?recursive=true",timeout=60)) if f["path"].endswith(".safetensors")]
def h(f):
    s=hashlib.sha256()
    with open(f"{d}/{f['path']}","rb") as x:
        while b:=x.read(1<<24): s.update(b)
    return s.hexdigest()==f["lfs"]["oid"]
with ThreadPoolExecutor(6) as p: ok=list(p.map(h,T))
print(r,"sha256 ok:",sum(ok),"/",len(T)); sys.exit(0 if T and all(ok) else 1)
PY
}
mkdir -p $M $M/cache $O/garbage; guard & G=$!
get Qwen/Qwen4-35B-A3B-FP8 $M/q4 & get incoai/Qwen4-35B-A3B-DFlash2 $M/d-incoai & wait %2 && wait %3 || { log "Q4FP8-DONE download failed"; kill $G; exit 1; }
for cfg in "fp8-nospec|--kv-codec int8 --mtp-steps 0" "fp8-mtp4|--kv-codec int8 --mtp-steps 4" "fp8-dflash2-incoai|--kv-codec int8 --dflash2-dir /ram/d-incoai"; do
  name=${cfg%%|*}; opt=${cfg#*|}; sudo docker rm -f qwen1m >/dev/null 2>&1; sudo rm -rf $M/cache; mkdir -p $M/cache; sleep 4; log "start garbage test $name"
  sudo docker run -d --name qwen1m --restart no --gpus all --network host --ipc host --ulimit memlock=-1 --user 0:0 \
    -v $M:/ram:ro -v $M/cache:/var/cache/onecat 1catrt:main-c961b11 \
    serve --model /ram/q4 $opt --tp 4 --max-context 262144 --served-name qwen4-35b --host 127.0.0.1 --port 8090 > /dev/null 2>&1
  if ready http://127.0.0.1:8090/ready qwen1m; then python3 $O/garbage/ask.py $name $O/garbage/$name.json 2>&1 | tail -3 | tee -a $L; else fail=1; log "$name did not start: $(sudo docker logs qwen1m 2>&1 | grep -m1 Error | cut -c1-200)"; fi
  sudo docker logs qwen1m > $O/garbage/$name.log 2>&1
done
read -r bad n <<< "$(python3 - $O/garbage/fp8-*.json <<'P'
import json, sys
r = [x for f in sys.argv[1:] for x in json.load(open(f)) if "answer" in x]; print(sum(any(x["bad"]) for x in r), len(r))
P
)"
log "official 8-bit: broken $bad of $n"
if [ "${n:-0}" -ge 96 ] && [ "$bad" -le 2 ] && [ "$(sudo docker inspect -f '{{.State.Running}}' qwen1m 2>/dev/null)" = true ]; then
  O=$OLD/qwen4fp8; mkdir -p $O; log "start qwen4fp8 full test"; model qwen4 qwen4-35b 8171 off cap500 low high; sudo docker logs qwen1m > $O/server.log 2>&1; O=$OLD
else log "no full test"; fi
sudo docker rm -f qwen1m >/dev/null 2>&1; [ -z "${fail:-}" ] && sudo rm -rf $M; kill $G; log "Q4FP8-DONE"

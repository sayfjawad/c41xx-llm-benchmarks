#!/usr/bin/env bash
# Parts 4 and 5, after part 3: Qwen/Qwen3.8-27B-FP8 + DFlash2, then RadixArk/Qwen4-35B-A3B-NVFP4 + DFlash2, both on the new 1Cat.
# Weights and packs live in /dev/shm (RAM), because /data is 97% full; they are removed after each test.
set -uo pipefail
B=/data/bench-run; F=$B/fair; OLD=$B/m5-results/fair; O=$OLD; S=$B/c41xx/scripts; L=$O/progress.log; M=/dev/shm/m5fair
P=/data/onecat-cache/packs; NANO=a17a086f0dc4551f224741585277845e
until grep -q "PART3-DONE" $L; do sleep 5; done
eval "$(sed -n '/^log()/p;/^ready()/p;/^guard()/,/^  if \[/p;/^quality()/,/^model()/{/^model()/!p};/^model()/,/^guard & G/{/^guard & G/!p}' $F/fair-run.sh)"
grep -q "STOP: GPU" $L && { log "PART5-DONE not started: earlier temperature stop"; exit 3; }
for d in $(sudo ls $P); do [ "$d" != $NANO ] && { log "remove test pack $d"; sudo rm -rf "$P/$d" "$P/.lock-$d"; }; done
get(){ local r=$1 d=$2 i; export HF_XET_HIGH_PERFORMANCE=1; log "download $r"
  for i in 1 2 3 4; do /data/vllm-venv/bin/hf download $r --local-dir $d >> $OLD/dl-part4.log 2>&1 && break; sleep 10; done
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
run(){ local name=$1 fam=$2 served=$3 port=$4 w=$5 draft=$6; shift 6
  sudo docker rm -f m5-server qwen1m >/dev/null 2>&1; sleep 5; mkdir -p $M/cache $OLD/$name; O=$OLD/$name; log "start $name"
  sudo docker run -d --name qwen1m --restart no --gpus all --network host --ipc host --ulimit memlock=-1 --user 0:0 \
    -v $M:/ram:ro -v /data/models:/models:ro -v $M/cache:/var/cache/onecat 1catrt:main-c961b11 \
    serve --model /ram/$w --dflash2-dir $draft --tp 4 --kv-codec fp8 --max-context 262144 --served-name $served --host 127.0.0.1 --port 8090 > $O/serve.txt 2>&1
  if ready http://127.0.0.1:8090/ready qwen1m; then model $fam $served $port "$@" && log "$name tested"; else log "STOP: $name not ready"; fi
  sudo docker logs qwen1m > $O/server.log 2>&1; sudo docker rm -f qwen1m >/dev/null; sudo rm -rf $M/cache $M/$w; O=$OLD; }
mkdir -p $M; guard & G=$!
if get Qwen/Qwen3.8-27B-FP8 $M/q38-fp8; then run qwenfp8 qwen qwen3.8-27b 8161 q38-fp8 /models/Qwen3.8-27B-DFlash2 off cap500 on; else log "STOP: FP8 download failed"; fi
if get RadixArk/Qwen4-35B-A3B-NVFP4 $M/q4 && get incoai/Qwen4-35B-A3B-DFlash2 $M/q4-dflash2; then run qwen4 qwen4 qwen4-35b 8171 q4 /ram/q4-dflash2 off cap500 low high; else log "STOP: Qwen4 download failed"; fi
sudo rm -rf $M; $B/m5-onecat-serve.sh --max-context 262144 > $O/serve-nano5.txt 2>&1; kill $G; log "PART5-DONE (Nano running again)"

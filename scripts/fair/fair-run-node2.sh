#!/usr/bin/env bash
# Parts 4 and 5 on the second node (c4140-2), at the same time as part 3 on c4140. First a calibration run, because the nodes differ a little
# (ECC on/off, driver, CPU): the QUASAR weights on the new 1Cat, which part 2 also measured on c4140. Then Qwen/Qwen3.8-27B-FP8 + DFlash2, then RadixArk/Qwen4-35B-A3B-NVFP4 + DFlash2, both on the new 1Cat.
# Weights and packs live in /dev/shm (RAM), because /data is 97% full; they are removed after each test.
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
run(){ local name=$1 fam=$2 served=$3 port=$4 w=$5 draft=$6; shift 6
  sudo docker rm -f m5-server qwen1m >/dev/null 2>&1; sleep 5; mkdir -p $M/cache $OLD/$name; O=$OLD/$name; log "start $name"
  sudo docker run -d --name qwen1m --restart no --gpus all --network host --ipc host --ulimit memlock=-1 --user 0:0 \
    -v $M:/ram:ro -v /data/models:/models:ro -v $M/cache:/var/cache/onecat 1catrt:main-c961b11 \
    serve --model $w --dflash2-dir $draft --tp 4 --kv-codec fp8 --max-context 262144 --served-name $served --host 127.0.0.1 --port 8090 > $O/serve.txt 2>&1
  if ready http://127.0.0.1:8090/ready qwen1m; then ${STEP:-model} $fam $served $port "$@" && log "$name tested"; else log "STOP: $name not ready"; fi
  sudo docker logs qwen1m > $O/server.log 2>&1; sudo docker rm -f qwen1m >/dev/null; sudo rm -rf $M/cache ${M:?}/$(basename $w); O=$OLD; }
speedonly(){ local fam=$1; shift 3; python3 $F/fairspeed.py $fam $O/$fam-speed.json long "$@" 2>&1 | sed -u "s/^/calib $fam /" | tee -a $L; }
mkdir -p $M; guard & G=$!
STEP=speedonly run calib qwen qwen3.8-27b 8151 /models/Qwen3.8-27B-QUASAR-NVFP4 /models/Qwen3.8-27B-DFlash2 off
if get Qwen/Qwen3.8-27B-FP8 $M/q38-fp8; then run qwenfp8 qwen qwen3.8-27b 8161 /ram/q38-fp8 /models/Qwen3.8-27B-DFlash2 off cap500 on; else log "STOP: FP8 download failed"; fi
if get RadixArk/Qwen4-35B-A3B-NVFP4 $M/q4 && get incoai/Qwen4-35B-A3B-DFlash2 $M/q4-dflash2; then run qwen4 qwen4 qwen4-35b 8171 /ram/q4 /ram/q4-dflash2 off cap500 low high; else log "STOP: Qwen4 download failed"; fi
sudo rm -rf $M; kill $G; log "NODE2-DONE"

#!/usr/bin/env bash
# Run 6 again on c4140-2. The first try (KV fp8 + DFlash2) crashed within 20 s at 4 requests at once: CUDA error 719, Xid 43.
# Tries in order: INT8 KV + DFlash2 (1Cat's own recipe), INT8 KV + built-in MTP-4, FP8 KV + DFlash2 without CUDA graphs.
# Every try must first survive a short load test; the first one that does gets the full test.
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
mkdir -p $M $M/cache; guard & G=$!
[ -d $O/qwen4 ] && mv $O/qwen4 $O/failed-qwen4-fp8kv-dflash2
get RadixArk/Qwen4-35B-A3B-NVFP4 $M/q4 && get incoai/Qwen4-35B-A3B-DFlash2 $M/q4-dflash2 || { log "NODE2B-DONE download failed"; kill $G; exit 1; }
load(){ python3 - <<P
import sys; sys.path.insert(0,"$F"); from fairgen import gen
from concurrent.futures import ThreadPoolExecutor
J=[(m,p) for m in ("off","low","cap500","high") for p in ("Schrijf 300 woorden over molens.","Write a Python LRU cache class with TTL, docstrings and tests.","Vat samen: "+"De raad besprak de begroting en het verkeer. "*1500,"Hoeveel is 17*23?")]*2
def f(j):
    try: return bool(gen("qwen4",j[0],[{"role":"user","content":j[1]}],3000,0.6)["completion_tokens"])
    except Exception as e: return str(e)[:80]
with ThreadPoolExecutor(12) as p: r=list(p.map(f,J))
bad=[x for x in r if x is not True]; print("load test",len(r)-len(bad),"of",len(r),"ok",bad[:2]); sys.exit(1 if bad else 0)
P
}
n=0; won=""
for cfg in "int8kv-dflash2|--kv-codec int8 --dflash2-dir /ram/q4-dflash2" "int8kv-mtp4|--kv-codec int8 --mtp-steps 4" "fp8kv-dflash2-nograph|--kv-codec fp8 --dflash2-dir /ram/q4-dflash2 --no-cudagraph"; do
  name=${cfg%%|*}; opt=${cfg#*|}; sudo docker rm -f qwen1m >/dev/null 2>&1; sleep 5; log "start qwen4 $name"
  sudo docker run -d --name qwen1m --restart no --gpus all --network host --ipc host --ulimit memlock=-1 --user 0:0 \
    -v $M:/ram:ro -v $M/cache:/var/cache/onecat 1catrt:main-c961b11 \
    serve --model /ram/q4 $opt --tp 4 --max-context 262144 --served-name qwen4-35b --host 127.0.0.1 --port 8090 > $OLD/serve-qwen4-$name.txt 2>&1
  if ready http://127.0.0.1:8090/ready qwen1m && load 2>&1 | tee -a $L && [ "$(sudo docker inspect -f '{{.State.Running}}' qwen1m)" = true ]; then won=$name; break; fi
  sudo docker logs qwen1m > $OLD/server-qwen4-$name-failed.log 2>&1; log "qwen4 $name failed: $(sed 's/\x1b\[[0-9;]*m//g' $OLD/server-qwen4-$name-failed.log | grep -E 'ERROR|^Error' | head -1 | cut -c1-250)"
done
if [ -n "$won" ]; then O=$OLD/qwen4; mkdir -p $O; log "full test with $won"; model qwen4 qwen4-35b 8171 off cap500 low high; sudo docker inspect -f 'running at the end: {{.State.Running}}' qwen1m >> $L; sudo docker logs qwen1m > $O/server.log 2>&1; O=$OLD; fi
sudo docker rm -f qwen1m >/dev/null 2>&1; sudo rm -rf $M; kill $G; log "NODE2B-DONE ${won:-no working setting}"

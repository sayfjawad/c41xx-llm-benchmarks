#!/usr/bin/env bash
# Each setting makes its own 45 GB pack in RAM, so the previous one is removed first. dflash2-incoai was measured in the first try (10 of 48).
# Run 6b: why does Qwen4 put Chinese characters in Dutch answers? Same 48 Dutch prompts (T=0.6, 8 at once, no thinking) with five settings.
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
get RadixArk/Qwen4-35B-A3B-NVFP4 $M/q4 & get incoai/Qwen4-35B-A3B-DFlash2 $M/d-incoai & get RadixArk/Qwen4-35B-A3B-Dflash2 $M/d-radix & wait %2 && wait %3 && wait %4 || { log "GARBAGE2-DONE download failed"; kill $G; exit 1; }
cat > $O/garbage/ask.py <<'P'
import json, statistics, sys, time
sys.path[:0] = ["/data/bench-run/fair"]
from concurrent.futures import ThreadPoolExecutor
from fairgen import gen; from garbage import bad
P = ["Leg in ongeveer 400 woorden uit hoe een warmtepomp werkt voor een huiseigenaar zonder technische kennis.",
     "Schrijf een nieuwsbericht van ongeveer 400 woorden over een gemeente die een nieuwe fietsbrug opent."]
def one(i):
    try: o = gen("qwen4", "off", [{"role": "user", "content": f"[{i}] {P[i % 2]}"}], 3000, 0.6)
    except Exception as e: return {"error": str(e)[:200]}
    return {"answer": o["content"], "finish": o["finish"], "tokens": o["completion_tokens"], "tps": o["completion_tokens"] / (o["end"] - o["t0"]), "bad": bad(o["content"])}
one(0); t = time.time()
with ThreadPoolExecutor(8) as p: r = list(p.map(one, range(1, 49)))
t = time.time() - t; json.dump(r, open(sys.argv[2], "w"), ensure_ascii=False, indent=1); ok = [x for x in r if "error" not in x]
print(f"{sys.argv[1]}: {len(ok)} answers, with Chinese characters {sum(x['bad'][0] > 0 for x in ok)}, endless repeat {sum(bool(x['bad'][1]) for x in ok)}, errors {len(r)-len(ok)}, total {sum(x['tokens'] for x in ok)/t:.0f} t/s")
P
for cfg in "nospec|--kv-codec int8 --mtp-steps 0" "dflash2-radixark|--kv-codec int8 --dflash2-dir /ram/d-radix" "mtp4|--kv-codec int8 --mtp-steps 4" "nospec-fp16kv|--kv-codec fp16 --mtp-steps 0"; do
  name=${cfg%%|*}; opt=${cfg#*|}; sudo docker rm -f qwen1m >/dev/null 2>&1; sudo rm -rf $M/cache; mkdir -p $M/cache; sleep 4; log "start garbage test $name"
  sudo docker run -d --name qwen1m --restart no --gpus all --network host --ipc host --ulimit memlock=-1 --user 0:0 \
    -v $M:/ram:ro -v $M/cache:/var/cache/onecat 1catrt:main-c961b11 \
    serve --model /ram/q4 $opt --tp 4 --max-context 262144 --served-name qwen4-35b --host 127.0.0.1 --port 8090 > /dev/null 2>&1
  if ready http://127.0.0.1:8090/ready qwen1m; then python3 $O/garbage/ask.py $name $O/garbage/$name.json 2>&1 | tail -3 | tee -a $L; else fail=1; log "$name did not start: $(sudo docker logs qwen1m 2>&1 | grep -m1 Error | cut -c1-200)"; fi
  sudo docker logs qwen1m > $O/garbage/$name.log 2>&1
done
sudo docker rm -f qwen1m >/dev/null 2>&1; [ -z "${fail:-}" ] && sudo rm -rf $M; kill $G; log "GARBAGE2-DONE"

#!/usr/bin/env bash
# Third part: nvidia/Qwen3.8-27B-NVFP4 (attention/GDN in FP8, MLP in NVFP4) + DFlash2, same tests. Waits for part 2.
# New 1Cat first; if that cannot load this layout, the current 1Cat 1.5.4 with the production settings.
set -uo pipefail
B=/data/bench-run; F=$B/fair; OLD=$B/m5-results/fair; O=$OLD; S=$B/c41xx/scripts; L=$O/progress.log
R=nvidia/Qwen3.8-27B-NVFP4; D=/data/models/Qwen3.8-27B-NVFP4-nvidia; P=/data/onecat-cache/packs; NANO=a17a086f0dc4551f224741585277845e
until grep -q "PART2-DONE" $L; do sleep 5; done
eval "$(sed -n '/^log()/p;/^ready()/p;/^guard()/,/^  if \[/p;/^quality()/,/^model()/{/^model()/!p};/^model()/,/^guard & G/{/^guard & G/!p}' $F/fair-run.sh)"
grep -q "STOP: GPU" $L && { log "PART3-DONE not started: earlier temperature stop"; exit 3; }
# The only pack before part 2 was Nano's; any other one is the QUASAR pack that part 2 made (can be made again in ~2 min)
for d in $(sudo ls $P); do [ "$d" != $NANO ] && { log "remove test pack $d $(sudo du -sh $P/$d | cut -f1)"; sudo rm -rf "$P/$d" "$P/.lock-$d"; }; done
[ $(df --output=avail -BG /data | tail -1 | tr -dc 0-9) -ge 48 ] || { log "PART3-DONE not started: less than 48 GB free"; exit 1; }
log "download $R"; export HF_XET_HIGH_PERFORMANCE=1
for i in 1 2 3 4; do /data/vllm-venv/bin/hf download $R --local-dir $D > $O/dl-nvidia.log 2>&1 && break; sleep 10; done
python3 - $R $D <<'PY' >> $L 2>&1 || { log "PART3-DONE not started: checksum failed"; exit 1; }
import hashlib,json,sys,urllib.request
from concurrent.futures import ThreadPoolExecutor
r,d=sys.argv[1:]; T=[f for f in json.load(urllib.request.urlopen(f"https://huggingface.co/api/models/{r}/tree/main",timeout=60)) if f["path"].endswith(".safetensors")]
def h(f):
    s=hashlib.sha256()
    with open(f"{d}/{f['path']}","rb") as x:
        while b:=x.read(1<<24): s.update(b)
    return s.hexdigest()==f["lfs"]["oid"]
with ThreadPoolExecutor(4) as p: ok=list(p.map(h,T))
print("nvidia weights sha256 ok:",sum(ok),"/",len(T)); sys.exit(0 if T and all(ok) else 1)
PY
guard & G=$!; sudo docker rm -f m5-server >/dev/null; sleep 5; log "start qwen-nvidia on new 1Cat"
sudo docker run -d --name qwen1m --restart no --gpus all --network host --ipc host --ulimit memlock=-1 --user 0:0 \
  -v /data/models:/models:ro -v /data/onecat-cache:/var/cache/onecat 1catrt:main-c961b11 \
  serve --model /models/${D##*/} --dflash2-dir /models/Qwen3.8-27B-DFlash2 --tp 4 --kv-codec fp8 --max-context 262144 \
  --served-name qwen3.8-27b --host 127.0.0.1 --port 8090 > $O/serve-nvidia.txt 2>&1
mkdir -p $O/qwennvidia; O=$O/qwennvidia
if ready http://127.0.0.1:8090/ready qwen1m && model qwen qwen3.8-27b 8141 off cap500 on; then log "nvidia tested on new 1Cat"; else
  sudo docker logs qwen1m > $OLD/server-nvidia-new-failed.log 2>&1; log "new 1Cat failed with nvidia weights, trying 1.5.4"
  sed "s#/models/Qwen3.8-27B-QUASAR-NVFP4#/models/${D##*/}#" $S/testplan/qwen-prd-node.sh > $F/qwen-nvidia-node.sh; sudo docker rm -f qwen1m >/dev/null; sleep 5; sudo bash $F/qwen-nvidia-node.sh 262k >> $OLD/serve-nvidia.txt 2>&1
  if ready http://127.0.0.1:8090/health qwen1m && model qwen qwen3.8-27b 8151 off cap500 on; then log "nvidia tested on 1.5.4"; else log "STOP: nvidia failed on both"; fi; fi
O=$OLD; sudo docker logs qwen1m > $O/server-nvidia.log 2>&1; sudo docker rm -f qwen1m >/dev/null; sleep 5
$B/m5-onecat-serve.sh --max-context 262144 > $O/serve-nano4.txt 2>&1; kill $G; log "PART3-DONE (Nano running again)"

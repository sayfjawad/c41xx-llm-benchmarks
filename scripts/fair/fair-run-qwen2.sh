#!/usr/bin/env bash
# Second part: the same Qwen3.8-27B weights + DFlash2, now on the NEW 1Cat (1CatRT main c961b11), same tests as fair-run.sh.
# Waits for fair-run.sh, then: off, cap500, on (does thinking close?), plus 1Cat's own thinking_token_budget as a check.
set -uo pipefail
B=/data/bench-run; F=$B/fair; O=$B/m5-results/fair; L=$O/progress.log
until grep -q "DONE (" $L; do sleep 5; done
cp $L $O/progress-part1.log
eval "$(sed -n '/^log()/p;/^ready()/p;/^guard()/,/^  if \[/p;/^quality()/,/^model()/{/^model()/!p};/^model()/,/^guard & G/{/^guard & G/!p}' $F/fair-run.sh)"
S=$B/c41xx/scripts
guard & G=$!
sudo docker rm -f m5-server >/dev/null; sleep 5; log "start qwen-new"
sudo docker run -d --name qwen1m --restart no --gpus all --network host --ipc host --ulimit memlock=-1 --user 0:0 \
  -v /data/models:/models:ro -v /data/onecat-cache:/var/cache/onecat 1catrt:main-c961b11 \
  serve --model /models/Qwen3.8-27B-QUASAR-NVFP4 --dflash2-dir /models/Qwen3.8-27B-DFlash2 --tp 4 --kv-codec fp8 --max-context 262144 \
  --served-name qwen3.8-27b --host 127.0.0.1 --port 8090 > $O/serve-qwen-new.txt 2>&1
if ready http://127.0.0.1:8090/ready qwen1m; then
  mkdir -p $O/qwennew; OLD=$O; O=$O/qwennew
  model qwen qwen3.8-27b 8121 off cap500 on
  python3 - <<'P' 2>&1 | tee -a $L
import json,urllib.request,time
for i in range(3):
    b={"model":"qwen3.8-27b","messages":[{"role":"user","content":"Leg in 150 woorden uit hoe een warmtepomp werkt."}],"max_tokens":3000,"temperature":0.6,"chat_template_kwargs":{"enable_thinking":True},"thinking_token_budget":500}
    t=time.time(); r=json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8090/v1/chat/completions",json.dumps(b).encode(),{"Content-Type":"application/json"}),timeout=300)); m=r["choices"][0]
    print("qwen-new own budget 500:",m["finish_reason"],"tokens",r["usage"]["completion_tokens"],"answer chars",len(m["message"].get("content") or ""),round(r["usage"]["completion_tokens"]/(time.time()-t)),"t/s")
P
  O=$OLD
else log "STOP: qwen-new not ready"; fi
sudo docker logs qwen1m > $O/server-qwen-new.log 2>&1; sudo docker rm -f qwen1m >/dev/null; sleep 5
$B/m5-onecat-serve.sh --max-context 262144 > $O/serve-nano3.txt 2>&1; kill $G; log "PART2-DONE (Nano running again)"

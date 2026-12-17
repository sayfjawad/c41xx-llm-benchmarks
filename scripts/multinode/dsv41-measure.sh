#!/usr/bin/env bash
# Runs ON c4140, detached (setsid nohup), so a dropped laptop/SSH session does not stop a measurement.
# Waits for dsv41-server, then: smoke test, prefill 5k/20k, quality battery. Everything is logged to
#   /data/bench-run/dsv41-results/<LABEL>/   (progress: tail -f .../progress.log)
# Usage: dsv41-measure.sh <LABEL>      e.g. dsv41-measure.sh run4-q2kxl-rdma
# Battery lessons (C4140-NODES.md §5): BENCH_MAX_TOKENS=8000 (reasoning budget), thinking ON for
# hard/knowledge/math, OFF for format tasks; long-context sweep skipped at a 32k window.
set -uo pipefail
LABEL="${1:?label}"; PORT=8092; URL="http://127.0.0.1:$PORT"; MODEL=deepseek-v4.1-flash
OUT=/data/bench-run/dsv41-results/$LABEL; mkdir -p "$OUT"; LOG="$OUT/progress.log"
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }

log "START $LABEL — waiting for server"
until curl -fs -m 5 "$URL/health" | grep -q ok; do
  if ! sudo docker ps --format '{{.Names}}' | grep -q '^dsv41-server$'; then log "ABORT: dsv41-server not running"; exit 1; fi
  sleep 15
done
log "server ready"
sudo docker logs dsv41-server > "$OUT/server-load.log" 2>&1
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader > "$OUT/vram-c4140.txt"

log "smoke test"
curl -s -m 900 "$URL/v1/chat/completions" -H 'Content-Type: application/json' -d '{"model":"'$MODEL'","messages":[{"role":"user","content":"Wat is de hoofdstad van Nederland, en waarom zit de regering in een andere stad? Antwoord in 3 zinnen."}],"max_tokens":600,"temperature":0}' > "$OUT/smoke.json"
python3 -c "import json;d=json.load(open('$OUT/smoke.json'));t=d['timings'];print('smoke: decode %.2f t/s n=%s | %s'%(t['predicted_per_second'],t['predicted_n'],d['choices'][0]['message']['content'][:160].replace(chr(10),' ')))" | tee -a "$LOG"

PREFILL_SIZES="${PREFILL_SIZES:-4000 16000}"
STEPS="${STEPS:-hard,longctx,notulen,tools,knowledge,math}"     # add ",sweep" only if the server defaults to thinking OFF
SWEEP_SIZES="${SWEEP_SIZES:-8192,32768}"
log "prefill $PREFILL_SIZES"
python3 /data/bench-run/dsv41-prefill.py "$URL" $PREFILL_SIZES 2>&1 | tee -a "$LOG" > "$OUT/prefill.txt"

log "battery steps=$STEPS sweep_sizes=$SWEEP_SIZES"
cd /data/bench-run/c41xx/scripts
BENCH_MAX_TOKENS=8000 OUT_DIR="$OUT" ./run_vllm_battery.sh "$MODEL" "$PORT" "c4140x2-dsv41-$LABEL" \
  --steps "$STEPS" --sizes "$SWEEP_SIZES" >> "$OUT/battery.log" 2>&1
python3 summarize_runs.py --results-dir "$OUT" "c4140x2-dsv41-$LABEL" >> "$LOG" 2>&1 || true
log "DONE $LABEL"

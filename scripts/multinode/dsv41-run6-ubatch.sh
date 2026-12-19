#!/usr/bin/env bash
# Run 6: UD-Q2_K_XL, RDMA, ctx 262k, larger ubatch to test prefill speedup vs run 5 (ubatch 512).
# Baseline (run 5, ubatch 512): 5k=437 t/s, 40k=277 t/s, 152k=115 t/s.
set -uo pipefail
LABEL=run6-q2kxl-rdma-262k-ub2048
OUT=/data/bench-run/dsv41-results/$LABEL
mkdir -p "$OUT"
log(){ echo "$(date -u +%FT%TZ) $*" | tee -a "$OUT/progress.log"; }
log "START $LABEL — restarting server with -ub 2048 -b 2048"
bash /data/bench-run/dsv41-server.sh UD-Q2_K_XL 262144 -ub 2048 -b 2048 >>"$OUT/server-restart.log" 2>&1
log "server (re)started; waiting for ready"
for i in $(seq 1 240); do
  s=$(curl -s -m3 -o /dev/null -w "%{http_code}" 127.0.0.1:8092/health 2>/dev/null)
  [ "$s" = "200" ] && break
  sleep 5
done
log "server ready (http ${s:-timeout})"
python3 /data/bench-run/dsv41-prefill.py http://127.0.0.1:8092 4000 32000 120000 2>&1 | tee -a "$OUT/progress.log" > "$OUT/prefill.txt"
log "DONE $LABEL"

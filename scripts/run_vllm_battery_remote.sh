#!/usr/bin/env bash
# run_vllm_battery_remote.sh — same battery as run_vllm_battery.sh, but against a server on a
# DIFFERENT machine (all bench scripts honor BENCH_URL). Results land in the local results/ dir.
#
# Usage:
#   ./run_vllm_battery_remote.sh <BENCH_URL> <SERVED_MODEL> <RESULT_PREFIX> [--sizes a,b,c] [--speed-sizes a,b,c]
#
#   BENCH_URL      full base URL, e.g. http://100.64.0.31:8000
#   SERVED_MODEL   the id the server answers to (e.g. comet-60b)
#   RESULT_PREFIX  e.g. c4140-2-comet-60b-bf16-vllm-cpuoff8-262k
#
# Thinking per task type follows the same contract as run_vllm_battery.sh; the server must run
# with thinking OFF by default (--default-chat-template-kwargs '{"enable_thinking":false}').
set -uo pipefail

if [ $# -lt 3 ]; then
  sed -n 2,14p "$0"; exit 1
fi
BASE="${1%/}"; MODEL="$2"; PREFIX="$3"; shift 3
SIZES="8192,32768,65536,131072,220000"
SPEED_SIZES="512,4096,32768,131072,250000"
while [ $# -gt 0 ]; do
  case "$1" in
    --sizes) SIZES="$2"; shift ;;
    --speed-sizes) SPEED_SIZES="$2"; shift ;;
    *) echo "unknown option: $1"; exit 1 ;;
  esac
  shift
done

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
OUT_DIR="${OUT_DIR:-$SCRIPT_DIR/../results}"
TMP="$OUT_DIR/.tmp-$PREFIX"
mkdir -p "$TMP"
cd "$SCRIPT_DIR"

export BENCH_URL="$BASE"

curl -fsS -m 10 "$BASE/v1/models" >/dev/null || { echo "server not reachable on $BASE"; exit 2; }

step() {
  local name="$1"; shift
  echo ""; echo "=== [$(date '+%H:%M:%S')] $name"
  "$@" || echo "!! step failed: $name (continuing)"
}

step speed     env -u FORCE_THINKING python3 bench_vllm_speed.py "$MODEL" "$TMP/$MODEL-speed.json" "$SPEED_SIZES"
step hard      env FORCE_THINKING=1 python3 bench_hard.py 0 "$MODEL" --out-dir "$TMP"
step longctx   env FORCE_THINKING=1 python3 bench_longctx.py 0 "$MODEL" --nothink --out-dir "$TMP"
step notulen   env FORCE_THINKING=1 python3 bench_notulen_repeat.py 0 "$MODEL" 5 --nothink --out-dir "$TMP"
step tools     env FORCE_THINKING=1 python3 bench_tools.py 0 "$MODEL" --nothink --out-dir "$TMP"
step knowledge env FORCE_THINKING=1 python3 bench_knowledge.py 0 "$MODEL" --out-dir "$TMP"
step math      env FORCE_THINKING=1 python3 bench_math.py 0 "$MODEL" --out-dir "$TMP"
step sweep     env -u FORCE_THINKING python3 bench_longctx_sweep.py 0 "$MODEL" --out-dir "$TMP" --sizes "$SIZES"

for f in "$TMP"/"$MODEL"-*; do
  [ -e "$f" ] || continue
  base="$(basename "$f")"
  mv "$f" "$OUT_DIR/${PREFIX}-${base#"$MODEL"-}"
done
rmdir "$TMP" 2>/dev/null || true
echo ""
echo "=== DONE -> $OUT_DIR/${PREFIX}-*"

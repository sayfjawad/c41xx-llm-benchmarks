#!/usr/bin/env bash
# Resumable HF download with sha256 check. Usage: m5-download.sh <repo> <destdir> <file>...
set -uo pipefail
R=$1; D=$2; shift 2; mkdir -p "$D"; cd "$D"
curl -fsS "https://huggingface.co/api/models/$R?blobs=true" -o .blobs.json || exit 1
for f in "$@"; do
  for try in $(seq 1 20); do curl -fsSL -C - -o "$f" "https://huggingface.co/$R/resolve/main/$f" && break; sleep 10; done
  want=$(python3 -c "import json,sys;print(next(s['lfs']['sha256'] for s in json.load(open('.blobs.json'))['siblings'] if s['rfilename']==sys.argv[1]))" "$f")
  got=$(sha256sum "$f" | cut -d' ' -f1)
  [ "$want" = "$got" ] && echo "$(date -u +%FT%TZ) OK $f" || { echo "$(date -u +%FT%TZ) SHA-MISMATCH $f"; exit 2; }
done
echo "$(date -u +%FT%TZ) DOWNLOAD-KLAAR"

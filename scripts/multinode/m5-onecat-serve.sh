#!/usr/bin/env bash
# c4140: Mistral 5 Nano (official MXFP4) on 1CatRT main c961b11 (#1934/#1942/#1943), 4x V100-32GB TP4, built-in MTP3.
# Usage: m5-onecat-serve.sh [extra onecat args]   (API on 127.0.0.1:8093 only)
set -euo pipefail
mkdir -p /data/onecat-cache
sudo docker rm -f m5-server 2>/dev/null || true
sudo docker run -d --name m5-server --restart no --gpus all --network host --ipc host --ulimit memlock=-1 --user 0:0 \
  -v /data/models:/models:ro -v /data/onecat-cache:/var/cache/onecat 1catrt:main-c961b11 \
  serve --model /models/NemoChonk-Nano-95B-A7B-Preview --tp 4 --kv-codec fp8 --mtp-steps 3 \
  --served-name mistral-5-nano --host 127.0.0.1 --port 8093 "$@"

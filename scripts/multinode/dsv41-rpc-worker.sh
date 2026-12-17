#!/usr/bin/env bash
# c4140-2: llama.cpp RPC worker for DeepSeek-V4.1-Flash-1214 GGUF (2026-12-17).
# Exposes the 4 local V100-32GB to the llama-server on c4140.
# Lessons applied (C4140-NODES.md §5):
#  - rpc-server has NO authentication -> bind to the 100G direct-link IP only, never LAN/tailnet.
#  - Run inside the CUDA 12.4 devel image: c4140-2 has no host CUDA toolkit; binaries are built with gcc 11
#    in that image (nvcc 12.4 + host gcc 13 fails on amxtileintrin.h).
#  - --ipc host (rule 13: never the default 64 MB /dev/shm for multi-GPU work).
#  - -c: local tensor cache, so a restart does not resend ~130 GB over the link.
set -euo pipefail
BIN=/data/llama.cpp-dsv41/build-docker/bin          # llama.cpp 26c4f74c (2026-12-16), sm_70 + RPC
docker rm -f dsv41-rpc 2>/dev/null || true
mkdir -p /data/bench-run/rpc-cache
docker run -d --name dsv41-rpc --restart no --gpus all --network host --ipc host \
  -v "$BIN":/b:ro -v /data/bench-run/rpc-cache:/root/.cache/llama.cpp \
  -e LD_LIBRARY_PATH=/b nvidia/cuda:12.4.1-devel-ubuntu22.04 \
  /b/ggml-rpc-server -H 10.77.77.2 -p 50052 -d CUDA0,CUDA1,CUDA2,CUDA3 -c

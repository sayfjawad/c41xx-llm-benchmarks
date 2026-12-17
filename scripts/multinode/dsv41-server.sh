#!/usr/bin/env bash
# c4140: llama-server for DeepSeek-V4.1-Flash-1214 GGUF over c4140 + c4140-2 (RPC), MoE experts that do not fit
# in 8x 32 GB VRAM go to c4140's system RAM (2026-12-17).
#
# Usage: dsv41-server.sh <quant-dir> [ctx] [extra llama-server args...]
#   e.g. dsv41-server.sh UD-IQ2_XXS 32768
#        dsv41-server.sh UD-IQ2_XXS 32768 --n-cpu-moe 12      (manual instead of --fit)
#
# Lessons applied (c41xx-llm-benchmarks README/C4140-NODES/MOE-OFFLOAD, infra-landscape rules):
#  - sm_70-specific build (CMAKE_CUDA_ARCHITECTURES=70), else FlashAttention silently drops out.
#  - FA needs K and V in the SAME quant type: -ctk q8_0 -ctv q8_0. Never BF16 KV on Volta (emulated).
#  - -fa auto first: DeepSeek's MLA head size may have no Volta FA kernel; read the log for what it picked.
#  - -np 1 -kvu: -c is divided over slots otherwise.
#  - RPC devices come FIRST in the device order / tensor split (reverse order OOMed while loading).
#  - --ipc host; bind the API to 127.0.0.1 only; port 8092 (8090 = mnserve).
#  - --numa distribute + 40 threads (2x Gold 6138 = 40 physical cores, 2 NUMA nodes).
#  - Reasoning model: --jinja, give benchmarks a large max_tokens (empty answers = budget artefact).
set -euo pipefail
Q="${1:?quant dir, e.g. UD-IQ2_XXS}"; CTX="${2:-32768}"; shift $(( $# >= 2 ? 2 : 1 ))
# RDMA=1 (default) uses the GGML_RPC_RDMA build + llamacpp-rdma:local image; RDMA=0 = TCP build (run 1 baseline).
if [ "${RDMA:-1}" = 1 ]; then
  BIN=/data/llama.cpp-dsv41-bin-rdma; IMG=llamacpp-rdma:local; RDMA_ARGS=(--device /dev/infiniband --cap-add IPC_LOCK)
else
  BIN=/data/llama.cpp-dsv41-bin; IMG=nvidia/cuda:12.4.1-devel-ubuntu22.04; RDMA_ARGS=()
fi                                                   # same build as c4140-2 (gcc 11, CUDA 12.4 image)
DIR=/models/DeepSeek-V4.1-Flash-1214-GGUF/$Q
FIRST=$(cd /data/models/DeepSeek-V4.1-Flash-1214-GGUF/$Q && ls *-00001-of-*.gguf)
mkdir -p /data/bench-run/logs
sudo docker rm -f dsv41-server 2>/dev/null || true
sudo docker run -d --name dsv41-server --restart no --gpus all --network host --ipc host \
  --ulimit memlock=-1 "${RDMA_ARGS[@]}" \
  -v /data/models:/models:ro -v "$BIN":/b:ro -e LD_LIBRARY_PATH=/b \
  "$IMG" \
  /b/llama-server -m "$DIR/$FIRST" --alias deepseek-v4.1-flash \
    --rpc 10.77.77.2:50052 -ngl 999 \
    -c "$CTX" -np 1 -kvu -fa auto -ctk q8_0 -ctv q8_0 \
    -sm layer --fit on --fit-target 1536 \
    --numa distribute -t 40 \
    --jinja --host 127.0.0.1 --port 8092 --metrics "$@"
echo "started; follow with: sudo docker logs -f dsv41-server"

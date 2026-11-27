#!/bin/bash
# Qwen3.8-27B NVFP4 op 1 node (c4140, TP4). qwen-node.sh <aantal-spec-tokens | 0 = zonder drafter>
set -euo pipefail
N=$1; SPEC=()
[ "$N" != 0 ] && SPEC=(--speculative-config "{\"method\":\"dflash\",\"model\":\"/models/Qwen3.8-27B-DFlash2\",\"num_speculative_tokens\":$N}")
sudo docker rm -f dsv4 >/dev/null 2>&1 || true
sudo docker run -d --name dsv4 --restart no --gpus all --ipc host --ulimit memlock=-1 -p 127.0.0.1:8090:8000 \
  -v /data/models:/models:ro -v /data/bench-run/vllm-cache-152:/root/.cache -e VLLM_1CAT_ENABLE_SM70_MTP_DEFAULTS=1 \
  --entrypoint vllm 1cat152-rdma:local serve /models/Qwen3.8-27B-QUASAR-NVFP4 --served-model-name qwen3.8-27b --host 0.0.0.0 --port 8000 \
  --tensor-parallel-size 4 --dtype half --attention-backend FLASH_ATTN_V100 --kv-cache-dtype fp8_e4m3 --max-model-len 262144 \
  --gpu-memory-utilization 0.90 --max-num-seqs 64 --block-size 2048 --mamba-block-size 8192 --enable-prefix-caching --mamba-cache-mode align \
  --trust-remote-code --seed 0 --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
  --default-chat-template-kwargs '{"enable_thinking":false}' "${SPEC[@]}"

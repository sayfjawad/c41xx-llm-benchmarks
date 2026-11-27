#!/bin/bash
# Qwen3.8-27B NVFP4 + DFlash2 op c4130-2 (4x V100-32GB, TP4) met de productie-instellingen van q38 (c4130),
# maar op 1Cat 1.5.4. gebruik: qwen-prd-node.sh <262k|1m>
#   262k: exact productie (0.80 geheugen, 4 slots, 262144)
#   1m:   idem + YaRN factor 4, venster 1048576, drafter met YaRN-config, geheugen 0.83 (als 1Cat PR #1425)
set -euo pipefail
MODE=$1
LEN=262144; UTIL=0.80; DRAFT=/models/Qwen3.8-27B-DFlash2; YARN=(); ENVY=()
if [ "$MODE" = 1m ]; then
  LEN=1048576; UTIL=0.83; DRAFT=/models/Qwen3.8-27B-DFlash2-Yarn4x; ENVY=(-e VLLM_ALLOW_LONG_MAX_MODEL_LEN=1)
  YARN=(--hf-overrides '{"text_config":{"max_position_embeddings":1048576,"rope_parameters":{"mrope_interleaved":true,"mrope_section":[11,11,10],"partial_rotary_factor":0.25,"rope_theta":10000000,"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":262144}}}')
fi
docker rm -f qwen1m >/dev/null 2>&1 || true
docker run -d --name qwen1m --restart no --gpus all --ipc host --shm-size 2g --ulimit memlock=-1 -p 127.0.0.1:8090:8000 \
  -v /data/models:/models:ro -v /data/bench-run/vllm-cache-154:/root/.cache -e PYTHONFAULTHANDLER=1 "${ENVY[@]}" \
  --entrypoint vllm 1cat154-rdma:local serve /models/Qwen3.8-27B-QUASAR-NVFP4 --served-model-name qwen3.8-27b \
  --host 0.0.0.0 --port 8000 --trust-remote-code --dtype half --tensor-parallel-size 4 --attention-backend FLASH_ATTN_V100 \
  --kv-cache-dtype fp8_e4m3 --max-model-len $LEN --gpu-memory-utilization $UTIL --max-num-batched-tokens 4096 --max-num-seqs 4 \
  --block-size 2048 --mamba-block-size 8192 --enable-prefix-caching --mamba-cache-mode align \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
  --default-chat-template-kwargs '{"enable_thinking":false}' --seed 0 "${YARN[@]}" \
  --speculative-config "{\"method\":\"dflash\",\"model\":\"$DRAFT\",\"num_speculative_tokens\":7,\"kv_cache_dtype\":\"auto\",\"attention_backend\":\"FLASH_ATTN_V100\",\"draft_sample_method\":\"probabilistic\",\"enforce_eager\":false}"

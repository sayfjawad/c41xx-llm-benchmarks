#!/bin/bash
# Qwen3.8-Flash-Next NVFP4 op c4140 (TP4), recept 1Cat. flashnext-node.sh <max-len> <specfile|none>
set -euo pipefail
LEN=$1; SPEC=(); [ "$2" != none ] && SPEC=(--speculative-config "$(cat $2)")
YARN=(); ENVY=()
if [ "$LEN" -gt 262144 ]; then
  ENVY=(-e VLLM_ALLOW_LONG_MAX_MODEL_LEN=1)
  YARN=(--hf-overrides '{"text_config":{"max_position_embeddings":1048576,"rope_parameters":{"mrope_interleaved":true,"mrope_section":[11,11,10],"partial_rotary_factor":0.25,"rope_theta":10000000,"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":262144}}}')
fi
sudo docker rm -f dsv4 >/dev/null 2>&1 || true
sudo docker run -d --name dsv4 --restart no --gpus all --ipc host --ulimit memlock=-1 --cap-add IPC_LOCK -p 127.0.0.1:8090:8000 \
  -v /data/models:/models:ro -v /data/bench-run/vllm-cache-152:/root/.cache -e PYTHONFAULTHANDLER=1 "${ENVY[@]}" \
  --entrypoint vllm ghcr.io/dsyzayn/1cat-vllm-v100-docker:latest \
  serve /models/Qwen3.8-Flash-Next-NVFP4 --served-model-name flash-next --host 0.0.0.0 --port 8000 \
  --tensor-parallel-size 4 --dtype half --kv-cache-dtype float16 --max-model-len $LEN \
  --max-num-seqs 8 --max-num-batched-tokens 4096 --gpu-memory-utilization 0.89 \
  --attention-backend FLASH_ATTN_V100 --enable-prefix-caching --partial-prefix-cache \
  --block-size 2048 --mamba-block-size 2048 --mixed-prefill-step-latency-ms 0 \
  --mamba-ssm-cache-dtype float32 --language-model-only --trust-remote-code \
  --enable-prompt-tokens-details --enable-auto-tool-choice --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 --default-chat-template-kwargs '{"enable_thinking":false}' --seed 0 \
  --kernel-config '{"sm70_hcx": true, "sm70_qsa_prep": true, "sm70_hcx_local_schedule": true, "qsa_host_kv": true, "qsa_host_kv_dtype": "fp8_e4m3", "qsa_host_kv_hot_dtype": "fp8_e4m3", "qsa_host_kv_hot_tokens": 32768, "qsa_host_kv_prefill_stage_tokens": 262144}' \
  "${YARN[@]}" "${SPEC[@]}"

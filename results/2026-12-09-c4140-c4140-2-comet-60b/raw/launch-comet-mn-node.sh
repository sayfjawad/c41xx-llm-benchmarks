#!/usr/bin/env bash
# comet-mn-node.sh — Comet 60B two-node TP8 launch (1Cat-vLLM, 100G RoCE link)
# (PP2 rejected: model class lacks SupportsPP; TP8 keeps all traffic on the link but the
#  per-token all-reduce/all-to-all is only ~18 MB at 11.8 GB/s — acceptable.)
# max-model-len 128K: 262K én 160K profile_run OOMen op 8x32GB (weights 15.3 GB/GPU + dummy-tensor
#  pre-allocaties vullen de 30.4 GB budget; de SSD-warmup-autotune is dan het eerste slachtoffer).
# usage: comet-mn-node.sh <RANK> <MYIP> <IFACE> <ROLE>
#   RANK 0: ROLE="--host 127.0.0.1 --port 8090"   (API node, runs battery locally)
#   RANK 1: ROLE="--headless"
set -euo pipefail
RANK=$1; MYIP=$2; IFACE=$3; ROLE=$4

NAME=comet-60b-mn
docker rm -f "$NAME" 2>/dev/null || true

docker run -d --name "$NAME" \
  --gpus all --network host --ipc host --ulimit memlock=-1 --cap-add IPC_LOCK --device /dev/infiniband \
  -v /data/models:/models:ro \
  -v /tmp/comet-patch/radio.py:/usr/local/lib/python3.12/dist-packages/vllm/model_executor/models/radio.py:ro \
  -e PYTHONFAULTHANDLER=1 -e VLLM_USE_V2_MODEL_RUNNER=0 -e VLLM_SSM_CONV_STATE_LAYOUT=DS \
  -e NCCL_IB_HCA=mlx5_0 -e NCCL_IB_GID_INDEX=3 -e NCCL_SOCKET_IFNAME="$IFACE" -e GLOO_SOCKET_IFNAME="$IFACE" \
  -e VLLM_HOST_IP="$MYIP" \
  --entrypoint vllm 1cat-vllm-rdma:comet \
  serve /models/Comet_60B_A12B_BF16 --served-model-name comet-60b $ROLE \
  --trust-remote-code --dtype half \
  --attention-backend FLASH_ATTN_V100 --kv-cache-dtype fp8_e5m2 \
  --mamba-cache-mode align --mamba-ssm-cache-dtype float32 \
  --tensor-parallel-size 8 \
  --nnodes 2 --node-rank "$RANK" --master-addr 10.77.77.2 --master-port 29501 \
  --max-model-len 131072 --gpu-memory-utilization 0.95 \
  --max-num-batched-tokens 4096 --max-num-seqs 4 \
  --block-size 128 --enable-prefix-caching --no-disable-hybrid-kv-cache-manager --enable-chunked-prefill \
  --enable-expert-parallel \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser nemotron_v3 \
  --limit-mm-per-prompt '{"image": 4, "video": 0}' \
  --default-chat-template-kwargs '{"enable_thinking":false}' \
  --seed 0

echo "rank $RANK started: $NAME"

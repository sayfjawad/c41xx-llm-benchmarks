#!/bin/bash
# DeepSeek-V4-Flash NVFP4, 1Cat 1.5.2, PP2xTP4 over c4140 (rank 0) + c4130-2 (rank 1).
# gebruik: dsv4-node.sh <rank 0|1> [max-model-len]    API alleen op 127.0.0.1:8090 van rank 0.
set -euo pipefail
RANK=$1; LEN=${2:-32768}
if [ "$RANK" = 0 ]; then MYIP=10.77.77.1; IFACE=enp94s0np0; HCA=mlx5_0; ROLE="--host 127.0.0.1 --port 8090"; else MYIP=10.77.77.2; IFACE=enp5s0f1np1; HCA=mlx5_1; ROLE="--headless"; fi
sudo docker rm -f dsv4 >/dev/null 2>&1 || true
sudo mkdir -p /data/bench-run/vllm-cache-152
sudo docker run -d --name dsv4 --restart no --gpus all --network host --ipc host --ulimit memlock=-1 --cap-add IPC_LOCK --device /dev/infiniband \
  -v /data/models:/models:ro -v /data/bench-run/vllm-cache-152:/root/.cache \
  -e NCCL_IB_HCA=$HCA -e NCCL_IB_GID_INDEX=3 -e NCCL_SOCKET_IFNAME=$IFACE -e GLOO_SOCKET_IFNAME=$IFACE -e VLLM_HOST_IP=$MYIP \
  -e NCCL_DEBUG=INFO -e NCCL_DEBUG_SUBSYS=INIT,NET -e PYTHONFAULTHANDLER=1 \
  --entrypoint vllm 1cat152-rdma:local \
  serve /models/DeepSeek-V4-Flash-0731-NVFP4 --served-model-name deepseek-v4-flash $ROLE \
  --tensor-parallel-size 4 --pipeline-parallel-size 2 --nnodes 2 --node-rank $RANK --master-addr 10.77.77.1 --master-port 29501 \
  --trust-remote-code --dtype half --kv-cache-dtype fp8_e4m3 --max-model-len $LEN --gpu-memory-utilization ${UTIL:-0.97} --max-num-seqs ${SEQS:-1} --max-num-batched-tokens ${BATCH:-2048} --seed 0 --enable-auto-tool-choice --tool-call-parser deepseek_v4 --reasoning-parser deepseek_v4

#!/bin/bash
# generieke 1Cat-launcher. Twee nodes: model-node.sh <rank 0|1> <max-len> ; omgevingsvariabelen: MODEL NAME UTIL SEQS BATCH EXTRA
set -euo pipefail
RANK=$1; LEN=$2
if [ "$RANK" = 0 ]; then MYIP=10.77.77.1; IFACE=enp94s0np0; HCA=mlx5_0; ROLE="--host 127.0.0.1 --port 8090"; else MYIP=10.77.77.2; IFACE=enp5s0f1np1; HCA=mlx5_1; ROLE="--headless"; fi
sudo docker rm -f dsv4 >/dev/null 2>&1 || true
sudo docker run -d --name dsv4 --restart no --gpus all --network host --ipc host --ulimit memlock=-1 --cap-add IPC_LOCK --device /dev/infiniband \
  -v /data/models:/models:ro -v /data/bench-run/vllm-cache-152:/root/.cache \
  -e NCCL_IB_HCA=$HCA -e NCCL_IB_GID_INDEX=3 -e NCCL_SOCKET_IFNAME=$IFACE -e GLOO_SOCKET_IFNAME=$IFACE -e VLLM_HOST_IP=$MYIP -e PYTHONFAULTHANDLER=1 \
  --entrypoint vllm 1cat152-rdma:local \
  serve /models/$MODEL --served-model-name $NAME $ROLE \
  --tensor-parallel-size 4 --pipeline-parallel-size 2 --nnodes 2 --node-rank $RANK --master-addr 10.77.77.1 --master-port 29501 \
  --dtype half --max-model-len $LEN --gpu-memory-utilization ${UTIL:-0.97} --max-num-seqs ${SEQS:-4} --max-num-batched-tokens ${BATCH:-2048} --seed 0 ${EXTRA:-} ${SPECFILE:+--speculative-config "$(cat $SPECFILE)"} ${COMPFILE:+--compilation-config "$(cat $COMPFILE)"}

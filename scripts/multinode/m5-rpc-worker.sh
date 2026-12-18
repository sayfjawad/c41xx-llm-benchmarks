#!/usr/bin/env bash
# c4140: RPC worker for Mistral 5 Flash; bound to the 100G link only (rpc-server has no authentication).
set -euo pipefail
sudo docker rm -f m5-rpc 2>/dev/null || true
sudo docker run -d --name m5-rpc --restart no --gpus all --network host --ipc host --ulimit memlock=-1 \
  --device /dev/infiniband --cap-add IPC_LOCK -v /data/llama.cpp-m5-bin:/b:ro -e LD_LIBRARY_PATH=/b \
  llamacpp-rdma:local /b/ggml-rpc-server -H 10.77.77.1 -p 50053 -d CUDA0,CUDA1,CUDA2,CUDA3

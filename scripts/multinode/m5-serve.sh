#!/usr/bin/env bash
# Mistral 5 on llama.cpp (sm_70). Usage: m5-serve.sh nano|flash <ctx> [extra args]
#   nano : on c4140, 4 local GPUs.   flash: on c4140-2, 4 local GPUs + RPC worker on c4140 (10.77.77.1, RDMA).
# API on 127.0.0.1:8093 only. Start the worker first: m5-rpc-worker.sh (c4140).
set -euo pipefail
W=$1; CTX=$2; shift 2
D=docker; docker ps >/dev/null 2>&1 || D="sudo docker"
case $W in
  nano)  BIN=/data/llama.cpp-m5-bin; M=/models/NemoChonk-Nano-GGUF/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf; X=() ;;
  flash) BIN=/data/llama.cpp-m5/llama.cpp/build/bin; M=/models/NemoChonk-Flash-GGUF/NemoChonk-Flash-422B-A24B-Preview-MXFP4-00001-of-00003.gguf
         X=(--rpc 10.77.77.1:50053) ;;
esac
$D rm -f m5-server 2>/dev/null || true
$D run -d --name m5-server --restart no --gpus all --network host --ipc host --ulimit memlock=-1 \
  --device /dev/infiniband --cap-add IPC_LOCK -v /data/models:/models:ro -v $BIN:/b:ro -e LD_LIBRARY_PATH=/b \
  llamacpp-rdma:local /b/llama-server -m $M --alias mistral-5-$W "${X[@]}" -ngl 999 -sm layer -fa auto \
  -c $CTX -np 8 -kvu --jinja --host 127.0.0.1 --port 8093 --metrics "$@"

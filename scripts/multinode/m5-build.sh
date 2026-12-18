#!/usr/bin/env bash
# c4140-2: llama.cpp master with NemoChonk (#35028) + MTP (#35052), CUDA sm_70 + RPC over RDMA.
set -euo pipefail
COMMIT=${COMMIT:-5079a972341cd8a0efc6af42e3ee5ea604d1c8a7}
S=/data/llama.cpp-m5; mkdir -p $S
docker run --rm --gpus all -v $S:/src -e COMMIT=$COMMIT nvidia/cuda:12.4.1-devel-ubuntu22.04 bash -c '
set -euo pipefail
apt-get update -qq >/dev/null && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends git cmake build-essential ca-certificates python3 libibverbs-dev librdmacm-dev libssl-dev >/dev/null
git config --global --add safe.directory "*"
[ -d /src/llama.cpp/.git ] || git clone -q https://github.com/ggml-org/llama.cpp /src/llama.cpp
cd /src/llama.cpp && git fetch -q origin && git checkout -q $COMMIT && git log -1 --format="commit %h %cd"
cmake -B build -DGGML_CUDA=ON -DGGML_RPC=ON -DGGML_RPC_RDMA=ON -DCMAKE_CUDA_ARCHITECTURES=70 -DCMAKE_BUILD_TYPE=Release | grep -iE "rdma|cuda|warn|error" || true
cmake --build build -j44 --target llama-server llama-bench ggml-rpc-server 2>&1 | tail -25
ls build/bin; echo BUILD-KLAAR'

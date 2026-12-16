#!/usr/bin/env bash
# One-time setup of a new CUDA host for the pipeline (A100 run, 2026-12-16).
# Puts the work on a large volume: WORK (default /workspace/run), linked as /root/run.
set -uo pipefail
WORK=${WORK:-/workspace/run}
mkdir -p "$WORK" && [ -e /root/run ] || ln -s "$WORK" /root/run
cd /root/run
echo "=== tools $(date -u +%T)"
command -v tmux >/dev/null || (DEBIAN_FRONTEND=noninteractive apt-get update -qq && apt-get install -y -qq tmux rsync >/dev/null)
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
echo "=== repo $(date -u +%T)"
[ -d littlebit-fim ] || git clone -q littlebit-fim.bundle littlebit-fim -b training-pipeline
cd littlebit-fim && git log --oneline -1
echo "=== venv $(date -u +%T)"
uv sync -q --no-dev && uv pip install -q "mlx[cuda]" "nvidia-cuda-runtime-cu12==12.9.*" "nvidia-cuda-cccl-cu12==12.9.*" && echo "PASS: venv"
echo "=== models $(date -u +%T)"
for m in Qwen/Qwen2.5-Coder-1.5B Qwen/Qwen2.5-Coder-0.5B; do HF_HUB_DOWNLOAD_TIMEOUT=120 .venv/bin/hf download $m > /dev/null && echo "PASS: $m"; done
echo "=== mlx check $(date -u +%T)"
NV=$(realpath .venv/lib/python3.12/site-packages/nvidia); H=/root/cuda-headers
rm -rf $H && mkdir -p $H/include && cp -rs $NV/cuda_runtime/include/. $H/include/ && cp -rsn $NV/cuda_cccl/include/. $H/include/
env -u LD_LIBRARY_PATH CUDA_HOME=$H MLX_ENABLE_TF32=0 MLX_USE_CUDA_GRAPHS=0 .venv/bin/python -c "import mlx.core as mx; a=mx.ones((256,256),dtype=mx.bfloat16); print('device', mx.default_device(), (a@a).sum().item())" && echo "PASS: mlx on GPU"
echo "=== SETUP DONE $(date -u +%T)"

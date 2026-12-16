#!/usr/bin/env bash
# Short CUDA test of the sweep stages on one train shard (split cudatest). Runs beside run_all.sh.
set -uo pipefail
export PYTHONUNBUFFERED=1 PATH=/root/.local/bin:$PATH CUDA_HOME=/root/cuda-headers HF_HUB_OFFLINE=1 MLX_USE_CUDA_GRAPHS=0
export LBFIM_MEMORY_LIMIT_GB=6 LBFIM_CACHE_LIMIT_GB=1
unset LD_LIBRARY_PATH
# TF32 float32 matmuls stop Newton-Schulz at 2.7e-4 orthogonality error, so every ITQ step fell back
# to the slow SVD. TF32 off: 2.4e-7 and 0 fallbacks. More BLAS threads made the init slower.
export MLX_ENABLE_TF32=0 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MLX_PTX_CACHE_DIR=/root/.cache/mlx-ptx
exec > >(tee -a /root/run/cudatest.log) 2>&1
check() { if [ "$1" -eq 0 ]; then echo "PASS: $2"; else echo "FAIL: $2 (exit $1)"; fi; }
R="uv run --no-sync"; T=Qwen/Qwen2.5-Coder-0.5B
cd /root/run/littlebit-fim
mkdir -p data/samples/cudatest && cp "$(ls data/samples/train/*.npz | head -1)" data/samples/cudatest/
echo "=== teacher-logits $(date -u +%T)"; $R python -m lbfim.teacher --teacher $T --split cudatest 2>&1 | tail -3; check ${PIPESTATUS[0]} "teacher logits"
echo "=== blockwise $(date -u +%T)"; $R python -m lbfim.train.blockwise --teacher $T --eff-bit 2.0 --run runs/cudatest --split cudatest --tokens-per-block 20000 2>&1 | grep -Ei "tok/s|peak|error" | tail -6; check ${PIPESTATUS[0]} "blockwise"
echo "=== e2e $(date -u +%T)"; $R python -m lbfim.train.e2e --from runs/cudatest --eff-bit 2.0 --tokens 200000 --split cudatest 2>&1 | grep -Ei "tok/s|peak|error" | tail -4; check ${PIPESTATUS[0]} "e2e"
echo "=== eval $(date -u +%T)"; $R python -m lbfim.eval.run_eval --model runs/cudatest/final --set evalsets/crossfile --out runs/cudatest/crossfile.json 2>&1 | tail -3; check ${PIPESTATUS[0]} "run_eval"
echo "=== cudatest done $(date -u +%T)"

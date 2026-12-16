#!/usr/bin/env bash
# Probe part 2: the training stages only. The install is done. uv run --no-sync keeps the dev group (torch) out.
set -uo pipefail
export PYTHONUNBUFFERED=1 PATH="$HOME/.local/bin:$PATH" LBFIM_MEMORY_LIMIT_GB=none LBFIM_CACHE_LIMIT_GB=none
KIT=/root/cuda-kit; LOG=$KIT/probe.log
# The PyTorch image sets LD_LIBRARY_PATH to /usr/local/cuda/lib64. Its libcublas is older than the one mlx-cuda needs.
unset LD_LIBRARY_PATH
export CUDA_HOME=/root/cuda-headers  # made by run_all.sh setup
exec > >(tee -a "$LOG") 2>&1
stage() { echo; echo "=== $1 $(date '+%F %T')"; }
check() { if [ "$1" -eq 0 ]; then echo "PASS: $2"; else echo "FAIL: $2 (exit $1)"; fi; }
R="uv run --no-sync"
cd /root/run/littlebit-fim  # the run_all.sh repo and venv
[ -d data/samples/probe ] || tar -xzf $KIT/data-probe.tgz
until [ -d "$CUDA_HOME/include" ]; do sleep 10; done
# Use the Qwen copy from the Mac when the HF cache has no complete model.
if [ -d /root/xfer/hf/models--Qwen--Qwen2.5-Coder-0.5B ] && ! ls /root/.cache/huggingface/hub/models--Qwen--Qwen2.5-Coder-0.5B/snapshots/*/model.safetensors >/dev/null 2>&1; then
  mkdir -p /root/.cache/huggingface/hub; rm -rf /root/.cache/huggingface/hub/models--Qwen--Qwen2.5-Coder-0.5B
  cp -r /root/xfer/hf/models--Qwen--Qwen2.5-Coder-0.5B /root/.cache/huggingface/hub/
fi
export HF_HUB_OFFLINE=1
$R python -c "import mlx.core as mx; print('device', mx.default_device()); a=mx.ones((1024,1024)); print('sum', (a@a).sum().item())"; check $? "mlx on GPU"
stage teacher-logits
$R python -m lbfim.teacher --teacher Qwen/Qwen2.5-Coder-0.5B --split probe 2>&1 | tail -5; check ${PIPESTATUS[0]} "teacher logits"
stage blockwise
$R python -m lbfim.train.blockwise --teacher Qwen/Qwen2.5-Coder-0.5B --eff-bit 1.0 --run runs/probe --split probe --tokens-per-block 100000 2>&1 | grep -Ei "tok/s|peak|block|Elapsed|Maximum resident|error" | tail -40; check ${PIPESTATUS[0]} "blockwise"
stage e2e
$R python -m lbfim.train.e2e --from runs/probe --eff-bit 1.0 --tokens 1000000 --split probe 2>&1 | grep -Ei "tok/s|peak|step|error" | tail -20; check ${PIPESTATUS[0]} "e2e"
stage finetune-teacher
$R python -m lbfim.train.finetune_teacher --tokens 1000000 --split probe --out runs/probe-ft --work runs/probe-ft-train 2>&1 | grep -Ei "tok/s|peak|step|error" | tail -20; check ${PIPESTATUS[0]} "finetune_teacher"
stage eval
$R python -m lbfim.eval.run_eval --model runs/probe/final --set evalsets/crossfile --out runs/probe/crossfile.json 2>&1 | tail -5; check ${PIPESTATUS[0]} "run_eval"
stage summary
grep -E "^(PASS|FAIL)" "$LOG"

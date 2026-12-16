#!/usr/bin/env bash
# CUDA probe for the littlebit-fim MLX pipeline. Run it on the rented GPU from the folder that holds this kit.
# Result: probe.log. Each stage prints PASS or FAIL. The script continues after a failure.
set -uo pipefail
export PYTHONUNBUFFERED=1
KIT=$(cd "$(dirname "$0")" && pwd)
LOG=$KIT/probe.log
exec > >(tee -a "$LOG") 2>&1
stage() { echo; echo "=== $1 $(date '+%F %T')"; }
check() { if [ "$1" -eq 0 ]; then echo "PASS: $2"; else echo "FAIL: $2 (exit $1)"; fi; }

stage system
nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv
nvcc --version 2>/dev/null | tail -1
python3 --version; df -h "$KIT" | tail -1; free -g | head -2

stage install
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
rm -rf "$KIT/littlebit-fim"
git clone -q "$KIT/littlebit-fim.bundle" "$KIT/littlebit-fim" -b training-pipeline
cd "$KIT/littlebit-fim"
tar -xzf "$KIT/data-probe.tgz"
uv sync -q; check $? "uv sync"
uv pip install -q "mlx[cuda]" ; R=$?
if [ $R -ne 0 ]; then uv pip install -q "mlx[cuda13]"; R=$?; fi
check $R "install mlx with CUDA"
uv run python -c "import mlx.core as mx; print('device', mx.default_device()); a=mx.ones((1024,1024)); print('sum', (a@a).sum().item())"; check $? "mlx on GPU"

stage unit-tests
uv run pytest -q -x 2>&1 | tail -15; check ${PIPESTATUS[0]} "pytest"

stage teacher-logits
uv run python -m lbfim.teacher --teacher Qwen/Qwen2.5-Coder-0.5B --split probe; check $? "teacher logits"

stage blockwise
/usr/bin/time -v uv run python -m lbfim.train.blockwise --teacher Qwen/Qwen2.5-Coder-0.5B --eff-bit 1.0 --run runs/probe --split probe --tokens-per-block 100000 2>&1 | grep -Ei "tok/s|peak|block|Elapsed|Maximum resident|error" | tail -40; check ${PIPESTATUS[0]} "blockwise"

stage e2e
uv run python -m lbfim.train.e2e --from runs/probe --eff-bit 1.0 --tokens 1000000 --split probe 2>&1 | grep -Ei "tok/s|peak|step|error" | tail -20; check ${PIPESTATUS[0]} "e2e"

stage finetune-teacher
uv run python -m lbfim.train.finetune_teacher --tokens 1000000 --split probe --out runs/probe-ft --work runs/probe-ft-train 2>&1 | grep -Ei "tok/s|peak|step|error" | tail -20; check ${PIPESTATUS[0]} "finetune_teacher"

stage eval
uv run python -m lbfim.eval.run_eval --model runs/probe/final --set evalsets/crossfile --out runs/probe/crossfile.json 2>&1 | tail -5; check ${PIPESTATUS[0]} "run_eval"

stage summary
grep -E "^(PASS|FAIL)" "$LOG"

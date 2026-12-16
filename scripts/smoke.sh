#!/usr/bin/env bash
# Smoke run (M3) at eff_bit 1.0. Run it from the project root.
# Stages: block-wise (20k tokens per block), end-to-end (500k tokens),
# end-to-end with --l2l (about 20 steps, on a copy of the block-wise run),
# then run_eval on cross-file and, when it exists, on heldout.
# The training logs hold tok/s and peak memory (mx.get_peak_memory()).
set -euo pipefail
export PYTHONUNBUFFERED=1  # show the log lines at once through tee

RUN=${RUN:-runs/smoke}
TEACHER=${TEACHER:-Qwen/Qwen2.5-Coder-0.5B}
BIT=${BIT:-1.0}
LOGS=runs/logs
mkdir -p "$LOGS"

stage() { echo "=== $1 $(date '+%F %T')"; }
# Run a Python module again after a Metal command-buffer error (lbfim.retry).
# The training stages resume from their latest checkpoint.
retry() { uv run python -m lbfim.retry python "$@"; }

stage blockwise
retry -m lbfim.train.blockwise --teacher "$TEACHER" --eff-bit "$BIT" \
  --run "$RUN" --tokens-per-block 20000 2>&1 | tee "$LOGS/smoke-blockwise.log"

# Copy the finished block-wise run for the --l2l speed test.
rm -rf "$RUN-l2l"
cp -R "$RUN" "$RUN-l2l"

stage e2e
retry -m lbfim.train.e2e --from "$RUN" --eff-bit "$BIT" --tokens 500000 \
  2>&1 | tee "$LOGS/smoke-e2e.log"

stage evals
mkdir -p "$RUN"
retry -m lbfim.eval.run_eval --model "$RUN/final" --set evalsets/crossfile \
  --out "$RUN/crossfile.json" 2>&1 | tee "$LOGS/smoke-eval-crossfile.log"
if [ -d data/samples/heldout ]; then
  retry -m lbfim.eval.run_eval --model "$RUN/final" --set data/samples/heldout \
    --out "$RUN/heldout.json" 2>&1 | tee "$LOGS/smoke-eval-heldout.log"
else
  echo "no data/samples/heldout: skip the heldout eval"
fi

# 20 steps of 8 samples, about 2800 tokens each.
stage e2e-l2l
retry -m lbfim.train.e2e --from "$RUN-l2l" --eff-bit "$BIT" --tokens 450000 --l2l \
  2>&1 | tee "$LOGS/smoke-e2e-l2l.log"
stage done

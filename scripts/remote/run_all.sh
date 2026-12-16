#!/usr/bin/env bash
# Full littlebit-fim training pipeline on the rented CUDA GPU.
# Run it in a tmux session on the GPU machine: tmux new -s lbfim 'bash /root/run/run_all.sh'
# A rerun continues: each stage resumes from its checkpoint or skips when its output exists.
# Log: /root/run/pipeline.log. Each stage prints "=== <stage>" and then PASS or FAIL.
set -uo pipefail
export PYTHONUNBUFFERED=1
export PATH="$HOME/.local/bin:$PATH"
# The PyTorch image sets LD_LIBRARY_PATH to /usr/local/cuda/lib64. Its libcublas is older than the one mlx-cuda needs.
unset LD_LIBRARY_PATH
# MLX compiles CUDA kernels at run time and needs cuda_bf16.h and the CCCL headers.
# The image has no CUDA headers, so setup installs them as wheels and links them here.
export CUDA_HOME=/root/cuda-headers

RUN=/root/run
REPO=$RUN/littlebit-fim
LOG=$RUN/pipeline.log
FT_TOKENS=${FT_TOKENS:-20000000}          # Task 6b teacher fine-tune tokens
TPB=${TPB:-2000000}                       # sweep block-wise tokens per block
E2E_TOKENS=${E2E_TOKENS:-100000000}       # sweep end-to-end tokens per target
L2L=${L2L:-}                              # set to --l2l to add the hidden-state MSE in e2e

# The 5090 has 32 GB. Do not limit MLX memory (owner decision 2026-12-16).
export LBFIM_MEMORY_LIMIT_GB=none
export LBFIM_CACHE_LIMIT_GB=4   # leaves room for a second job on the GPU
# With CUDA graphs on, MLX 0.32.5 runs out of memory on the first training step
# (cudaGraphInstantiate), even with a 28 GB limit. Graphs off: 9.5k tok/s, peak 26 GB.
export MLX_USE_CUDA_GRAPHS=0
# TF32 float32 matmuls stop Newton-Schulz at 2.7e-4 orthogonality error, so every ITQ step fell back
# to the slow SVD. TF32 off: 2.4e-7 and 0 fallbacks. More BLAS threads made the init slower.
export MLX_ENABLE_TF32=0 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MLX_PTX_CACHE_DIR=/root/.cache/mlx-ptx

exec > >(tee -a "$LOG") 2>&1
# uv run without --no-sync installs the dev group (torch, several GB). The GPU link is slow, so never sync in uv run.
R="uv run --no-sync"
stage() { echo; echo "=== $1 $(date -u '+%F %T') UTC"; }
die() { echo "FAIL: $1"; echo "=== STOPPED $(date -u '+%F %T') UTC"; exit "${2:-1}"; }
ok() { echo "PASS: $1"; }

stage setup
if [ ! -d "$REPO" ]; then
  git clone -q "$RUN/littlebit-fim.bundle" "$REPO" -b training-pipeline || die "git clone"
else
  git -C "$REPO" pull -q "$RUN/littlebit-fim.bundle" training-pipeline || die "git pull from bundle"
fi
cd "$REPO"
git log --oneline -1
[ -d data/samples/train ] || tar -xzf /root/xfer/samples.tgz -C "$REPO" || die "extract samples"
[ -d data/samples/train ] && [ -d data/samples/heldout ] || die "data/samples/train or heldout missing"
uv sync -q --no-dev || die "uv sync"
uv pip install -q "mlx[cuda]" || uv pip install -q "mlx[cuda13]" || die "install mlx with CUDA"
uv pip install -q "nvidia-cuda-runtime-cu12==12.9.*" "nvidia-cuda-cccl-cu12==12.9.*" || die "install CUDA headers"
NV=$(realpath .venv/lib/python3.12/site-packages/nvidia)
rm -rf "$CUDA_HOME" && mkdir -p "$CUDA_HOME/include" && cp -rs "$NV/cuda_runtime/include/." "$CUDA_HOME/include/" \
  && cp -rsn "$NV/cuda_cccl/include/." "$CUDA_HOME/include/" || die "link CUDA headers"
$R python -c "import mlx.core as mx; a=mx.ones((256,256), dtype=mx.bfloat16); print('device', mx.default_device(), (a@a).sum().item())" || die "mlx on GPU"
# Use the Qwen copy from the Mac (/root/xfer/hf). The GPU link to Hugging Face is slow.
HUB=/root/.cache/huggingface/hub
if ! ls $HUB/models--Qwen--Qwen2.5-Coder-0.5B/snapshots/*/model.safetensors >/dev/null 2>&1; then
  [ -d /root/xfer/hf/models--Qwen--Qwen2.5-Coder-0.5B ] || die "no Qwen model in /root/xfer/hf"
  mkdir -p $HUB && cp -r /root/xfer/hf/models--Qwen--Qwen2.5-Coder-0.5B $HUB/ || die "copy Qwen model"
fi
export HF_HUB_OFFLINE=1
ok setup

stage teacher-finetune
# MLX on CUDA slows down inside one process (9.5k tok/s at the start, 4k after 500 steps).
# Each process runs 150 steps, saves and exits. The loop resumes from the checkpoint.
until [ -f runs/teacher-ft/config.json ]; do
  $R python -m lbfim.train.finetune_teacher --tokens "$FT_TOKENS" --out runs/teacher-ft \
    --work runs/teacher-ft-train --max-steps 150 || die "finetune_teacher"
done
ok teacher-finetune

stage teacher-eval
mkdir -p runs/sweep-teacher
for s in heldout:data/samples/heldout crossfile:evalsets/crossfile; do
  name=${s%%:*}; set_path=${s#*:}
  [ -s "runs/sweep-teacher/$name.json" ] && continue
  $R python -m lbfim.eval.run_eval --model runs/teacher-ft --set "$set_path" \
    --out "runs/sweep-teacher/$name.json" || die "run_eval $name"
done
ok teacher-eval

stage teacher-bar
# Task 6 step 3 bar: EM >= 0.25 for each language (held-out) and cross-file pass rate >= 0.8.
$R python - <<'EOF' || die "teacher-ft fails the Task 6 bar. Stop and report to the owner." 3
import json, sys
h = json.load(open("runs/sweep-teacher/heldout.json"))
c = json.load(open("runs/sweep-teacher/crossfile.json"))
for lang, s in h["by_lang"].items():
    print(f"{lang}: EM {s['em']:.3f} ES {s['es']:.3f} n {s['n']}")
rate = c["crossfile_pass_rate"]
print(f"total EM {h['total']['em']:.3f}, cross-file {rate:.3f} ({c['total']['n']} cases)")
sys.exit(0 if all(s["em"] >= 0.25 for s in h["by_lang"].values()) and rate >= 0.8 else 1)
EOF
ok teacher-bar

stage teacher-logits
for split in heldout train; do
  $R python -m lbfim.teacher --teacher runs/teacher-ft --split "$split" || die "teacher logits $split"
done
ok teacher-logits

stage sweep
$R python -m lbfim.sweep --teacher runs/teacher-ft --tokens "$E2E_TOKENS" --tokens-per-block "$TPB" \
  $L2L || die "sweep"
ok sweep

stage eval16k
# Task 20: the 16k eval (n_ctx 16384) reports quality only. It does not change the sweep or the pass rule.
# A failure here prints WARN and the pipeline continues.
if [ -d data/samples/heldout16k ]; then
  for model in runs/teacher-ft runs/sweep-b*/final; do
    [ -f "$model/config.json" ] || continue
    case $model in runs/teacher-ft) out=runs/sweep-teacher/heldout16k.json ;; *) out=$(dirname "$model")/heldout16k.json ;; esac
    [ -s "$out" ] && continue
    $R python -m lbfim.eval.run_eval --model "$model" --set data/samples/heldout16k --out "$out" \
      || echo "WARN: run_eval heldout16k for $model failed (info only)"
  done
  ok eval16k
else
  echo "WARN: data/samples/heldout16k missing, no 16k eval (info only)"
fi

stage package
mkdir -p "$RUN/out"
tar -czf "$RUN/out/results.tgz" runs/teacher-ft runs/sweep-teacher runs/sweep-b*/final runs/sweep-b*/*.json \
  || die "package"
ls -la "$RUN/out"
ok package
echo "=== DONE $(date -u '+%F %T') UTC"

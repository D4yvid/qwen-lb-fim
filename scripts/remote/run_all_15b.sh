#!/usr/bin/env bash
# Full littlebit-fim training pipeline on the rented CUDA GPU, for Qwen2.5-Coder-1.5B (Task 19).
# A copy of run_all.sh (the 0.5B run) with its own folders, so the two runs do not share outputs:
#   teacher fine-tune runs/teacher-ft-1.5b, teacher eval runs/sweep15-teacher,
#   teacher logits data/teacher-1.5b, sweep runs/sweep15-b<target>, results out/results-1.5b.tgz.
# The sweep order is 1.0, 0.55, 0.3. It stops at the first target that fails the bar.
# Run it in a tmux session on the GPU machine: tmux new -s lbfim15 'bash /root/run/run_all_15b.sh'
# A rerun continues: each stage resumes from its checkpoint or skips when its output exists.
# Log: /root/run/pipeline-1.5b.log. Each stage prints "=== <stage>" and then PASS or FAIL.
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
LOG=$RUN/pipeline-1.5b.log
BASE=Qwen/Qwen2.5-Coder-1.5B
SMALL=Qwen/Qwen2.5-Coder-0.5B             # lbfim.infill.load_tokenizer reads the tokenizer of this model (same files)
FT_TOKENS=${FT_TOKENS:-20000000}          # Task 6b teacher fine-tune tokens
TPB=${TPB:-2000000}                       # sweep block-wise tokens per block
E2E_TOKENS=${E2E_TOKENS:-100000000}       # sweep end-to-end tokens per target
L2L=${L2L:-}                              # set to --l2l to add the hidden-state MSE in e2e
# 1.5B fine-tune: bf16 weights 3.1 GB + float32 AdamW m and v 12.4 GB + gradient sum (float32 6.2 GB, bf16 3.1 GB).
GRAD_SUM_DTYPE=${GRAD_SUM_DTYPE:-bfloat16}

# The 5090 has 32 GB. Do not limit MLX memory (owner decision 2026-12-16).
export LBFIM_MEMORY_LIMIT_GB=none
export LBFIM_CACHE_LIMIT_GB=4   # leaves room for a second job on the GPU
# Disk: the A100 host has 53 GB on /workspace. A 1.5B fine-tune checkpoint is about 15 GB
# (bf16 weights + float32 AdamW m and v) and the teacher logits need about 19 GB. Keep 1 checkpoint.
export LBFIM_CKPT_KEEP=1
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
# Use the Qwen copies from the Mac (/root/xfer/hf). The GPU link to Hugging Face is slow.
# The 1.5B is the base model. The 0.5B supplies the tokenizer for the eval (lbfim.infill.MODEL_ID).
HUB=/root/.cache/huggingface/hub
for m in "$BASE" "$SMALL"; do
  d=models--${m//\//--}
  if ! ls $HUB/$d/snapshots/*/model.safetensors >/dev/null 2>&1; then
    [ -d /root/xfer/hf/$d ] || die "no $m in /root/xfer/hf"
    mkdir -p $HUB && cp -r /root/xfer/hf/$d $HUB/ || die "copy $m"
  fi
done
export HF_HUB_OFFLINE=1
ok setup

stage teacher-finetune
# MLX on CUDA slows down inside one process (9.5k tok/s at the start, 4k after 500 steps).
# Each process runs 150 steps, saves and exits. The loop resumes from the checkpoint.
until [ -f runs/teacher-ft-1.5b/config.json ]; do
  $R python -m lbfim.train.finetune_teacher --base "$BASE" --tokens "$FT_TOKENS" --out runs/teacher-ft-1.5b \
    --work runs/teacher-ft-1.5b-train --max-steps 150 --grad-sum-dtype "$GRAD_SUM_DTYPE" || die "finetune_teacher"
done
# write_final renames the finished folder into place, so config.json means a complete model.
# The checkpoints are not necessary after that. Remove them to free disk for the teacher logits.
rm -rf runs/teacher-ft-1.5b-train
ok teacher-finetune

stage teacher-eval
mkdir -p runs/sweep15-teacher
for s in heldout:data/samples/heldout crossfile:evalsets/crossfile; do
  name=${s%%:*}; set_path=${s#*:}
  [ -s "runs/sweep15-teacher/$name.json" ] && continue
  $R python -m lbfim.eval.run_eval --model runs/teacher-ft-1.5b --set "$set_path" \
    --out "runs/sweep15-teacher/$name.json" || die "run_eval $name"
done
ok teacher-eval

stage teacher-bar
# Task 6 step 3 bar: EM >= 0.25 for each language (held-out) and cross-file pass rate >= 0.8.
$R python - <<'EOF' || die "teacher-ft-1.5b fails the Task 6 bar. Stop and report to the owner." 3
import json, sys
h = json.load(open("runs/sweep15-teacher/heldout.json"))
c = json.load(open("runs/sweep15-teacher/crossfile.json"))
for lang, s in h["by_lang"].items():
    print(f"{lang}: EM {s['em']:.3f} ES {s['es']:.3f} n {s['n']}")
rate = c["crossfile_pass_rate"]
print(f"total EM {h['total']['em']:.3f}, cross-file {rate:.3f} ({c['total']['n']} cases)")
sys.exit(0 if all(s["em"] >= 0.25 for s in h["by_lang"].values()) and rate >= 0.8 else 1)
EOF
ok teacher-bar

stage teacher-logits
for split in heldout train; do
  $R python -m lbfim.teacher --teacher runs/teacher-ft-1.5b --split "$split" --teacher-dir data/teacher-1.5b \
    || die "teacher logits $split"
done
ok teacher-logits

stage sweep
$R python -m lbfim.sweep --teacher runs/teacher-ft-1.5b --tokens "$E2E_TOKENS" --tokens-per-block "$TPB" \
  --order 1.0,0.55,0.3 --name-prefix sweep15 --teacher-dir data/teacher-1.5b $L2L || die "sweep"
ok sweep

stage eval16k
# Task 20: the 16k eval (n_ctx 16384) reports quality only. It does not change the sweep or the pass rule.
# A failure here prints WARN and the pipeline continues.
if [ -d data/samples/heldout16k ]; then
  n16=0; n16_ok=0
  for model in runs/teacher-ft-1.5b runs/sweep15-b*/final; do
    [ -f "$model/config.json" ] || continue
    case $model in runs/teacher-ft-1.5b) out=runs/sweep15-teacher/heldout16k.json ;; *) out=$(dirname "$model")/heldout16k.json ;; esac
    n16=$((n16 + 1))
    if [ -s "$out" ] || $R python -m lbfim.eval.run_eval --model "$model" --set data/samples/heldout16k --out "$out"; then
      n16_ok=$((n16_ok + 1))
    else
      echo "WARN: run_eval heldout16k for $model failed (info only)"
    fi
  done
  if [ "$n16_ok" -gt 0 ]; then
    ok "eval16k ($n16_ok of $n16 models)"
  else
    echo "WARN: eval16k: no 16k eval result ($n16 models, info only)"
  fi
else
  echo "WARN: data/samples/heldout16k missing, no 16k eval (info only)"
fi

stage package
mkdir -p "$RUN/out"
tar -czf "$RUN/out/results-1.5b.tgz" runs/teacher-ft-1.5b runs/sweep15-teacher runs/sweep15-b*/final \
  runs/sweep15-b*/*.json || die "package"
ls -la "$RUN/out"
ok package
echo "=== DONE $(date -u '+%F %T') UTC"

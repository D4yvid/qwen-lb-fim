# Training on a rented NVIDIA GPU

The pipeline uses MLX. MLX also runs on Linux with NVIDIA GPUs (the `mlx[cuda]`
package). This document tells you how to run the full pipeline on a rented GPU.
The numbers come from an RTX 5090 (32 GB) with MLX 0.32.5.

The script `scripts/remote/run_all.sh` contains all the fixes below. Read it
before you start. It expects this layout on the GPU host:

| Path | Contents |
|---|---|
| `/root/run/littlebit-fim.bundle` | `git bundle` of the `training-pipeline` branch |
| `/root/run/run_all.sh` | copy of `scripts/remote/run_all.sh` |
| `/root/xfer/samples.tgz` | `data/samples/train` and `data/samples/heldout`, made on the Mac |
| `/root/xfer/hf/` | Hugging Face cache folders of the base model, copied from the Mac |

In the commands below, `GPU_HOST` and `GPU_PORT` are the SSH host and port of
your rented machine.

## Steps

1. Make the data on the Mac (steps 1 and 2 of the README quick start).
2. Pack and copy it:

   ```sh
   tar -czf runs/samples.tgz data/samples/train data/samples/heldout
   git bundle create runs/littlebit-fim.bundle training-pipeline
   ssh -p GPU_PORT root@GPU_HOST 'mkdir -p /root/run /root/xfer/hf'
   scp -P GPU_PORT runs/samples.tgz root@GPU_HOST:/root/xfer/samples.tgz
   scp -P GPU_PORT runs/littlebit-fim.bundle scripts/remote/run_all.sh root@GPU_HOST:/root/run/
   scp -r -P GPU_PORT ~/.cache/huggingface/hub/models--Qwen--Qwen2.5-Coder-0.5B root@GPU_HOST:/root/xfer/hf/
   ```

3. Install uv on the GPU host, then start the pipeline in tmux:

   ```sh
   ssh -p GPU_PORT root@GPU_HOST
   curl -LsSf https://astral.sh/uv/install.sh | sh
   tmux new -s lbfim 'bash /root/run/run_all.sh'
   ```

4. Watch `/root/run/pipeline.log`. Each stage prints `=== <stage>` and then `PASS` or `FAIL`.
   To continue after a stop, run the script again. Each stage resumes from its
   checkpoint, or skips when its output exists.
5. Copy `/root/run/out/results.tgz` to the Mac. Verify it, then stop the instance.

Environment variables of `run_all.sh`:

| Variable | Default | What it sets |
|---|---|---|
| `FT_TOKENS` | 20M | Teacher fine-tune tokens |
| `TPB` | 2M | Block-wise tokens per block |
| `E2E_TOKENS` | 100M | End-to-end tokens per target |
| `L2L` | empty | Set to `--l2l` to add the hidden-state MSE |

## Problems and fixes

### `uv run` installs torch

Symptom: the first `uv run` downloads several GB and takes a long time.

Cause: `uv run` syncs the environment, and the sync includes the `dev` group. The
`dev` group contains `torch` (the tests use it).

Fix: install once with `uv sync --no-dev`. Then always use `uv run --no-sync`.

### Old libcublas from `LD_LIBRARY_PATH`

Symptom: MLX fails to load or fails at the first matmul with a cuBLAS error.

Cause: the PyTorch image sets `LD_LIBRARY_PATH=/usr/local/cuda/lib64`. The
libcublas in that folder is older than the one that `mlx-cuda` needs.

Fix: `unset LD_LIBRARY_PATH` before you start Python. MLX then loads the
libraries from its own wheels.

### MLX JIT has no CUDA headers

Symptom: a kernel compile fails, for example with `cuda_bf16.h: No such file`.

Cause: MLX compiles some CUDA kernels at run time. The compiler needs the CUDA
runtime headers and the CCCL headers. Many images do not contain them.

Fix: install the headers as wheels, link them into one folder and set `CUDA_HOME`:

```sh
export CUDA_HOME=/root/cuda-headers
uv pip install "nvidia-cuda-runtime-cu12==12.9.*" "nvidia-cuda-cccl-cu12==12.9.*"
NV=$(realpath .venv/lib/python3.12/site-packages/nvidia)
rm -rf "$CUDA_HOME" && mkdir -p "$CUDA_HOME/include"
cp -rs "$NV/cuda_runtime/include/." "$CUDA_HOME/include/"
cp -rsn "$NV/cuda_cccl/include/." "$CUDA_HOME/include/"
```

### CUDA graphs run out of memory on step 1

Symptom: the first training step fails in `cudaGraphInstantiate` with an
out-of-memory error, also with a 28 GB memory limit.

Fix: `export MLX_USE_CUDA_GRAPHS=0`. With graphs off, the teacher fine-tune runs
at 9.5k tok/s with a peak of 26 GB. Graphs gave no speed gain in the end-to-end
stage (749 tok/s with graphs on, against 2.25k tok/s steady with graphs off).

### MLX slows down in one long process

Symptom: the teacher fine-tune starts at 9.5k tok/s and falls to about 4k tok/s
after 500 steps.

Fix: run 150 steps per process, save a checkpoint and exit. A loop starts the
next process, which resumes from the checkpoint:

```sh
until [ -f runs/teacher-ft/config.json ]; do
  uv run --no-sync python -m lbfim.train.finetune_teacher --tokens 20000000 \
    --out runs/teacher-ft --work runs/teacher-ft-train --max-steps 150 || exit 1
done
```

### TF32 breaks the Newton-Schulz ITQ step

Symptom: the LittleBit init is very slow, and `itq_fallbacks()` is high (in the
measured run, 100 of 100 ITQ steps fell back to the numpy SVD).

Cause: MLX on CUDA uses TF32 for float32 matmuls by default. With TF32,
Newton-Schulz stops at an orthogonality error of 2.7e-4. The tolerance is 1e-5.

Fix: `export MLX_ENABLE_TF32=0`. The error is then 2.4e-7 with 0 fallbacks. The
`down_proj` init takes 6.3 s and the `q_proj` init 1.0 s, about 9 minutes per
bit target for the 0.5B model.

### Too many BLAS threads

Symptom: the init is slower on a host with many CPU cores.

Cause: more threads made the init slower (`down_proj`: 26.8 s with 1 thread, 38.4 s
with 32, 66.4 s with 64, measured before the TF32 fix).

Fix: `export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4`.

### Slow host network

Symptom: downloads from Hugging Face run at less than 1 MB/s. The SSH link can
also be slow (about 0.6 MB/s in the measured run) and can drop for some seconds.

Fix:

- Make the data on the Mac and copy only the sample shards (`samples.tgz`).
- Copy the base model cache from the Mac. Then set `HF_HUB_OFFLINE=1` on the GPU host.
- If you must download on the host, use `hf download`. It can resume. Set
  `HF_HUB_DOWNLOAD_TIMEOUT=120` for slow links.
- Run long jobs in tmux, so that a dropped SSH link does not stop them.
- Do not install the `dev` group (see the first problem).

### Memory limits

The stages limit MLX memory to 8 GB by default (for a Mac). On the GPU host, set
`LBFIM_MEMORY_LIMIT_GB=none`. `run_all.sh` also sets `LBFIM_CACHE_LIMIT_GB=4`,
so that a second job can use the GPU at the same time.

### Pad sequences to a multiple of 128

MLX CUDA uses its memory-efficient attention only when the sequence length is a
multiple of 128. Other lengths take a fallback path that makes the full score
matrix. Measured on 2026-12-16 (RTX 5090, 0.5B fine-tune step, one sequence):

| Length | Peak | tok/s |
|---|---|---|
| 4096 | 13.1 GB | 10.6k |
| 4095, 4104, 4112, 4128, 4160 | 28.5-29.1 GB | 7.8-8.2k |
| 4224 (33*128) | 13.2 GB | 11.5k |
| 5000 | 30.3 GB | 7.5k |
| 7943 | out of memory | - |
| 7936, 8064, 8192 | 22.7-23.4 GB | 16.2-16.6k |

The real 8k samples have arbitrary lengths. Thus every training forward pass
pads its input at the end to a multiple of 128 (`lbfim/train/pad.py`). The pad
token is `<|endoftext|>`. In a causal model, end padding does not change the
outputs at the real positions. The losses (teacher fine-tune, block-wise,
end-to-end) and the stored teacher logits use the real positions only. The
file formats do not change.

## Measured speeds (RTX 5090, 0.5B)

| Stage | Speed |
|---|---|
| Teacher fine-tune | about 9.5k tok/s (20M tokens in about 35 min), peak about 25 GB |
| Block-wise | 15-30k tok/s (8.5 min for the test run) |
| End-to-end | about 2.25k tok/s steady |
| Batched eval | 21 cross-file cases in 17 s, with model load (batch size 32) |

Compare eval results only at the same batch size. bf16 near-ties can change some
greedy outputs between batch sizes.

## Checklist for a new GPU host

- [ ] `uv sync --no-dev`, then `uv pip install "mlx[cuda]"` (or `mlx[cuda13]`).
- [ ] `unset LD_LIBRARY_PATH`.
- [ ] CUDA header wheels linked into `CUDA_HOME`.
- [ ] `MLX_USE_CUDA_GRAPHS=0`, `MLX_ENABLE_TF32=0`, `OMP_NUM_THREADS=4`, `OPENBLAS_NUM_THREADS=4`.
- [ ] `LBFIM_MEMORY_LIMIT_GB=none`.
- [ ] Base model in the Hugging Face cache, `HF_HUB_OFFLINE=1`.
- [ ] Every Python command uses `uv run --no-sync`.
- [ ] A quick test: `uv run --no-sync python -c "import mlx.core as mx; print(mx.default_device())"`.

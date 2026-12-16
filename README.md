# qwen-lb-fim

qwen-lb-fim compresses Qwen2.5-Coder to less than 2 bits per weight with the
[LittleBit](https://github.com/SamsungLabs/LittleBit) factorization. The result is a
small fill-in-the-middle (FIM) model for code completion on Apple Silicon.

Target languages: C, TypeScript (with TSX), JSX, Vue, HTML and CSS.

## Parts

| Part | Folder | What it does |
|---|---|---|
| Training pipeline | `lbfim/` | Python and MLX. Data from The Stack, teacher fine-tune, block-wise and end-to-end LittleBit training, eval, export to `.lbf`. |
| Runner | `runner/` | Swift and Metal. Reads the `.lbf` file and serves completions. Format: [docs/lbf-format.md](docs/lbf-format.md). |
| Vim plugin | separate repo `D4yvid/lbfim.vim` | Planned. A thin Vim9script client for the runner. |

## Status

| Item | State |
|---|---|
| Training pipeline code | Done and reviewed |
| 0.5B training (C and web data) | In progress on a rented GPU |
| 1.5B training | Planned after the 0.5B run |
| Runner | Tasks 1-3 done (package and `.lbf` reader, tokenizer and prompt builder, Metal kernels) |
| Vim plugin | Planned |

Trained weights go to private Hugging Face repos (`d4yvid/qwen-lb-fim-0.5b`,
`d4yvid/qwen-lb-fim-1.5b`).

## Quick start (Mac)

You need Apple Silicon, [uv](https://docs.astral.sh/uv/) and a Hugging Face account
with access to the gated dataset `bigcode/the-stack-dedup`.

```sh
uv sync
hf auth login

# 1. Repo store from The Stack (one command per language)
for lang in c typescript jsx vue html css; do
  uv run python -m lbfim.data.stack --lang "$lang"
done

# 2. FIM samples (70% at 8k context, 30% at 4k), and the 16k eval set
uv run python -m lbfim.data.samples --split heldout --n 2000 --seed 1
uv run python -m lbfim.data.samples --split heldout16k --n 500 --profile eval16k --seed 2
uv run python -m lbfim.data.samples --split train --n 100000000 --seed 0

# 3. Teacher fine-tune, eval and top-k logits
uv run python -m lbfim.train.finetune_teacher --tokens 20000000 --out runs/teacher-ft
uv run python -m lbfim.eval.run_eval --model runs/teacher-ft --set data/samples/heldout --out runs/teacher-heldout.json
uv run python -m lbfim.eval.run_eval --model runs/teacher-ft --set evalsets/crossfile --out runs/teacher-crossfile.json
uv run python -m lbfim.eval.run_eval --model runs/teacher-ft --set data/samples/heldout16k --out runs/teacher-heldout16k.json
uv run python -m lbfim.teacher --teacher runs/teacher-ft --split heldout
uv run python -m lbfim.teacher --teacher runs/teacher-ft --split train

# 4. Bit-target sweep (block-wise, end-to-end and eval for each target)
uv run python -m lbfim.sweep --teacher runs/teacher-ft --tokens 100000000

# 5. Export the selected target for the runner
uv run python -m lbfim.export runs/sweep-b1.0 runs/final/model.lbf
```

Context sizes (owner decision 2026-12-16, `lbfim/vimreq.py` `PROFILES`):

| Use | n_ctx | n_batch | Lines above | Lines below | Extra chunks |
|---|---|---|---|---|---|
| Training, 70% of samples (`long`) | 8192 | 4096 | 512 | 128 | 32 |
| Training, 30% of samples (`short`) | 4096 | 2048 | 256 | 64 | 16 |
| Inference and the 16k eval (`eval16k`) | 16384 | 8192 | 1024 | 128 | 48 |

The 16k eval reports quality only. It does not decide the sweep. The cross-file
eval uses `long` by default (`run_eval --profile` sets another profile).

Each stage resumes from its checkpoint, or skips when its output exists. On the Mac
the stages limit MLX memory to 8 GB. Set `LBFIM_MEMORY_LIMIT_GB` and
`LBFIM_CACHE_LIMIT_GB` to change the limits, or `none` to remove them.

The full run is slow on a Mac. For a rented NVIDIA GPU, read
[docs/training-on-cuda.md](docs/training-on-cuda.md).

Tests: `uv run pytest` (Python) and `swift test --package-path runner` (runner).

## Docs

- [docs/training-on-cuda.md](docs/training-on-cuda.md): run the pipeline on a rented NVIDIA GPU with MLX CUDA.
- [docs/reuse.md](docs/reuse.md): change the base model, the languages or the bit targets, and publish weights.
- [docs/lbf-format.md](docs/lbf-format.md): the `.lbf` file layout.
- [docs/results/](docs/results/): measured results.
- Design specs: [docs/superpowers/specs/](docs/superpowers/specs/).
- Implementation plans: [docs/superpowers/plans/](docs/superpowers/plans/).

## License

CC BY-NC 4.0. See [LICENSE](LICENSE). This project ports SamsungLabs LittleBit,
which uses the same license.

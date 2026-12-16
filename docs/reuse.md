# Reuse the pipeline

This document tells you how to change the base model, the languages and the bit
targets, and how to publish the trained weights.

## Change the base model

The default base model is `Qwen/Qwen2.5-Coder-0.5B` (`MODEL_ID` in
`lbfim/infill.py`). Each stage takes the model as an option, so you do not have
to change the code for another Qwen2.5-Coder size.

Example for `Qwen/Qwen2.5-Coder-1.5B`. Keep the outputs separate from the 0.5B run:

```sh
# Teacher fine-tune. --grad-sum-dtype bfloat16 cuts the gradient sum from 6.2 GB to 3.1 GB.
uv run python -m lbfim.train.finetune_teacher --base Qwen/Qwen2.5-Coder-1.5B --tokens 20000000 \
  --out runs/teacher-ft-1.5b --work runs/teacher-ft-1.5b-train --grad-sum-dtype bfloat16

# Top-k teacher logits in their own folder
for split in heldout train; do
  uv run python -m lbfim.teacher --teacher runs/teacher-ft-1.5b --split "$split" --teacher-dir data/teacher-1.5b
done

# Sweep with its own run folders and bit order
uv run python -m lbfim.sweep --teacher runs/teacher-ft-1.5b --teacher-dir data/teacher-1.5b \
  --tokens 100000000 --order 1.0,0.55,0.3 --name-prefix q15
```

The options:

| Option | Stage | What it does |
|---|---|---|
| `--base` | `finetune_teacher` | The model to fine-tune. |
| `--teacher-dir` | `teacher`, `sweep`, `train.e2e` | Folder of the stored teacher shards. Default: `data/teacher`. Use one folder per teacher. |
| `--order` | `sweep` | The bit targets in sweep order, a comma list. |
| `--name-prefix` | `sweep` | Run folders are `runs/<prefix>-b<target>` and `runs/<prefix>-teacher`. Default: `sweep`. |

The sample shards do not change, because all Qwen2.5-Coder sizes use the same
tokenizer. On the GPU, copy `scripts/remote/run_all.sh` and change the model name,
the output folders and the options above. There is no 1.5B script in the repo now.
Also copy the 1.5B Hugging Face cache folder to the GPU host.

Memory: the 1.5B model needs more memory than the 8 GB default limit of a Mac.
Train it on a GPU host (see [training-on-cuda.md](training-on-cuda.md)).

For a model of another family, more changes are necessary:

- `lbfim/infill.py`: the tokenizer (`MODEL_ID`) and the FIM prompt layout.
- `runner/Sources/Core/FimTokens.swift` and `runner/Sources/Prompt/`: the FIM tokens and the prompt builder of the runner.
- `lbfim/export.py` and [lbf-format.md](lbf-format.md): the config fields, if the architecture is not Qwen2.
- Make the sample shards again, because the tokens change.

## Change the languages

| File | What to change |
|---|---|
| `lbfim/data/stack.py` | `LANGS` (folder names in `bigcode/the-stack-dedup`) and `DEFAULT_FRACTION` (share of repos to download per language). |
| `lbfim/data/links.py` | How a file links to other files (C `#include`, imports, stylesheets and so on). The samples use the links for cross-file context. |
| `lbfim/data/samples.py` | `LANGS`, `WEB_LANGS` and `LANG_SHARES` (the token budget of each language). The shares must add up to 1. |
| `lbfim/data/filters.py` | Rules that reject generated or minified files. |
| `evalsets/crossfile/` | Cross-file eval cases. Add cases for the new languages. The quality bar needs at least 20 cases. |

Current budgets: C 40%, TypeScript 30%, Vue 10%, HTML 10%, JSX 5%, CSS 5%.

For a large language folder, download the parquet files with `hf download` (it can
resume), then read them with `--local`:

```sh
hf download bigcode/the-stack-dedup --repo-type dataset --include "data/html/*" --local-dir data/hf-html
uv run python -m lbfim.data.stack --lang html --local data/hf-html
```

After a language change, make the samples, the teacher fine-tune and the teacher
logits again.

## Change the bit targets and the quality bar

The sweep tries the targets in `--order` (default `2.0,1.0,0.55,0.3,0.1`). It
stops at the first target that fails. The selected model is the smallest target
that passes. When the first target fails, the sweep stops and reports.

The quality bar is in `lbfim/sweep.py` (`passes`):

- Total exact match (EM) is at least 0.9 times the teacher total EM (`EM_RATIO`).
- The cross-file set has at least 20 cases (`CROSSFILE_MIN_CASES`).
- The cross-file pass rate is at least 0.8 (`CROSSFILE_MIN_RATE`).

The teacher must also pass a bar before the sweep starts. The stage `teacher-bar`
in `run_all.sh` checks it. The bar is EM of at least 0.25 for each language on the
held-out set, and a cross-file pass rate of at least 0.8.

## Publish weights to Hugging Face

Keep the weight repos private. Log in first with a token that can write
(`hf auth login`).

```sh
hf repos create d4yvid/qwen-lb-fim-0.5b --private
uv run python -m lbfim.export runs/sweep-b1.0 runs/final/model.lbf
hf upload d4yvid/qwen-lb-fim-0.5b runs/final/model.lbf model.lbf --private
hf upload d4yvid/qwen-lb-fim-0.5b runs/sweep-b1.0/final final --private
hf upload d4yvid/qwen-lb-fim-0.5b runs/sweep-b1.0/eval.json eval.json --private
```

Use the run folder of the selected target. `final/` is the MLX model (fp32) for
more training or eval. `model.lbf` is the file for the runner. Add a model card
(`README.md`) that names the base model, the bit target, the eval results and the
license (CC BY-NC 4.0).

To get the weights on another machine:

```sh
hf download d4yvid/qwen-lb-fim-0.5b --local-dir runs/hf-0.5b
```

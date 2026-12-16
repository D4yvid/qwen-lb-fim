# M0: teacher baseline

Model: `Qwen/Qwen2.5-Coder-0.5B` (fp16 base, no fine-tune).
Date: 2026-12-16.

EM and ES score the editor view: the llama.cpp `n_indent` stop, then the llama.vim `s:fim_render` trim (`lbfim/eval/editor.py`). EM_raw scores the raw model output (stop at end-of-text, file separator, or 128 tokens).

## Held-out set

Set: `data/samples/heldout` (2000 samples, seed 1).
Command: `uv run python -m lbfim.eval.run_eval --model Qwen/Qwen2.5-Coder-0.5B --set data/samples/heldout --out runs/m0/heldout.json`

| Lang | n | EM (editor view) | EM_raw | ES (editor view) |
|---|---|---|---|---|
| c | 1200 | 0.168 | 0.104 | 0.402 |
| elixir | 400 | 0.173 | 0.105 | 0.400 |
| zig | 400 | 0.113 | 0.073 | 0.356 |
| total | 2000 | 0.158 | 0.098 | 0.393 |

## Cross-file set

Set: `evalsets/crossfile` (21 hand-made cases, 7 per language).
Command: `uv run python -m lbfim.eval.run_eval --model Qwen/Qwen2.5-Coder-0.5B --set evalsets/crossfile --out runs/m0/crossfile.json`

| Lang | n | EM (editor view) | EM_raw | ES (editor view) |
|---|---|---|---|---|
| c | 7 | 0.429 | 0.429 | 0.811 |
| elixir | 7 | 0.429 | 0.429 | 0.659 |
| zig | 7 | 0.429 | 0.286 | 0.499 |
| total | 21 | 0.429 | 0.381 | 0.656 |

Cross-file pass rate: 9/21 (0.429) in the editor view, 8/21 (0.381) raw.

## Decision (Task 6 step 3)

The bar is EM of at least 25% for each language, and a cross-file pass rate of at least 80%. The base model fails both parts. No language reaches 25% EM, and the cross-file pass rate is 43%. Task 6b (teacher fine-tune) is required.

## Fine-tuned teacher

Task 6b adds its scores here after the full run.

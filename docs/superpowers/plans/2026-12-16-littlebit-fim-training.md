# LittleBit FIM Training Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. Load and apply the `asd-ste100` skill for all text you write.

**Goal:** Train, evaluate and export a LittleBit-compressed Qwen2.5-Coder-0.5B FIM model on this Mac, with MLX.

**Architecture:** A Python package `lbfim` makes FIM samples in the exact token layout that the llama.cpp `/infill` endpoint builds from llama.vim requests. It ports `LittleBitLinear` to MLX, puts it into the mlx-lm Qwen2 model, and trains in two stages (block-wise, then end-to-end distillation from stored teacher logits). A sweep picks the smallest bit target that passes the quality bar. An exporter writes one mmap-ready file for the Swift runner (a separate plan).

**Tech Stack:** Python 3.12, uv, MLX, mlx-lm, Hugging Face `datasets` and `huggingface_hub`, numpy, pytest. PyTorch (CPU) only in tests, as the reference.

**Spec:** `docs/superpowers/specs/2026-12-15-littlebit-fim-design.md`

**Out of scope for this plan:** the Swift runner, Metal kernels and the HTTP server (design 8.7 and 8.8). They get their own plan after Task 15.

## Global Constraints

- Hardware: Apple M2 Pro, 16 GB, shared with the owner's daily work. Training processes call `mx.set_memory_limit(8 * 2**30)` and `mx.set_cache_limit(1 * 2**30)` at start.
- Base model: `Qwen/Qwen2.5-Coder-0.5B` (base, not instruct). Teacher: the same model in fp16.
- Owner decision, 2026-12-16 15:02 -03: the model languages change to C, TypeScript (with TSX), JSX (React), Vue, HTML, CSS. Elixir and Zig are out. Swift and Svelte are out. Plain JavaScript and SCSS are out.
- Languages: C (`.c`, `.h`), TypeScript (`.ts`, `.tsx`, not `.d.ts` as a FIM target), JSX (`.jsx`), Vue (`.vue`), HTML (`.html`, `.htm`), CSS (`.css`).
- Language shares of each split (fixed, Ruling): c 40 percent, typescript 30, vue 10, html 10, jsx 5, css 5.
- Data: `bigcode/the-stack-dedup` folders `data/c`, `data/typescript`, `data/jsx`, `data/vue`, `data/html`, `data/css`. No owner repos.
- Prompt layout: token-for-token equal to llama.cpp `format_prompt_infill` (`tools/server/server-common.cpp`), with `n_ctx = 4096`, `n_batch = 2048`, `n_predict = 128`, `spm_infill = false`.
- Request shape: llama.vim defaults. `n_prefix = 256` lines, `n_suffix = 64` lines, up to 16 chunks, chunk size 16 to 32 lines.
- LittleBit math: same as `SamsungLabs/LittleBit` `quantization/modules/littlebit.py` and `quantization/functions/binary.py` (commit pinned in Task 1). SmoothSign alpha = 100. ITQ on, 50 iterations. Residual on. `kv_factor = 1.0`. Split dim: multiple of 8, minimum 8, cap min(in, out).
- Loss: KL(student, teacher) + 10 * sum of per-layer hidden-state MSE. AdamW, lr 4e-5, warmup 2 percent.
- Embedding: tied, 4-bit, group size 64, frozen, quantized before training.
- Checkpoints: at least every 30 minutes, atomic write (write to temp file, then rename). Resume from the last checkpoint.
- Bit sweep order: 2.0, 1.0, 0.55, 0.3, 0.1. The sweep stops at the first target that fails. The selected model is the smallest passing target. If 2.0 fails: stop and report (the 1.5B model is a new decision for the owner). There is no other fallback target.
- Owner decision, 2026-12-16 11:02: the sweep starts at eff_bit 2.0.
- Quality bar: held-out exact match at least 90 percent of the teacher. Cross-file cases: at least 20, pass rate at least 80 percent.
- Disk: all large data goes under `data/` and `runs/` in the project. Both are in `.gitignore`.

## Review Focus

- **Prompt longer than the context:** the extra chunks must be cut from the front, and prefix and suffix must be cut, exactly as llama.cpp does. Test in Task 2.
- **No extra chunks** (first request after Vim starts): the prompt still has `<|repo_name|>myproject\n` and the current-file separator. 10 percent of samples have no chunks. Test in Tasks 2 and 5.
- **Nothing to complete** (the cursor is at a place where the correct middle is empty): the model must output end-of-text at once. 5 percent of samples have an empty middle. Test in Task 5.
- **Bad source files** (not UTF-8, generated or minified code, files over 1 MB, lines over 1000 characters): the data step skips them. Test in Task 4.
- **Training stops without warning** (sleep, kill, out of memory): resume loses at most 30 minutes, and a stop during a checkpoint write does not damage the last good checkpoint. Test in Task 11.

---

### Task 1: Project setup and the infill prompt builder

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `lbfim/__init__.py`, `lbfim/infill.py`
- Create: `vendor/README.md` (records the pinned LittleBit and llama.cpp commits)
- Test: `tests/test_infill.py`

**Interfaces:**
- Produces:
  - `FimTokens` (dataclass): `rep: int, sep: int, pre: int, suf: int, mid: int, eot: int`. Read from the tokenizer with `convert_tokens_to_ids` for `<|repo_name|>`, `<|file_sep|>`, `<|fim_prefix|>`, `<|fim_suffix|>`, `<|fim_middle|>`, `<|endoftext|>`.
  - `load_tokenizer() -> tuple[Tokenizer, FimTokens]`
  - `InfillRequest` (dataclass): `input_prefix: str, input_suffix: str, prompt: str, input_extra: list[dict]` (each dict has `filename` and `text`).
  - `build_infill_tokens(tok, fim: FimTokens, req: InfillRequest, n_ctx=4096, n_batch=2048, n_predict=128) -> list[int]`

- [ ] **Step 1:** Run `git init` in `/Users/dayvid/projects/littlebit-fim` and commit the existing `docs/` folder. Run `uv init --package --python 3.12`. Add `mlx`, `mlx-lm`, `datasets`, `huggingface_hub`, `numpy`. Add dev deps `pytest`, `torch` (CPU wheels). Clone `SamsungLabs/LittleBit` and `ggml-org/llama.cpp` (sparse, `tools/server` only) into `vendor/` at their current commits. Write the commit hashes in `vendor/README.md`. Add `vendor/`, `data/`, `runs/` to `.gitignore`.
- [ ] **Step 2: Write the failing tests**

```python
def test_layout_with_two_chunks():
    tok, f = load_tokenizer()
    req = InfillRequest("int x;\n", "\n}\n", "  ret", [
        {"filename": "a.h", "text": "enum E { A, B };\n"},
        {"filename": "b.c", "text": "void f(void);\n"}])
    t = build_infill_tokens(tok, f, req)
    enc = lambda s: tok.encode(s, add_special_tokens=False)
    assert t == ([f.rep] + enc("myproject\n")
                 + [f.sep] + enc("a.h\n") + enc("enum E { A, B };\n")
                 + [f.sep] + enc("b.c\n") + enc("void f(void);\n")
                 + [f.sep] + enc("filename\n")
                 + [f.pre] + enc("int x;\n") + enc("  ret")
                 + [f.suf] + enc("\n}\n") + [f.mid])

def test_no_chunks_keeps_repo_and_current_file_header():
    tok, f = load_tokenizer()
    t = build_infill_tokens(tok, f, InfillRequest("a", "b", "", []))
    assert t[0] == f.rep and f.sep in t and t[-1] == f.mid

def test_truncation_matches_llama_cpp_rules():
    tok, f = load_tokenizer()
    big = "x = 1\n" * 5000
    req = InfillRequest(big, big, "", [{"filename": "z.zig", "text": big}])
    t = build_infill_tokens(tok, f, req)
    pre_i, suf_i = t.index(f.pre), t.index(f.suf)
    assert suf_i - pre_i - 1 == 3 * (2048 // 4)          # prefix take, prompt empty
    assert len(t) - suf_i - 2 == 2048 // 4 - 2            # suffix take
    assert pre_i == 4096 - 2048 - 2 * 128                 # extra take (last tokens)
```

- [ ] **Step 3:** Run `uv run pytest tests/test_infill.py -v`. Expected: FAIL (module not found).
- [ ] **Step 4:** Implement `lbfim/infill.py`. Port `format_prompt_infill` from `vendor/llama.cpp/tools/server/server-common.cpp` line by line. Each piece is tokenized on its own and the token lists are joined. Do not tokenize the joined string. Keep the literal `"myproject\n"` and `"filename\n"`, as llama.cpp does. Qwen adds no BOS.
- [ ] **Step 5:** Run the tests. Expected: PASS.
- [ ] **Step 6:** Commit: `git add -A && git commit -m "Add project setup and llama.cpp infill prompt builder"`

### Task 2: llama.vim request maker

**Files:**
- Create: `lbfim/vimreq.py`
- Test: `tests/test_vimreq.py`

**Interfaces:**
- Consumes: `InfillRequest` (Task 1).
- Produces: `make_request(text: str, cursor: int, chunks: list[tuple[str, str]], n_prefix=256, n_suffix=64) -> InfillRequest`. `cursor` is a character offset into `text`. `chunks` is a list of (filename, chunk text).

- [ ] **Step 1: Write the failing tests**

```python
def test_split_at_cursor_like_llama_vim():
    text = "l1\nl2\nab|cd\nl4\n".replace("|", "")
    r = make_request(text, text.index("cd"), [])
    assert r.input_prefix == "l1\nl2\n"
    assert r.prompt == "ab"
    assert r.input_suffix == "cd\nl4\n"

def test_prefix_and_suffix_line_limits():
    text = "".join(f"{i}\n" for i in range(1000))
    r = make_request(text, text.index("500\n"), [])
    assert r.input_prefix.count("\n") == 256
    assert r.input_suffix.count("\n") == 64 + 1   # rest of current line + 64 lines

def test_chunks_become_input_extra_in_order():
    r = make_request("x", 0, [("a.ex", "A"), ("b.ex", "B")])
    assert r.input_extra == [{"filename": "a.ex", "text": "A"}, {"filename": "b.ex", "text": "B"}]
```

- [ ] **Step 2:** Run `uv run pytest tests/test_vimreq.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement `make_request`. Copy the exact join and newline rules from `llama.vim` `s:fim_ctx_local` (`autoload/llama.vim`, around lines 810 to 860 at the commit in `vendor/README.md`; clone `ggml-org/llama.vim` into `vendor/` too). If the source differs from the tests above, the source wins: update the tests and write the reason in the commit message.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:** Commit: `git commit -am "Add llama.vim request maker"`

### Task 3: Evaluation harness and cross-file test cases

**Files:**
- Create: `lbfim/eval/metrics.py`, `lbfim/eval/generate.py`, `lbfim/eval/run_eval.py`
- Create: `evalsets/crossfile/*.json` (at least 20 cases: at least 7 each for C, Elixir and Zig)
- Test: `tests/test_metrics.py`

**Interfaces:**
- Consumes: `build_infill_tokens`, `make_request`.
- Produces:
  - Case file format: `{"id": str, "lang": "c"|"elixir"|"zig", "file": str, "text": str, "cursor": int, "chunks": [[filename, text], ...], "expected": str}`
  - `exact_match(pred: str, ref: str) -> bool`. Compare after `rstrip()` of each line and of the whole string.
  - `edit_sim(pred: str, ref: str) -> float`. Value is 1 - Levenshtein / max(len). Two empty strings give 1.0.
  - `generate(model, tok, fim, tokens: list[int], max_new=128) -> str`. Greedy. Stop at `fim.eot`, at `fim.sep`, or after 128 tokens.
  - CLI: `uv run python -m lbfim.eval.run_eval --model <path or hf id> --set <dir or shard> --out runs/<name>/eval.json`. The output has EM and ES per language and in total, plus the pass rate on cross-file cases.

- [ ] **Step 1: Write failing tests** for `exact_match` (trailing spaces are ignored, other differences are not) and `edit_sim` (`edit_sim("abc", "abd") == pytest.approx(2/3)`, `edit_sim("", "") == 1.0`).
- [ ] **Step 2:** Run `uv run pytest tests/test_metrics.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement `metrics.py` and `generate.py`. Load the model with `mlx_lm.load`. Use the mlx-lm KV cache.
- [ ] **Step 4:** Write the cross-file cases by hand. Each case needs a symbol from a chunk to be correct. Include: a C `switch` on an enum from a `.h` chunk (the owner's example), a C struct field access, an Elixir pattern match on a struct from another module, an Elixir `case` on atoms that another module returns, a Zig `switch` on an `enum` from an `@import` file, and a Zig struct init. Each `expected` value is at most 128 tokens.
- [ ] **Step 5:** Run the tests. Expected: PASS.
- [ ] **Step 6:** Run `uv run python -m lbfim.eval.run_eval --model Qwen/Qwen2.5-Coder-0.5B --set evalsets/crossfile --out runs/m0/crossfile.json`. Expected: the file is written. Record the pass rate in `runs/m0/NOTES.md`. This is the first teacher score.
- [ ] **Step 7:** Commit: `git add lbfim/eval evalsets tests/test_metrics.py && git commit -m "Add FIM evaluation harness and cross-file cases"`

### Task 4: Source data download and repo split

**Files:**
- Create: `lbfim/data/stack.py`, `lbfim/data/zigstd.py`, `lbfim/data/filters.py`
- Test: `tests/test_filters.py`

**Interfaces:**
- Produces:
  - `keep_file(path: str, content: bytes) -> bool`
  - Repo store: `data/repos/{lang}/{split}/{shard:04d}.jsonl`. Each line is `{"repo": str, "lang": str, "files": [{"path": str, "text": str}]}`. `split` is `train` or `heldout`.
  - CLI: `uv run python -m lbfim.data.stack --lang c|elixir|zig --max-repos N` and `uv run python -m lbfim.data.zigstd --version <x.y.z>`.

**Owner step before this task:** accept the terms of `bigcode/the-stack-dedup` on Hugging Face. Then run `! uvx hf auth login` in the Claude session.

- [ ] **Step 1: Write failing tests**: `keep_file` rejects files that contain any Qwen special-token string (`<|endoftext|>`, `<|fim_prefix|>`, `<|fim_middle|>`, `<|fim_suffix|>`, `<|fim_pad|>`, `<|repo_name|>`, `<|file_sep|>`, `<|im_start|>`, `<|im_end|>`), invalid UTF-8, size over 1 MB, any line over 1000 characters, a share of letters and digits under 25 percent, and files with `generated` or `DO NOT EDIT` in the first 5 lines. It accepts a normal 50-line `.zig` file.
- [ ] **Step 2:** Run `uv run pytest tests/test_filters.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement `filters.py`. Implement `stack.py`: stream with `datasets.load_dataset("bigcode/the-stack-dedup", data_dir=f"data/{lang}", split="train", streaming=True)`. Group rows by `max_stars_repo_name`. Keep repos with at least 2 kept files. Assign a repo to `heldout` when `int(sha1(repo).hexdigest(), 16) % 50 == 0` (2 percent). Default `--max-repos`: c 20000, elixir all, zig all.
- [ ] **Step 4:** Implement `zigstd.py`: download the source tarball of the given release from ziglang.org. Store `lib/std/**/*.zig` as one repo named `ziglang/zig-std-<version>` in `train`.
- [ ] **Step 5:** Run the tests. Expected: PASS.
- [ ] **Step 6:** Run the three `stack` downloads and `zigstd` (use the latest stable Zig release). Write repo, file and byte counts per language and split to `data/repos/STATS.md`. Expected: no split is empty.
- [ ] **Step 7:** Commit the code only: `git add lbfim/data tests/test_filters.py && git commit -m "Add Stack v1 and Zig std data download"`

### Task 5: FIM sample generator

**Files:**
- Create: `lbfim/data/links.py`, `lbfim/data/samples.py`
- Test: `tests/test_links.py`, `tests/test_samples.py`

**Interfaces:**
- Consumes: the repo store (Task 4), `make_request`, `build_infill_tokens`.
- Produces:
  - `linked_files(lang: str, target: dict, repo_files: list[dict]) -> list[dict]`. Rules: C uses `#include "x.h"` (match on basename). Elixir uses `alias`, `import` and `use` module names, matched to `defmodule` in other files. Zig uses `@import("x.zig")`, matched on the relative path.
  - `Sample` (dataclass): `tokens: np.ndarray[int32]`, `n_prompt: int`, `middle: str`, `lang: str`, `span_kind: str`, `n_chunks: int`
  - Shards: `data/samples/{split}/{shard:05d}.npz` with arrays `tokens` (concatenated), `offsets`, `n_prompt`, plus a `meta.jsonl` (middle, lang, span_kind, n_chunks, text, cursor) for each shard. `text` and `cursor` are the target file text and cursor that Task 3 `editor_view(pieces, text, cursor)` needs. Add a heldout shard loader to `lbfim/eval/run_eval.py` that uses them.
  - CLI: `uv run python -m lbfim.data.samples --split train|heldout --n N --seed S`

- [ ] **Step 1: Write failing tests** for `linked_files`: one test per language, with a 3-file repo where one file links to another and one does not.
- [ ] **Step 2: Write failing tests** for the sample mix over 2000 samples with a fixed seed. Chunk-style samples are 80 percent (plus or minus 3). Samples with no chunks are 10 percent (plus or minus 3). Samples with an empty middle are 5 percent (plus or minus 2). No sample is over 4096 + 128 tokens. Each sample ends with the middle tokens and `fim.eot`. At least 30 percent of chunk samples have a chunk from a linked file.
- [ ] **Step 3:** Run `uv run pytest tests/test_links.py tests/test_samples.py -v`. Expected: FAIL.
- [ ] **Step 4:** Implement. Rules:
  - Target file: any kept file. Cursor: a random position, with an extra weight of 3 for positions just before an identifier that is defined in a linked file.
  - Middle kinds (equal weight): rest of the line; 1 to 8 full lines; the rest of a block up to the closing `}` or `end`; a random span of 1 to 200 characters. Empty middle is its own kind (5 percent).
  - Chunk samples: 1 to 16 chunks of 16 to 32 lines each. Take them from linked files first, then from other files in the repo. Order them by "last used" so linked chunks are near the end, as the llama.vim ring buffer does.
  - Full-file samples: 1 to 5 whole files, with linked files first.
  - Token layout: `build_infill_tokens(...)` + middle tokens + `[fim.eot]`.
- [ ] **Step 5:** Run the tests. Expected: PASS.
- [ ] **Step 6:** Generate `heldout` with 2000 samples and `train` with 100M tokens. Split the train set so that each language is at least 20 percent of the tokens (Elixir and Zig repos are used again when they are too small). Write the token counts to `data/samples/STATS.md`.
- [ ] **Step 7:** Commit the code only: `git commit -am "Add cross-file FIM sample generator"`

### Task 6: Teacher baseline (M0) and the teacher decision

**Files:**
- Create: `runs/m0/NOTES.md` (not committed), `docs/results/m0-baseline.md` (committed)

- [ ] **Step 1:** Run `uv run python -m lbfim.eval.run_eval --model Qwen/Qwen2.5-Coder-0.5B --set data/samples/heldout --out runs/m0/heldout.json`.
- [ ] **Step 2:** Write `docs/results/m0-baseline.md` with EM and ES per language, and the cross-file pass rate from Task 3.
- [ ] **Step 3: Decision.** If the cross-file pass rate is at least 80 percent and the EM of each language is at least 25 percent, use the base model as the teacher. Go to Task 7. If not, do Task 6b first.
- [ ] **Step 4:** Commit: `git add docs/results/m0-baseline.md && git commit -m "Record M0 teacher baseline"`

### Task 6b (do only if Task 6 says so): Fine-tune the teacher

**Files:**
- Create: `lbfim/train/finetune_teacher.py`

**Interfaces:**
- Produces: `runs/teacher-ft/` (an mlx-lm model folder). All later tasks use this folder as the teacher and the student start point.

- [ ] **Step 1:** Implement a full fine-tune with the mlx-lm model. Use cross-entropy on the middle and `eot` tokens only (positions from `n_prompt`). Use AdamW at lr 1e-5, 20M train tokens, and the memory limits from Global Constraints. Use the checkpoint code from Task 11 when it exists. Until then, save each 30 minutes with `mx.save_safetensors` and an atomic rename.
- [ ] **Step 2:** Run it. Then run Task 6 Step 1 on `runs/teacher-ft`. Expected: the Task 6 Step 3 bar passes. If it does not, stop and report to the owner. A 1.5B teacher is the owner's decision.
- [ ] **Step 3:** Add the new scores to `docs/results/m0-baseline.md` and commit.

### Task 7: SmoothSign and the LittleBit layer in MLX

**Files:**
- Create: `lbfim/littlebit.py`
- Test: `tests/test_littlebit_parity.py`

**Interfaces:**
- Produces:
  - `smooth_sign(x: mx.array, alpha: float = 100.0) -> mx.array`, built with `mx.custom_function` and a custom VJP. Forward: +1 where x >= 0, else -1. Backward: `g * alpha * (1 - tanh(alpha * x)**2)`.
  - `estimate_split_dim(a, b, eff_bit, residual) -> float | None`, `finalize_split_dim(f, default=1024, min_dim=8) -> int`, `compute_eff_bits(a, b, s, residual) -> float`. Same formulas as the reference.
  - `class LittleBitLinear(nn.Module)`: `__init__(in_features, out_features, split_dim, bias: bool, residual=True)`. Parameters `U, V, u1, u2, v1, v2` and `U_R, V_R, u1_R, u2_R, v1_R, v2_R` with the reference shapes. Optional `bias`. `__call__(x)` gives `((((x * v2) @ sign(V).T) * (v1 * u2)) @ sign(U).T) * u1` plus the residual term plus bias.

- [ ] **Step 1: Write failing tests**
  - `test_split_dim_matches_reference`: for (a, b) in [(896, 896), (896, 128), (896, 4864), (4864, 896)] and eff_bit in [2.0, 1.0, 0.55, 0.3, 0.1], the result is equal to the reference `LittleBitLinear._estimate_split_dim` and `_finalize_split_dim` (import from `vendor/LittleBit`), and the cap at min(a, b) holds.
  - `test_forward_matches_reference`: give random parameters to the reference torch layer (`do_train=False`, `quant_func=SmoothSign`) and the same values to the MLX layer. For a random `x` of shape (3, 896), the outputs agree with `atol=1e-4` in fp32.
  - `test_backward_matches_reference`: the gradients for `V`, `U`, `v1`, `u1` agree with `rtol=1e-3`.
- [ ] **Step 2:** Run `uv run pytest tests/test_littlebit_parity.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement `lbfim/littlebit.py`.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:** Commit: `git commit -am "Port LittleBitLinear and SmoothSign to MLX"`

### Task 8: LittleBit initialization (SVD, ITQ, rank-one, residual)

**Files:**
- Modify: `lbfim/littlebit.py`
- Test: `tests/test_littlebit_init.py`

**Interfaces:**
- Produces: `LittleBitLinear.from_dense(W: mx.array, bias: mx.array | None, eff_bit: float, residual=True, itq_iters=50, seed=0) -> LittleBitLinear`

- [ ] **Step 1: Write failing tests**
  - `test_init_error_close_to_reference`: for a random (896, 896) W with a decaying spectrum (`W = A @ diag(0.97**i) @ B`), the relative Frobenius error of the MLX layer's `W_hat` is at most 1.05 times the reference error at eff_bit 1.0 and 0.3. The reference runs on CPU with the same W.
  - `test_itq_lowers_error`: the error with `itq_iters=50` is lower than with `itq_iters=0`.
- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement `from_dense`. Use `mx.linalg.svd(W, stream=mx.cpu)` and keep the top `split_dim` values. Steps: sqrt(S) split into U and V. ITQ rotation on `concat([U, V.T])`. Rank-one SVD of `|U|` and `|V|` for the scale vectors. The residual is `W` minus the first approximation, then do the same steps on it. Port the order of operations from the reference `_decompose_matrix` and `_initialize_parameters`.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:** Commit: `git commit -am "Add LittleBit initialization with ITQ"`

### Task 9: Convert the Qwen2 model

**Files:**
- Create: `lbfim/convert.py`
- Test: `tests/test_convert.py`

**Interfaces:**
- Consumes: `LittleBitLinear.from_dense`.
- Produces:
  - `convert_model(model, eff_bit: float) -> model`. Replaces `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` in each decoder layer, and keeps the biases. Replaces `model.model.embed_tokens` with `nn.QuantizedEmbedding` (bits 4, group 64). The tied output uses `embed_tokens.as_linear`.
  - `freeze_non_littlebit(model) -> None`. Only LittleBit parameters and biases can train.
  - `littlebit_bits(model) -> dict` with the real bit count per layer and in total.

- [ ] **Step 1: Write failing tests** on the real 0.5B model at eff_bit 1.0: the output logits have the same shape as the base model's. No `nn.Linear` is left in the decoder layers. The total of `littlebit_bits` divided by the number of linear weights is between 0.9 and 1.1. The trainable parameter names all come from LittleBit layers or biases.
- [ ] **Step 2:** Run `uv run pytest tests/test_convert.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement `convert.py`. Convert one layer at a time and call `mx.eval` after each one, so peak memory stays low.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:** Commit: `git commit -am "Convert Qwen2 linears to LittleBit and quantize embedding"`

### Task 10: Stored teacher logits

**Files:**
- Create: `lbfim/teacher.py`
- Test: `tests/test_teacher.py`

**Interfaces:**
- Produces:
  - CLI: `uv run python -m lbfim.teacher --teacher <path> --split train --k 32`. It writes `data/teacher/{split}/{shard:05d}.npz` with `ids` (int32, [n_tokens, 32]) and `logits` (fp16, [n_tokens, 32]), with rows aligned to the sample shards.
  - `TeacherShard.topk(sample_index) -> tuple[np.ndarray, np.ndarray]`
  - `topk_kl(student_logits: mx.array, ids: mx.array, t_logits: mx.array) -> mx.array`: KL over the top-k set. Renormalize the teacher's top-k with a softmax. Use the student's log-softmax over the full vocabulary, gathered at `ids`.

- [ ] **Step 1: Write failing tests**: when the student logits equal the teacher logits, `topk_kl` is 0 within 1e-5. With k equal to the full vocabulary of a tiny model (vocab 64), `topk_kl` equals the full KL within 1e-4. A writer and reader round trip gives the same arrays.
- [ ] **Step 2:** Run `uv run pytest tests/test_teacher.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement. The teacher runs in fp16 with batch 1 and 4096 tokens.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:** Run the CLI on the train and heldout splits. It runs in the background. It must continue from the last finished shard after a restart.
- [ ] **Step 6:** Commit: `git commit -am "Add stored top-k teacher logits"`

### Task 11: Checkpoints and block-wise training (stage 2)

**Files:**
- Create: `lbfim/train/checkpoint.py`, `lbfim/train/blockwise.py`
- Test: `tests/test_checkpoint.py`, `tests/test_blockwise.py`

**Interfaces:**
- Produces:
  - `save_checkpoint(dir: Path, model, optimizer, state: dict) -> None`. Writes to `dir/tmp-<n>`, then renames it to `dir/step-<n>`, then removes all `step-*` folders except the last 2. `state` holds step, stage, block index, data position and RNG state.
  - `load_latest(dir: Path, model, optimizer) -> dict | None`
  - CLI: `uv run python -m lbfim.train.blockwise --teacher <path> --eff-bit F --run runs/<name> --tokens-per-block N`

- [ ] **Step 1: Write failing tests**
  - `test_resume_equals_uninterrupted`: on a tiny Qwen2 config (2 layers, hidden 64), 20 steps without a stop and 10 + resume + 10 give the same parameters within 1e-6.
  - `test_partial_write_is_ignored`: a leftover `tmp-*` folder is not loaded, and the last `step-*` folder is loaded.
  - `test_blockwise_loss_goes_down`: on the tiny model, the block 0 MSE after 50 steps is less than half of the MSE at step 0.
- [ ] **Step 2:** Run `uv run pytest tests/test_checkpoint.py tests/test_blockwise.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement. For block i: compute the teacher hidden state into block i on the fly (the teacher stays in memory in fp16, about 1 GB). Train only student block i on MSE against the teacher block output. Settings: AdamW lr 4e-5, warmup 2 percent of the block's steps. Save a checkpoint each 30 minutes and at the end of each block. Set the memory limits from Global Constraints.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:** Commit: `git commit -am "Add atomic checkpoints and block-wise LittleBit training"`

### Task 12: End-to-end distillation (stage 3)

**Files:**
- Create: `lbfim/train/e2e.py`
- Test: `tests/test_e2e.py`

**Interfaces:**
- Consumes: `topk_kl`, `TeacherShard`, the checkpoint functions, `convert_model`.
- Produces: CLI `uv run python -m lbfim.train.e2e --from runs/<name> --eff-bit F --tokens N [--l2l]`. It writes `runs/<name>/final/` (MLX safetensors and `config.json` with `eff_bit`, the split dims and the git commit).

- [ ] **Step 1: Write a failing test**: on the tiny model with stored top-k logits from a tiny teacher, the loss after 50 steps is lower than at step 0, and `final/` loads back with the same logits.
- [ ] **Step 2:** Run `uv run pytest tests/test_e2e.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement. Loss = `topk_kl` over all positions. With `--l2l`, add `10 * sum(MSE)` of the hidden states against an online teacher. This is off by default, because of the 8 GB limit. Use gradient checkpointing for each block (`mx.checkpoint`), micro-batch 1, sequence 4096 and gradient accumulation 8. Use the same settings for checkpoints and memory as Task 11.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:** Commit: `git commit -am "Add end-to-end top-k distillation"`

### Task 13: Smoke run (M3)

**Files:**
- Create: `scripts/smoke.sh`, `docs/results/m3-smoke.md`

- [ ] **Step 1:** Write `scripts/smoke.sh`. At eff_bit 1.0 it runs block-wise training with 20k tokens per block, then end-to-end training with 500k tokens, then `run_eval` on heldout and crossfile. It records tokens per second for each stage and the peak memory (`mx.get_peak_memory()` in the training logs).
- [ ] **Step 2:** Run it. Expected: it ends without an error. The peak memory is at most 8 GB. The end-to-end loss goes down.
- [ ] **Step 3:** Write `docs/results/m3-smoke.md`. Include the measured speeds, the peak memory, and an estimate of the time for the full sweep at 100M end-to-end tokens and 2M block-wise tokens per block. Report it to the owner.
- [ ] **Step 4:** Commit: `git add scripts docs/results/m3-smoke.md && git commit -m "Add smoke run and results"`

### Task 14: Bit-target sweep (M4)

**Files:**
- Create: `lbfim/sweep.py`, `docs/results/m4-sweep.md`
- Test: `tests/test_sweep.py`

**Interfaces:**
- Produces:
  - `passes(eval: dict, teacher_eval: dict) -> bool`. True when total EM >= 0.9 * teacher total EM, and the cross-file pass rate >= 0.8, and the cross-file set has at least 20 cases.
  - `next_target(history: list[tuple[float, bool]]) -> float | None`. It implements the order in Global Constraints.
  - CLI: `uv run python -m lbfim.sweep --teacher <path> --tokens 100000000`. It runs blockwise, e2e and eval for each target. It can continue after a restart.

- [ ] **Step 1: Write failing tests** for `next_target`: `[] -> 2.0`, `[(2.0, True)] -> 1.0`, `[(2.0, False)] -> None`, `[(2.0, True), (1.0, True), (0.55, False)] -> None`, `[(2.0, True), (1.0, True), (0.55, True), (0.3, True), (0.1, True)] -> None`. Also write tests for `passes` at the exact limit values.
- [ ] **Step 2:** Run `uv run pytest tests/test_sweep.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement `sweep.py`.
- [ ] **Step 4:** Run the tests. Expected: PASS. Commit: `git commit -am "Add bit-target sweep driver"`
- [ ] **Step 5:** Run the sweep in the background (`nohup` with `caffeinate -i`). This takes days.
- [ ] **Step 6:** Write `docs/results/m4-sweep.md`. For each target, give the bits, the model size in MB, EM and ES per language, the cross-file pass rate and the pass result. Name the selected target: the smallest one that passes. If none passes, write that and stop for an owner decision.
- [ ] **Step 7:** Commit: `git add docs/results/m4-sweep.md && git commit -m "Record bit-target sweep results"`

### Task 15: Export to the runner file format

**Files:**
- Create: `lbfim/export.py`, `lbfim/lbf_reader.py`, `docs/lbf-format.md`
- Test: `tests/test_export.py`

**Interfaces:**
- Consumes: `runs/<name>/final/`.
- Produces:
  - File layout (`.lbf`): bytes 0 to 7 are the magic `LBFIM\0\0\1`. Bytes 8 to 15 are the header length H (uint64, little endian). Then H bytes of UTF-8 JSON: `{"config": {...}, "tensors": {name: {"dtype": "u32"|"f16"|"u8", "shape": [...], "offset": int, "nbytes": int}}}`. Each tensor offset is a multiple of 256 (ledger ruling, 2026-12-16).
  - Binary factors: `U`, `V`, `U_R` and `V_R` are stored as `u32` rows. Bits are LSB first. Bit 0 is +1 and bit 1 is -1. Rows are padded with bit 0. This is the same as `binary_packer.py`.
  - Scale vectors, biases and norm weights: `f16`. Embedding: the MLX 4-bit packed `u32` weight, plus the `f16` scales and biases (group 64).
  - `export(run_dir: Path, out: Path) -> None`, `read_lbf(path: Path) -> tuple[dict, dict[str, np.ndarray]]` (it uses `np.memmap`).
  - `docs/lbf-format.md` is the reference for the Swift plan.

- [ ] **Step 1: Write failing tests**
  - `test_roundtrip_bits`: unpacked `U` from the file equals `sign(U)` of the trained layer for each layer.
  - `test_alignment`: each offset % 256 == 0.
  - `test_reference_forward_from_file`: a numpy forward pass of block 0 that uses only `read_lbf` output matches the MLX block 0 within `atol=1e-2` (fp16).
  - `test_file_size`: for eff_bit 1.0 the file is under 140 MB.
- [ ] **Step 2:** Run `uv run pytest tests/test_export.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement `export.py`, `lbf_reader.py` and `docs/lbf-format.md`.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:** Export the selected model from Task 14 to `runs/final/model.lbf`. Run the full test suite: `uv run pytest -v`. Expected: all tests pass.
- [ ] **Step 6:** Commit: `git add lbfim/export.py lbfim/lbf_reader.py docs/lbf-format.md tests/test_export.py && git commit -m "Add LBF exporter for the Swift runner"`

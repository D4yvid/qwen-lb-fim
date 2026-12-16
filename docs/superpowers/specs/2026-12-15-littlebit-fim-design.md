# LittleBit FIM: a sub-1-bit code completion model for a Mac

Date: 2026-12-15
Status: approved by the owner on 2026-12-16

## 1. Intent

The owner wants a code completion model that runs on their own Mac and uses as little memory as possible.
The model fills in code at the cursor (FIM, fill-in-the-middle).
The editor gives the model the recently opened files as context.
The model must use that context.

Example: the owner writes a `switch` on an enum value. The file `enum.h` is open.
The model must complete the `case` labels with the values from `enum.h`.

The owner accepts the cost of retraining to get the smallest model that is still good.
The owner cannot rent a GPU. All training runs on the Mac.

## 2. Goals

- G1. One FIM model that uses cross-file context, compressed with LittleBit (latent factorization with binary factors).
- G2. A training program that runs on this Mac (Apple M2 Pro, 16 GB unified memory, 16-core GPU), written with MLX in Python.
- G3. A sweep over bit targets. Keep the smallest model that passes the quality bar (section 9).
- G4. An inference runner in Swift with custom Metal kernels. It memory-maps the weights and keeps total RAM use low.
- G5. A local HTTP server that editor plugins can call for completions.

## 3. Non-goals

- No agent or chat model. No tool calling. (The owner put this out of scope on 2026-12-15.)
- No training on rented or NVIDIA GPUs.
- No support for other hardware than Apple Silicon in the runner.
- No new editor plugin. We use an existing plugin that speaks the server API (section 8.4).
- No commercial use. The LittleBit code is CC BY-NC 4.0.

## 4. Anti-goals (failure, even if the code works)

- The compressed model ignores the cross-file context. The enum example in section 1 fails.
- The model output is broken code most of the time. A small model that is useless is a failure.
- The runner uses more RAM than a 4-bit build of the same model in a normal runtime (for example llama.cpp Q4_K_M). Then the work gave no memory benefit.
- Completion latency is too slow to use while typing (target in section 9).

## 5. Constraints

- Hardware: Apple M2 Pro, 16 GB RAM, 16-core GPU, about 260 GB free disk.
- Training framework: MLX (Python). The owner chose this on 2026-12-15.
- Runner language: Swift and Metal.
- Reference method: SamsungLabs/LittleBit (LittleBit, NeurIPS 2025, and LittleBit-2, ICML 2026). License CC BY-NC 4.0.
- The original LittleBit code needs CUDA and DeepSpeed. We port the method, not the code.

## 6. Approaches considered

Training program:

- A. MLX in Python. **Chosen by the owner.** MLX computes gradients on Metal, loads Qwen models and tokenizers, and has a 4-bit quantizer. The LittleBit layer is a small port.
- B. MLX Swift. One language for all parts, but fewer tools for data preparation and evaluation. More time to build.
- C. The original PyTorch code on MPS. Slower, uses more memory, and some operations (for example `svd_lowrank`) fall back to the CPU.

Runner:

- Swift and Metal, written from the start. **Owner requirement.** It gives full control of memory (mmap, no allocator cache).
- MLX Swift and llama.cpp were not chosen. MLX Swift adds a runtime that we do not need. llama.cpp needs a new tensor type in C++, plus changes to its graph.

## 7. Base model

My call: **Qwen2.5-Coder-0.5B (base model, not instruct).**

Reasons:

- It was trained with a repo-level FIM format. The prompt lists other files, then the file with the gap. This is the exact use case.
- It is small enough to train on 16 GB with an fp16 teacher in memory.
- Config: hidden size 896, 24 layers, 14 query heads, 2 KV heads, head dim 64, MLP size 4864, vocabulary 151,936, tied input and output embeddings.

Prompt format (from Qwen2.5-Coder):

```
<|repo_name|>{repo}
<|file_sep|>{path of context file 1}
{text}
<|file_sep|>{path of context file 2}
{text}
<|file_sep|>{path of current file}
<|fim_prefix|>{code before cursor}<|fim_suffix|>{code after cursor}<|fim_middle|>
```

The builder must check this format against the Qwen2.5-Coder documentation before data generation.

If the 0.5B model cannot reach the quality bar at any bit target, the next step is Qwen2.5-Coder-1.5B. That model needs about 3 times more training time.

## 8. Design

### 8.1 Where memory goes (0.5B model)

| Part | fp16 | After this project |
|---|---|---|
| Linear layers (about 360M weights) | about 720 MB | about 45 MB at 1.0 bit, about 4.5 MB at 0.1 bit |
| Embedding table (136M weights, tied with output) | about 272 MB | about 70 MB at 4-bit |
| Context cache, 8k tokens | about 100 MB | about 50 MB at 8-bit |

The embedding table is larger than all compressed linear layers. The design compresses it too (8.3, step 1).

### 8.2 The LittleBit layer in MLX

Port `LittleBitLinear` from `quantization/modules/littlebit.py`. Port `SmoothSign` from `quantization/functions/binary.py`.

Forward pass (same as the reference):

```
y = ((((x * v2) @ sign(V).T) * (v1 * u2)) @ sign(U).T) * u1
```

With residual on, add a second term with `V_R, U_R, v2_R, v1_R, u2_R, u1_R`.

- `sign(x)` gives +1 for x >= 0, and -1 for x < 0.
- `SmoothSign` backward: `grad * alpha * (1 - tanh(alpha * x)^2)`, alpha = 100. Use `mx.custom_function` with a custom VJP.
- Split dimension (rank) from the bit target: use `_estimate_split_dim`, `_finalize_split_dim` and `_compute_eff_bits` exactly as in the reference. Round down to a multiple of 8, minimum 8, cap at min(in, out).
- Initialization: truncated SVD of W, sqrt(S) split into U and V. LittleBit-2 ITQ rotation on (U, V) (`use_itq`, 50 iterations). Rank-one SVD of |U| and |V| to get the scale vectors. Residual factors from W minus the first approximation.
- MLX has `mx.linalg.svd` on the CPU stream. The init runs once per layer. CPU speed is acceptable.
- `kv_factor` (bit-budget multiplier for `k_proj` and `v_proj`): keep at 1.0 unless the sweep shows a need.
- The parity test: with the same parameters, the MLX layer and the PyTorch reference layer (CPU) give the same output within fp32 tolerance.

### 8.3 Training

Step 1. Embedding. Quantize the tied embedding table to 4-bit (MLX group quantization, group size 64) before training. Freeze it. The student then learns with the final embedding in place.

Step 2. Block-wise reconstruction. For each of the 24 decoder blocks, in order: the input is the teacher hidden state into that block. Train the student block so that its output matches the teacher block output (MSE). Only one student block is trainable at a time. Memory use is low.

Step 3. End-to-end distillation. Train all LittleBit layers together. Loss = KL(student logits, teacher logits) + 10 * sum of per-layer hidden-state MSE. This is the reference loss (`utils/kd_utils.py`, `l2l_loss_scale = 10`). The fp16 teacher (about 1 GB) stays in memory and runs online.

Settings to start from (reference values): AdamW, lr 4e-5, warmup 2 percent. Norm layers, the embedding and the rotary settings stay frozen.

Shared Mac (owner, 2026-12-16): the owner uses the Mac for other work during training. Training uses at most 8 GB (set the MLX memory limit) (my call). It saves a checkpoint at least every 30 minutes, and it can stop and continue from the last checkpoint. With this limit, step 3 probably needs the stored-logit option below.

No deadline (owner, 2026-12-16). Training can run in the background for as long as the sweep needs.

Memory control: gradient checkpointing per block, fp16 or bf16 activations, sequence length 4096 tokens, micro-batch size 1 with gradient accumulation. The builder sets the exact values from a smoke run.

Option if step 3 is too slow: run the teacher once and store its top-32 logits per token on disk (about 192 bytes per token). Then the KL term uses the stored logits. The hidden-state term then needs the teacher online, or the builder drops it in step 3, because step 2 already used it.

Time estimate (not measured): about 1 day for 100M tokens at 1.0 bit on this Mac. Lower bit targets have fewer trainable values and train faster. Milestone M3 measures the real speed.

### 8.4 Training data

Each sample is one FIM prompt in the format of section 7, plus the correct middle.

Sources:
- Languages (owner, 2026-12-16 15:02 -03): **C, TypeScript (with TSX), JSX (React), Vue, HTML and CSS**. Elixir and Zig are out. Swift and Svelte are out. Plain JavaScript and SCSS are out. C headers (`.h`) count as C. A `.d.ts` file is not a FIM target, but it can be a linked file.
- Language shares of each split (fixed, owner Ruling): C 40 percent, TypeScript 30, Vue 10, HTML 10, JSX 5, CSS 5.
- The owner's own repos are NOT used (owner, 2026-12-16).
- Main source: Hugging Face dataset `bigcode/the-stack-dedup` (The Stack v1, permissive licenses only), folders `data/c`, `data/typescript`, `data/jsx`, `data/vue`, `data/html` and `data/css`. Each row has `max_stars_repo_name` and `max_stars_repo_path`. Group rows by repo to make cross-file samples. The dataset is gated. The owner must accept its terms on Hugging Face and log in with a token.
- The Stack v2 is not used. Its Hugging Face copy has only file IDs, and the file contents are on Software Heritage S3.

M0 must score each language separately.

Context-file selection uses each language's links: `#include` for C. Relative `import`/`export ... from`, `import()` and `require()` for TypeScript and JSX, the same inside `<script>` blocks for Vue. `<link rel="stylesheet">` and `<script src>` for HTML. `@import` for CSS.

Sample generation:
1. Pick a target file in a repo.
2. Pick 1 to 5 context files. Prefer files that the target file uses: includes, imports and symbols defined in them. Add some unrelated files from the same repo, because an editor also sends files that do not matter.
3. Pick a span to mask. Mix: a random span of characters, a full line, a block of lines, and a span that ends at a syntax boundary. Give extra weight to spans that use a symbol from a context file. The enum example is one such case.
4. Cut the context to the token budget (4096 tokens to start). The current file has priority over context files.

Context shape must match what the editor plugin sends at serving time. llama.vim and llama.vscode send short chunks of recently used buffers, not full files. So the generator makes both kinds of samples: full context files, and chunks of about 64 lines from recent files. Owner editor (2026-12-16): **Vim 9 with llama.vim** (needs Vim 9.1 or later). Its defaults: up to 16 extra chunks, picked from the lines around the cursor when a buffer is entered, left or saved. A chunk is up to 32 lines (half of `ring_chunk_size` = 64). The local prefix is 256 lines and the local suffix is 64 lines. So most training samples (my call: 80 percent) use chunks of 16 to 32 lines from other files in the same repo, with their file names. The rest use full files.

The prompt text must be byte-for-byte the same as what the llama.cpp server builds from an `/infill` request (function `format_infill` in the llama.cpp server). The builder copies that logic into the data generator and into the Swift server, and tests both against it.

Hold out complete repos for evaluation. Do not hold out only files. The model must not have seen the evaluation repo.

Teacher check: the fp16 teacher must complete the held-out samples well. If it fails on a sample type, the student cannot learn it from this teacher.

If the teacher fails the cross-file test at M0 (my call): first fine-tune the fp16 0.5B teacher on the same FIM data (full fine-tune fits in 16 GB at this size). Then use the fine-tuned model as both the teacher and the start point for the student. Change to 1.5B only if the fine-tuned 0.5B teacher still fails.

### 8.5 Bit-target sweep

"Smallest" means the lowest total resident RAM of the runner, not the lowest bits per weight (my call, from the owner's goal of memory efficiency).

Train at 2.0, 1.0, 0.55, 0.3 and 0.1 bits per weight, all with residual on. Start at 2.0. Go lower only while the model passes the quality bar. The sweep stops at the first target that fails. The selected model is the smallest passing target.

If 0.5B fails at 2.0 bits: stop and report. The 1.5B model is a new decision for the owner. There is no other fallback target.

Owner decision, 2026-12-16 11:02: the sweep starts at eff_bit 2.0.

### 8.6 Export format

One file, written by a Python exporter, read by the Swift runner with mmap.

- A header: magic bytes, version, and a JSON block with the model config, tensor names, shapes, dtypes and offsets.
- The runner maps the whole file and wraps it as one Metal buffer without a copy (`makeBuffer(bytesNoCopy:)`; mmap gives a page-aligned start). Each tensor starts at a 256-byte offset inside the file, which Metal accepts for buffer offsets. (Changed on 2026-12-16 from 16 KB per tensor: with 2140 tensors, 16 KB padding added 29 MB.)
- Binary factors: packed 1 bit per value, LSB first, 32 bits per word, rows padded with +1 (same as `binary_packer.py`). Bit 0 is +1, bit 1 is -1.
- Scale vectors and norms: fp16.
- Embedding: 4-bit values plus fp16 scales and biases per group of 64.

### 8.7 Swift runner

- Swift package with a library and a command-line tool.
- Metal kernels:
  - Binary matrix-vector product for decode. The weight bit sets the sign of the fp16 input value (XOR on the sign bit), then the kernel sums. There are no multiplications by weights.
  - Binary matrix-matrix product for prefill.
  - RMSNorm, RoPE, SiLU-gated MLP and attention with grouped KV heads.
  - 8-bit context cache with one scale per head per token.
  - 4-bit embedding lookup and 4-bit output projection (tied embedding).
- Tokenizer: Qwen BPE. The builder can use the `Tokenizers` module from `swift-transformers` or write a port.
- Sampling: greedy by default. Stop at end-of-text, at `<|file_sep|>`, or at a maximum token count.
- Parity test: for the same prompt, the Swift runner and the MLX reference give the same top-1 token for each position, and logits within a set tolerance.

### 8.8 Server

- A local HTTP server in the Swift tool.
- `POST /infill`, compatible with the llama.cpp server: `input_prefix`, `input_suffix`, `input_extra` (list of `{filename, text}` for context files), `n_predict`, and streaming. Existing plugins use this API (llama.vim, llama.vscode). These plugins already collect chunks from recently opened files, so they match the use case.
- The server reuses the context cache when the context files did not change between requests.

## 9. Quality bar and targets

My calls. The owner can change them.

- Quality: exact match on the held-out FIM set is at least 90 percent of the fp16 teacher score. Edit similarity is reported too.
- Cross-file check: a small hand-made test set of cases like the enum example, in C, TypeScript, Vue, JSX, HTML and CSS, at least 20 cases. The model must pass at least 80 percent of them (my call).
- Public check: CrossCodeEval is not used. It has no C, Vue, JSX, HTML or CSS (Python, Java, TypeScript and C# only). The held-out repos take its place.
- Latency (my call): first token in less than 300 ms when the context cache is reused and only the current file changed. First token in less than 1.5 s for a cold 4096-token prompt. If the cold target fails, the prefill kernel unpacks bits to fp16 tiles and uses the simdgroup matrix units.
- Memory: total resident memory of the runner during a 4096-token completion, compared with llama.cpp Q4_K_M of the same base model.

## 10. Milestones

- M0. Baseline. Run the fp16 Qwen2.5-Coder-0.5B on the held-out set and the enum test set in MLX. Record the scores. This is the teacher score.
- M1. MLX LittleBit layer, init and parity test against the reference.
- M2. Data pipeline and held-out set.
- M3. Smoke run: about 1M tokens through steps 1 to 3. Measure speed, memory and loss. Update the time estimate.
- M4. Sweep (8.5). Pick the final bit target.
- M5. Exporter and Swift runner with the parity test.
- M6. Server and editor hookup.

## 11. Left to the builder

- Exact batch size, sequence length, checkpointing and dtype settings, from M3 data.
- Token count per bit target, from the loss curves.
- Whether step 3 uses an online teacher or stored logits.
- Kernel tile sizes and threadgroup layout.
- The tokenizer choice in Swift.
- Directory layout of the repo.

## 12. Open items for the owner

- None. The owner must accept the `bigcode/the-stack-dedup` terms on Hugging Face and log in before M2.

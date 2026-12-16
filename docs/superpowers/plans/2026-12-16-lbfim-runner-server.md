# lbfim Runner and Server Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. Load and apply the `asd-ste100` skill for all text you write.

**Goal:** Build `lbfim-server`, a Swift and Metal process that runs the exported LittleBit model, serves FIM completions to the Vim plugin over a JSON channel and to other clients over `POST /infill`, and suggests cross-file edits with two rules.

**Architecture:** One Swift package in `runner/`. A Metal runner maps the `.lbf` file and runs the Qwen2 decoder with binary kernels. A prompt module ports `lbfim/infill.py`, `lbfim/vimreq.py` and `lbfim/eval/editor.py` exactly. The server holds the runner, keeps per-connection buffer state, builds extra chunks, asks Vim for LSP data through `lsp` / `lsp_result` messages, and runs tree-sitter rules. Python scripts in `runner/fixtures/` make a tiny random-weight model and MLX reference outputs. The Swift tests compare against them.

**Tech Stack:** Swift 6.4 toolchain (package language mode 5), Metal, Network.framework, swift-testing. Packages: `swift-transformers` (`Tokenizers`), `SwiftTreeSitter`, `tree-sitter-c`, `tree-sitter-typescript`. Python 3.12 with the existing `lbfim` package, MLX and mlx-lm, for fixtures only.

**Spec:** `docs/superpowers/specs/2026-12-16-lbfim-runner-plugin-design.md` (approved by the owner on 2026-12-16). Background: `docs/superpowers/specs/2026-12-15-littlebit-fim-design.md` sections 8.1 to 9, and `docs/lbf-format.md`.

**Out of scope for this plan:** the Vim plugin `lbfim.vim` (separate plan, separate repo `~/projects/lbfim.vim`), the plugin README, the owner's Vim config, and the headless-Vim end-to-end test of spec section 8. The message API below is the contract between the two plans.

## Message contract (spec 7.2, copied exactly)

Plugin → server:

```
["complete", {id, file, cursor:[line,col], prefix, suffix}]
["changed",  {id, file, before, after, cursor:[line,col]}]
["buffer",   {file, version, text}]
["cancel",   {id}]
```

Server → plugin:

```
["chunk",   {id, text}]                 streamed completion text
["done",    {id}]
["suggest", {id, items:[{file, line, label, range:[l1,c1,l2,c2], text}]}]
["lsp",     {req, method, params}]      the plugin answers with ["lsp_result", {req, result}]
```

Rules:

- `complete` is sent on InsertEnter, after typing pauses (debounce, my call: 120 ms) and on a keymap (default `<C-a><C-n>`). `prefix` holds up to 256 lines and `suffix` up to 64 lines: the training shape (my call; the owner's "about 100 lines" was an example).
- `changed` is sent after any change to a buffer, not only after Insert mode (owner, 2026-12-16): InsertLeave, and TextChanged debounced at 400 ms (my call). This covers `p`, `dd`, `:s`, `.`, undo and LSP renames. `before` is the buffer text at the last `changed` message. Hints show in Normal mode too.
- `buffer` is sent on BufEnter and on TextChanged (debounced). The server keeps the latest text of each open buffer, so other requests do not resend files.
- A new `complete` or `changed` cancels the old one of the same kind. Generation stops at once.
- Lines and columns are 1-based Vim positions. The plugin converts LSP positions (0-based, UTF-16) in the forwarded requests.

### How this plan reads the contract

The spec does not fix these details. This plan uses the readings below. The plugin plan must use the same readings. Report any difference to the owner before Task 6 starts.

1. Framing: Vim JSON channel mode. The plugin sends each message with `ch_sendexpr()`, so the server gets `[n, message]`. The server ignores `n` and never answers with it. The server sends each message as `[0, message]`, so Vim gives it to the channel callback.
2. `id` and `req` are echoed back unchanged (number or string).
3. `file` is an absolute path. `suggest` items also carry absolute paths. The plugin shortens them for display.
4. `prefix` is the buffer text from the start of line (cursor line − 256) to the cursor. `suffix` is the text from the cursor to the end of line (cursor line + 64), with a final `\n`. So `prefix + suffix` is a window of the buffer, and the cursor is at the join.
5. Columns are byte columns (Vim `col()`). `range` end `[l2,c2]` is exclusive. An insert has `[l1,c1] == [l2,c2]`.
6. The `chunk` texts, joined, are the text to insert at the cursor. The server sends 0 or more `chunk` messages, then one `done`. A cancelled request gets no more messages, and no `done`.
7. `lsp` params use LSP method names and LSP shapes, but every `position` is `{line, character}` with a 1-based line and a 1-based byte column, and every `uri` is a `file://` URI. `lsp_result.result` uses the same form. On an LSP error or no answer, the plugin sends `result: null`.
8. `textDocument/diagnostic` (pull) is the way to ask for clangd `-Wswitch` diagnostics. The plugin forwards it to clangd like any other method (plugin plan, "Open contract points"). A `null` result (clangd without pull diagnostics, or an error) means "not available": the rule then uses references only. Positions in `lsp` params and results hold 1-based lines and 1-based byte columns under the LSP field names `line` and `character`; the plugin converts to and from LSP form. An empty `suggest` does not remove a hint that shows.
9. The server sends one `suggest` per `changed` id, after all rules end, and only when there is at least one item.

## Global Constraints

- Hardware: Apple M2 Pro, 16 GB, macOS, shared with daily work. Only one model process runs at a time.
- Runner and server: Swift and Metal. Weights are memory-mapped (`.lbf`, spec 8.6): one `mmap` of the whole file and one `makeBuffer(bytesNoCopy:)`. Tensor offsets are multiples of 256.
- The `.lbf` reader matches `lbfim/export.py` and `docs/lbf-format.md` byte for byte: magic `4C 42 46 49 4D 00 00 01`, uint64 little-endian header length at bytes 8 to 15, JSON header, `format_version` 1.
- Prompt layout: token for token equal to `lbfim/infill.py` `build_infill_tokens` with `n_ctx = 4096`, `n_batch = 2048`, `n_predict = 128` for the parity fixtures. The runner default is `n_ctx = 16384`, `n_batch = 8192` (owner, 2026-12-16: training uses 8192 tokens, inference supports 16384). Literal `"myproject\n"` and `"filename\n"`. Each piece is tokenized alone.
- Request shape: `lbfim/vimreq.py` `make_request` with `n_prefix = 256` lines, `n_suffix = 64` lines. Up to 16 extra chunks of 16 to 32 lines.
- Editor view: `lbfim/eval/editor.py` (`server_indent_stop`, `editor_view`). Like the Python port, the Swift port counts Unicode code points, not bytes, inside these functions.
- Tokenizer: `Qwen/Qwen2.5-Coder-0.5B`. FIM token ids come from the `.lbf` config `fim_tokens`.
- Real model shapes (for the bench model): hidden 896, 24 layers, 14 heads, 2 KV heads, head_dim 64, intermediate 4864, vocab 151936, rope_theta 1000000.0, rms_norm_eps 1e-6, tied embedding.
- Sampling: greedy. Stop at `<|endoftext|>`, at `<|file_sep|>`, at the maximum token count, at the `n_indent` rule, or (JSON channel and HTTP when set) at `t_max_predict_ms` after a new line. JSON channel defaults: `n_predict` 128, `t_max_predict_ms` 1000 (the llama.vim defaults).
- KV cache: 8-bit, one scale and one bias per head per token (MLX affine quantization, group size 64 = head_dim, so the reference is `mlx_lm` `QuantizedKVCache(group_size=64, bits=8)`). A 16-bit KV mode exists for parity tests.
- Ports: JSON channel on `127.0.0.1:9932`. HTTP on `127.0.0.1:9933` (same port + 1). Bind to 127.0.0.1 only.
- The server exits when no client is connected for 10 minutes.
- Model languages: C, TypeScript, JSX, Vue, HTML, CSS. Elixir, Zig, Swift and Svelte are out.
- Rule languages (G4): C, TypeScript (with TSX), JSX, Vue. Vue rules depend on the Task 10 spike.
- No language server inside `lbfim-server`. LSP data comes only from `lsp` / `lsp_result` messages. Rule tests use recorded LSP replies.
- Rules: each rule runs in at most 1.5 s, or the server drops its result. Every suggested edit must parse with no new ERROR nodes in the edited range.
- Targets (spec 9): first token under 300 ms with a warm KV prefix, under 1.5 s for a cold 4096-token prompt. Decode at least 60 tokens per second. Hint within 1 s after InsertLeave for a project with 1000 files. Runner + server at most 400 MB resident at n_ctx 16384 for the completion slot (8-bit KV), weights included, language servers excluded (controller ruling, 2026-12-16. It replaces "under 300 MB"). The completion slot holds 16384 tokens. The edit (rule) slot holds 8192 tokens.
- Test model: the trained model does not exist yet. Tests use a tiny random-weight model made with `lbfim` code and `lbfim/export.py`. Generated fixtures go in `runner/Tests/Fixtures/generated/` (gitignored). A Swift test that needs a missing fixture fails with the message `missing fixture <name>: run uv run python runner/fixtures/make_fixtures.py`.
- Do not change files outside `runner/` and `docs/results/`, except where a task says so. Task 16 of the training plan (data languages, `lbfim/data/links.py`) must be committed before Task 9 runs.
- Git: work on branch `runner-server` in a worktree. Do not push. Every commit message ends with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Swift tests: `swift test --package-path runner --filter <Suite>`. Python: `uv run python ...` from the repo root.

## Review Focus

- **Non-ASCII text and tabs** in `prefix`, `suffix`, buffers and LSP positions: byte columns, code-point counts in the editor view, and token parity must all agree. Expected: the same tokens as Python, and ranges that hit the right bytes. Tests in Tasks 2, 5 and 12.
- **Broken channel input:** a message split over two TCP reads, two messages in one read, an unknown message type, a message with missing fields, and invalid JSON. Expected: split and joined messages work, unknown or incomplete messages are ignored, and invalid JSON closes only that connection. Test in Task 6.
- **Fast typing:** a new `complete` arrives while the old one generates. Expected: the old generation stops within one decode step, and no `chunk` or `done` for the old id arrives after the new request starts. Test in Task 6.
- **LSP that does not answer:** no `lsp_result`, a `null` result, or a disconnect during a rule. Expected: the rule ends within its 1.5 s budget, the pending request is removed, and other connections are not affected. Tests in Tasks 8 and 12.
- **Target file not open in Vim, or gone:** a reference points to a file with no `buffer` message, or to a deleted file. Expected: the server reads the file from disk, or skips that target. A stale disk copy never wins over a buffer. Test in Task 12.

---

### Task 1: Package, `.lbf` reader and tiny-model fixtures

**Files:**
- Create: `runner/Package.swift`, `runner/.gitignore`, `runner/Sources/Core/JSONValue.swift`, `runner/Sources/Core/FimTokens.swift`, `runner/Sources/LBF/LBFFile.swift`, `runner/Sources/LBF/LBFConfig.swift`, `runner/Sources/TestSupport/Fixtures.swift`
- Create: `runner/fixtures/make_fixtures.py`
- Test: `runner/Tests/LBFTests/LBFFileTests.swift`

**Interfaces:**
- Produces:
  - `JSONValue` (Core): `enum JSONValue: Codable, Equatable, Hashable, Sendable { case null, bool(Bool), number(Double), string(String), array([JSONValue]), object([String: JSONValue]) }` with `subscript(key: String) -> JSONValue?`, `subscript(index: Int) -> JSONValue?`, `var string: String?`, `var int: Int?`, `var array: [JSONValue]?`, `var object: [String: JSONValue]?`.
  - `FimTokens` (Core): `struct FimTokens: Codable, Sendable { rep, sep, pre, suf, mid, eot: Int32 }`.
  - `LBFFile` (LBF): `final class LBFFile { init(url: URL) throws; let config: LBFConfig; let tensors: [String: LBFTensor]; let base: UnsafeRawPointer; let length: Int; func bytes(_ name: String) throws -> UnsafeRawBufferPointer }`. The file stays mapped while the object lives.
  - `LBFTensor`: `struct { dtype: LBFDType (.u32, .f16, .u8); shape: [Int]; offset: Int; nbytes: Int; cols: Int? }`.
  - `LBFConfig: Decodable`: `formatVersion: Int; modelArgs: ModelArgs; effBit: Double; splitDims: [String: Int]; embedding: EmbeddingInfo (bits, groupSize); fimTokens: FimTokens; gitCommit: String?`. `ModelArgs`: `hiddenSize, numHiddenLayers, numAttentionHeads, numKeyValueHeads, headDim, intermediateSize, vocabSize, maxPositionEmbeddings: Int; ropeTheta, rmsNormEps: Double; ropeTraditional, tieWordEmbeddings: Bool; ropeScaling: JSONValue?`. Keys are the snake_case names of `docs/lbf-format.md`.
  - `LBFError`: `badMagic, badHeader(String), unsupportedVersion(Int), badTensor(String)`.
  - `Fixtures` (TestSupport): `static func url(_ relative: String) throws -> URL` (fails with the Global Constraints message when the file is missing). Later tasks add the helpers their tests use: `json(_:)`, `jsonLines(_:)`, `tokenizer()`, `tinyModel(kvBits:)`, `Scenario.load(_:_:)`, and `JSONValue` accessors for fixture fields (`ids`, `floats`, `chunks`). Each task adds its helpers in the same commit.
  - `make_fixtures.py` writes `generated/tiny/final/` (from `write_final`), `generated/tiny/model.lbf`, `generated/tiny/tokenizer/` (`tok.save_pretrained`) and `generated/lbf_header.json` (the parsed header plus the first 8 bytes of each tensor as hex, read with `lbfim/lbf_reader.py`). Later tasks add more outputs to this script.

- [ ] **Step 1:** Run `xcrun metal --version`. If it reports a missing Metal Toolchain, ask the owner to run `xcodebuild -downloadComponent MetalToolchain` (Task 19 needs it). Tasks 1 to 18 compile Metal source at run time and do not need it.
- [ ] **Step 2:** Write `runner/Package.swift`: `swift-tools-version: 6.0`, `platforms: [.macOS(.v14)]`, `swiftLanguageModes: [.v5]`. Library targets: `Core`, `LBF` (Core), `Runner` (LBF, Core, resources `.copy("Metal")`), `Prompt` (Core, `Tokenizers`), `Context` (Prompt), `Rules` (Prompt, `SwiftTreeSitter`, `TreeSitterC`, `TreeSitterTypeScript`), `Server` (Runner, Prompt, Context, Rules), `TestSupport` (Core, LBF, Runner, Prompt, Rules). Executables: `lbfim-server`, `lbfim-bench`. Test targets: `LBFTests`, `PromptTests`, `RunnerTests`, `ServerTests`, `ContextTests`, `RulesTests`. Dependencies, each with `from:` and then the exact versions in `Package.resolved`: `huggingface/swift-transformers` from `1.0.0`, `ChimeHQ/SwiftTreeSitter` from `0.25.0`, `tree-sitter/tree-sitter-c` from `0.23.0`, `tree-sitter/tree-sitter-typescript` from `0.23.2`. Add empty placeholder files so every target builds. `runner/.gitignore`: `.build/`, `Tests/Fixtures/generated/`, `spikes/vue/pack/`, `spikes/vue/node_modules/`.
- [ ] **Step 3:** Write `runner/fixtures/make_fixtures.py` (argparse, `--out` default `runner/Tests/Fixtures/generated`). The tiny model: `ModelArgs(model_type="qwen2", hidden_size=256, num_hidden_layers=2, intermediate_size=512, num_attention_heads=4, num_key_value_heads=2, rms_norm_eps=1e-6, vocab_size=151936, rope_theta=1000000.0, tie_word_embeddings=True)`. `mx.random.seed(0)`, set fp16, set fp32, `convert_model(model, 1.0)`, then `model.set_dtype(mx.float16)` so the safetensors and the `.lbf` hold the same fp16 values. Then `write_final`, `export`, and `save_pretrained` of the tokenizer. head_dim is 64 so that the 8-bit KV group (64) is one group per head.
- [ ] **Step 4:** Run `uv run python runner/fixtures/make_fixtures.py`. Expected: the four outputs exist. `model.lbf` is about 22 MB.
- [ ] **Step 5: Write the failing tests** in `LBFFileTests.swift`:

```swift
@Test func headerMatchesPythonReader() throws {
    let file = try LBFFile(url: Fixtures.url("tiny/model.lbf"))
    let ref = try JSONDecoder().decode(JSONValue.self, from: Data(contentsOf: Fixtures.url("lbf_header.json")))
    #expect(file.config.modelArgs.hiddenSize == 256)
    #expect(file.config.modelArgs.headDim == 64)
    #expect(file.tensors.count == ref["tensors"]!.object!.count)
    for (name, t) in file.tensors {
        #expect(t.offset % 256 == 0)
        #expect(t.offset == ref["tensors"]![name]!["offset"]!.int)
        let head = try file.bytes(name).prefix(8).map { String(format: "%02x", $0) }.joined()
        #expect(head == ref["first8"]![name]!.string)
    }
    #expect(file.tensors["model.layers.0.self_attn.q_proj.U"]!.cols == file.config.splitDims["model.layers.0.self_attn.q_proj"])
}
@Test func rejectsBadMagic() throws { /* 16 zero bytes in a temp file */ #expect(throws: LBFError.badMagic) { try LBFFile(url: tmp) } }
@Test func rejectsTensorPastEnd() throws { /* copy of model.lbf truncated by 256 bytes */ #expect(throws: LBFError.self) { try LBFFile(url: tmp) } }
```

- [ ] **Step 6:** Run `swift test --package-path runner --filter LBFTests`. Expected: FAIL (types not defined).
- [ ] **Step 7:** Implement `LBFFile` with `open` + `mmap(PROT_READ, MAP_PRIVATE)` of the whole file. Check the magic, the version, that each tensor range is inside the file, that each offset is a multiple of 256, and that `nbytes` equals the shape product times the dtype size. Implement `JSONValue` and `LBFConfig` (snake_case `CodingKeys`).
- [ ] **Step 8:** Run the tests. Expected: PASS.
- [ ] **Step 9:** Commit: `git add runner && git commit -m "Add runner package, LBF reader and tiny-model fixtures"`

### Task 2: Tokenizer and prompt builder

**Files:**
- Create: `runner/Sources/Prompt/QwenTokenizer.swift`, `runner/Sources/Prompt/Infill.swift`, `runner/Sources/Prompt/VimRequest.swift`
- Modify: `runner/fixtures/make_fixtures.py` (add `prompts.jsonl`, `pieces.json`)
- Test: `runner/Tests/PromptTests/PromptParityTests.swift`

**Interfaces:**
- Consumes: `FimTokens` (Task 1).
- Produces:
  - `final class QwenTokenizer: Sendable { init(folder: URL, fim: FimTokens) async throws; func encode(_ s: String) -> [Int32]; func piece(_ id: Int32) -> Data }`. `encode` adds no special tokens. `piece` returns the token bytes through the inverse GPT-2 byte map, and empty data for special or added tokens (same as `lbfim/eval/generate.py` `token_piece`).
  - `struct ExtraChunk: Codable, Equatable, Sendable { filename: String; text: String }`
  - `struct InfillRequest: Codable, Equatable, Sendable { inputPrefix, inputSuffix, prompt: String; inputExtra: [ExtraChunk] }`
  - `func buildInfillTokens(_ tok: QwenTokenizer, _ req: InfillRequest, nCtx: Int = 16384, nBatch: Int = 8192, nPredict: Int = 128) -> [Int32]` (defaults raised in Task 4 fix round 1)
  - `func makeRequest(prefix: String, suffix: String, chunks: [ExtraChunk], nPrefix: Int = 256, nSuffix: Int = 64) -> InfillRequest`. It equals Python `make_request(prefix + suffix, len(prefix), chunks)`.

- [ ] **Step 1:** Add to `make_fixtures.py`: `prompts.jsonl`, one JSON object per line with `source`, `prefix`, `suffix`, `chunks` (list of `[filename, text]`), `input_prefix`, `input_suffix`, `prompt`, `ids`. Sources:
  - `heldout`: 100 samples from `data/samples/heldout/*.meta.jsonl` with `context == "none"`. `prefix = text[:cursor]`, `suffix = text[cursor:]`, `chunks = []`. `ids` = `tokens[:n_prompt]` from the matching `.npz` row. These are the real training prompt ids. Assert that `build_infill_tokens(make_request(...))` gives the same ids.
  - `crossfile`: every case in `evalsets/crossfile/*.json`, with its chunks.
  - `synthetic`: an empty buffer, a cursor on a blank indented line, a cursor at line 1 column 1, a file of 5000 lines with 16 chunks of 32 lines (truncation), a line with `é`, `→` and a tab before the cursor, and a chunk text that holds the literal string `<|fim_prefix|>`.
  - `pieces.json`: `{"ids": [...], "pieces_b64": [...]}` for 2000 ids: all six FIM ids, 200 ids whose bytes are not valid UTF-8 alone, and random ids.
- [ ] **Step 2: Write the failing tests:**

```swift
@Test func promptIdsMatchPython() async throws {
    let tok = try await Fixtures.tokenizer()   // TestSupport helper: tiny/tokenizer + fim from tiny/model.lbf
    var n = 0
    for c in try Fixtures.jsonLines("prompts.jsonl") {
        let req = makeRequest(prefix: c["prefix"]!.string!, suffix: c["suffix"]!.string!, chunks: c.chunks)
        #expect(req.inputPrefix == c["input_prefix"]!.string!)
        #expect(req.inputSuffix == c["input_suffix"]!.string!)
        #expect(req.prompt == c["prompt"]!.string!)
        #expect(buildInfillTokens(tok, req) == c.ids, "\(c["source"]!)")
        n += 1
    }
    #expect(n >= 130)
}
@Test func piecesMatchPython() async throws { /* tok.piece(id) == base64-decoded piece for each id */ }
```

- [ ] **Step 3:** Run `swift test --package-path runner --filter PromptTests`. Expected: FAIL.
- [ ] **Step 4:** Implement. `QwenTokenizer` wraps `AutoTokenizer.from(modelFolder:)` of swift-transformers. Port `build_infill_tokens` and `make_request` line by line. Python string slicing works on code points, so use `Array(s.unicodeScalars)` where the Python code slices by position. If swift-transformers gives other ids than Python for a case, write a Qwen2 BPE port in `QwenTokenizer.swift` (section 10 allows a port) and keep the same interface.
- [ ] **Step 5:** Run the tests. Expected: PASS.
- [ ] **Step 6:** Commit: `git add runner && git commit -m "Add Qwen tokenizer and infill prompt builder with Python parity"`

### Task 3: Metal kernels

**Files:**
- Create: `runner/Sources/Runner/Metal/kernels.metal`, `runner/Sources/Runner/MetalContext.swift`, `runner/Sources/Runner/Kernels.swift`
- Modify: `runner/fixtures/make_fixtures.py` (add `ops.json`)
- Test: `runner/Tests/RunnerTests/KernelTests.swift`

**Interfaces:**
- Consumes: `LBFFile` (Task 1).
- Produces:
  - `final class MetalContext { init() throws; let device: MTLDevice; let queue: MTLCommandQueue; func pipeline(_ name: String) throws -> MTLComputePipelineState }`. It compiles `Metal/kernels.metal` from `Bundle.module` with `makeLibrary(source:options:)`.
  - `struct Kernels` with one encode function per kernel. Each takes an `MTLComputeCommandEncoder` and buffers with offsets:
    - `binaryMatvec(signs:rows:cols:x:preScale:postScale:out:)`: `out[r] = postScale[r] * Σ_c sign(r,c) * x[c] * preScale[c]`. The sign bit flips the sign bit of the fp16 input (XOR). No multiply by a weight.
    - `binaryMatmul(signs:rows:cols:x:tokens:preScale:postScale:out:)`: the same for `tokens` input rows (prefill).
    - `rmsNorm(x:weight:eps:tokens:dim:out:)`, `rope(x:positions:heads:headDim:theta:)` (non-traditional, in place), `siluMul(gate:up:count:out:)`.
    - `embedRows(weight:scales:biases:ids:dim:groupSize:out:)` (4-bit dequant), `q4Matvec(weight:scales:biases:x:rows:cols:out:)` (tied output head).
    - `kvQuantize(x:heads:headDim:outQ:outScale:outBias:)` (MLX affine 8-bit, group 64).
    - `attention(q:kCache:vCache:kvBits:positions:nHeads:nKV:headDim:out:)`: causal, grouped KV, scale `1/sqrt(headDim)`, online softmax over key blocks. It never stores a full score matrix.
  - Activations between kernels are fp16. Sums use fp32. The residual stream is fp32.

- [ ] **Step 1:** Add `ops.json` to `make_fixtures.py`, computed with numpy on the tiny `.lbf` (use `lbfim/lbf_reader.py` and the helpers in `tests/test_export.py` as the model): a binary matvec for the `V` and `U` signs of `q_proj` (main branch) with a random fp16 `x`, the same for 7 input rows, `rms_norm` on 3 rows, `rope` at positions `[0, 1, 17, 4095]`, `embed_rows` for ids `[0, 151659, 42]`, the output head for one `x`, `silu_mul`, `kv_quantize` of 5 random head vectors with `mx.quantize(x, group_size=64, bits=8)` (store `q`, `scales`, `biases`), and attention for 1 and 9 query positions over 9 keys in fp16 and in 8-bit KV form.
- [ ] **Step 2: Write the failing tests**, one `@Test` per kernel: `binaryMatvecMatchesNumpy`, `binaryMatmulMatchesNumpy`, `rmsNormMatchesNumpy`, `ropeMatchesNumpy`, `embedRowsMatchNumpy`, `outputHeadMatchesNumpy`, `siluMulMatchesNumpy`, `kvQuantizeMatchesMLX`, `attentionMatchesNumpy`, `attentionKV8MatchesNumpy`. Tolerances: `kvQuantize` codes exactly equal, scales and biases equal in fp16. All others `|got − ref| ≤ 1e-2 + 1e-2 * |ref|`.
- [ ] **Step 3:** Run `swift test --package-path runner --filter KernelTests`. Expected: FAIL.
- [ ] **Step 4:** Implement the kernels and wrappers. Copy the MLX `quantize` rounding rule for `kvQuantize` (read `mlx/backend/metal/kernels/quantized.h` in the installed MLX source) so that the codes are equal.
- [ ] **Step 5:** Run the tests. Expected: PASS.
- [ ] **Step 6:** Commit: `git add runner && git commit -m "Add Metal kernels with numpy and MLX op fixtures"`

### Task 4: Model forward pass, KV cache and MLX parity

**Files:**
- Create: `runner/Sources/Runner/Model.swift`, `runner/Sources/Runner/KVCache.swift`
- Modify: `runner/fixtures/make_fixtures.py` (add `parity_kv16.json`, `parity_kv8.json`)
- Test: `runner/Tests/RunnerTests/ParityTests.swift`

**Interfaces:**
- Consumes: `LBFFile`, `MetalContext`, `Kernels`.
- Produces:
  - `final class Model { init(file: LBFFile, context: MetalContext, kvBits: Int = 8, maxContext: Int = 16384, slots: Int = 2, ruleContext: Int = 8192, batchSize: Int = 512) throws }`. Slot 0 serves completions and holds `maxContext` tokens. Slot 1 serves rules and holds `min(maxContext, ruleContext)` tokens. The default model keeps one logits row. Only `allLogits` makes a larger logits buffer (as built in Task 4 fix round 1).
  - `struct PrefillResult { let logits: [Float]; let reused: Int }`
  - `func prefill(slot: Int, tokens: [Int32]) throws -> PrefillResult`: reuses the longest common token prefix of the slot cache. When the whole prompt is cached, it runs the last token again to get its logits. Prefill runs in batches of 512 tokens.
  - `func decode(slot: Int, token: Int32) throws -> [Float]`
  - `func allLogits(slot: Int, tokens: [Int32]) throws -> [[Float]]` (tests only, clears the slot first).
  - `func resetSlot(_ slot: Int)`. `var cachedTokens: [[Int32]] { get }`.

- [ ] **Step 1:** Add to `make_fixtures.py`: load `tiny/final` with `load_final`, then `set_dtype(mx.float32)` (the math runs in fp32 on the fp16 file values). For prompts of length 1, 7, 64 and 300 (random ids from 0 to 151935, seed 1), store for each position the top-16 ids, their logits, and the margin between top-1 and top-2. Store also 32 greedy decode steps after the 64-token prompt, with the margin of each step. Write `parity_kv16.json` with the default cache and `parity_kv8.json` with `QuantizedKVCache(group_size=64, bits=8)`. Assert that at least 90 percent of positions have a margin above 0.1. If not, change the seed.
- [ ] **Step 2: Write the failing tests:**

```swift
@Test(arguments: [16, 8]) func logitsMatchMLX(kvBits: Int) throws {
    let ref = try Fixtures.json("parity_kv\(kvBits).json")
    let model = try Fixtures.tinyModel(kvBits: kvBits)
    for p in ref["prompts"]!.array! {
        let all = try model.allLogits(slot: 0, tokens: p.ids("tokens"))
        for (i, row) in all.enumerated() {
            for (id, want) in zip(p.ids2("topk_ids")[i], p.floats2("topk_logits")[i]) {
                #expect(abs(row[Int(id)] - want) <= 0.05 + 0.02 * abs(want))
            }
            if p.floats("margin")[i] > 0.1 { #expect(argmax(row) == p.ids2("topk_ids")[i][0]) }
        }
    }
}
@Test(arguments: [16, 8]) func greedyDecodeMatchesMLX(kvBits: Int) throws { /* prefill + 32 decode steps. Ids equal up to the first step whose MLX margin ≤ 0.1 */ }
@Test func prefixReuseGivesSameLogits() throws {
    // prefill A+B, then A+C: reused == A.count, and logits equal a cold prefill of A+C within 1e-3
    // prefill X twice: second reused == X.count - 1
}
@Test func longPromptUsesNoFullScoreMatrix() throws { /* 4096-token prefill succeeds. MTLDevice.currentAllocatedSize grows by < 64 MB beyond the KV cache */ }
```

- [ ] **Step 3:** Run `swift test --package-path runner --filter ParityTests`. Expected: FAIL.
- [ ] **Step 4:** Implement `Model`. Bind every tensor to the one `bytesNoCopy` buffer at its file offset. Precompute `v1 * u2` per branch in fp32 at load. Layer order (mlx-lm Qwen2): embed, then per layer `rmsNorm → q,k,v (LittleBit + bias) → rope → kvQuantize/store → attention → o_proj → add`, then `rmsNorm → gate, up → siluMul → down → add`, then the final norm and the 4-bit output head. A LittleBit linear is `V` matvec with pre-scale `v2` and post-scale `v1*u2`, then `U` matvec with post-scale `u1`, for the main and the `_R` branch, plus the bias. Do not loosen a tolerance. If a test fails, find the kernel that differs with the Task 3 fixtures.
  - **Deviation (as built):** the scale order is the Task 3 order, not a precomputed fp32 `v1*u2`. The V call has pre-scale `v2` and post-scale `v1`. The U call has pre-scale `u2` and post-scale `u1`. The result is the same formula as `LittleBitLinear._branch`, and the Task 3 fixtures check it. Do not add the fp32 product in later tasks.
- [ ] **Step 5:** Run the tests. Expected: PASS.
- [ ] **Step 6:** Commit: `git add runner && git commit -m "Add Metal forward pass, 8-bit KV cache and MLX parity tests"`

### Task 5: Generator, indent stop and editor view

**Files:**
- Create: `runner/Sources/Core/IndentStop.swift`, `runner/Sources/Runner/Generator.swift`, `runner/Sources/Prompt/EditorView.swift`
- Modify: `runner/fixtures/make_fixtures.py` (add `editor.jsonl`, `generate.jsonl`)
- Test: `runner/Tests/PromptTests/EditorViewTests.swift`, `runner/Tests/RunnerTests/GeneratorTests.swift`

**Interfaces:**
- Consumes: `Model` (Task 4), `QwenTokenizer`, `makeRequest`, `buildInfillTokens` (Task 2).
- Produces:
  - `struct IndentStopper { init(nIndent: Int); mutating func feed(_ piece: Data) -> Bool; var bytes: Data { get } }`. `feed` returns true when the n_indent rule stops generation. It equals `server_indent_stop` run one piece at a time.
  - `func serverIndentStop(pieces: [Data], nIndent: Int) -> String`
  - `func vimIndent(_ lineCur: String) -> Int`
  - `func editorView(pieces: [Data], prefix: String, suffix: String) -> String`: equals Python `editor_view(pieces, prefix + suffix, len(prefix))`.
  - `func insertionAtCursor(view: String, prefix: String, suffix: String) -> String?`: on a non-blank cursor line it returns `view`. On a blank cursor line, `view` replaces the whole line. The function then removes the line text before the cursor from the start of `view` and the line text after the cursor from its end. It returns nil when `view` does not start and end with them, or when `view` is empty.
  - `struct GenerateOptions { var maxTokens = 128; var nIndent = 0; var tMaxPredictMs = 0; var stopIds: Set<Int32> }`
  - `enum StopReason { case stopToken, indent, maxTokens, time, cancelled }`
  - `struct GenerateResult { let pieces: [Data]; let text: String; let stop: StopReason; let promptTokens: Int; let reusedTokens: Int; let promptMs: Double; let predictMs: Double }`
  - `func generate(model: Model, slot: Int, prompt: [Int32], options: GenerateOptions, piece: (Int32) -> Data, isCancelled: () -> Bool) throws -> GenerateResult`. A stop token adds an empty piece, as in `generate_pieces`. `isCancelled` is checked before each decode step. The `t_max_predict_ms` stop fires only after a new line, as in llama.cpp.

- [ ] **Step 1:** Add to `make_fixtures.py`:
  - `editor.jsonl`: for 300 held-out samples (any context), split the true middle into per-token pieces with the tokenizer, and also cut it after a random token. Store `prefix`, `suffix`, `pieces_b64`, `n_indent` (`vim_indent` of the cursor line), `indent_text` (`server_indent_stop`) and `view` (`editor_view`). Add synthetic cases: a cursor line with `é`, `→` and a tab, a blank indented cursor line with a deeper, an equal and a shallower model indent, a suggestion that repeats the suffix, one that repeats the next lines, and a whitespace-only suggestion.
  - `generate.jsonl`: 20 requests from `prompts.jsonl`, at least 5 of them with no chunks. For each, run `generate_pieces` on the tiny MLX model (fp32, max 32 tokens) and `server_indent_stop`. Keep only requests whose decode margins are all above 0.1. Store `prefix`, `suffix`, `chunks`, `n_indent`, `pieces_b64`, `text`.
- [ ] **Step 2: Write the failing tests:** `indentStopMatchesPython` (every `editor.jsonl` case, `serverIndentStop == indent_text`, and the incremental `IndentStopper` gives the same bytes), `editorViewMatchesPython` (`editorView == view`), `insertionOnBlankLine` (line `"    "` with cursor at column 4 and view `"    return 1;"` gives `"return 1;"`; view `"  return 1;"` gives nil), `generateMatchesMLX` (`generate(...)` pieces equal `pieces_b64` and `text` equals `text`), `cancelStopsWithinOneStep` (`isCancelled` turns true after 3 pieces gives `stop == .cancelled` and 3 pieces), `timeStopNeedsNewLine`.
- [ ] **Step 3:** Run `swift test --package-path runner --filter "EditorViewTests|GeneratorTests"`. Expected: FAIL.
- [ ] **Step 4:** Implement. Port `server_indent_stop` and `editor_view` line by line. They work on bytes and code points as the Python code does.
- [ ] **Step 5:** Run the tests. Expected: PASS.
- [ ] **Step 6:** Commit: `git add runner && git commit -m "Add greedy generator, n_indent stop and editor view"`

### Task 6: JSON channel server and `complete`

**Files:**
- Create: `runner/Sources/Core/Positions.swift`, `runner/Sources/Server/Channel.swift`, `runner/Sources/Server/Messages.swift`, `runner/Sources/Server/Engine.swift`, `runner/Sources/Server/Session.swift`, `runner/Sources/Server/ChannelServer.swift`, `runner/Sources/lbfim-server/main.swift`
- Test: `runner/Tests/ServerTests/ChannelTests.swift`, `runner/Tests/ServerTests/CompleteTests.swift`

**Interfaces:**
- Consumes: `Model`, `generate`, `QwenTokenizer`, `makeRequest`, `buildInfillTokens`, `editorView`, `insertionAtCursor`, `vimIndent`.
- Produces:
  - Core: `struct VimPos: Hashable, Codable, Sendable { var line: Int; var col: Int }` (1-based, byte column). `struct VimRange: Hashable, Sendable { var start: VimPos; var end: VimPos }` (end exclusive). `struct TextDoc { init(_ text: String); func byteOffset(_ p: VimPos) -> Int?; func pos(byteOffset: Int) -> VimPos; func line(_ n: Int) -> String? }`. `struct SuggestItem: Equatable, Sendable { var file: String; var line: Int; var label: String; var range: VimRange; var text: String }`.
  - `struct JSONStream { mutating func append(_ data: Data) throws -> [JSONValue] }`: returns each complete top-level JSON value. It keeps a partial value for the next call. It throws on invalid JSON or on a value over 32 MB.
  - `enum ClientMessage { case complete(CompleteMsg), changed(ChangedMsg), buffer(BufferMsg), cancel(id: JSONValue), lspResult(req: JSONValue, result: JSONValue) }` with `static func parse(_ frame: JSONValue) -> ClientMessage?` (frame is `[n, message]`, nil for unknown or incomplete). `CompleteMsg { id: JSONValue; file: String; cursor: VimPos; prefix: String; suffix: String }`. `ChangedMsg { id; file; before; after: String; cursor: VimPos }`. `BufferMsg { file: String; version: Int; text: String }`.
  - `enum ServerMessage { case chunk(id: JSONValue, text: String), done(id: JSONValue), suggest(id: JSONValue, items: [SuggestItem]), lsp(req: JSONValue, method: String, params: JSONValue) }` with `func encoded() -> Data` (`[0, message]` plus `\n`; `range` as `[l1,c1,l2,c2]`).
  - `actor Engine { init(model: Model, tokenizer: QwenTokenizer); func complete(_ req: InfillRequest, options: GenerateOptions, isCancelled: @escaping @Sendable () -> Bool) async throws -> GenerateResult }`. One model job runs at a time. Completion jobs use slot 0 and run before queued rule jobs (slot 1).
  - `actor Session`: per connection. Holds `buffers: [String: (version: Int, text: String)]`, the running `complete` task and the running `changed` task. `func handle(_ m: ClientMessage) async`. A `complete` builds `makeRequest(prefix:suffix:chunks:)` (chunks are empty until Task 9), runs `Engine.complete` with `nIndent = vimIndent(cursor line)`, `maxTokens = 128`, `tMaxPredictMs = 1000`, then sends one `chunk` with `insertionAtCursor(editorView(...))` when it is not nil or empty, then `done`.
  - `final class ChannelServer { init(engine: Engine, port: UInt16, idleExit: TimeInterval); func start() throws; var onIdleExit: () -> Void }`. NWListener on 127.0.0.1. Idle timer starts when the last client leaves.
  - `lbfim-server` CLI: `--model <path.lbf>` (required), `--tokenizer <dir>` (default `<model dir>/tokenizer`), `--port 9932`, `--idle-exit 600` (seconds), `--kv-bits 8`. Exit code 3 with `lbfim-server: port <p> in use` on stderr when the port is busy. Exit code 0 on idle exit.

- [ ] **Step 1: Write the failing tests** (`ChannelTests`, no model): `splitMessageAcrossReads`, `twoMessagesInOneRead`, `invalidJSONThrows`, `unknownTypeIsIgnored` (`["hello", {}]` parses to nil), `missingFieldIsIgnored`, `encodesWithZeroPrefix` (`.done(id: .number(7))` gives `[0,["done",{"id":7}]]\n`), `textDocBytesWithMultibyte` (line `"aé→b"`: `byteOffset(VimPos(line:1, col:7))` is the offset of `b`).
- [ ] **Step 2: Write the failing tests** (`CompleteTests`, tiny model, a real `ChannelServer` on port 0 and a test TCP client): `completeSendsChunkThenDone` (for the first `generate.jsonl` case with no chunks, the joined `chunk` texts equal `insertionAtCursor(editorView(pieces,...))` of the fixture), `newCompleteCancelsOld` (send complete id 1 with `maxTokens` forced high through a test hook, then complete id 2: no message for id 1 arrives after the first message for id 2, and id 2 gets `done`), `cancelMessageStopsGeneration`, `disconnectStopsGeneration`, `invalidJSONClosesOnlyThatConnection` (a second client still gets `done`), `idleExitFires` (`idleExit: 0.5`, connect, disconnect, `onIdleExit` runs within 2 s), `portInUseExitsWith3` (run the built `lbfim-server` binary twice on one port).
- [ ] **Step 3:** Run `swift test --package-path runner --filter "ChannelTests|CompleteTests"`. Expected: FAIL.
- [ ] **Step 4:** Implement. Parse frames with `JSONStream` per connection. Close the connection when it throws. Send messages in order per connection.
- [ ] **Step 5:** Run the tests. Expected: PASS.
- [ ] **Step 6:** Run the server by hand: `swift run --package-path runner lbfim-server --model runner/Tests/Fixtures/generated/tiny/model.lbf`. In another shell, send a `complete` frame with `nc 127.0.0.1 9932`. Expected: `[0,["chunk",...]]` (or none) and `[0,["done",...]]`.
- [ ] **Step 7:** Commit: `git add runner && git commit -m "Add JSON channel server with streamed completions"`

### Task 7: `POST /infill` endpoint

**Files:**
- Create: `runner/Sources/Server/HTTPServer.swift`
- Modify: `runner/Sources/lbfim-server/main.swift` (start HTTP on port + 1), `runner/fixtures/make_fixtures.py` (add `http.jsonl`)
- Test: `runner/Tests/ServerTests/HTTPTests.swift`

**Interfaces:**
- Consumes: `Engine`, `buildInfillTokens`, `InfillRequest`.
- Produces: `final class HTTPServer { init(engine: Engine, tokenizer: QwenTokenizer, port: UInt16); func start() throws; var onRequest: () -> Void }`. `onRequest` resets the idle timer.
  - Request JSON (llama.cpp names): `input_prefix`, `input_suffix`, `prompt` (default `""`), `input_extra` (list of `{filename, text}`), `n_predict` (default 128), `n_indent` (default 0), `t_max_predict_ms` (default 0), `stream` (default false). Other fields are ignored.
  - Response (not streamed): `{"content": text, "stop": true, "tokens_cached": reused, "timings": {"prompt_n", "prompt_ms", "predicted_n", "predicted_ms"}}`. `content` is the `serverIndentStop` text (llama.cpp server behavior, not the editor view).
  - Streamed: `text/event-stream`, one `data: {"content": piece, "stop": false}\n\n` per token, then `data: {"content": "", "stop": true, ...timings}\n\n`.
  - 400 with `{"error": ...}` for invalid JSON or a missing `input_prefix`/`input_suffix`. 404 for other paths.

- [ ] **Step 1:** Add `http.jsonl` to `make_fixtures.py`: 10 requests in llama.cpp form, made from `generate.jsonl` cases (`make_request` output plus `n_predict: 32` and `n_indent`), with the expected `content` from the tiny MLX model and `server_indent_stop`.
- [ ] **Step 2: Write the failing tests:** `infillMatchesMLX` (each `http.jsonl` request gives `content` equal to the fixture), `streamJoinsToSameContent`, `secondRequestReusesCache` (same request twice: second `tokens_cached ≥ prompt_n − 1`), `badRequestGives400`, `unknownPathGives404`.
- [ ] **Step 3:** Run `swift test --package-path runner --filter HTTPTests`. Expected: FAIL.
- [ ] **Step 4:** Implement a small HTTP/1.1 handler on NWListener (127.0.0.1): read headers, read `Content-Length` bytes, one request per connection, `Connection: close`.
- [ ] **Step 5:** Run the tests. Expected: PASS.
- [ ] **Step 6:** Commit: `git add runner && git commit -m "Add llama.cpp-compatible POST /infill endpoint"`

### Task 8: LSP forwarding

**Files:**
- Create: `runner/Sources/Core/LSP.swift`, `runner/Sources/Server/LSPBridge.swift`
- Modify: `runner/Sources/Server/Session.swift`
- Test: `runner/Tests/ServerTests/LSPBridgeTests.swift`

**Interfaces:**
- Produces:
  - Core: `protocol LSPClient: Sendable { func request(_ method: String, _ params: JSONValue) async throws -> JSONValue }`. It returns `.null` for no result. It throws `LSPError.timeout` or `LSPError.disconnected`.
  - Core: `struct Location: Equatable, Sendable { var file: String; var range: VimRange }` with `static func list(from: JSONValue) -> [Location]` (accepts a `Location`, a list of `Location`, or a list of `LocationLink`, in contract form 7). `func fileURI(_ path: String) -> String`, `func path(fromURI: String) -> String?`.
  - Core: `func positionParams(file: String, pos: VimPos) -> JSONValue` (`{"textDocument": {"uri"}, "position": {"line", "character"}}`).
  - `actor LSPBridge: LSPClient { init(send: @escaping @Sendable (ServerMessage) -> Void, timeout: Duration = .milliseconds(1200)); func deliver(req: JSONValue, result: JSONValue); func failAll() }`. `req` values are integers from 1, per connection. Each `Session` owns one bridge. `lsp_result` messages go to `deliver`. A disconnect calls `failAll`.

- [ ] **Step 1: Write the failing tests:** `requestSendsLspAndReturnsResult` (the sent message is `["lsp", {"req": 1, "method": "textDocument/definition", "params": ...}]`, then `deliver(req: 1, ...)` resolves it), `nullResultReturnsNull`, `timeoutThrowsAndRemovesPending` (timeout 100 ms, then a late `deliver` for that req is ignored), `disconnectFailsAll`, `requestsGoToTheTriggeringConnection` (two clients: a request made for client A's session reaches only client A), `locationListAcceptsAllShapes`.
- [ ] **Step 2:** Run `swift test --package-path runner --filter LSPBridgeTests`. Expected: FAIL.
- [ ] **Step 3:** Implement with a `[Int: CheckedContinuation]` map and a timeout task per request.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:** Commit: `git add runner && git commit -m "Add LSP request forwarding over the Vim channel"`

### Task 9: Context builder

Precondition: training plan Task 16 (data languages) is committed, so `lbfim/data/links.py` has the six languages.

**Files:**
- Create: `runner/Sources/Core/Lang.swift`, `runner/Sources/Context/Links.swift`, `runner/Sources/Context/ContextBuilder.swift`
- Modify: `runner/Sources/Server/Session.swift` (use the builder in `complete`, record recent edits on `changed`), `runner/fixtures/make_fixtures.py` (add `links.jsonl`)
- Test: `runner/Tests/ContextTests/LinksTests.swift`, `runner/Tests/ContextTests/ContextBuilderTests.swift`

**Interfaces:**
- Consumes: `QwenTokenizer`, `ExtraChunk`, `LSPClient`, `Location`, `positionParams`.
- Produces:
  - Core: `enum Lang: String, Sendable { case c, typescript, jsx, vue, html, css }` and `func fileLang(_ path: String) -> Lang?` (the `_EXTENSIONS` map of `links.py`).
  - `func linkedPaths(lang: Lang, file: String, text: String, candidates: [String]) -> [String]`: port of `linked_files` over repo-relative paths, in `candidates` order.
  - `func projectRoot(for file: String) -> String`: the nearest ancestor with `.git`, else the file directory.
  - `struct ContextState { var recent: [(file: String, line: Int)]; var definitions: [(file: String, line: Int)] }`. `recent` is newest first, at most 16, one entry per file.
  - `final class ContextBuilder { init(tokenizer: QwenTokenizer, budget: Int = 1792); func chunks(file: String, text: String, cursor: VimPos, state: ContextState, buffers: [String: String], first: ExtraChunk? = nil) -> [ExtraChunk] }`. `1792 = n_ctx − n_batch − 2 * n_predict`.
  - `func definitionLookups(text: String, cursor: VimPos) -> [VimPos]`: at most 4 identifier positions on the cursor line and the line above, keywords removed.

Chunk rules (my calls, within spec 7.4):
1. Order: `first` (the changed declaration of an edit suggestion), then linked files, then recent buffers, then LSP definitions. At most 16 chunks.
2. `filename` is the path relative to the project root.
3. A linked file of 32 lines or fewer is one whole chunk. A longer file gives the 32-line window that holds the most identifiers that the current file also uses. This depends only on the two texts, so the chunk stays the same while the owner types.
4. A recent buffer gives 32 lines centered on its last `changed` cursor line. A definition gives the lines from (definition line − 4) to (definition line + 27).
5. The builder counts each chunk's tokens (filename line plus text plus 1 separator) and stops adding chunks when the next one does not fit in `budget`. So `buildInfillTokens` never cuts the front of the extra tokens, and `first` always stays.
6. Chunks that overlap an earlier chunk of the same file are skipped. The current file is never a chunk.
7. The builder reads linked files from `buffers` first, then from disk.
8. Definition lookups run after the `complete` result is sent. They never delay a completion. Results go into `state.definitions` for the next request. A cache keyed by (file, buffer version, identifier) stops repeated lookups.

- [ ] **Step 1:** Add `links.jsonl` to `make_fixtures.py`: for each language, at least 3 small synthetic repos (list of `{path, text}`) and a target path, with the expected `[f["path"] for f in linked_files(...)]`. Include C basename matching, TS `./x.js` to `x.ts`, Vue `<script>` only, HTML stylesheet and script, CSS `@import url(...)`, and an external URL that must not link.
- [ ] **Step 2: Write the failing tests:** `linksMatchPython` (every `links.jsonl` case), `firstChunkAlwaysKept` (24 long candidate files and a `first` chunk: the result starts with `first`, has at most 16 chunks, and its extra token count is at most 1792), `chunksStableWhileTyping` (two calls whose current file differs only at the cursor give equal chunk lists), `orderIsFirstLinkedRecentDefinitions`, `bufferWinsOverDisk` (a temp project where the disk header differs from the buffer: the chunk text is the buffer text), `missingLinkedFileIsSkipped`, `definitionLookupsSkipKeywords`, `completeUsesChunks` (server test: a `buffer` message for `token.h` and a `complete` on `token.c` that includes it give a prompt whose ids contain the `token.h` chunk; add a test hook in `Session` that exposes the last prompt ids).
- [ ] **Step 3:** Run `swift test --package-path runner --filter ContextTests`. Expected: FAIL.
- [ ] **Step 4:** Implement. Port the regexes of `links.py` to `NSRegularExpression` with the same patterns and flags.
- [ ] **Step 5:** Run the tests. Expected: PASS.
- [ ] **Step 6:** Commit: `git add runner && git commit -m "Add context builder with linked, recent and LSP definition chunks"`

### Task 10: Vue spike and LSP fixture recorder

This task gives a GO or NO-GO result for Vue rules (spec 7.8). It also makes the recorded LSP replies that the rule tests use.

**Files:**
- Create: `runner/spikes/vue/run.sh`, `runner/spikes/vue/vimrc`, `runner/spikes/vue/spike.vim`, `runner/spikes/vue/project/` (`kind.ts`, `Panel.vue`, `tsconfig.json`, `package.json`)
- Create: `runner/fixtures/record_lsp.py`
- Create: `runner/Tests/Fixtures/projects/c-enum/`, `c-sig/`, `ts-enum/`, `ts-sig/` (source files plus `scenarios.json`), and the recorded `lsp.json` in each
- Create: `runner/Sources/TestSupport/RecordedLSP.swift`
- Create: `docs/results/vue-spike.md`
- Test: `runner/Tests/RulesTests/RecordedLSPTests.swift`

**Interfaces:**
- Produces:
  - `scenarios.json` per project: a list of `{"name", "file", "before", "after", "cursor": [l, c], "queries": [{"method", "file", "pos": [l, c]}], "infill": [string], "expect": [{"file", "line", "label", "range": [l1,c1,l2,c2], "text"}]}`. `before` and `after` are full file texts. `infill` holds the scripted model replies, in call order. Paths are relative to the project folder.
  - `record_lsp.py --project <dir>`: for each scenario, start the language server over stdio (`clangd` for `.c`/`.h`, `typescript-language-server --stdio` for TS, and with `@vue/typescript-plugin` in `initializationOptions.plugins` for Vue), open all project files, send `didChange` with `after`, wait for the server to be ready, send each query, and write `lsp.json`: a list of `{"method", "params", "result"}` in contract form 7 (convert LSP 0-based positions to 1-based Vim positions. Assert the fixtures are ASCII, so UTF-16 and byte columns are equal).
  - `final class RecordedLSP: LSPClient { init(url: URL, projectRoot: String); var misses: [String] { get } }`: matches on method, uri and position. A query with no recording returns `.null` and appends to `misses`.

- [ ] **Step 1:** Write the Vue project: `kind.ts` exports `enum Kind { Open, Closed }` and `function label(k: Kind): string`. `Panel.vue` has `<script setup lang="ts">` that imports both and has `switch (k) { case Kind.Open: ... case Kind.Closed: ... }`.
- [ ] **Step 2:** Write `run.sh`: install `@vue/language-server` and `@vue/typescript-plugin` (latest 3.x) and `typescript` into `runner/spikes/vue/node_modules`. Clone `yegappan/lsp` into `runner/spikes/vue/pack/plugins/start/lsp` and record its commit in `docs/results/vue-spike.md`. Run `vim -Nu runner/spikes/vue/vimrc -es -S runner/spikes/vue/spike.vim`. `vimrc` registers `typescript-language-server` with the Vue TS plugin for `typescript` and `vue` file types, and the Vue language server for `vue`, as the yegappan/lsp README shows. `spike.vim` opens `Panel.vue`, waits up to 20 s for the servers, then sends through the yegappan/lsp server object (`rpc_a` or the name in the cloned source) `textDocument/references` on `Open` in `kind.ts` and `textDocument/definition` on `label` in `Panel.vue`. It writes the replies and the time of each to `spike-result.json`.
- [ ] **Step 3:** Run `runner/spikes/vue/run.sh`. GO when both hold: the references reply holds a location inside the `Panel.vue` script block on the `case Kind.Open` line, and the definition reply points to `label` in `kind.ts`, each within 2 s. Else NO-GO. Write the result, the replies, the versions and the reason in `docs/results/vue-spike.md`. Record a `Ruling:` line in the SDD ledger.
- [ ] **Step 4:** Write the four fixture projects and their scenarios. Each project has one scenario per rule case of Tasks 12 to 15:
  - `c-enum`: `token.h` (`typedef enum { TOK_NUMBER, TOK_IDENT, TOK_PLUS, TOK_STAR, TOK_SLASH, TOK_EOF } TokenKind;`), `token.c` and `parser.c` (each has one `switch` on a `TokenKind`, one with `default:`). Scenarios: `add_value` (add `TOK_PERCENT` after `TOK_SLASH`), `rename_value` (`TOK_PLUS` to `TOK_ADD`), `utf8_line` (a `case` line in `parser.c` with a comment `/* é → */` before the label).
  - `c-sig`: `test.h` (`int test_run_step(struct test *t, int step);`), `test.c` (definition), `main.c` (two calls). Scenarios: `proto_changed` (add `int flags`), `def_changed` (edit the definition first), `calls_changed`.
  - `ts-enum`: `kind.ts` (`export enum Kind { A, B }` and `export type Mode = 'on' | 'off'`), `use.ts` (a `switch` on a `Kind` value and a `switch` on a `Mode` parameter). Scenarios: `add_enum_member`, `rename_enum_member`, `add_union_literal`.
  - `ts-sig`: `shape.ts` (`interface Shape { area(scale: number): number }`), `circle.ts` (`class Circle implements Shape`), `main.ts` (calls `area`). Scenarios: `interface_method_changed`, `calls_changed`.
  - If GO: `vue-enum` with `kind.ts` and `Panel.vue`, scenario `add_enum_member`.
- [ ] **Step 5:** Run `uv run python runner/fixtures/record_lsp.py --project runner/Tests/Fixtures/projects/<name>` for each project. Expected: each `lsp.json` exists and has a non-null result for each `textDocument/references` query. Commit the recordings (they are small text files, not generated).
- [ ] **Step 6: Write the failing test:** `RecordedLSPTests.replaysAndReportsMisses` (a recorded query returns its result, an unknown query returns `.null` and adds one miss).
- [ ] **Step 7:** Run `swift test --package-path runner --filter RecordedLSPTests`. Expected: FAIL, then implement `RecordedLSP`, then PASS.
- [ ] **Step 8:** Commit: `git add runner docs/results/vue-spike.md && git commit -m "Add Vue spike result, LSP recorder and rule fixture projects"`

### Task 11: Syntax layer and declaration diff

**Files:**
- Create: `runner/Sources/Rules/Syntax.swift`, `runner/Sources/Rules/Declarations.swift`, `runner/Sources/Rules/Diff.swift`
- Test: `runner/Tests/RulesTests/SyntaxTests.swift`, `runner/Tests/RulesTests/DiffTests.swift`

**Interfaces:**
- Consumes: `Lang`, `fileLang`, `VimPos`, `TextDoc`.
- Produces:
  - `enum Grammar { case c, typescript, tsx }`. Map: `.c` and `.h` to `c`. `.ts`, `.mts`, `.js`, `.mjs` to `typescript`. `.tsx` and `.jsx` to `tsx`. `.vue` to `typescript`, or `tsx` when the `<script>` tag has `lang="tsx"` or `lang="jsx"`.
  - `final class ParsedFile { init?(path: String, text: String); let text: String; let regions: [Range<Int>] }`. For `.vue`, each `<script>` block (same regex as `links.py` `_VUE_SCRIPT`) is parsed alone, and byte offsets map back to the whole file. Other files have one region.
  - `func newErrorCount(before: ParsedFile, after: ParsedFile, range: Range<Int>) -> Int`: ERROR and MISSING nodes that overlap `range` in `after`, minus those in the same place in `before`.
  - `struct EnumDecl { var name: String?; var kind: EnumKind (.cEnum, .tsEnum, .tsUnion); var members: [String]; var memberRanges: [Range<Int>]; var nameRange: Range<Int>? }`. For a C `typedef enum {...} T;` the name is `T`.
  - `struct Param { var name: String?; var optional: Bool; var rest: Bool }`. `struct FuncDecl { var name: String; var kind: FuncKind (.cPrototype, .cDefinition, .tsFunction, .tsMethod, .tsInterfaceMethod, .tsAbstractMethod, .tsOverload); var params: [Param]; var variadic: Bool; var returnType: String; var nameRange: Range<Int>; var signatureRange: Range<Int> }`. `signatureRange` runs from the start of the return type (or the declaration start) to the end of the parameter list or return type, before `{` or `;`. `var arity: ClosedRange<Int>` and `var acceptsAnyCount: Bool` (C `...`, TS rest).
  - `func enums(in f: ParsedFile) -> [EnumDecl]`, `func functions(in f: ParsedFile) -> [FuncDecl]`.
  - `enum EnumChange: Equatable { case added(EnumDecl, value: String, neighbor: String?), renamed(EnumDecl, old: String, new: String) }`. `func enumChanges(before: ParsedFile, after: ParsedFile) -> [EnumChange]`. Match enums by name (anonymous ones by position). Same member count and exactly one member differs: `renamed`. Else each new member is `added`. `neighbor` is the member before it, or the first unchanged member.
  - `struct SignatureChange { var old: FuncDecl; var new: FuncDecl }`. `func signatureChanges(before: ParsedFile, after: ParsedFile) -> [SignatureChange]`: same name and kind, and the parameter text or return type text differs (whitespace collapsed).

- [ ] **Step 1: Write the failing tests:** `parsesEachGrammar` (C, TS, TSX, JSX and a Vue file with two script blocks, no ERROR nodes), `vueOffsetsMapToFile` (a node in the second script block has its byte offset in the whole file), `newErrorCountIgnoresOldErrors`, `cTypedefEnumName`, `tsUnionOfLiterals` (`type Mode = 'on' | 'off'` is an enum of kind `.tsUnion`, and `type X = A | B` with type names is not), `enumAddedAndRenamed` (the c-enum `add_value` and `rename_value` scenarios), `signatureChangedCProto` (c-sig `proto_changed`: old arity 2..2, new 3..3), `signatureKindsTS` (interface method, abstract method, overload signature and implementation each get the right kind), `variadicAndOptionalArity` (`int f(int a, ...)`, `f(a: number, b?: number)`, `f(...xs: number[])`).
- [ ] **Step 2:** Run `swift test --package-path runner --filter "SyntaxTests|DiffTests"`. Expected: FAIL.
- [ ] **Step 3:** Implement with SwiftTreeSitter queries. Keep the query strings in `Declarations.swift`, one per grammar and declaration kind.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:** Commit: `git add runner && git commit -m "Add tree-sitter syntax layer and declaration diff"`

### Task 12: Rule engine and rule 1 rename

**Files:**
- Create: `runner/Sources/Rules/RuleEngine.swift`, `runner/Sources/Rules/FileSource.swift`, `runner/Sources/Rules/EnumSwitchRule.swift`
- Modify: `runner/Sources/Server/Session.swift` (handle `changed`, send `suggest`, add `SessionInfiller`)
- Create: `runner/Sources/Prompt/Infiller.swift`
- Test: `runner/Tests/RulesTests/EnumRenameTests.swift`, `runner/Tests/RulesTests/RuleEngineTests.swift`, `runner/Tests/ServerTests/ChangedTests.swift`

**Interfaces:**
- Consumes: `LSPClient`, `Location`, `positionParams`, `ParsedFile`, `enumChanges`, `newErrorCount`, `SuggestItem`, `RecordedLSP`.
- Produces:
  - Prompt: `struct InfillCall: Equatable, Sendable { var file: String; var prefix: String; var suffix: String; var first: ExtraChunk?; var maxTokens: Int; var nIndent: Int }` and `protocol Infiller: Sendable { func infill(_ call: InfillCall) async throws -> String }`. It returns the `serverIndentStop` text. `SessionInfiller` (in `Server/Session.swift`) conforms: it builds chunks with the session `ContextBuilder` (with `first` as the first chunk), calls `makeRequest(prefix:suffix:chunks:)`, and runs `Engine` on slot 1. TestSupport: `final class ScriptedInfiller: Infiller { init(_ replies: [String]); var calls: [InfillCall] { get } }`.
  - `protocol FileSource: Sendable { func text(_ path: String) -> String? }`. `struct SessionFiles: FileSource`: the session buffer first, then the disk file, else nil.
  - `struct RuleContext { var file: String; var before: String; var after: String; var cursor: VimPos; var lsp: LSPClient; var infiller: Infiller; var files: FileSource }`
  - `protocol Rule: Sendable { var name: String { get }; func run(_ ctx: RuleContext) async throws -> [SuggestItem] }`
  - `struct RuleEngine { init(rules: [Rule], budget: Duration = .milliseconds(1500)); func run(_ ctx: RuleContext) async -> [SuggestItem] }`. Rules run at the same time. A rule that passes the budget or throws gives no items. Each item goes through the quality guard: apply it to the target text, parse, and drop it when `newErrorCount > 0`. Items are deduplicated by (file, range).
  - `struct EnumSwitchRule: Rule` (rename part in this task). Find: `textDocument/references` on the neighbor member, and on the enum name when it has one. Keep locations inside a `case` label or a `switch` condition. The target is the enclosing `switch`. For `renamed`, each `case OLD` label in a target switch becomes one item: range = the `OLD` identifier, text = `NEW`, label = `rename OLD to NEW`, no model call.
  - Session: a `changed` message cancels the running `changed` task, starts `RuleEngine.run`, and sends one `suggest` when items exist. The session keeps `after` as the new text of that buffer.

- [ ] **Step 1: Write the failing tests:**

```swift
@Test func renameInBothSwitches() async throws {
    let s = try Scenario.load("c-enum", "rename_value")       // TestSupport: loads files, RecordedLSP, ScriptedInfiller
    let items = try await EnumSwitchRule().run(s.context)
    #expect(items == s.expected)
    #expect(s.lsp.misses.isEmpty)
    #expect(s.infiller.calls.isEmpty)
}
@Test func renameTSEnumMember() async throws { /* ts-enum rename_enum_member */ }
@Test func utf8LineRangeHitsLabel() async throws { /* c-enum utf8_line: the range bytes in parser.c equal "TOK_PLUS" */ }
```

  `RuleEngineTests`: `slowRuleIsDropped` (a rule that sleeps 2 s gives nothing, and `run` returns within 1.7 s), `throwingRuleIsDropped`, `brokenEditIsDropped` (an item whose text is `case (:` is dropped), `lspTimeoutEndsRule` (an `LSPClient` that never answers: `run` returns within 1.7 s), `fileMissingIsSkipped` (a reference to a deleted file gives no item and no error), `bufferWinsOverDisk`.
  `ChangedTests` (server, tiny model, RecordedLSP behind a fake plugin client that answers `lsp` messages from `lsp.json`): `changedSendsSuggest` (c-enum `rename_value`: one `suggest` with the expected items), `newChangedCancelsOld`, `noItemsSendsNothing`.
- [ ] **Step 2:** Run `swift test --package-path runner --filter "EnumRenameTests|RuleEngineTests|ChangedTests"`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:** Commit: `git add runner && git commit -m "Add rule engine, quality guard and enum rename rule"`

### Task 13: Rule 1 new value and `-Wswitch`

**Files:**
- Modify: `runner/Sources/Rules/EnumSwitchRule.swift`
- Test: `runner/Tests/RulesTests/EnumAddTests.swift`

**Interfaces:**
- Consumes: `EnumSwitchRule` find step (Task 12), `Infiller`, `makeRequest`.
- Produces: `EnumSwitchRule` handles `added`:
  - Skip a target switch that already has `case NEW`.
  - Insert point: the start of the `default:` line, else the start of the line of the closing `}`. The case line indent equals the indent of the first `case` label in that switch.
  - Value text: C and TS enum: `NEW` for C, `Enum.NEW` for a TS enum. TS union: the literal as written in the union (`'new'`).
  - FIM: an `InfillCall` with `prefix` = target text up to the insert point plus `<indent>case VALUE:`, `suffix` = `"\n"` plus the target text from the insert point, `maxTokens` 128, `nIndent` = case indent, `first` = the changed enum declaration text from `after` (filename relative to the project root).
  - The reply is cut at the first line whose indent is at most the case indent and that starts with `case`, `default` or `}`. Item: range = empty range at the insert point, text = `<indent>case VALUE:` + reply + `"\n"`, label = `case VALUE in <function name>`, `line` = insert line.
  - C only: also send `textDocument/diagnostic` for each file that holds a reference. A diagnostic whose message matches `enumeration value '(\w+)' not handled in switch` for `NEW` adds its `switch` as a target. A `null` result adds nothing.
  - TS union: references on the alias name that sit in a parameter or variable type annotation lead to `switch` statements on that identifier inside the same function body.

- [ ] **Step 1: Write the failing tests:** `addCaseInBothCSwitches` (c-enum `add_value`: two items, one before `default:`, one before `}`, and each `ScriptedInfiller` call has `first` equal to the new enum text), `addCaseTSEnum`, `addCaseTSUnion` (ts-enum `add_union_literal`: the item text holds `case 'new':`), `skipSwitchThatHasCase`, `diagnosticAddsTarget` (a recorded diagnostic for a switch that references do not find), `nullDiagnosticIsHarmless`, `replyCutAtNextCase` (scripted reply `" return 1;\n    case TOK_X: return 2;"` gives item text ending in `return 1;\n`).
- [ ] **Step 2:** Run `swift test --package-path runner --filter EnumAddTests`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:** Commit: `git add runner && git commit -m "Add enum new-value rule with FIM case bodies"`

### Task 14: Rule 2 signature to definition, both ways

**Files:**
- Create: `runner/Sources/Rules/SignatureRule.swift`
- Test: `runner/Tests/RulesTests/SignatureTests.swift`

**Interfaces:**
- Consumes: `signatureChanges`, `functions(in:)`, `LSPClient`, `Infiller`, `RuleEngine`.
- Produces: `struct SignatureRule: Rule`.
  - Find, by the kind of the changed declaration: `.cPrototype` → `textDocument/definition` at the name. `.cDefinition` → `textDocument/declaration`. `.tsInterfaceMethod`, `.tsAbstractMethod` → `textDocument/implementation`. `.tsFunction` with `.tsOverload` siblings of the same name in the same file → those overload signatures (no LSP). A `.d.ts` declaration → `textDocument/implementation`. Drop targets in the changed file at the changed range.
  - Edit at each target: find the `FuncDecl` at the location. Gap = its `signatureRange`. FIM: an `InfillCall` with `prefix` = target text before the gap, `suffix` = text after the gap, `maxTokens` 64, `nIndent` 0, `first` = the new declaration text.
  - Accept the reply only when the target text with the reply in the gap parses, has a `FuncDecl` with the same name at that place, and `newErrorCount == 0`. Else drop.
  - Item: range = the gap, text = the reply, label = `signature of NAME`, `line` = the gap start line.

- [ ] **Step 1: Write the failing tests:** `protoToDefinition` (c-sig `proto_changed`: one item in `test.c`, the scripted reply is accepted), `definitionToProto` (c-sig `def_changed`: one item in `test.h`), `interfaceToImplementation` (ts-sig `interface_method_changed`: one item in `circle.ts`), `overloadSiblings` (a TS file with two overloads and one implementation, no LSP queries), `wrongNameIsDropped` (scripted reply `int other_fn(struct test *t, int step, int flags)` gives no item), `garbageIsDropped` (scripted reply `)(` gives no item).
- [ ] **Step 2:** Run `swift test --package-path runner --filter SignatureTests`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:** Commit: `git add runner && git commit -m "Add signature-to-definition rule in both directions"`

### Task 15: Rule 2 call sites

**Files:**
- Modify: `runner/Sources/Rules/SignatureRule.swift`
- Test: `runner/Tests/RulesTests/CallSiteTests.swift`

**Interfaces:**
- Consumes: `SignatureChange`, `FuncDecl.arity`, `acceptsAnyCount`.
- Produces: `SignatureRule` also finds call sites, for C and TS:
  - `textDocument/references` on the function name in `after`. Keep locations that are the function part of a `call_expression`.
  - A call becomes a target when its argument count is outside `new.arity` and `new.acceptsAnyCount` is false.
  - Gap = the text between the parentheses. FIM with `maxTokens` 64, `nIndent` 0, `first` = the new declaration text. Accept only when the call still parses and `newErrorCount == 0`.
  - Item: range = the gap, text = the reply, label = `call of NAME`, `line` = the call line.

- [ ] **Step 1: Write the failing tests:** `cCallsGetSuggestions` (c-sig `calls_changed`: two items in `main.c`), `tsCallsGetSuggestions` (ts-sig `calls_changed`), `fittingCallIsSkipped` (a call with an optional parameter left out gives no item), `variadicNeverTargets`.
- [ ] **Step 2:** Run `swift test --package-path runner --filter CallSiteTests`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:** Commit: `git add runner && git commit -m "Add call-site suggestions for changed signatures"`

### Task 16 (do only if Task 10 is GO): Vue in the rules

**Files:**
- Modify: `runner/Sources/Rules/EnumSwitchRule.swift`, `runner/Sources/Rules/SignatureRule.swift` (only if a test shows a need)
- Test: `runner/Tests/RulesTests/VueRuleTests.swift`

**Interfaces:**
- Consumes: `ParsedFile` Vue regions (Task 11), the `vue-enum` fixture (Task 10).

- [ ] **Step 1: Write the failing tests:** `vueSwitchGetsNewCase` (vue-enum `add_enum_member`: one item inside the `Panel.vue` script block, at a byte range that is correct in the whole file), `vueTemplateIsNotTouched` (a `case`-like text in the template gives no item).
- [ ] **Step 2:** Run `swift test --package-path runner --filter VueRuleTests`. Expected: FAIL or PASS. If PASS, Task 11 already covers Vue, and this task adds only the tests.
- [ ] **Step 3:** Fix what fails.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:** Commit: `git add runner && git commit -m "Add Vue script blocks to the edit rules"`

If Task 10 is NO-GO: `Rules` skip `.vue` files (`Grammar` for `.vue` returns nil in rules only). Add the test `vueIsSkippedAfterNoGo` to `SyntaxTests` and commit. Completion in Vue stays.

### Task 17: Bench tool and baseline measurement

**Files:**
- Create: `runner/Sources/lbfim-bench/main.swift`
- Modify: `runner/fixtures/make_fixtures.py` (add `--bench`)
- Create: `docs/results/runner-speed.md`

**Interfaces:**
- Consumes: `Model`, `generate`.
- Produces:
  - `make_fixtures.py --bench --eff-bit 2.0` writes `generated/bench/model.lbf`: the real Qwen2.5-Coder-0.5B shapes (Global Constraints), random weights, `convert_model(model, 2.0, init=False)`, fp16, `write_final`, `export`. Also `--eff-bit 1.0` to `generated/bench-1.0/`.
  - `lbfim-bench --model <path> [--runs 5] [--json]` prints the median of 5 runs after 1 warm-up, for: `cold_prefill_ms` (4096 random tokens, empty cache), `warm_first_token_ms` (the same prompt with the last 64 tokens changed, so the prefix is reused), `decode_tok_s` (128 decode steps, stop tokens ignored), `rss_mb` (max resident size from `getrusage`) and `footprint_mb` (`task_vm_info.phys_footprint`). The bench runs one prefill and decode loop per run, in one process.

- [ ] **Step 1:** Run `uv run python runner/fixtures/make_fixtures.py --bench --eff-bit 2.0` and the same with `1.0`. Expected: two `model.lbf` files, about 160 MB and 115 MB.
- [ ] **Step 2:** Implement `lbfim-bench`.
- [ ] **Step 3:** Run `swift run -c release --package-path runner lbfim-bench --model runner/Tests/Fixtures/generated/bench/model.lbf --json` and the same for `bench-1.0`. Expected: five numbers per model.
- [ ] **Step 4:** Write `docs/results/runner-speed.md`: a table with columns `step`, `model`, `cold_prefill_ms`, `warm_first_token_ms`, `decode_tok_s`, `rss_mb`, `footprint_mb`, `kept`. Add the baseline rows. A step "helps" when `decode_tok_s` or `warm_first_token_ms` or `cold_prefill_ms` improves by at least 3 percent, no other column gets worse by more than 3 percent, and all `RunnerTests` pass.
- [ ] **Step 5:** Commit: `git add runner docs/results/runner-speed.md && git commit -m "Add runner bench and baseline speed numbers"`

### Task 18: Speed step 1, fused kernels

**Files:**
- Modify: `runner/Sources/Runner/Metal/kernels.metal`, `runner/Sources/Runner/Kernels.swift`, `runner/Sources/Runner/Model.swift`, `docs/results/runner-speed.md`
- Test: `runner/Tests/RunnerTests/KernelTests.swift` (add one test per fused kernel)

**Interfaces:**
- Consumes: `Kernels`, the Task 3 op fixtures, the Task 4 parity fixtures.
- Produces: fused kernels, each behind a flag in `Model` (`ModelOptions.fusedQKV`, `.fusedMLP`, `.fusedNorm`, default from the measurement):
  - QKV projection in one dispatch.
  - The whole MLP block in one dispatch.
  - RMSNorm folded into the next projection.

- [ ] **Step 1: Write the failing tests:** `fusedQKVMatchesUnfused`, `fusedMLPMatchesUnfused`, `fusedNormMatchesUnfused` (same inputs, outputs within `1e-2 + 1e-2 * |ref|`).
- [ ] **Step 2:** Run `swift test --package-path runner --filter KernelTests`. Expected: FAIL.
- [ ] **Step 3:** Implement the three fusions. Tile sizes and threadgroup layout are your choice (spec 10).
- [ ] **Step 4:** Run `swift test --package-path runner --filter RunnerTests`. Expected: PASS, with all parity tests.
- [ ] **Step 5:** Run the bench for each fusion alone and for all three. Add the rows. Set each flag default to on only when that fusion helps (Task 17 rule). Record the result as a `Ruling:` in the SDD ledger.
- [ ] **Step 6:** Commit: `git add runner docs/results/runner-speed.md && git commit -m "Add fused QKV, MLP and norm kernels"`

### Task 19: Speed step 2, function constants and a prebuilt `.metallib`

**Files:**
- Create: `runner/scripts/build-metallib.sh`
- Modify: `runner/Sources/Runner/Metal/kernels.metal`, `runner/Sources/Runner/MetalContext.swift`, `runner/Package.swift` (copy `default.metallib` as a resource), `docs/results/runner-speed.md`
- Test: `runner/Tests/RunnerTests/MetalLibTests.swift`

**Interfaces:**
- Produces: shapes (hidden size, heads, KV heads, head_dim, split dims, intermediate size, group size) become Metal function constants. `MetalContext(library: .prebuilt)` loads `default.metallib` and makes one pipeline per (kernel, shape set). `MetalContext(library: .source)` stays for tests and for a missing metallib. Kernels have no run-time branches on shape.
- `build-metallib.sh`: `xcrun metal -O3 -c kernels.metal -o kernels.air` and `xcrun metallib kernels.air -o Sources/Runner/Metal/default.metallib`.

- [ ] **Step 1: Write the failing test:** `prebuiltMatchesSource` (the tiny model gives equal logits with `.prebuilt` and `.source`, within 1e-3).
- [ ] **Step 2:** Run `swift test --package-path runner --filter MetalLibTests`. Expected: FAIL.
- [ ] **Step 3:** Implement. Run `runner/scripts/build-metallib.sh` (needs the Metal Toolchain from Task 1 Step 1).
- [ ] **Step 4:** Run `swift test --package-path runner --filter RunnerTests`. Expected: PASS.
- [ ] **Step 5:** Run the bench. Add the row. Keep the step only when it helps. Else revert to the Task 18 state and record why.
- [ ] **Step 6:** Commit: `git add runner docs/results/runner-speed.md && git commit -m "Compile kernels ahead with shape function constants"`

### Task 20: Speed step 3, one command buffer per decode step

**Files:**
- Modify: `runner/Sources/Runner/Model.swift`, `docs/results/runner-speed.md`
- Test: `runner/Tests/RunnerTests/ParityTests.swift` (add one test)

**Interfaces:**
- Produces: `decode` encodes all layers and the output head into one `MTLCommandBuffer` and one compute encoder, and waits once. The argmax runs on the GPU, so only one token id comes back. `decode` keeps its signature. Add `func decodeArgmax(slot: Int, token: Int32) throws -> Int32`, and `generate` uses it.

- [ ] **Step 1: Write the failing test:** `decodeArgmaxEqualsArgmaxOfDecode` (32 steps on the tiny model).
- [ ] **Step 2:** Run `swift test --package-path runner --filter ParityTests`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run `swift test --package-path runner --filter "RunnerTests|ServerTests"`. Expected: PASS.
- [ ] **Step 5:** Run the bench. Add the row. Keep the step only when it helps.
- [ ] **Step 6:** Commit: `git add runner docs/results/runner-speed.md && git commit -m "Run each decode step in one command buffer"`

### Task 21: Speed step 4, decode megakernel

Start only after Tasks 18 to 20 have rows in `docs/results/runner-speed.md`.

**Files:**
- Modify: `runner/Sources/Runner/Metal/kernels.metal`, `runner/Sources/Runner/Model.swift`, `docs/results/runner-speed.md`
- Test: `runner/Tests/RunnerTests/ParityTests.swift` (add one test)

**Interfaces:**
- Produces: `ModelOptions.megakernel: MegakernelMode (.off, .perLayer, .wholeModel)`. Try `.perLayer` first. Try `.wholeModel` only when `.perLayer` helps.

- [ ] **Step 1: Write the failing test:** `megakernelMatchesBaseline` (for each mode, 32 greedy steps on the tiny model give the same ids as `.off`, and logits within 1e-2).
- [ ] **Step 2:** Run `swift test --package-path runner --filter ParityTests`. Expected: FAIL.
- [ ] **Step 3:** Implement `.perLayer`. Measure. If it helps, implement `.wholeModel` and measure.
- [ ] **Step 4:** Run `swift test --package-path runner --filter RunnerTests`. Expected: PASS.
- [ ] **Step 5:** Add the rows. Set the default to the fastest mode that helps, else `.off`. Remove the code of a mode that does not help.
- [ ] **Step 6:** Commit: `git add runner docs/results/runner-speed.md && git commit -m "Add decode megakernel option"`

### Task 22 (do only if `cold_prefill_ms` ≥ 1500 after Task 21): simdgroup prefill

**Files:**
- Modify: `runner/Sources/Runner/Metal/kernels.metal`, `runner/Sources/Runner/Kernels.swift`, `docs/results/runner-speed.md`
- Test: `runner/Tests/RunnerTests/KernelTests.swift`

**Interfaces:**
- Produces: `binaryMatmul` unpacks sign bits to fp16 tiles in threadgroup memory and multiplies with `simdgroup_matrix` (old spec section 9).

- [ ] **Step 1: Write the failing test:** `simdgroupMatmulMatchesNumpy` (the Task 3 matmul fixture, plus 512 input rows).
- [ ] **Step 2:** Run `swift test --package-path runner --filter KernelTests`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run `swift test --package-path runner --filter RunnerTests`. Expected: PASS.
- [ ] **Step 5:** Run the bench. Add the row. Keep it only when it helps.
- [ ] **Step 6:** Commit: `git add runner docs/results/runner-speed.md && git commit -m "Add simdgroup matrix prefill kernel"`

### Task 23: Targets report and README

**Files:**
- Create: `runner/README.md`, `runner/Sources/lbfim-bench/HintBench.swift`, `runner/fixtures/make_big_project.py`
- Modify: `docs/results/runner-speed.md`

**Interfaces:**
- Consumes: everything above.
- Produces:
  - `make_big_project.py --out <dir>`: a C project with 1000 files (one header with an enum, 40 files with a `switch` on it, the rest filler), plus a recorded-form `lsp.json` for the `add_value` edit.
  - `lbfim-bench hint --model <path> --project <dir>`: runs a `Session` with the `bench` model, a fake plugin client that answers from `lsp.json` with 50 ms delay per reply, and sends the `changed` message. It prints the time from `changed` to `suggest`.
  - `runner/README.md`: build (`swift build -c release --package-path runner`, `runner/scripts/build-metallib.sh`), run (`lbfim-server --model ... --tokenizer ...`), ports, idle exit, the "How this plan reads the contract" list, and how to make fixtures.

- [ ] **Step 1:** Run the bench on `bench/model.lbf` (eff_bit 2.0) with the final defaults. Expected: `warm_first_token_ms` < 300, `cold_prefill_ms` < 1500, `decode_tok_s` ≥ 60.
- [ ] **Step 2:** Start `lbfim-server` with `bench/model.lbf` and one client. Send a 4096-token `complete`. Read the server RSS with `ps -o rss= -p <pid>`. Expected: at most 400 MB (n_ctx 16384, 8-bit KV).
- [ ] **Step 3:** If `llama-server` (llama.cpp) is installed, measure its RSS with `Qwen2.5-Coder-0.5B-Q4_K_M.gguf` on the same prompt. Else record the size of that GGUF file as a lower bound. Expected: the lbfim-server RSS is lower (anti-goal 4).
- [ ] **Step 4:** Run `uv run python runner/fixtures/make_big_project.py --out runner/Tests/Fixtures/generated/big` and `lbfim-bench hint`. Expected: under 1000 ms.
- [ ] **Step 5:** Write all numbers, pass or fail, in a "Targets" section of `docs/results/runner-speed.md`. If a target fails, stop and report to the owner with the numbers. Do not change a target.
- [ ] **Step 6:** Write `runner/README.md`. Run `swift test --package-path runner`. Expected: all tests pass.
- [ ] **Step 7:** Commit: `git add runner docs/results/runner-speed.md && git commit -m "Add targets report and runner README"`

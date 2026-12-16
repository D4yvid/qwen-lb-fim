# lbfim runner, server and Vim plugin

Date: 2026-12-16
Status: draft for owner review (builder check done)
Replaces: sections 8.7 (Swift runner) and 8.8 (Server) of `2026-12-15-littlebit-fim-design.md`, and its non-goal "no new editor plugin".

## 1. Intent

The owner wants to use the LittleBit FIM model in Vim 9 on the Mac, with no llama.cpp and no llama.vim.
llama.cpp cannot run LittleBit weights, so a custom runner is required in any case.

The owner also wants the completion to be a little smarter than plain FIM, in the style of Cursor Tab:
when an edit in one file makes another file wrong, the editor shows a hint such as `⇥ Open src/test.c:42`.
TAB opens that file at that place and shows the suggested edit there. A second TAB applies it.

Two cases come first (owner choice, 2026-12-16):

1. **Enum → switch.** The owner adds or renames a value in an enum or a union type. Each `switch` on that type in the project needs a change.
2. **Signature → definition.** The owner changes a function signature (for example a prototype in `test.h`). The definition (in `test.c`) needs the same change.

The "smart" part lives in the plugin and server (owner: "we can make the plugin smart too"). The model does only FIM.

## 2. Goals

- G1. A Swift runner with custom, fused Metal kernels that runs the exported LittleBit model (`.lbf`, plan Task 15) on the M2 Pro.
- G2. A Swift server process (`lbfim-server`) that holds the runner, builds prompts, and runs the edit rules.
- G3. A Vim9script plugin (`lbfim.vim`) that shows ghost-text completions and cross-file edit suggestions, and applies them with TAB.
- G4. The two edit rules (rule 2 both ways, plus call sites) in section 1, for C, TypeScript (with TSX), JSX and Vue.
- G5. The plugin works with yegappan/lsp. The owner moves his own Vim config from coc.nvim to yegappan/lsp (he edits it himself, 2026-12-16). The plugin README lists the language servers it needs.

## 3. Non-goals

- No tool calling in the model. A 0.5B sub-1-bit model cannot do it reliably (in a test on 2026-12-16, Qwen3-4B already wrote a wrong `old_text` in an edit tool call).
- No retraining for next-edit prediction. The model stays a FIM model.
- No Elixir, Zig, Swift or Svelte support (owner, 2026-12-16). The model languages are C, TypeScript, JSX, Vue, HTML, CSS.
- No Neovim and no other editors in this plan. The plain `POST /infill` endpoint stays for tests and other clients.
- No language server inside `lbfim-server`. Vim owns the language servers (section 6.4).

## 4. Anti-goals (failure, even if the code works)

- Typing feels slow: a completion or a hint arrives after the owner has moved on (targets in section 9).
- Wrong suggestions are common enough that the owner turns the feature off. Few good hints are better than many bad hints.
- The plugin or server breaks the owner's normal LSP use in Vim (diagnostics, go to definition, and so on).
- Total memory (runner + server) is more than a llama.cpp Q4_K_M build of the same base model.

## 5. Constraints

- Hardware: M2 Pro, 16 GB, shared with daily work. Only one model process runs at a time.
- Editor: Vim 9 with vim9script. Vim 9 has no tree-sitter, so parsing runs in the server.
- Runner and server: Swift and Metal. Weights are memory-mapped (`.lbf`, spec 8.6).
- Repos (owner, 2026-12-16): the Vim plugin is a separate repo, `~/projects/lbfim.vim`. The Swift runner and server stay in this repo under `runner/`, because they share the `.lbf` format and the MLX parity tests (my call).
- The prompt must match the training layout token for token: llama.cpp `format_prompt_infill` with the request shapes of `lbfim/vimreq.py` `PROFILES`. Training (Task 20, owner 2026-12-16) uses 70% `long` (`n_ctx` 8192, `n_batch` 4096, 512 lines above, 128 lines below, up to 32 extra chunks) and 30% `short` (`n_ctx` 4096, `n_batch` 2048, 256 and 64 lines, up to 16 chunks). Chunks have 16 to 32 lines. `n_predict` is 128. The model saw nothing else in training.
- Inference (owner, 2026-12-16): the owner's plugin builds the requests, so the llama.vim defaults do not bind. The runner uses `n_ctx` 16384 and `n_batch` 8192 (the `eval16k` profile). A request has at most 1024 lines above, 128 lines below and 48 extra chunks. Training stays at 8192 tokens (16384 tokens need 30 GB on the RTX 5090 for the 0.5B fine-tune). The 16k eval (`data/samples/heldout16k`) reports the quality at this size.
- Language servers: clangd (C), typescript-language-server (TS, JS, JSX, TSX), the Vue language server (`.vue`). They run inside Vim through yegappan/lsp.

## 6. Approaches

### 6.1 Where the analysis lives

- **A. Thin plugin, smart server.** The plugin captures events and shows results. The server parses with tree-sitter, runs the rules and calls the model.
- **B. Smart plugin, simple runner.** The plugin finds changes with regex, ctags and `:vimgrep`. Fragile without a real parser, and slow in vimscript.
- **C. LSP as the source of truth.** Definitions, references and diagnostics (clangd `-Wswitch`) come from the language servers.

**Chosen by the owner: A + C.** The server uses tree-sitter to see what changed and the language servers to find where it matters.

### 6.2 Transport between plugin and server

- **Vim JSON channel over local TCP (chosen, my call).** `ch_open('localhost:9932', {'mode': 'json'})`. One long-lived connection, no process per request, native Vim callbacks, and the server can stream and also send requests to Vim.
- HTTP with `curl` jobs (llama.vim style). One process per request, and the server cannot ask Vim for anything.

### 6.3 Who runs the language servers

- Server runs its own clangd and tsserver: doubles memory and indexing work next to the ones in Vim.
- **Vim runs them, and the server asks Vim (chosen by the owner).** The plugin forwards server requests through yegappan/lsp.

## 7. Design

### 7.1 Processes

```
Vim 9 ──(yegappan/lsp)── clangd, typescript-language-server, vue language server
  │
  └─ lbfim.vim ──JSON channel, localhost:9932── lbfim-server (Swift)
                                                 ├─ runner (Metal, mmap .lbf)
                                                 ├─ context builder
                                                 ├─ rule engine (tree-sitter)
                                                 └─ POST /infill (HTTP, same port + 1)
```

The plugin starts `lbfim-server` with `job_start` when no server answers on the port. The server exits when no client is connected for 10 minutes (my call).

### 7.2 Messages (Vim JSON channel)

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

- `complete` is sent on InsertEnter, after typing pauses (debounce, my call: 120 ms) and on a keymap (default `<C-a><C-n>`). `prefix` holds up to 1024 lines and `suffix` up to 128 lines: the `eval16k` request shape (Task 20, owner 2026-12-16).
- `changed` is sent after any change to a buffer, not only after Insert mode (owner, 2026-12-16): InsertLeave, and TextChanged debounced at 400 ms (my call). This covers `p`, `dd`, `:s`, `.`, undo and LSP renames. `before` is the buffer text at the last `changed` message. Hints show in Normal mode too.
- `buffer` is sent on BufEnter and on TextChanged (debounced). The server keeps the latest text of each open buffer, so other requests do not resend files.
- A new `complete` or `changed` cancels the old one of the same kind. Generation stops at once.
- Lines and columns are 1-based Vim positions. The plugin converts LSP positions (0-based, UTF-16) in the forwarded requests.

### 7.3 Plugin behavior (`lbfim.vim`)

- Completion: ghost text with `prop_add` virtual text at the cursor. In Insert mode `<Tab>` accepts it. The owner moves menu navigation to `<C-n>`/`<C-p>` only, so `<Tab>` is free in Insert mode. When no ghost text shows, `<Tab>` inserts a tab. `<Esc>` or any other key hides the ghost text.
- Suggestion: a one-line hint below the cursor line (virtual text): `⇥ Open src/test.c:42  (signature of test_run_step)`. With more than one item: `⇥ Open src/a.c:10 (+2 more)`.
- In Normal mode, `<Tab>` acts on a hint only while a hint shows. At other times it keeps its normal meaning (`<C-i>`, jump forward). `<Tab>` on a hint opens the file at `line` (`:edit` + cursor). The plugin shows the change at `range` as a diff: the old text struck through, the new text as virtual text below. `<Tab>` applies it, `<Esc>` drops it, and `]s` goes to the next item.
- The plugin holds no rules. It shows text, jumps and applies ranges.
- LSP forwarding: `lsp.Server()` (for the file in the request, loaded with `bufadd`/`bufload` when needed) and `rpc_a(method, params, cb)`. The reply goes back as `lsp_result`.

### 7.4 Context builder

- Builds the exact llama.cpp `/infill` token layout used in training: `<|repo_name|>`, extra chunks with `<|file_sep|>` and file names, then the current file with the FIM tokens.
- Extra chunks, in this order, up to 48: chunks from files that the current file includes or imports (same link rules as training, `lbfim/data/links.py`), chunks from recently edited buffers, chunks around the symbols in the current window (from the LSP, `textDocument/definition`). Chunk size 16 to 32 lines, as in training.
- For an edit suggestion, the changed declaration (for example the new prototype from `test.h`) is always included, as the LAST extra chunk (next to the current file, as training places linked chunks). The extra-chunk budget is n_ctx - n_batch - 2*n_predict (7936 tokens at 16k), so llama.cpp never cuts a chunk (ruling 2026-12-16, runner Task 9).

### 7.5 Rule engine

Tree-sitter grammars: C, TypeScript, TSX, Vue (with embedded script). Each rule: detect from `before` / `after`, find targets with the LSP, then build edits with the model.

**Rule 1: enum → switch.**

- Detect: a value added to or renamed in a C `enum`, a TS `enum`, or a TS union of string or number literals (`type Kind = 'a' | 'b'`).
- Find: `textDocument/references` on the enum type name (or on a neighbor value). Keep the references inside a `switch` condition, or inside a `case` label of a `switch`. In C, also use clangd diagnostics `-Wswitch` ("enumeration value not handled") when they are available.
- Edit: insert a new `case NEW_VALUE:` before `default:` or before the closing `}`. The model fills the case body with FIM (prefix up to the new `case` line, suffix from the next `case` or `}`).
- Rename: replace the old name in each `case` label. No model call.

**Rule 2: signature → definition, both ways (owner, 2026-12-16).**

- Detect: a function declaration or definition whose parameter list or return type changed (C prototype or definition, TS function, method, or interface method).
- Find: from a C prototype, `textDocument/definition`. From a C definition, `textDocument/declaration` (the prototype in the header). For TS, `textDocument/implementation` for interface and abstract methods, and the declaration for overloads and `.d.ts` files.
- Edit: cut the old signature span at the target (from the return type to the opening `{`). The model fills that gap with FIM, with the new declaration as the last extra chunk (see 7.4). If the model output does not parse as a signature with the same name, drop the suggestion.
- Call sites (in v1 for TS, owner, 2026-12-16; also C): `textDocument/references` on the function name. Each call whose argument count no longer fits the new parameter list becomes a suggestion. The model fills the argument list with FIM (the gap is the text between the parentheses).

**Quality guard (my call).** Every suggested edit must parse (tree-sitter, no new ERROR nodes in the edited range). Otherwise it is dropped. Each rule runs in at most 1.5 s, or it is dropped.

### 7.6 Runner

- Loads `.lbf` with mmap and one `makeBuffer(bytesNoCopy:)` (spec 8.6).
- Kernels (from spec 8.7): binary matrix-vector product for decode (the weight bit flips the sign of the fp16 input, then a sum, no multiplications by weights), binary matrix-matrix product for prefill, RMSNorm, RoPE, SiLU-gated MLP, attention with grouped KV heads, 8-bit KV cache with one scale per head per token, 4-bit tied embedding and output projection.
- Speed work, in this order. Measure after each step and keep a step only if it helps:
  1. Fused kernels: QKV projection in one dispatch. The whole MLP block in one dispatch. RMSNorm folded into the next projection.
  2. Shapes as Metal function constants (dims, heads, split sizes), compiled ahead into a `.metallib`. No runtime branches on shape.
  3. One command buffer per decode step for the whole model.
  4. A per-layer (or whole-model) decode megakernel. Try only after 1 to 3 are measured.
- KV prefix reuse: the cache keeps the token prefix of the last prompt. A new prompt reuses the longest common token prefix. Extra chunks come before the current file in the layout, so a change in the current file reuses all the chunk work.
- Greedy sampling. Stop at end-of-text, at `<|file_sep|>`, at a maximum token count, or at the llama.vim `n_indent` rule (the same editor view as `lbfim/eval/editor.py`).

### 7.7 Vim config

The owner changes his own Vim config (coc.nvim to yegappan/lsp, menu keys to `<C-n>`/`<C-p>`). The plan does not edit `~/.config/vim`. The plugin README gives the yegappan/lsp server registrations it expects: clangd, typescript-language-server, and the Vue language server.

### 7.8 Calls made by the builder check (my calls)

- Vue: the plan starts with a short spike. It checks that the Vue language server (hybrid mode, TS requests through the TS server plugin) answers `references` and `definition` in `.vue` script blocks through yegappan/lsp. If it does not, Vue leaves the v1 rules. Ghost-text completion in Vue stays.
- Several Vim instances: one server for all clients, with buffer state per connection. The server sends each `lsp` request to the Vim that sent the trigger.

## 8. Testing

- Runner parity: for the same prompt, the Swift runner and the MLX reference give the same top-1 token at each position, and logits within a set tolerance (spec 8.7).
- Prompt parity: for 100 held-out samples, the context builder gives the same token ids as `lbfim/infill.py`.
- Rules: small fixture projects (C and TS, Vue) with scripted edits. Each test checks the targets found and the parsed edit. LSP replies come from recorded fixtures, so the tests do not need Vim.
- End to end: a headless Vim (`vim -Nu NONE -es`) with the plugin, a recorded server reply, and a check of the applied buffer text.

## 9. Targets

- Completion first token: under 300 ms with a warm KV prefix, under 1.5 s for a cold 4096-token prompt (spec 9). A cold 16384-token prompt has no target yet: measure it.
- Decode: at least 60 tokens per second on the M2 Pro (my call).
- Hint: shown within 1 s after InsertLeave for a project with 1000 files (my call).
- Memory: runner + server under 300 MB resident, not counting the language servers (my call).

## 10. Left to the builder

- Kernel tile sizes, threadgroup layout, and the fusion boundaries after measurement.
- The Swift tree-sitter binding (for example SwiftTreeSitter) and how the grammars are built.
- The Swift tokenizer (port or `swift-transformers`).
- Exact debounce times and keymaps beyond the defaults above.
- Directory layout inside `runner/` (Swift package). The plugin is the separate repo `~/projects/lbfim.vim` (section 5).

## 11. Open items for the owner

- None yet. The builder check may add some.

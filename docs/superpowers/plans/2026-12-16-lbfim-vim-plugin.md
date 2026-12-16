# lbfim.vim Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `lbfim.vim`, a Vim9script plugin that shows ghost-text completions and cross-file edit hints from `lbfim-server`, applies them with `<Tab>`, and forwards the server's LSP requests through yegappan/lsp.

**Architecture:** One JSON channel to `localhost:9932` carries all messages. A small channel module owns the connection, the server start and the message dispatch. Five feature modules sit on top of it: sync (`buffer` and `changed`), ghost (`complete`, `chunk`, `done`), hint (`suggest`), lspfwd (`lsp`, `lsp_result`) and position (Vim to LSP position conversion). The plugin holds no edit rules. It shows text, jumps and applies ranges.

**Tech Stack:** Vim 9.1 (vim9script, text properties with virtual text, JSON channels, jobs, timers), yegappan/lsp, Python 3 (fake server and test runner only).

**Spec:** `/Users/dayvid/projects/littlebit-fim/docs/superpowers/specs/2026-12-16-lbfim-runner-plugin-design.md` (approved by the owner on 2026-12-16). This plan covers spec 7.2 (plugin side), 7.3, 7.7, 7.8 and the plugin part of section 8. The Swift server has its own plan. Where spec 10 says "`vim/` in this repo", spec 5 and the owner decision win: the plugin is a separate repo.

**Repo:** `/Users/dayvid/projects/lbfim.vim` (new). Task 1 creates it and puts a copy of this plan at `/Users/dayvid/projects/lbfim.vim/docs/plan.md`. All paths in the tasks are relative to the repo root.

## Global Constraints

- Vim 9.1 or later, `vim9script` in every `.vim` file. No legacy Vim script functions. No Neovim support.
- Do not edit `~/.config/vim`. The README tells the owner what to change.
- Message API (spec 7.2). Copy it exactly. The plugin sends:
  - `["complete", {id, file, cursor:[line,col], prefix, suffix}]`
  - `["changed",  {id, file, before, after, cursor:[line,col]}]`
  - `["buffer",   {file, version, text}]`
  - `["cancel",   {id}]`
  - `["lsp_result", {req, result}]` (answer to `lsp`)
- The server sends: `["chunk", {id, text}]`, `["done", {id}]`, `["suggest", {id, items:[{file, line, label, range:[l1,c1,l2,c2], text}]}]`, `["lsp", {req, method, params}]`.
- Channel framing (Vim JSON mode, checked on Vim 9.1.1752): the plugin sends every message with `ch_sendexpr(ch, [kind, body])` and no callback. Vim writes `[N,[kind,body]]` plus a newline, with a new positive `N` each time. The server ignores `N`. The server sends every message as `[0,[kind,body]]`. Vim passes `[kind,body]` to the channel callback. The plugin never calls `ch_sendraw()` or `ch_evalexpr()`.
- Lines and columns on the channel are 1-based Vim positions. A column is a 1-based byte index. `cursor` is `[line('.'), col('.')]`.
- Contract readings made by this plan follow. The Swift plan must agree (see "Open contract points" at the end). `id` is a Number from one counter per Vim. `range` end column `c2` is exclusive. In `lsp` params and in `lsp_result` results, every LSP `Position` object keeps its field names `line` and `character`, but holds a 1-based line and a 1-based byte column. The plugin converts them to and from LSP form (0-based, UTF-16). On any LSP failure, `result` is `v:null` (JSON `null`).
- `file` values that the plugin sends are absolute paths (`expand('%:p')` form). The plugin accepts absolute or cwd-relative `file` values from the server.
- `prefix`: up to 256 lines above the cursor line, then the cursor line up to the cursor, joined with `"\n"`. `suffix`: the cursor line from the cursor, then up to 64 lines below, joined with `"\n"`.
- Default options: `g:lbfim_enabled = 1`, `g:lbfim_port = 9932`, `g:lbfim_server_path = 'lbfim-server'`, `g:lbfim_server_args = []`, `g:lbfim_complete_delay = 120`, `g:lbfim_changed_delay = 400`, `g:lbfim_trigger_map = '<C-a><C-n>'`, `g:lbfim_no_maps = 0`, `g:lbfim_filetypes = ['c', 'cpp', 'typescript', 'typescriptreact', 'javascript', 'javascriptreact', 'vue', 'html', 'css']`.
- Hint text: one item gives `⇥ Open {file}:{line}  ({label})` (two spaces before the parenthesis). More than one item gives `⇥ Open {file}:{line} (+{n-1} more)` (one space). `{file}` is `fnamemodify(file, ':.')`.
- Text property types: `lbfim_ghost` (highlight `LbfimGhost`), `lbfim_hint` (`LbfimHint`), `lbfim_old` (`LbfimOld`), `lbfim_new` (`LbfimNew`). The plugin defines its own highlight groups with `highlight default link LbfimGhost Comment`, `highlight default link LbfimHint Comment`, `highlight default LbfimOld cterm=strikethrough gui=strikethrough`, `highlight default link LbfimNew DiffAdd`. Reason: with `-u NONE`, `prop_type_add()` fails with E970 for a group that does not exist.
- User messages start with `lbfim: `. Show them with `echohl ErrorMsg | echomsg ... | echohl None`. Never use `echoerr` and never let an exception leave a callback.
- Tests run headless: `vim -Nu NONE -i NONE -Es`. Facts checked on Vim 9.1.1752: in `-Es` mode, `TextChanged` and `CursorMoved` never fire (Ex mode has no Normal-mode main loop), so tests fire them with `doautocmd`. Insert-mode sessions work with `feedkeys(keys, 'xt!')` plus timers, but only when stdin stays open. `InsertEnter`, `InsertLeave`, `TextChangedI` and `CursorMovedI` fire. Normal-mode mappings work with `feedkeys(keys, 'xt')`.
- Commit messages use STE-flavored English and follow the session's commit attribution rules.

## Review Focus

1. The completion menu is open while ghost text shows. The owner's yegappan/lsp config has `autoComplete: true`, so the menu opens while he types. The ghost text must stay, and `<Tab>` must accept it. Task 5 has `Test_tab_accepts_with_menu_open`.
2. Replies that come late: a `chunk` or `suggest` arrives after the cursor moved, the buffer changed or a newer request went out. The plugin must show nothing in the wrong place. Task 5 has `Test_late_chunk_after_typing_is_ignored`. Task 6 has `Test_stale_suggest_is_ignored`.
3. No server: the binary is missing, or the server stops in the middle of a session. The owner expects one message, no error on each key, and a reconnect later. Task 2 has `Test_missing_binary_gives_one_message` and `Test_server_exit_then_reconnect`.
4. A suggestion that is out of date: its range is past the end of the file or past the end of a line. The plugin must not change the file. Task 6 has `Test_out_of_date_range_is_dropped`.
5. Positions with multibyte text: UTF-8 bytes versus UTF-16 units, and a column at the end of a line. Task 3 has `Test_multibyte_round_trip` and `Test_end_of_line_clamp`.

---

## File Structure

| File | Responsibility |
|---|---|
| `plugin/lbfim.vim` | Option defaults, highlight groups, `:LbfimEnable`/`:LbfimDisable`, calls each module's `Setup()` |
| `autoload/lbfim/channel.vim` | Connect, server start with `job_start`, send, dispatch by message kind, id counter |
| `autoload/lbfim/position.vim` | URI to path, Vim positions to LSP positions and back |
| `autoload/lbfim/sync.vim` | `buffer` and `changed` messages, debounce, filetype filter |
| `autoload/lbfim/ghost.vim` | `complete`, `chunk`, `done`, `cancel`, ghost text, Insert `<Tab>` |
| `autoload/lbfim/hint.vim` | `suggest`, hint line, open, diff preview, apply, `]s`, Normal `<Tab>` and `<Esc>` |
| `autoload/lbfim/lspfwd.vim` | `lsp` requests through yegappan/lsp, `lsp_result` replies |
| `test/fake_server.py` | Fake `lbfim-server`: speaks the JSON channel, plays a script, logs what it receives |
| `test/run.py` | Runs each `test/test_*.vim` in its own headless Vim |
| `test/runner.vim` | Inside Vim: runs every `g:Test_*` function and writes the result |
| `test/helpers.vim` | Shared test helpers |
| `test/fakelsp/autoload/lsp/lsp.vim` | Fake yegappan `lsp.Server()` for tests |
| `test/scripts/*.json` | Fake server scripts (recorded replies) |
| `test/fixtures/proj/*` | Small C project for hint and end-to-end tests |
| `tools/vue_spike.vim` | Manual spike for spec 7.8 (Vue language server) |
| `README.md` | Install, options, keys, yegappan/lsp registrations, test command |

---

### Task 1: Repo, fake server and test runner

**Files:**
- Create: `.gitignore`, `Makefile`, `docs/plan.md` (copy of this plan), `test/fake_server.py`, `test/run.py`, `test/runner.vim`, `test/helpers.vim`, `test/scripts/echo.json`, `test/test_harness.vim`

**Interfaces:**
- Produces (fake server CLI): `python3 test/fake_server.py --script PATH --log PATH [--port N] [--root DIR]`. With `--port 0` (default) it binds a free port on `127.0.0.1` and prints `PORT <n>` as its first stdout line.
- Produces (script format):
  ```json
  {"on_connect": [["kind", {}]],
   "rules": [{"when": "complete", "match": {}, "delay_ms": 0, "once": false,
              "send": [["chunk", {"id": "$id", "text": "x"}]]}]}
  ```
  `when` matches the received kind. `match` is a subset of the received body. A string value `"$id"` becomes the received body's `id` (a Number). The substring `$root` becomes the `--root` value (an absolute path with no trailing slash). An optional top-level `"on_connect_delay_ms"` delays the `on_connect` messages. Each received message goes to the log as one JSON line `[kind, body]`. The server binds with `SO_REUSEADDR`, so a test can start it again on the same port.
- Produces (`test/helpers.vim`, imported with `import './helpers.vim' as h`):
  - `StartFake(script: string): number` starts the fake with `test/scripts/{script}`, a new log in `$LBFIM_TEST_TMP`, and `--root` set to `fnamemodify('test/fixtures/proj', ':p:h')`. It uses `--port g:lbfim_port` when that variable exists, else `--port 0`. It waits for the `PORT` line, sets `g:lbfim_port` and returns the port.
  - `StopFake()`, `FakeLog(): list<any>`, `FakeMsgs(kind: string): list<dict<any>>` (bodies of one kind), `FreePort(): number`
  - `WaitFor(Cond: func(): bool, ms: number = 2000)` loops with `sleep 10m`. On timeout it adds `'WaitFor timeout'` to `v:errors`.
  - `InsertWith(start: string, Step: func(): string, ms: number = 3000)` starts Insert mode with `feedkeys(start, 'xt!')`. A 20 ms repeating timer calls `Step()`. When `Step()` returns a non-empty key string, the timer stops and feeds it with `feedkeys(keys, 't')`. The string must end Insert mode. On timeout it feeds `"\<Esc>"` and adds an error.
  - `PropTexts(lnum: number, type: string): list<string>` gives the `text` of the props of that type on that line, inline props first, then `below` props in order.
- Produces (runner): each test file is a vim9script file with `def g:Test_name()` functions and an optional `def g:Teardown()`.

- [ ] **Step 1: Create the repo**

```bash
mkdir -p /Users/dayvid/projects/lbfim.vim && cd /Users/dayvid/projects/lbfim.vim
git init
mkdir -p plugin autoload/lbfim test/scripts test/fixtures/proj test/fakelsp/autoload/lsp tools docs
cp /Users/dayvid/projects/littlebit-fim/docs/superpowers/plans/2026-12-16-lbfim-vim-plugin.md docs/plan.md
printf 'test/out/\n__pycache__/\n' > .gitignore
```

- [ ] **Step 2: Write the harness test**

`test/test_harness.vim`:

```vim
vim9script
import './helpers.vim' as h

def g:Test_fake_echo_round_trip()
  var port = h.StartFake('echo.json')
  var got: list<any> = []
  var ch = ch_open($'localhost:{port}', {mode: 'json', waittime: 200, callback: (_, m) => got->add(m)})
  ch_sendexpr(ch, ['complete', {id: 5}])
  h.WaitFor(() => len(got) > 0)
  assert_equal([['chunk', {id: 5, text: 'echo'}]], got)
  assert_equal([['complete', {id: 5}]], h.FakeLog())
  ch_close(ch)
enddef

def g:Test_insert_with_runs_keys()
  setline(1, 'a')
  h.InsertWith('A', () => "yy\<Esc>")
  assert_equal('ayy', getline(1))
enddef

def g:Teardown()
  h.StopFake()
  :%bwipe!
enddef
```

`test/scripts/echo.json`: one rule, `when: "complete"`, sends `["chunk", {"id": "$id", "text": "echo"}]`.

- [ ] **Step 3: Run it to see it fail**

Run: `python3 test/run.py test/test_harness.vim`
Expected: FAIL (`test/run.py` does not exist yet, or the helpers are missing).

- [ ] **Step 4: Write `test/fake_server.py`**

Use `asyncio` streams. Parse the input with `json.JSONDecoder().raw_decode` on a buffer and skip whitespace between messages. Vim ends each message with a newline, but do not rely on it. Write `json.dumps([0, msg]) + "\n"` for each sent message. Accept more than one connection. Flush the log after each line. Rules with `"once": true` fire one time.

- [ ] **Step 5: Write `test/run.py`, `test/runner.vim` and `test/helpers.vim`**

`test/run.py [files...]` (default: all `test/test_*.vim`). For each file it starts
`vim -Nu NONE -i NONE -Es --cmd 'set rtp^=.' -S test/runner.vim` with the environment variables `LBFIM_TEST=<file>` and `LBFIM_TEST_TMP=test/out/<name>`. Start Vim with `stdin=subprocess.PIPE` and keep the pipe open until Vim exits (Insert-mode tests need an open stdin). Time limit 120 s per file. Print `PASS <file>` or `FAIL <file>` and the result file. Exit 1 when one file fails.

`test/runner.vim` does these steps:
1. Run `filetype on` one time. Source `$LBFIM_TEST`.
2. Find the `Test_` functions with `getcompletion('Test_', 'function')`.
3. For each test: set `g:lbfim_server_path = '/nonexistent/lbfim-server'` (no test starts a real server by accident), run the test in a `try`, then call `g:Teardown()` when it exists. Collect `v:errors` and exceptions per test.
4. Write `$LBFIM_TEST_TMP/result.txt`. Run `qa!` when all tests pass, else `cquit 1`.

`Makefile`: target `test` runs `python3 test/run.py`.

- [ ] **Step 6: Run the tests**

Run: `make test`
Expected: `PASS test/test_harness.vim`, exit 0.

- [ ] **Step 7: Commit**

```bash
git add -A
git commit -m "Add the repo layout, the fake server and the headless test runner"
```

---

### Task 2: Channel module (connect, start, send, dispatch)

**Files:**
- Create: `autoload/lbfim/channel.vim`, `test/test_channel.vim`, `test/scripts/silent.json`, `test/scripts/push.json`

**Interfaces:**
- Consumes: `g:lbfim_port`, `g:lbfim_server_path`, `g:lbfim_server_args` (Task 8 sets defaults. Each function here reads them with `get(g:, name, default)` and the defaults from Global Constraints.)
- Produces:
  - `export def Connect(): bool` returns true when the channel is open after the call.
  - `export def IsOpen(): bool`
  - `export def Send(kind: string, body: dict<any>): bool` sends `[kind, body]` and returns true. When the channel is closed, it calls `Connect()`. When that opens the channel, it sends the message. Else it drops the message and returns false.
  - `export def Register(kind: string, Handler: func(dict<any>))` (one handler per kind, a new call replaces the old one)
  - `export def OnConnect(Handler: func())` (handlers run in order after each new connection)
  - `export def NextId(): number` (starts at 1, increases by 1)
  - `export def Close()`
  - `export def ResetForTest()` clears the failed state and the message flags (tests only).

Connect state machine:
1. `Connect()` calls `ch_open($'localhost:{port}', {mode: 'json', waittime: 50, callback: OnMessage, close_cb: OnClose})`. On success it runs the `OnConnect` handlers.
2. On failure, when no job started by the plugin runs: if `executable(g:lbfim_server_path)` is false, show `lbfim: cannot start lbfim-server: {path} is not executable` one time and enter the failed state. Else call `job_start([path] + args, {stoponexit: '', in_io: 'null', out_io: 'null', err_io: 'null'})` (the server serves several Vim instances and stops on its own after 10 minutes without clients). Then try `ch_open` every 100 ms, up to 50 times.
3. After 50 failed tries, show `lbfim: cannot connect to lbfim-server on port {port}` one time and enter the failed state.
4. In the failed state, `Connect()` does nothing for 10 s after the last failure. After 10 s, it starts again at step 1.
5. `OnClose` sets the state to closed. The next `Send()` reconnects (step 1).

`OnMessage(ch, msg)` calls the registered handler when `msg` is a list of 2 items, `msg[0]` is a string with a handler and `msg[1]` is a dict. It ignores all other messages. It catches all exceptions from handlers and shows them as `lbfim: {v:exception}`.

- [ ] **Step 1: Write the failing tests**

```vim
vim9script
import './helpers.vim' as h
import autoload 'lbfim/channel.vim'

def g:Test_send_wraps_kind_and_body()
  h.StartFake('silent.json')
  assert_true(channel.Connect())
  channel.Send('buffer', {file: '/x.c', version: 3, text: 'a'})
  h.WaitFor(() => len(h.FakeLog()) == 1)
  assert_equal([['buffer', {file: '/x.c', version: 3, text: 'a'}]], h.FakeLog())
enddef

def g:Test_server_message_reaches_handler()
  g:got = []
  channel.Register('suggest', (b) => g:got->add(b))
  h.StartFake('push.json')        # on_connect: ["suggest", {"id": 1, "items": []}], ["bogus", 1], "x"
  channel.Connect()
  h.WaitFor(() => len(g:got) == 1)
  sleep 100m
  assert_equal([{id: 1, items: []}], g:got)
enddef

def g:Test_next_id_increases()
  var a = channel.NextId()
  assert_equal(a + 1, channel.NextId())
enddef

def g:Test_autostart_runs_server_binary()
  var port = h.FreePort()
  g:lbfim_port = port
  g:lbfim_server_path = 'python3'
  g:lbfim_server_args = ['test/fake_server.py', '--port', string(port),
    '--script', 'test/scripts/silent.json', '--log', $'{$LBFIM_TEST_TMP}/auto.log']
  assert_false(channel.Connect())
  h.WaitFor(() => channel.IsOpen(), 6000)
enddef

def g:Test_missing_binary_gives_one_message()
  g:lbfim_port = h.FreePort()
  g:lbfim_server_path = '/nonexistent/lbfim-server'
  :messages clear
  channel.Send('buffer', {})
  channel.Send('buffer', {})
  var msgs = execute('messages')->split("\n")->filter((_, l) => l =~ '^lbfim: ')
  assert_equal(['lbfim: cannot start lbfim-server: /nonexistent/lbfim-server is not executable'], msgs)
enddef

def g:Test_server_exit_then_reconnect()
  h.StartFake('silent.json')
  channel.Connect()
  h.StopFake()
  h.WaitFor(() => !channel.IsOpen())
  h.StartFake('silent.json')      # the same port: StartFake reuses g:lbfim_port
  assert_true(channel.Send('cancel', {id: 1}))
  h.WaitFor(() => len(h.FakeMsgs('cancel')) == 1)
enddef

def g:Teardown()
  channel.Close()
  channel.ResetForTest()
  h.StopFake()
  unlet! g:lbfim_port g:lbfim_server_args
enddef
```

- [ ] **Step 2: Run the tests to see them fail**

Run: `python3 test/run.py test/test_channel.vim`
Expected: FAIL with E1053 or "Could not import" for `lbfim/channel.vim`.

- [ ] **Step 3: Implement `autoload/lbfim/channel.vim`** with the interfaces and the state machine above.

- [ ] **Step 4: Run the tests to see them pass**

Run: `python3 test/run.py test/test_channel.vim`
Expected: `PASS`.

- [ ] **Step 5: Commit**

```bash
git add autoload/lbfim/channel.vim test/test_channel.vim test/scripts test/helpers.vim
git commit -m "Add the channel module with server start, reconnect and dispatch"
```

---

### Task 3: Position module

**Files:**
- Create: `autoload/lbfim/position.vim`, `test/test_position.vim`, `test/fixtures/proj/utf.c`, `test/fixtures/proj/test.c`

**Interfaces:**
- Produces:
  - `export def UriToPath(uri: string): string` removes `file://` and decodes `%XX`.
  - `export def ToLsp(value: any, bnr: number): any` returns a deep copy with each Position converted from Vim form to LSP form.
  - `export def ToVim(value: any, bnr: number): any` returns a deep copy with each Position converted from LSP form to Vim form.

Rules for both walks:
- A Position is a dict with exactly the keys `line` and `character`, both Numbers.
- The line text comes from a context file. The start context is buffer `bnr`. In a dict with a string `uri` or `targetUri` key, that file is the context for the dict's other values. The key `originSelectionRange` always uses `bnr`.
- Line text: `getbufline()` when the file's buffer is loaded, else `readfile()` (cache per file for one walk). A line past the end gives `''`.
- Vim to LSP: `line - 1`, and `utf16idx(text, character - 1)`. When the byte index is past the end, use `strutf16len(text)`.
- LSP to Vim: `line + 1`, and `byteidx(text, character, true) + 1`. When `byteidx()` gives -1, use `strlen(text) + 1`.

`test/fixtures/proj/utf.c` line 2 is `aé😀b` (bytes: `a`=1, `é`=2, `😀`=4, `b`=1. UTF-16 units: a=0, é=1, 😀=2..3, b=4).

- [ ] **Step 1: Write the failing tests**

```vim
vim9script
import autoload 'lbfim/position.vim' as pos

const UTF = fnamemodify('test/fixtures/proj/utf.c', ':p')

def g:Test_uri_to_path()
  assert_equal('/a b/c.c', pos.UriToPath('file:///a%20b/c.c'))
enddef

def g:Test_multibyte_round_trip()
  var bnr = bufadd(UTF)
  bufload(bnr)
  var v = {position: {line: 2, character: 8}}
  var l = pos.ToLsp(v, bnr)
  assert_equal({position: {line: 1, character: 4}}, l)
  assert_equal(v, pos.ToVim(l, bnr))
  assert_equal({position: {line: 2, character: 2}}, pos.ToVim({position: {line: 1, character: 1}}, bnr))
enddef

def g:Test_end_of_line_clamp()
  var bnr = bufadd(UTF)
  bufload(bnr)
  assert_equal({line: 1, character: 5}, pos.ToLsp({line: 2, character: 9}, bnr))
  assert_equal({line: 1, character: 5}, pos.ToLsp({line: 2, character: 40}, bnr))
  assert_equal({line: 2, character: 9}, pos.ToVim({line: 1, character: 99}, bnr))
enddef

def g:Test_uri_sets_context_and_lists_recurse()
  var other = fnamemodify('test/fixtures/proj/test.c', ':p')
  var bnr = bufadd(UTF)
  bufload(bnr)
  var r = pos.ToVim([{targetUri: 'file://' .. UTF, targetRange: {start: {line: 1, character: 4}, end: {line: 1, character: 5}},
                      originSelectionRange: {start: {line: 0, character: 0}, end: {line: 0, character: 1}}},
                     {uri: 'file://' .. other, range: {start: {line: 0, character: 0}, end: {line: 0, character: 3}}}], bnr)
  assert_equal({line: 2, character: 8}, r[0].targetRange.start)
  assert_equal({line: 1, character: 1}, r[0].originSelectionRange.start)
  assert_equal({line: 1, character: 4}, r[1].range.end)
enddef

def g:Test_other_values_unchanged()
  assert_equal({line: 3, other: 'x'}, pos.ToLsp({line: 3, other: 'x'}, bufnr()))
  assert_equal(v:null, pos.ToVim(v:null, bufnr()))
enddef
```

`test/fixtures/proj/test.c` has 5 lines: `#include "test.h"`, an empty line, `int test_run_step(int a) {`, `  return a;`, `}`. Tasks 4, 6 and 8 use it too.

- [ ] **Step 2: Run the tests to see them fail**

Run: `python3 test/run.py test/test_position.vim`
Expected: FAIL, cannot import `lbfim/position.vim`.

- [ ] **Step 3: Implement `autoload/lbfim/position.vim`** with the rules above.

- [ ] **Step 4: Run the tests to see them pass**

Run: `python3 test/run.py test/test_position.vim`
Expected: `PASS`.

- [ ] **Step 5: Commit**

```bash
git add autoload/lbfim/position.vim test/test_position.vim test/fixtures/proj
git commit -m "Add Vim to LSP position conversion"
```

---

### Task 4: Sync module (`buffer` and `changed`)

**Files:**
- Create: `autoload/lbfim/sync.vim`, `test/test_sync.vim`, `test/fixtures/proj/notes.txt`, `test/fixtures/proj/test.h`

**Interfaces:**
- Consumes: `channel.Send`, `channel.NextId`, `channel.OnConnect` (Task 2).
- Produces:
  - `export def Setup()` adds augroup `lbfim_sync` and an `OnConnect` handler.
  - `export def Teardown()` removes the augroup and stops the timers.
  - `export def Tracked(bnr: number): bool` is true when `&buftype` is empty, the name is not empty and `&filetype` is in `g:lbfim_filetypes`.
  - `export def SendBuffer(bnr: number)` sends `buffer` when `b:changedtick` differs from `b:lbfim_sent_tick`. `version` is `b:changedtick`.
  - `export def SendChanged(bnr: number)` sends `changed` when the text differs from `b:lbfim_before`, then sets `b:lbfim_before` to the new text. It stores the id for `LastChangedId()` and the buffer for `LastChangedBuf()`.
  - `export def LastChangedId(): number` and `export def LastChangedBuf(): number`

Events (only for tracked buffers):
- `BufEnter`: `SendBuffer()` at once. Set `b:lbfim_before` to the current text when it does not exist.
- `TextChanged`: restart one timer of `g:lbfim_changed_delay` ms. When it fires: `SendBuffer()` and `SendChanged()` for the buffer that was current at the event.
- `InsertLeave`: `SendChanged()` at once (spec 9: hint within 1 s after InsertLeave).
- On connect: `SendBuffer()` for each loaded, tracked buffer, with `b:lbfim_sent_tick` cleared first.
- Text is `getbufline(bnr, 1, '$')->join("\n")`. `cursor` is `[line('.'), col('.')]` of the current window.

- [ ] **Step 1: Write the failing tests**

```vim
vim9script
import './helpers.vim' as h
import autoload 'lbfim/channel.vim'
import autoload 'lbfim/sync.vim'

const C = fnamemodify('test/fixtures/proj/test.c', ':p')

def Start()
  g:lbfim_changed_delay = 50
  h.StartFake('silent.json')
  channel.Connect()
  sync.Setup()
enddef

def g:Test_buffer_on_bufenter()
  Start()
  exe 'edit' C
  h.WaitFor(() => len(h.FakeMsgs('buffer')) == 1)
  assert_equal({file: C, version: b:changedtick, text: getline(1, '$')->join("\n")}, h.FakeMsgs('buffer')[0])
enddef

def g:Test_other_filetype_is_ignored()
  Start()
  edit test/fixtures/proj/notes.txt
  sleep 150m
  assert_equal([], h.FakeLog())
enddef

def g:Test_header_is_tracked()
  Start()
  edit test/fixtures/proj/test.h
  assert_true(index(['c', 'cpp'], &filetype) >= 0)
  h.WaitFor(() => len(h.FakeMsgs('buffer')) == 1)
enddef

def g:Test_changed_after_normal_edit_debounced()
  Start()
  exe 'edit' C
  var before = getline(1, '$')->join("\n")
  normal! dd
  doautocmd TextChanged
  normal! dd
  doautocmd TextChanged
  h.WaitFor(() => len(h.FakeMsgs('changed')) == 1)
  sleep 150m
  var m = h.FakeMsgs('changed')
  assert_equal(1, len(m))
  assert_equal([C, before, getline(1, '$')->join("\n"), [line('.'), col('.')]], [m[0].file, m[0].before, m[0].after, m[0].cursor])
  assert_equal(m[0].id, sync.LastChangedId())
  assert_equal(2, len(h.FakeMsgs('buffer')))
enddef

def g:Test_changed_on_insert_leave_uses_last_text_as_before()
  Start()
  exe 'edit' C
  h.InsertWith('A', () => "x\<Esc>")
  h.InsertWith('A', () => "y\<Esc>")
  h.WaitFor(() => len(h.FakeMsgs('changed')) == 2)
  var m = h.FakeMsgs('changed')
  assert_equal(m[0].after, m[1].before)
enddef

def g:Test_no_changed_when_text_is_same()
  Start()
  exe 'edit' C
  doautocmd InsertLeave
  sleep 100m
  assert_equal([], h.FakeMsgs('changed'))
enddef

def g:Teardown()
  sync.Teardown()
  channel.Close()
  h.StopFake()
  :%bwipe!
enddef
```

- [ ] **Step 2: Run the tests to see them fail**

Run: `python3 test/run.py test/test_sync.vim`
Expected: FAIL, cannot import `lbfim/sync.vim`.

- [ ] **Step 3: Implement `autoload/lbfim/sync.vim`** with the interfaces and events above.

- [ ] **Step 4: Run the tests to see them pass**

Run: `python3 test/run.py test/test_sync.vim`
Expected: `PASS`.

- [ ] **Step 5: Commit**

```bash
git add autoload/lbfim/sync.vim test/test_sync.vim test/fixtures/proj
git commit -m "Send buffer and changed messages"
```

---

### Task 5: Ghost text (`complete`, `chunk`, `done`, `cancel`, Insert `<Tab>`)

**Files:**
- Create: `autoload/lbfim/ghost.vim`, `test/test_ghost.vim`, `test/scripts/ghost.json`, `test/scripts/ghost_late.json`, `test/scripts/silent.json` (exists)

**Interfaces:**
- Consumes: `channel.Send`, `channel.NextId`, `channel.Register` (Task 2), `sync.Tracked` (Task 4).
- Produces:
  - `export def Setup()` adds the prop type `lbfim_ghost`, augroup `lbfim_ghost`, the `chunk` and `done` handlers and, when `g:lbfim_no_maps` is 0, the maps below.
  - `export def Teardown()`
  - `export def Request()` sends `complete` for the cursor and remembers `{id, bnr, line, col, tick}`.
  - `export def Visible(): bool`
  - `export def Hide()` removes the ghost props. When the current request has no `done` yet, it sends `cancel {id}`.
  - `export def TabExpr(): string` returns `"\<Cmd>call lbfim#ghost#Accept()\<CR>"` when `Visible()`, else `"\<Tab>"`.
  - `export def Accept()` inserts the ghost text at the cursor and puts the cursor after it.
- Maps: `inoremap <expr> <Tab> ghost.TabExpr()`, `inoremap {g:lbfim_trigger_map} <Cmd>call lbfim#ghost#Request()<CR>`, `<Plug>(lbfim-accept)` and `<Plug>(lbfim-complete)`.

Behavior:
- Events in tracked buffers: `InsertEnter` calls `Request()`. `TextChangedI` and `CursorMovedI` call `Hide()` and restart one timer of `g:lbfim_complete_delay` ms that calls `Request()`. `CursorMovedI` does nothing when `[line('.'), col('.')]` equals the position stored at the last `Request()` (Vim fires it when Insert mode starts). `InsertLeave` calls `Hide()` and stops the timer. Do not hide on `CompleteChanged`: the owner's yegappan `autoComplete` opens the menu while he types, and the ghost text must stay.
- A `chunk` counts only when `id` is the current id, `mode()` is `i`, and `[bufnr(), line('.'), col('.'), b:changedtick]` equals the values stored at `Request()`. Else drop it. A counted chunk appends `text` and redraws.
- Render: `lines = split(text, "\n", 1)`. Line 1 is an inline prop at `[line('.'), col('.')]` (skip it when empty). Lines 2 and up are props at column 0 with `text_align: 'below'`. Call `redraw` after the props change.
- Accept: `head = strpart(cur, 0, col - 1)`, `tail = strpart(cur, col - 1)`. Replace the cursor line with `[head .. lines[0]] + lines[1 : -2] + [lines[-1] .. tail]` (one line when `lines` has one item). Put the cursor at the end of the inserted text.

`test/scripts/ghost.json`: on `complete` send `["chunk", {"id": "$id", "text": "foo("}]`, `["chunk", {"id": "$id", "text": "a)\n  bar"}]`, `["done", {"id": "$id"}]`. Also on `complete` send `["chunk", {"id": 999999, "text": "WRONG"}]` first.
`test/scripts/ghost_late.json`: on `complete`, `once: true`, `delay_ms: 300`, send one chunk `"late"` and `done`.

- [ ] **Step 1: Write the failing tests**

```vim
vim9script
import './helpers.vim' as h
import autoload 'lbfim/channel.vim'
import autoload 'lbfim/ghost.vim'

def Start(script: string)
  g:lbfim_complete_delay = 120
  h.StartFake(script)
  channel.Connect()
  ghost.Setup()
  enew
  setfiletype c
  file /tmp/lbfim_ghost_test.c
  setline(1, range(1, 300)->mapnew((_, n) => $'line {n}'))
enddef

def g:Test_complete_shape_on_insert_enter()
  Start('silent.json')
  cursor(280, 3)
  h.InsertWith('i', () => len(h.FakeMsgs('complete')) > 0 ? "\<Esc>" : '')
  var m = h.FakeMsgs('complete')[0]
  var p = split(m.prefix, "\n", 1)
  assert_equal([257, 'line 24', 'li'], [len(p), p[0], p[-1]])
  var s = split(m.suffix, "\n", 1)
  assert_equal([21, 'ne 280', 'line 300'], [len(s), s[0], s[-1]])
  assert_equal([280, 3], m.cursor)
  assert_equal(fnamemodify('/tmp/lbfim_ghost_test.c', ':p'), m.file)
enddef

def g:Test_chunks_render_then_tab_accepts()
  Start('ghost.json')
  setline(1, 'x = ;')
  cursor(1, 5)
  g:seen = []
  h.InsertWith('i', () => {
    g:seen = h.PropTexts(1, 'lbfim_ghost')
    return g:seen == ['foo(a)', '  bar'] ? "\<Tab>\<Esc>" : ''
  })
  assert_equal(['foo(a)', '  bar'], g:seen)
  assert_equal(['x = foo(a)', '  bar;'], getline(1, 2))
  assert_equal([], h.PropTexts(1, 'lbfim_ghost'))
enddef

def g:Test_tab_without_ghost_inserts_tab()
  Start('silent.json')
  setlocal noexpandtab
  setline(1, 'a')
  h.InsertWith('A', () => "\<Tab>\<Esc>")
  assert_equal("a\t", getline(1))
enddef

def g:Test_other_key_hides_ghost()
  Start('ghost.json')
  g:lbfim_complete_delay = 1000
  setline(1, '')
  g:step = 0
  g:after = ['not checked']
  h.InsertWith('A', () => {
    if g:step == 0 && !h.PropTexts(1, 'lbfim_ghost')->empty()
      g:step = 1
      feedkeys('z', 't')
      return ''
    endif
    if g:step == 1 && getline(1) == 'z'
      g:after = h.PropTexts(1, 'lbfim_ghost')
      return "\<Esc>"
    endif
    return ''
  })
  assert_equal([], g:after)
enddef

def g:Test_tab_accepts_with_menu_open()
  Start('ghost.json')
  set completeopt=menuone,noinsert,noselect
  setline(1, ['foobar', 'x = ;'])
  cursor(2, 5)
  g:step = 0
  h.InsertWith('i', () => {
    if g:step == 0 && h.PropTexts(2, 'lbfim_ghost') == ['foo(a)', '  bar']
      g:step = 1
      return ''
    endif
    if g:step == 1
      g:step = 2
      feedkeys("\<C-n>", 't')
      return ''
    endif
    return g:step == 2 && pumvisible() ? "\<Tab>\<Esc>" : ''
  })
  assert_equal(['x = foo(a)', '  bar;'], getline(2, 3))
enddef

def g:Test_late_chunk_after_typing_is_ignored()
  Start('ghost_late.json')
  setline(1, '')
  g:t0 = reltime()
  g:typed = false
  h.InsertWith('A', () => {
    if !g:typed
      g:typed = true
      feedkeys('q', 't')
      return ''
    endif
    return reltimefloat(reltime(g:t0)) > 0.6 ? "\<Esc>" : ''
  })
  assert_equal('q', getline(1))
  assert_equal([], h.PropTexts(1, 'lbfim_ghost'))
enddef

def g:Test_leave_before_done_sends_cancel()
  Start('silent.json')
  h.InsertWith('A', () => len(h.FakeMsgs('complete')) > 0 ? "\<Esc>" : '')
  h.WaitFor(() => len(h.FakeMsgs('cancel')) == 1)
  assert_equal(h.FakeMsgs('complete')[0].id, h.FakeMsgs('cancel')[0].id)
enddef

def g:Test_trigger_keymap_sends_complete()
  Start('silent.json')
  g:lbfim_complete_delay = 100000
  h.InsertWith('A', () => len(h.FakeMsgs('complete')) == 1 ? "\<C-a>\<C-n>\<Esc>" : '')
  h.WaitFor(() => len(h.FakeMsgs('complete')) == 2)
enddef

def g:Teardown()
  ghost.Teardown()
  channel.Close()
  h.StopFake()
  :%bwipe!
enddef
```

`ghost.Setup()` reads `g:lbfim_trigger_map` with default `'<C-a><C-n>'`.

- [ ] **Step 2: Run the tests to see them fail**

Run: `python3 test/run.py test/test_ghost.vim`
Expected: FAIL, cannot import `lbfim/ghost.vim`.

- [ ] **Step 3: Implement `autoload/lbfim/ghost.vim`** with the interfaces and behavior above.

- [ ] **Step 4: Run the tests to see them pass**

Run: `python3 test/run.py test/test_ghost.vim`
Expected: `PASS`.

- [ ] **Step 5: Commit**

```bash
git add autoload/lbfim/ghost.vim test/test_ghost.vim test/scripts
git commit -m "Show streamed ghost text and accept it with Tab"
```

---

### Task 6: Hints (`suggest`, open, diff preview, apply)

**Files:**
- Create: `autoload/lbfim/hint.vim`, `test/test_hint.vim`, `test/fixtures/proj/a.c`, `test/scripts/suggest_one.json`, `test/scripts/suggest_three.json`, `test/scripts/suggest_two.json`, `test/scripts/suggest_bad.json`, `test/scripts/suggest_stale.json`
- Modify: `test/fixtures/proj/test.h`

**Interfaces:**
- Consumes: `channel.Register` (Task 2), `sync.LastChangedId`, `sync.LastChangedBuf`, `sync.SendChanged` (Task 4).
- Produces:
  - `export def Setup()` adds the prop types `lbfim_hint`, `lbfim_old` and `lbfim_new`, augroup `lbfim_hint`, the `suggest` handler and, when `g:lbfim_no_maps` is 0, the maps below.
  - `export def Teardown()`
  - `export def Active(): bool` is true while a hint or a preview shows.
  - `export def HintText(items: list<dict<any>>): string` (format in Global Constraints)
  - `export def Tab()` opens the current item (hint state) or applies it (preview state).
  - `export def Next()` previews the next item (wraps to the first).
  - `export def Drop()` removes the hint, the preview and all items.
  - `export def NormalTabExpr(): string` returns `"\<Cmd>call lbfim#hint#Tab()\<CR>"` when `Active()`, else `"\<C-i>"`.
- Maps: `nnoremap <expr> <Tab> hint.NormalTabExpr()` stays while the plugin is on. The Normal maps `<Esc>` (calls `Drop()`) and `]s` (calls `Next()`, preview state only) exist only while `Active()` is true. Add them when a hint shows. Remove them in `Drop()`. Before you add one, save a user map of the same key with `maparg(key, 'n', false, true)` and put it back with `mapset()` on removal. Reason: a permanent Normal `<Esc>` map can delay terminal key codes, and `]s` is a spell command.

Behavior:
- `suggest` counts only when `id == sync.LastChangedId()` and `bufnr() == sync.LastChangedBuf()`. A counted `suggest` with items replaces the old items and shows the hint: a `lbfim_hint` prop at column 0 of the cursor line with `text_align: 'below'`. A `suggest` with no items changes nothing. Reason: the plugin's own apply sends a new `changed`, and an empty reply to it must not remove the items that remain.
- `InsertEnter` and `BufLeave` (of the buffer with the hint or preview) call `Drop()`. `BufLeave` does nothing while `Tab()` or `Next()` opens a file (use a script flag).
- Open: when `file` is not the current buffer, `:edit` it. When the current buffer is modified and `&hidden` is off, use `:split` instead. Then `cursor(line, 1)`.
- Validate the range before the preview: `1 <= l1 <= l2 <= line('$')`, `1 <= c1 <= strlen(getline(l1)) + 1`, `1 <= c2 <= strlen(getline(l2)) + 1`, and `c1 <= c2` when `l1 == l2`. On failure, show `lbfim: suggestion is out of date`, remove the item and show the hint for the next item (or `Drop()` when none remain).
- Preview: a `lbfim_old` prop from `[l1, c1]` to `[l2, c2]` (use `end_lnum` and `end_col`), and one `lbfim_new` prop with `text_align: 'below'` on line `l2` for each line of `split(text, "\n", 1)`.
- Apply: `head = strpart(getline(l1), 0, c1 - 1)`, `tail = strpart(getline(l2), c2 - 1)`, `new = split(head .. text .. tail, "\n", 1)`. Replace lines `l1..l2` with `new` in one change. Remove the preview props. Remove the item. Show the hint for the next item, or `Drop()`.

Fixtures:
- `test/fixtures/proj/test.h`: `int test_run_step(int a);` on line 1.
- `test/fixtures/proj/a.c`: 12 lines of `/* a */`.
- `suggest_one.json`: on `changed` send `["suggest", {"id": "$id", "items": [{"file": "$root/test.c", "line": 3, "label": "signature of test_run_step", "range": [3, 1, 3, 25], "text": "int test_run_step(int a, int b)"}]}]`.
- `suggest_three.json`: three items, the first is `{"file": "$root/a.c", "line": 10, ...}`.
- `suggest_two.json`: item 1 is the item of `suggest_one.json`. Item 2 is `{"file": "$root/a.c", "line": 10, "label": "x", "range": [10, 1, 10, 8], "text": "/* A */"}`.
- `suggest_bad.json`: one item with `"range": [40, 1, 40, 5]` in `test.c`.
- `suggest_stale.json`: on `changed` send a `suggest` with `"id": 999999`.

- [ ] **Step 1: Write the failing tests**

```vim
vim9script
import './helpers.vim' as h
import autoload 'lbfim/channel.vim'
import autoload 'lbfim/sync.vim'
import autoload 'lbfim/hint.vim'

const ROOT = fnamemodify('test/fixtures/proj', ':p:h')

def Start(script: string)
  h.StartFake(script)
  channel.Connect()
  sync.Setup()
  hint.Setup()
  exe 'edit' $'{ROOT}/test.h'
  setline(1, 'int test_run_step(int a, int b);')
  sync.SendChanged(bufnr())
enddef

def g:Test_single_item_hint_text()
  Start('suggest_one.json')
  h.WaitFor(() => hint.Active())
  assert_equal(['⇥ Open test/fixtures/proj/test.c:3  (signature of test_run_step)'], h.PropTexts(1, 'lbfim_hint'))
enddef

def g:Test_multi_item_hint_text()
  Start('suggest_three.json')
  h.WaitFor(() => hint.Active())
  assert_equal(['⇥ Open test/fixtures/proj/a.c:10 (+2 more)'], h.PropTexts(1, 'lbfim_hint'))
enddef

def g:Test_tab_opens_then_tab_applies()
  Start('suggest_one.json')
  h.WaitFor(() => hint.Active())
  set hidden
  feedkeys("\<Tab>", 'xt')
  assert_equal($'{ROOT}/test.c', expand('%:p'))
  assert_equal(3, line('.'))
  var old = prop_list(3)->filter((_, p) => p.type == 'lbfim_old')
  assert_equal([1, 24], [old[0].col, old[0].length])
  assert_equal(['int test_run_step(int a, int b)'], h.PropTexts(3, 'lbfim_new'))
  feedkeys("\<Tab>", 'xt')
  assert_equal('int test_run_step(int a, int b) {', getline(3))
  assert_equal([], prop_list(3))
  assert_false(hint.Active())
enddef

def g:Test_esc_drops_and_tab_is_ctrl_i_again()
  Start('suggest_one.json')
  h.WaitFor(() => hint.Active())
  feedkeys("\<Esc>", 'xt')
  assert_false(hint.Active())
  assert_equal([], h.PropTexts(1, 'lbfim_hint'))
enddef

def g:Test_tab_without_hint_jumps_forward()
  hint.Setup()
  exe 'edit' $'{ROOT}/a.c'
  normal! gg
  normal! 10G
  exe "normal! \<C-o>"
  assert_equal(1, line('.'))
  feedkeys("\<Tab>", 'xt')
  assert_equal(10, line('.'))
enddef

def g:Test_next_item_moves_to_second()
  Start('suggest_two.json')
  h.WaitFor(() => hint.Active())
  set hidden
  feedkeys("\<Tab>]s", 'xt')
  assert_equal([$'{ROOT}/a.c', 10], [expand('%:p'), line('.')])
enddef

def g:Test_out_of_date_range_is_dropped()
  Start('suggest_bad.json')
  h.WaitFor(() => hint.Active())
  set hidden
  :messages clear
  feedkeys("\<Tab>", 'xt')
  assert_equal(['#include "test.h"', '', 'int test_run_step(int a) {', '  return a;', '}'], getline(1, '$'))
  assert_match('lbfim: suggestion is out of date', execute('messages'))
  assert_false(hint.Active())
enddef

def g:Test_stale_suggest_is_ignored()
  Start('suggest_stale.json')
  h.WaitFor(() => len(h.FakeMsgs('changed')) == 1)
  sleep 150m
  assert_false(hint.Active())
enddef

def g:Test_modified_buffer_without_hidden_opens_split()
  Start('suggest_one.json')
  h.WaitFor(() => hint.Active())
  set nohidden
  feedkeys("\<Tab>", 'xt')
  assert_equal(2, winnr('$'))
  assert_equal($'{ROOT}/test.c', expand('%:p'))
enddef

def g:Teardown()
  hint.Teardown()
  sync.Teardown()
  channel.Close()
  h.StopFake()
  set hidden&
  :%bwipe!
  only
enddef
```

The tests run with cwd at the repo root, so `fnamemodify(file, ':.')` gives `test/fixtures/proj/...`.

- [ ] **Step 2: Run the tests to see them fail**

Run: `python3 test/run.py test/test_hint.vim`
Expected: FAIL, cannot import `lbfim/hint.vim`.

- [ ] **Step 3: Implement `autoload/lbfim/hint.vim`** with the interfaces and behavior above.

- [ ] **Step 4: Run the tests to see them pass**

Run: `python3 test/run.py test/test_hint.vim`
Expected: `PASS`.

- [ ] **Step 5: Commit**

```bash
git add autoload/lbfim/hint.vim test/test_hint.vim test/fixtures/proj test/scripts
git commit -m "Show edit hints, preview them as a diff and apply them with Tab"
```

---

### Task 7: LSP forwarding (`lsp` to yegappan/lsp, `lsp_result` back)

**Files:**
- Create: `autoload/lbfim/lspfwd.vim`, `test/fakelsp/autoload/lsp/lsp.vim`, `test/test_lspfwd.vim`, `test/scripts/lsp_refs.json`, `test/scripts/lsp_nodoc.json`

**Interfaces:**
- Consumes: `channel.Register`, `channel.Send` (Task 2), `position.UriToPath`, `position.ToLsp`, `position.ToVim` (Task 3).
- Produces:
  - `export def Setup()` registers the `lsp` handler.
  - `export def ServerFor(bnr: number): dict<any>` returns yegappan's server for buffer `bnr`, or `{}`.
  - `export def CaptureServer()` (internal helper for `win_execute`, exported only so that `win_execute` can call it)

How `ServerFor(bnr)` gets the right server (yegappan's public API `lsp.Server()` only looks at the current buffer, `buf.CurbufGetServer()` uses `bufnr()`):
1. When `globpath(&rtp, 'autoload/lsp/lsp.vim')` is empty, return `{}` (yegappan/lsp is not installed).
2. When `bnr == bufnr()`, return `lsp.Server()`.
3. Else take a window that shows `bnr` (`bufwinid(bnr)`). When none exists, create `popup_create(bnr, {hidden: true})` and close it after the call. Run `win_execute(winid, 'lbfim#lspfwd#CaptureServer()')` from the `def` function. `CaptureServer()` stores `lsp.Server()` in a script variable. This keeps the current buffer, the windows and the cursor of the user unchanged. Checked on Vim 9.1.1752: inside `win_execute()` on a hidden popup, `bufnr()` gives the popup's buffer, and `bufload()` fires the `BufRead` autocommands (filetype detection runs).

Handling `["lsp", {req, method, params}]`:
1. The target file is `position.UriToPath(params.textDocument.uri)` when that key exists. Else the target is the current buffer.
2. `bnr = bufadd(file)`, then `bufload(bnr)`. `bufload()` fires `BufReadPost`, and yegappan attaches its servers on that event (`AddFile()` in `autoload/lsp/lsp.vim`).
3. `s = ServerFor(bnr)`. When `s` is empty, try again every 100 ms, up to 20 times (the language server can still be starting). After that, reply `result: v:null`.
4. `id = s.rpc_a(method, position.ToLsp(params, bnr), (_, reply) => ...)`. yegappan calls the callback with the `result` part of the reply. When `rpc_a` returns -1, reply `v:null`.
5. Reply `channel.Send('lsp_result', {req: req, result: position.ToVim(reply, bnr)})`. An empty reply (`{}`, `[]` or `v:null`) goes back as it is.

Fake yegappan (`test/fakelsp/autoload/lsp/lsp.vim`): `export def Server(): dict<any>` returns `{}` when `get(g:, 'fakelsp_none', false)`. Else it returns `{bnr: bufnr(), rpc_a: (method, params, Cb) => ...}`. `rpc_a` appends `{bnr, method, params}` to `g:fakelsp_calls`, starts a 0 ms timer that calls `Cb({}, g:fakelsp_reply)`, and returns `get(g:, 'fakelsp_rpc_ret', 1)`.

`lsp_refs.json`: `on_connect` sends `["lsp", {"req": 7, "method": "textDocument/references", "params": {"textDocument": {"uri": "file://$root/utf.c"}, "position": {"line": 2, "character": 8}, "context": {"includeDeclaration": true}}}]`.
`lsp_nodoc.json`: `on_connect` sends `["lsp", {"req": 8, "method": "workspace/symbol", "params": {"query": "test"}}]`.

- [ ] **Step 1: Write the failing tests**

```vim
vim9script
import './helpers.vim' as h
import autoload 'lbfim/channel.vim'
import autoload 'lbfim/lspfwd.vim'

const UTF = fnamemodify('test/fixtures/proj/utf.c', ':p')

def Start(script: string)
  set rtp+=test/fakelsp
  g:fakelsp_calls = []
  g:fakelsp_reply = [{uri: 'file://' .. UTF, range: {start: {line: 1, character: 4}, end: {line: 1, character: 5}}}]
  lspfwd.Setup()
  h.StartFake(script)
  channel.Connect()
enddef

def g:Test_forward_converts_both_ways()
  Start('lsp_refs.json')
  h.WaitFor(() => len(h.FakeMsgs('lsp_result')) == 1)
  assert_equal({textDocument: {uri: 'file://' .. UTF}, position: {line: 1, character: 4}, context: {includeDeclaration: true}},
    g:fakelsp_calls[0].params)
  assert_equal('textDocument/references', g:fakelsp_calls[0].method)
  assert_equal({req: 7, result: [{uri: 'file://' .. UTF, range: {start: {line: 2, character: 8}, end: {line: 2, character: 9}}}]},
    h.FakeMsgs('lsp_result')[0])
enddef

def g:Test_forward_uses_server_of_target_buffer()
  enew
  var cur = bufnr()
  Start('lsp_refs.json')
  h.WaitFor(() => len(g:fakelsp_calls) == 1)
  assert_equal(bufnr(UTF), g:fakelsp_calls[0].bnr)
  assert_equal([cur, 1], [bufnr(), winnr('$')])
enddef

def g:Test_no_text_document_uses_current_buffer()
  enew
  Start('lsp_nodoc.json')
  h.WaitFor(() => len(g:fakelsp_calls) == 1)
  assert_equal(bufnr(), g:fakelsp_calls[0].bnr)
enddef

def g:Test_no_server_replies_null()
  g:fakelsp_none = true
  Start('lsp_refs.json')
  h.WaitFor(() => len(h.FakeMsgs('lsp_result')) == 1, 4000)
  assert_equal({req: 7, result: v:null}, h.FakeMsgs('lsp_result')[0])
enddef

def g:Test_rpc_error_replies_null()
  g:fakelsp_rpc_ret = -1
  Start('lsp_refs.json')
  h.WaitFor(() => len(h.FakeMsgs('lsp_result')) == 1)
  assert_equal(v:null, h.FakeMsgs('lsp_result')[0].result)
enddef

def g:Test_no_lsp_plugin_replies_null()
  Start('lsp_refs.json')
  set rtp-=test/fakelsp
  h.WaitFor(() => len(h.FakeMsgs('lsp_result')) == 1)
  assert_equal(v:null, h.FakeMsgs('lsp_result')[0].result)
enddef

def g:Teardown()
  channel.Close()
  h.StopFake()
  set rtp-=test/fakelsp
  unlet! g:fakelsp_none g:fakelsp_rpc_ret
  :%bwipe!
enddef
```

`lsp_refs.json` sets `"on_connect_delay_ms": 100`, so that in `Test_no_lsp_plugin_replies_null` the `lsp` message arrives after `set rtp-=test/fakelsp`.

- [ ] **Step 2: Run the tests to see them fail**

Run: `python3 test/run.py test/test_lspfwd.vim`
Expected: FAIL, cannot import `lbfim/lspfwd.vim`.

- [ ] **Step 3: Implement `autoload/lbfim/lspfwd.vim`** with the steps above.

- [ ] **Step 4: Run the tests to see them pass**

Run: `python3 test/run.py test/test_lspfwd.vim`
Expected: `PASS`.

- [ ] **Step 5: Commit**

```bash
git add autoload/lbfim/lspfwd.vim test/fakelsp test/test_lspfwd.vim test/scripts
git commit -m "Forward server LSP requests through yegappan/lsp"
```

---

### Task 8: Plugin entry, end-to-end tests and README

**Files:**
- Create: `plugin/lbfim.vim`, `test/test_e2e.vim`, `test/scripts/e2e.json`, `README.md`

**Interfaces:**
- Consumes: `Setup()`/`Teardown()` of sync, ghost, hint, lspfwd (Tasks 4 to 7), `channel.Close()` (Task 2).
- Produces: `g:loaded_lbfim`, the option defaults in Global Constraints (set only when the variable does not exist), the highlight groups, `:LbfimEnable` and `:LbfimDisable`.

`plugin/lbfim.vim`: return early when `g:loaded_lbfim` exists or `v:version < 901`. Define the highlight groups again on `ColorScheme`. When `g:lbfim_enabled` is 1, call the four `Setup()` functions. `:LbfimDisable` calls the four `Teardown()` functions, removes the maps and calls `channel.Close()`. `:LbfimEnable` calls `Setup()` again. Every `Setup()` must be safe to call twice: `autocmd!` in its augroup, `prop_type_add()` only when `prop_type_get()` is empty, and maps defined again. The plugin connects on the first `BufEnter` of a tracked buffer (sync sends `buffer`, and `Send()` connects).

`test/scripts/e2e.json`:
- on `complete`: `["chunk", {"id": "$id", "text": "a + b"}]`, `["done", {"id": "$id"}]`
- on `changed` with `match: {"file": "$root/test.h"}`: the `suggest` from `suggest_one.json`

- [ ] **Step 1: Write the failing end-to-end tests**

```vim
vim9script
import './helpers.vim' as h

const ROOT = fnamemodify('test/fixtures/proj', ':p:h')

def Start()
  g:lbfim_port = h.StartFake('e2e.json')
  set hidden
  runtime plugin/lbfim.vim
  LbfimEnable
enddef

def g:Test_signature_hint_applies_in_definition()
  Start()
  exe 'edit' $'{ROOT}/test.h'
  h.InsertWith('f)i', () => ", int b\<Esc>")
  h.WaitFor(() => !h.PropTexts(1, 'lbfim_hint')->empty())
  feedkeys("\<Tab>\<Tab>", 'xt')
  assert_equal($'{ROOT}/test.c', expand('%:p'))
  assert_equal(['#include "test.h"', '', 'int test_run_step(int a, int b) {', '  return a;', '}'], getline(1, '$'))
enddef

def g:Test_ghost_completion_accepts()
  Start()
  exe 'edit' $'{ROOT}/test.c'
  cursor(4, 1)
  h.InsertWith('A', () => h.PropTexts(4, 'lbfim_ghost') == ['a + b'] ? "\<Tab>\<Esc>" : '')
  assert_equal('  return a;a + b', getline(4))
enddef

def g:Test_disable_removes_maps_and_closes()
  Start()
  LbfimDisable
  assert_equal('', maparg('<Tab>', 'i'))
  assert_equal('', maparg('<Tab>', 'n'))
enddef

def g:Teardown()
  silent! LbfimDisable
  h.StopFake()
  :%bwipe!
enddef
```

The first test checks spec 8 "End to end". It uses a headless Vim with the plugin, a recorded server reply and a check of the applied buffer text. The buffers stay unsaved, so the fixture files on disk do not change.

- [ ] **Step 2: Run the tests to see them fail**

Run: `python3 test/run.py test/test_e2e.vim`
Expected: FAIL, `E492: Not an editor command: LbfimDisable`.

- [ ] **Step 3: Implement `plugin/lbfim.vim`.**

- [ ] **Step 4: Run all tests**

Run: `make test`
Expected: `PASS` for each of the 8 test files, exit 0.

- [ ] **Step 5: Write `README.md`**

Sections, in this order:
1. What the plugin does (two sentences, link to the spec path).
2. Install: Vim 9.1 or later, yegappan/lsp, `lbfim-server` in `PATH` or `g:lbfim_server_path`.
3. Keys: Insert `<Tab>` accepts ghost text, else inserts a tab. `<C-a><C-n>` asks for a completion. Normal `<Tab>` opens and applies a hint, else acts as `<C-i>`. `<Esc>` drops a hint or preview. `]s` goes to the next item in a preview. Tell the owner to remove his own Insert `<Tab>`/`<S-Tab>` maps from `~/.config/vim/Mappings.vim` and use `<C-n>`/`<C-p>` for the menu. The plugin's `<Tab>` map replaces his map only when the plugin loads after it.
4. Options: the table of defaults from Global Constraints.
5. yegappan/lsp registrations (spec 7.7), in the style of `~/.config/vim/Plugins/Lsp.vim`:
   ```vim
   {name: 'clangd', filetype: ['c', 'cpp'], path: 'clangd', args: ['--background-index']},
   {name: 'tsserver', filetype: ['javascript', 'javascriptreact', 'typescript', 'typescriptreact', 'vue'],
    path: 'typescript-language-server', args: ['--stdio'],
    initializationOptions: {plugins: [{name: '@vue/typescript-plugin',
      location: '<npm root -g>/@vue/language-server', languages: ['vue']}]}},
   {name: 'vue', filetype: ['vue'], path: 'vue-language-server', args: ['--stdio']},
   ```
   Vim 9.1.1752 gives `.h` files the filetype `c`. An older Vim needs `g:c_syntax_for_h = 1`. Replace the Vue lines with the result of Task 9.
6. Tests: `make test` (needs `python3`).
7. Manual check with the real yegappan/lsp (headless tests use a fake). Open a C file in a project with `compile_commands.json`. Start `lbfim-server`. Change a prototype in a header and leave Insert mode. Confirm that the hint shows within 1 s. Confirm that `:LspShowReferences` still works (spec anti-goal: normal LSP use stays intact).

- [ ] **Step 6: Commit**

```bash
git add plugin/lbfim.vim test/test_e2e.vim test/scripts/e2e.json README.md
git commit -m "Add the plugin entry, end-to-end tests and the README"
```

---

### Task 9: Vue language server spike (spec 7.8, manual)

This task needs the owner's yegappan/lsp config with the Vue registration from Task 8, Step 5. It does not block Tasks 1 to 8. Give its result to the owner of the Swift plan: it decides if Vue stays in the v1 rules.

**Files:**
- Create: `tools/vue_spike.vim`, `test/fixtures/vue/App.vue`, `test/fixtures/vue/kind.ts`, `test/fixtures/vue/package.json`, `test/fixtures/vue/tsconfig.json`
- Modify: `README.md` (Vue section)

**Interfaces:**
- Consumes: yegappan `lsp.Server()` and `rpc_a` only (no plugin module). The spike also lists `lsp.Server()` for each server attached to the buffer, because Vue hybrid mode attaches two servers and `lsp.Server()` returns the first one.

Fixtures: `kind.ts` exports `export type Kind = 'a' | 'b'` and `export function run(k: Kind): number`. `App.vue` has a `<script setup lang="ts">` block that imports both, has a `switch (k)` on a `Kind` value, and calls `run('a')`.

- [ ] **Step 1: Write `tools/vue_spike.vim`**

It defines `:LbfimVueSpike`. In the current `.vue` buffer it puts the cursor on `run` in the call. Then it sends `textDocument/references` and `textDocument/definition` with `s.rpc_a(method, s.getTextDocPosition(true), Cb)`, and writes each method name, the reply, and the time in ms to the buffer `lbfim-vue-spike`.

- [ ] **Step 2: Run the spike with the owner's config**

Run: `cd test/fixtures/vue && npm install typescript && vim App.vue`, then `:source ../../../tools/vue_spike.vim | LbfimVueSpike` after `:LspServer status` shows the servers as running.
Expected for PASS: `references` gives at least one location in `kind.ts` or `App.vue`, and `definition` gives a location in `kind.ts`, each in under 1.5 s.

- [ ] **Step 3: Record the result in `README.md`**

Write PASS or FAIL, the language server versions, and the working registration. On FAIL, write: "Vue leaves the v1 rules. Ghost-text completion in Vue stays." (spec 7.8).

- [ ] **Step 4: Commit**

```bash
git add tools/vue_spike.vim test/fixtures/vue README.md
git commit -m "Add the Vue language server spike and its result"
```

---

## Open contract points (for the Swift plan)

The spec message API does not fix these. This plan uses the readings below. The Swift plan must use the same readings, or the owner must decide.

1. `id` is a Number. The plugin keeps one counter for `complete` and `changed`.
2. `range` end column `c2` is exclusive (as in LSP ranges).
3. In `lsp` params and `lsp_result` results, Position objects keep the keys `line` and `character` but hold 1-based lines and 1-based byte columns. The plugin does all UTF-16 conversion.
4. On an LSP failure, `lsp_result.result` is `null`. There is no error field.
5. The server sends no `suggest` when it finds nothing, or it sends `items: []`. The plugin accepts both, and an empty list does not remove the hint.
6. The server command line: the plugin runs `g:lbfim_server_path` with `g:lbfim_server_args` (default none). The server listens on 9932 by default. When the owner changes `g:lbfim_port`, he must also pass the port in `g:lbfim_server_args` with the flag that the server plan defines.
7. Diagnostics: spec 7.5 wants clangd `-Wswitch` diagnostics "when available". The message API has no way to send diagnostics to the server. The server can send `textDocument/diagnostic` (pull) through `lsp`, and the plugin forwards it like any other method. Push diagnostics from clangd do not reach the server in this plan.

# Vendored sources

The `vendor/` folder is in `.gitignore`. This file records the pinned commits.
To rebuild the folder, clone each repo and check out the commit.

| Folder | Repo | Commit |
|---|---|---|
| `LittleBit/` | https://github.com/SamsungLabs/LittleBit | `f06278d60ecb04bc9ba5740c4a5150158240f1da` |
| `llama.cpp/` | https://github.com/ggml-org/llama.cpp (sparse checkout, `tools/server` only) | `ef7927ca1fc26053df1b433f57eb703191150fe7` |
| `llama.vim/` | https://github.com/ggml-org/llama.vim | `3f3617ba5ed6ad6c60309dd0bfe4870eacb6803f` |

The prompt builder in `lbfim/infill.py` ports `format_prompt_infill` from
`tools/server/server-common.cpp` at the llama.cpp commit above.

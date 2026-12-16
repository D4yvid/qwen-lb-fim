"""Build the token layout that llama.cpp makes for the /infill endpoint.

Port of `format_prompt_infill` in llama.cpp `tools/server/server-common.cpp`
(commit pinned in vendor/README.md), with spm_infill = false.
Each piece is tokenized on its own. The token lists are then joined.
"""

from dataclasses import dataclass

from transformers import AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-Coder-0.5B"


@dataclass(frozen=True)
class FimTokens:
    rep: int
    sep: int
    pre: int
    suf: int
    mid: int
    eot: int


@dataclass
class InfillRequest:
    input_prefix: str
    input_suffix: str
    prompt: str
    input_extra: list[dict]  # each dict has "filename" and "text"


def fim_tokens(tok) -> FimTokens:
    ids = tok.convert_tokens_to_ids(
        ["<|repo_name|>", "<|file_sep|>", "<|fim_prefix|>",
         "<|fim_suffix|>", "<|fim_middle|>", "<|endoftext|>"])
    return FimTokens(*ids)


def load_tokenizer():
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    return tok, fim_tokens(tok)


def build_infill_tokens(tok, fim: FimTokens, req: InfillRequest,
                        n_ctx: int = 4096, n_batch: int = 2048,
                        n_predict: int = 128) -> list[int]:
    def enc(s: str) -> list[int]:
        return tok.encode(s, add_special_tokens=False)

    tokens_prefix = enc(req.input_prefix)
    tokens_suffix = enc(req.input_suffix)
    tokens_prompt = enc(req.prompt)

    # Repo-level pattern: REP myproject, SEP file + chunk for each chunk,
    # then SEP for the current file.
    extra = [fim.rep] + enc("myproject\n")
    for chunk in req.input_extra:
        extra += [fim.sep] + enc(chunk.get("filename", "tmp") + "\n")
        extra += enc(chunk.get("text", ""))
    extra += [fim.sep] + enc("filename\n")

    # Prefix and suffix share one batch at a 3:1 ratio.
    n_prefix_take = min(len(tokens_prefix), 3 * (n_batch // 4))
    n_suffix_take = min(len(tokens_suffix),
                        max(0, n_batch // 4 - (2 + len(tokens_prompt))))
    # Extra chunks fill the rest of the context. The last tokens stay.
    n_extra_take = min(max(0, n_ctx - n_batch - 2 * n_predict), len(extra))

    # Keep the last n_prefix_take tokens of the prefix.
    tokens_prefix = tokens_prefix[len(tokens_prefix) - n_prefix_take:]
    tokens_suffix = tokens_suffix[:n_suffix_take]

    out = extra[len(extra) - n_extra_take:]
    out += [fim.pre] + tokens_prefix + tokens_prompt
    out += [fim.suf] + tokens_suffix
    out.append(fim.mid)
    return out

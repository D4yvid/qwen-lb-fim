"""Make an infill request the way llama.vim does.

Port of `s:fim_ctx_local` in llama.vim `autoload/llama.vim` (commit pinned in
vendor/README.md), for the case with no previous completion.
A text with a final newline has no empty last line, as in Vim.

A profile names one request shape and the llama.cpp layout for it (Task 20):
- short: n_ctx 4096, the llama.vim defaults. 30% of the training samples.
- long: n_ctx 8192. 70% of the training samples, and the cross-file eval.
- eval16k: n_ctx 16384, for the 16k eval only (the owner's Vim plugin).
"""

import re
from dataclasses import dataclass

from lbfim.infill import InfillRequest, build_infill_tokens


@dataclass(frozen=True)
class Profile:
    name: str
    n_ctx: int
    n_batch: int
    n_predict: int
    n_prefix: int  # lines above the cursor line
    n_suffix: int  # lines below the cursor line
    max_chunks: int  # items in input_extra. The last items stay.


PROFILES = {p.name: p for p in (
    Profile("short", 4096, 2048, 128, 256, 64, 16),
    Profile("long", 8192, 4096, 128, 512, 128, 32),
    Profile("eval16k", 16384, 8192, 128, 1024, 128, 48),
)}


def get_profile(profile: "str | Profile") -> Profile:
    return profile if isinstance(profile, Profile) else PROFILES[profile]


def make_request(text: str, cursor: int, chunks: list[tuple[str, str]],
                 n_prefix: int = 256, n_suffix: int = 64,
                 profile: "str | Profile | None" = None) -> InfillRequest:
    """The request for cursor in text. A profile sets the line limits and the chunk limit.

    Without a profile, n_prefix and n_suffix apply and all chunks stay.
    """
    if profile is not None:
        p = get_profile(profile)
        n_prefix, n_suffix = p.n_prefix, p.n_suffix
        chunks = chunks[-p.max_chunks:] if chunks else chunks
    lines = text.split("\n")
    line_idx = text.count("\n", 0, cursor)
    if len(lines) > 1 and lines[-1] == "" and line_idx < len(lines) - 1:
        lines.pop()  # final newline ends the last line, it does not start a new one

    line_cur = lines[line_idx]
    pos_x = cursor - (text.rfind("\n", 0, cursor) + 1)
    cur_prefix = line_cur[:pos_x]
    cur_suffix = line_cur[pos_x:]

    lines_prefix = lines[max(0, line_idx - n_prefix):line_idx]
    lines_suffix = lines[line_idx + 1:line_idx + 1 + n_suffix]

    if re.fullmatch(r"[ \t]*", line_cur):
        cur_prefix = ""
        cur_suffix = ""

    return InfillRequest(
        input_prefix="\n".join(lines_prefix) + "\n",
        input_suffix=cur_suffix + "\n" + "\n".join(lines_suffix) + "\n",
        prompt=cur_prefix,
        input_extra=[{"filename": f, "text": t} for f, t in chunks],
    )


def profile_tokens(tok, fim, text: str, cursor: int, chunks: list[tuple[str, str]],
                   profile: "str | Profile") -> list[int]:
    """The llama.cpp prompt tokens for the request of profile."""
    p = get_profile(profile)
    req = make_request(text, cursor, chunks, profile=p)
    return build_infill_tokens(tok, fim, req, n_ctx=p.n_ctx, n_batch=p.n_batch, n_predict=p.n_predict)

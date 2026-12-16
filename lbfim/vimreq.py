"""Make an infill request the way llama.vim does.

Port of `s:fim_ctx_local` in llama.vim `autoload/llama.vim` (commit pinned in
vendor/README.md), for the case with no previous completion.
A text with a final newline has no empty last line, as in Vim.
"""

import re

from lbfim.infill import InfillRequest


def make_request(text: str, cursor: int, chunks: list[tuple[str, str]],
                 n_prefix: int = 256, n_suffix: int = 64) -> InfillRequest:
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

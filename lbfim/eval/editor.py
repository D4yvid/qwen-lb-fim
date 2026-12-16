"""What the editor shows: the llama.cpp n_indent stop and the llama.vim trim.

Ports two parts of the request path:
- `server_indent_stop`: the n_indent check in `process_token` of the llama.cpp
  server (`tools/server/server-context.cpp`). It runs once per token, on bytes.
- `editor_view`: the client rules in `s:fim_render` of llama.vim
  (`autoload/llama.vim`). It trims whitespace on a blank current line, and it
  discards a suggestion that repeats the text after the cursor.
Commits are pinned in vendor/README.md.

The Vim functions count bytes. This port counts characters, so it is exact
for ASCII text only.
"""

import re

_BLANK = re.compile(r"[ \t]*")  # Vim '^\s*$': \s is a space or a tab, not a newline


def _lead(s: str) -> int:
    return len(s) - len(s.lstrip(" \t"))


def vim_indent(line_cur: str) -> int:
    """The n_indent that llama.vim sends: 0 on a blank line, else the indent."""
    return 0 if _BLANK.fullmatch(line_cur) else _lead(line_cur)


def server_indent_stop(pieces: list[bytes], n_indent: int) -> str:
    """Join the token pieces as the server does, with its n_indent stop.

    pieces has one item for each generated token, in order. The stop token
    (end-of-text or file separator) is an empty item, because the server
    also runs the check for that token.
    """
    text = b""
    last_nl_pos = 0
    has_new_line = False
    for piece in pieces:
        text += piece
        if has_new_line and n_indent > 0:
            if last_nl_pos > 0:
                pos = last_nl_pos
                indent = 0
                while pos < len(text) and text[pos] in b" \t":
                    indent += 1
                    pos += 1
                if pos < len(text) and indent < n_indent:
                    text = text[:pos]  # cut the last line and stop
                    break
            nl = text.find(b"\n", last_nl_pos)
            if nl != -1:
                last_nl_pos = nl + 1
        if b"\n" in piece:
            has_new_line = True
    return text.decode("utf-8", errors="replace")


def editor_view(pieces: list[bytes], text: str, cursor: int) -> str:
    """The text that the editor puts at the cursor when the user accepts.

    text is the buffer and cursor is a character offset, as in make_request.
    On a blank current line, the view replaces the whole line (the request
    also starts that line at column 0). A suggestion that llama.vim does not
    accept gives the empty string.
    """
    lines = text.split("\n")
    line_idx = text.count("\n", 0, cursor)
    if len(lines) > 1 and lines[-1] == "" and line_idx < len(lines) - 1:
        lines.pop()  # same as make_request: a final newline ends the last line
    last = len(lines)

    def getline(n: int) -> str:
        return lines[n - 1] if 1 <= n <= last else ""

    def getlines(a: int, b: int) -> list[str]:
        return lines[max(a, 1) - 1:min(b, last)] if a <= b else []

    pos_y = line_idx + 1
    pos_x = cursor - (text.rfind("\n", 0, cursor) + 1)
    line_cur = lines[line_idx]
    blank = _BLANK.fullmatch(line_cur) is not None

    content = server_indent_stop(pieces, vim_indent(line_cur)).split("\n")

    # remove trailing new lines
    while content and content[-1] == "":
        content.pop()

    can_accept = True
    if not content:
        content = [""]
        can_accept = False

    # if the current line is full of whitespaces, trim as much whitespaces from the suggestion
    if blank:
        lead = min(_lead(content[0]), len(line_cur))
        line_cur = content[0][:lead]
        content[0] = content[0][lead:]

    line_cur_prefix = line_cur[:pos_x]
    line_cur_suffix = line_cur[pos_x:]

    # truncate the suggestion if the first line is empty
    if len(content) == 1 and content[0] == "":
        content = [""]

    # ... and the next lines are repeated
    if (len(content) > 1 and content[0] == ""
            and content[1:] == getlines(pos_y + 1, pos_y + len(content) - 1)):
        content = [""]

    # truncate the suggestion if it repeats the suffix
    if len(content) == 1 and content[0] == line_cur_suffix:
        content = [""]

    # find the first non-empty line (strip whitespace)
    cmp_y = pos_y + 1
    while cmp_y < last and _BLANK.fullmatch(getline(cmp_y)):
        cmp_y += 1

    if line_cur_prefix + content[0] == getline(cmp_y):
        # truncate the suggestion if it repeats the next line
        if len(content) == 1:
            content = [""]

        # ... or if the second line of the suggestion is the prefix of line cmp_y + 1.
        # Vim s[:n - 1] with n = 0 is s[:-1], which is the whole string.
        if len(content) == 2:
            nxt = getline(cmp_y + 1)
            head = nxt[:len(content[-1])] if content[-1] else nxt
            if content[-1] == head:
                content = [""]

        # ... or if the middle chunk of lines of the suggestion is the same as the next lines
        if (len(content) > 2 and "\n".join(content[1:])
                == "\n".join(getlines(cmp_y + 1, cmp_y + len(content) - 1))):
            content = [""]

    shown = content[:-1] + [content[-1] + line_cur_suffix]

    # if only whitespaces - do not accept
    if _BLANK.fullmatch("\n".join(shown)):
        can_accept = False

    if not can_accept:
        return ""
    body = "\n".join(content)
    if blank:
        return line_cur_prefix + body + line_cur_suffix
    return body

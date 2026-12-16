from lbfim.eval.editor import editor_view, server_indent_stop
from lbfim.eval.generate import token_piece
from lbfim.infill import load_tokenizer


def b(*parts):
    return [p.encode() for p in parts]


# --- llama.cpp server: n_indent stop ---

def test_indent_stop_cuts_line_with_less_indent():
    # "}" has indent 0 < 4. The server cuts the text before "}" and stops.
    assert server_indent_stop(b("foo(x);", "\n", "}", "\n", "int"), 4) == "foo(x);\n"


def test_indent_stop_keeps_lines_with_enough_indent():
    pieces = b("a;", "\n", "    b;", "\n", "        c;", "")
    assert server_indent_stop(pieces, 4) == "a;\n    b;\n        c;"


def test_indent_stop_off_when_n_indent_is_zero():
    assert server_indent_stop(b("a;", "\n", "}", "\n", "x"), 0) == "a;\n}\nx"


def test_indent_stop_checks_one_step_late_like_the_server():
    # The server finds the new line one step after the token with "\n".
    # Here the generation ends before the check, so nothing is cut.
    assert server_indent_stop(b("foo", "\n}", ""), 4) == "foo\n}"


# --- llama.vim s:fim_render ---

def view(text, cursor_marker, *pieces):
    cursor = text.index(cursor_marker)
    return editor_view(b(*pieces), text.replace(cursor_marker, ""), cursor)


def test_good_single_line_suggestion_is_kept():
    text = "bool f(unsigned p) {\n    return (p & |) != 0;\n}\n"
    assert view(text, "|", "PERM_WRITE", "") == "PERM_WRITE"


def test_run_on_suggestion_is_cut_by_n_indent():
    text = "bool f(unsigned p) {\n    return (p & |) != 0;\n}\n"
    out = view(text, "|", "PERM_WRITE", ") != 0;", "\n", "}", "\n", "\n", "bool g")
    assert out == "PERM_WRITE) != 0;"


def test_empty_suggestion_is_empty():
    assert view("int x = |;\n", "|", "") == ""


def test_whitespace_trim_on_blank_line():
    # The blank line has 2 spaces. The first 2 spaces of the suggestion
    # become the line; the view starts at column 0 like the request.
    text = "{\n  |\n}\n"
    assert view(text, "|", "    x();", "") == "    x();"


def test_whitespace_trim_then_discard_repeat_of_next_lines():
    # After the trim the first line is empty and the next lines repeat the buffer.
    text = "int f(void) {\n    |\n}\n"
    assert view(text, "|", "    ", "\n", "}", "") == ""


def test_discard_single_line_that_repeats_line_suffix():
    assert view("x = f(|a, b);\n", "|", "a, b);", "") == ""


def test_discard_empty_first_line_and_repeated_next_lines():
    text = "int f(void) {\n|\n    return 1;\n}\n"
    assert view(text, "|", "\n", "    return 1;", "\n", "}", "") == ""


def test_discard_single_line_that_repeats_next_nonblank_line():
    text = "int f(void) {\n    return 1;\n|\n\n}\n"
    assert view(text, "|", "}", "") == ""


def test_discard_two_lines_when_second_is_prefix_of_line_after():
    text = "int f(void) {\n    return 1;\n|\n}\nint main(void) {\n"
    assert view(text, "|", "}", "\n", "int ma", "") == ""


def test_discard_many_lines_that_repeat_lines_after():
    text = "void f(void) {\n|\n}\nint main(void) {\n    return 0;\n}\n"
    out = view(text, "|", "}", "\n", "int main(void) {", "\n", "    return 0;", "")
    assert out == ""


def test_multi_line_suggestion_on_empty_line_is_kept():
    text = "switch (k) {\n|\n}\n"
    assert view(text, "|", "case A:", "\n", "    return 1;", "") == "case A:\n    return 1;"


# --- token bytes, as the server sends them ---

def test_token_pieces_join_to_the_text():
    tok, fim = load_tokenizer()
    s = 'def f():\n    return "h' + chr(0xE9) + 'llo ' + chr(0x2713) + '"\n'
    ids = tok.encode(s, add_special_tokens=False)
    assert b"".join(token_piece(tok, i) for i in ids).decode() == s
    assert token_piece(tok, fim.eot) == b""

from lbfim.vimreq import make_request


def test_split_at_cursor_like_llama_vim():
    text = "l1\nl2\nabcd\nl4\n"
    r = make_request(text, text.index("cd"), [])
    assert r.input_prefix == "l1\nl2\n"
    assert r.prompt == "ab"
    assert r.input_suffix == "cd\nl4\n"


def test_prefix_and_suffix_line_limits():
    text = "".join(f"{i}\n" for i in range(1000))
    r = make_request(text, text.index("500\n"), [])
    assert r.input_prefix.count("\n") == 256
    assert r.input_suffix.count("\n") == 64 + 1  # rest of current line + 64 lines


def test_chunks_become_input_extra_in_order():
    r = make_request("x", 0, [("a.ex", "A"), ("b.ex", "B")])
    assert r.input_extra == [{"filename": "a.ex", "text": "A"}, {"filename": "b.ex", "text": "B"}]


def test_first_line_has_bare_newline_prefix():
    # llama.vim joins an empty list to "" and then adds "\n".
    r = make_request("ab\ncd\n", 1, [])
    assert r.input_prefix == "\n"
    assert r.prompt == "a"
    assert r.input_suffix == "b\ncd\n"


def test_whitespace_only_line_starts_at_line_start():
    text = "a\n    \nb\n"
    r = make_request(text, text.index("    ") + 2, [])
    assert r.input_prefix == "a\n"
    assert r.prompt == ""
    assert r.input_suffix == "\nb\n"


def test_cursor_on_last_line_without_trailing_newline():
    r = make_request("a\nbc", 3, [])
    assert r.input_prefix == "a\n"
    assert r.prompt == "b"
    assert r.input_suffix == "c\n\n"


def test_cursor_on_empty_line_after_final_newline():
    r = make_request("a\n", 2, [])
    assert r.input_prefix == "a\n"
    assert r.prompt == ""
    assert r.input_suffix == "\n\n"


def test_custom_limits():
    text = "".join(f"{i}\n" for i in range(20))
    r = make_request(text, text.index("10\n"), [], n_prefix=3, n_suffix=2)
    assert r.input_prefix == "7\n8\n9\n"
    assert r.input_suffix == "10\n11\n12\n"

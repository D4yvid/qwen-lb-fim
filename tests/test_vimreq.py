import pytest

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


def test_profiles_hold_the_task_20_layouts():
    from lbfim.vimreq import PROFILES

    got = {name: (p.n_ctx, p.n_batch, p.n_predict, p.n_prefix, p.n_suffix, p.max_chunks)
           for name, p in PROFILES.items()}
    assert got == {
        "short": (4096, 2048, 128, 256, 64, 16),
        "long": (8192, 4096, 128, 512, 128, 32),
        "eval16k": (16384, 8192, 128, 1024, 128, 48),
    }
    assert all(p.name == name for name, p in PROFILES.items())


@pytest.mark.parametrize("name,above,below", [("short", 256, 64), ("long", 512, 128), ("eval16k", 1024, 128)])
def test_profile_line_limits(name, above, below):
    text = "".join(f"{i}\n" for i in range(3000))
    r = make_request(text, text.index("1500\n"), [], profile=name)
    assert r.input_prefix.count("\n") == above
    assert r.input_suffix.count("\n") == below + 1


def test_profile_keeps_the_last_max_chunks():
    chunks = [(f"f{i}.c", f"T{i}") for i in range(40)]
    r = make_request("x", 0, chunks, profile="long")
    assert [c["filename"] for c in r.input_extra] == [f"f{i}.c" for i in range(8, 40)]
    assert len(make_request("x", 0, chunks, profile="short").input_extra) == 16
    assert len(make_request("x", 0, chunks).input_extra) == 40  # no profile: no chunk limit


def test_profile_tokens_use_the_profile_layout():
    from lbfim.infill import build_infill_tokens, load_tokenizer
    from lbfim.vimreq import profile_tokens

    tok, fim = load_tokenizer()
    text = "".join(f"int value_{i} = {i} * {i} + {i};\n" for i in range(1500))
    cursor = text.index("int value_900 ")
    chunks = [(f"src/f{i}.c", "".join(f"int c{i}_{j};\n" for j in range(300))) for i in range(40)]
    got = profile_tokens(tok, fim, text, cursor, chunks, "long")
    req = make_request(text, cursor, chunks, n_prefix=512, n_suffix=128)
    req.input_extra = req.input_extra[-32:]
    assert got == build_infill_tokens(tok, fim, req, n_ctx=8192, n_batch=4096, n_predict=128)
    assert 4096 < len(got) <= 8192 - 128

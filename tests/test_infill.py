from lbfim.infill import InfillRequest, build_infill_tokens, load_tokenizer


def test_layout_with_two_chunks():
    tok, f = load_tokenizer()
    req = InfillRequest("int x;\n", "\n}\n", "  ret", [
        {"filename": "a.h", "text": "enum E { A, B };\n"},
        {"filename": "b.c", "text": "void f(void);\n"}])
    t = build_infill_tokens(tok, f, req)
    enc = lambda s: tok.encode(s, add_special_tokens=False)
    assert t == ([f.rep] + enc("myproject\n")
                 + [f.sep] + enc("a.h\n") + enc("enum E { A, B };\n")
                 + [f.sep] + enc("b.c\n") + enc("void f(void);\n")
                 + [f.sep] + enc("filename\n")
                 + [f.pre] + enc("int x;\n") + enc("  ret")
                 + [f.suf] + enc("\n}\n") + [f.mid])


def test_no_chunks_keeps_repo_and_current_file_header():
    tok, f = load_tokenizer()
    t = build_infill_tokens(tok, f, InfillRequest("a", "b", "", []))
    assert t[0] == f.rep and f.sep in t and t[-1] == f.mid


def test_truncation_matches_llama_cpp_rules():
    tok, f = load_tokenizer()
    big = "x = 1\n" * 5000
    req = InfillRequest(big, big, "", [{"filename": "z.ts", "text": big}])
    t = build_infill_tokens(tok, f, req)
    pre_i, suf_i = t.index(f.pre), t.index(f.suf)
    assert suf_i - pre_i - 1 == 3 * (2048 // 4)          # prefix take, prompt empty
    assert len(t) - suf_i - 2 == 2048 // 4 - 2            # suffix take
    assert pre_i == 4096 - 2048 - 2 * 128                 # extra take (last tokens)

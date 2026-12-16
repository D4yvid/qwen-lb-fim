import json
import re
from collections import Counter

import numpy as np
import pytest

from lbfim.data.samples import (
    LANGS, RepoIndex, ShardWriter, StoreIndex, draw_kinds, generate_split, language_budgets, make_sample, repo_stream,
)
from lbfim.infill import load_tokenizer

N = 2000


def _c_funcs(name, n, use=""):
    return "".join(
        f"int {name}_{i}(int x) {{\n    int y = x + {i};\n    if (y > {i}) {{\n"
        f"        y = y * 2;{use}\n    }}\n    return y;\n}}\n\n" for i in range(n))


def _ts_funcs(name, n, use=""):
    return "".join(
        f"export function {name}_{i}(a: number, b: number): number {{\n    if (a > b) {{\n"
        f"        return a - b{use};\n    }}\n    return a + b;\n}}\n\n" for i in range(n))


def _vue_file(name, n, script=""):
    items = "".join(f'      <li class="item-{i}">\n        <span>{{{{ {name}_{i} }}}}</span>\n      </li>\n'
                    for i in range(n))
    return (f"<template>\n  <div class=\"{name}\">\n    <ul>\n{items}    </ul>\n  </div>\n</template>\n\n"
            f"<script setup lang=\"ts\">\n{script}</script>\n")


REPOS = [
    {"repo": "t/c", "lang": "c", "files": [
        {"path": "src/perm.h", "text": "#ifndef PERM_H\n#define PERM_H\n\nenum {\n    PERM_READ = 1,\n"
                                       "    PERM_WRITE = 2,\n};\n\nint perm_check(unsigned p);\n\n#endif\n"
                                       + _c_funcs("perm", 6)},
        {"path": "src/access.c", "text": '#include "perm.h"\n\n' + _c_funcs("access", 12, " y += PERM_WRITE;")},
        {"path": "src/util.c", "text": '#include "perm.h"\n\n' + _c_funcs("util", 12, " y -= perm_check(y);")},
    ]},
    {"repo": "t/ts", "lang": "typescript", "files": [
        {"path": "src/util.ts", "text": "export enum Mode {\n  Fast,\n  Slow,\n}\n\n" + _ts_funcs("add", 6)},
        {"path": "src/main.ts", "text": 'import { add_1, Mode } from "./util";\n\n'
                                        + _ts_funcs("main", 10, " + add_1(a, b)")},
        {"path": "src/other.tsx", "text": 'import * as util from "./util";\n\n'
                                          + _ts_funcs("other", 10, " + util.add_2(a, b)")},
    ]},
    {"repo": "t/vue", "lang": "vue", "files": [
        {"path": "src/Item.vue", "text": _vue_file("item", 6, "defineProps<{ label: string }>()\n")},
        {"path": "src/List.vue", "text": _vue_file("list", 10, 'import Item from "./Item.vue";\n')},
        {"path": "src/Page.vue", "text": _vue_file("page", 10, 'import Item from "./Item.vue";\n')},
    ]},
]


@pytest.fixture(scope="module")
def tok_fim():
    return load_tokenizer()


@pytest.fixture(scope="module")
def samples(tok_fim):
    tok, fim = tok_fim
    return _make_samples(tok, fim, REPOS, N, seed=1234)


def _make_samples(tok, fim, repos, n, seed):
    """n samples. Kinds that a repo cannot make go to the next repo, as in generate_split."""
    rng = np.random.default_rng(seed)
    indexes = [RepoIndex(r) for r in repos]
    out, kinds, i = [], None, 0
    while len(out) < n:
        kinds = kinds or draw_kinds(rng)
        s = make_sample(tok, fim, indexes[i % len(indexes)], rng, kinds)
        i += 1
        if s is not None:
            out.append(s)
            kinds = None
    return out


def test_context_mix_holds_with_a_single_file_repo(tok_fim):
    tok, fim = tok_fim
    single = {"repo": "t/one", "lang": "typescript", "files": [REPOS[1]["files"][1]]}
    samples = _make_samples(tok, fim, [single, *REPOS], N, seed=99)
    assert any(s.n_chunks == 0 and s.text.startswith("import { add_1") for s in samples)
    assert abs(_share(samples, lambda s: s.context == "chunks") - 0.80) <= 0.03
    assert abs(_share(samples, lambda s: s.context == "none") - 0.10) <= 0.03
    assert abs(_share(samples, lambda s: s.context == "files") - 0.10) <= 0.03


def test_repo_stream_raises_when_shards_have_no_repos(tmp_path):
    shard_dir = tmp_path / "css" / "train"
    shard_dir.mkdir(parents=True)
    (shard_dir / "0000.jsonl").write_text("")
    (shard_dir / "0001.jsonl").write_text("\n")
    with pytest.raises(ValueError, match="No repos"):
        next(repo_stream(tmp_path, "css", "train", np.random.default_rng(0)))


def _share(samples, pred):
    return sum(1 for s in samples if pred(s)) / len(samples)


def test_context_mix(samples):
    assert abs(_share(samples, lambda s: s.context == "chunks") - 0.80) <= 0.03
    assert abs(_share(samples, lambda s: s.n_chunks == 0) - 0.10) <= 0.03
    assert all((s.context == "none") == (s.n_chunks == 0) for s in samples)
    assert all(1 <= s.n_chunks <= 16 for s in samples if s.context == "chunks")
    assert all(1 <= s.n_chunks <= 5 for s in samples if s.context == "files")


def test_empty_middle_share(samples):
    assert abs(_share(samples, lambda s: s.middle == "") - 0.05) <= 0.02
    assert all((s.span_kind == "empty") == (s.middle == "") for s in samples)


def test_all_span_kinds_occur(samples):
    kinds = Counter(s.span_kind for s in samples)
    assert set(kinds) == {"line_rest", "lines", "block", "chars", "empty"}
    for kind in ("line_rest", "lines", "block", "chars"):
        assert kinds[kind] / N > 0.15, kinds


def test_sample_fits_the_teacher_limit(samples):
    assert max(len(s.tokens) for s in samples) <= 4096  # short profile: n_ctx 4096
    assert all(s.tokens.dtype == np.int32 for s in samples)


def test_sample_ends_with_middle_and_eot(samples, tok_fim):
    tok, fim = tok_fim
    for s in samples:
        assert s.tokens[s.n_prompt - 1] == fim.mid
        assert s.tokens[-1] == fim.eot
        middle = s.tokens[s.n_prompt:-1].tolist()
        assert middle == tok.encode(s.middle, add_special_tokens=False)
        assert len(middle) <= 127


def test_text_and_cursor_rebuild_the_prompt(samples, tok_fim):
    from lbfim.infill import build_infill_tokens
    from lbfim.vimreq import make_request

    tok, fim = tok_fim
    for s in samples[:200]:
        assert s.text[:s.cursor] + s.text[s.cursor:] == s.text
        if s.context == "none":
            req = make_request(s.text, s.cursor, [])
            assert s.tokens[:s.n_prompt].tolist() == build_infill_tokens(tok, fim, req)


def test_linked_chunks(samples):
    chunk_samples = [s for s in samples if s.context == "chunks"]
    assert _share(chunk_samples, lambda s: s.n_linked > 0) >= 0.30


def test_language_budgets_use_fixed_shares():
    assert language_budgets(100_000_000) == {
        "c": 40_000_000, "typescript": 30_000_000, "vue": 10_000_000,
        "html": 10_000_000, "jsx": 5_000_000, "css": 5_000_000}
    assert language_budgets(2000) == {"c": 800, "typescript": 600, "vue": 200, "html": 200, "jsx": 100, "css": 100}
    assert set(LANGS) == {"c", "typescript", "jsx", "vue", "html", "css"}


def test_language_budgets_for_a_subset_keep_the_ratio_and_the_total():
    b = language_budgets(1000, ("c", "css"))
    assert b == {"c": 889, "css": 111}
    b = language_budgets(7, ("c", "typescript", "jsx"))
    assert sum(b.values()) == 7


def test_generate_split_fails_when_a_language_has_no_repos(tmp_path):
    shard = tmp_path / "repos" / "c" / "train" / "0000.jsonl"
    shard.parent.mkdir(parents=True)
    shard.write_text(json.dumps(REPOS[0]) + "\n")
    with pytest.raises(SystemExit, match="typescript"):
        generate_split(None, None, tmp_path / "repos", tmp_path / "out", "train", 1000, 0)


def test_d_ts_files_are_linked_but_not_targets():
    repo = RepoIndex({"repo": "t/d", "lang": "typescript", "files": [
        {"path": "src/env.d.ts", "text": "declare const VERSION: string;\n"},
        {"path": "src/main.ts", "text": 'import "./env";\nconsole.log(VERSION);\n'}]})
    assert repo.targets == [1]
    assert repo.linked(1) == [0]


def test_hot_positions_ts_names_from_linked_file():
    repo = RepoIndex(REPOS[1])
    text = repo.files[1]["text"]
    words = {re.match(r"\w+", text[p:]).group() for p in repo.hot_positions(1).tolist()}
    assert words == {"add_1", "Mode"}


def test_hot_positions_html_uses_css_names_with_hyphens():
    page = '<link rel="stylesheet" href="main.css">\n<div class="btn-primary">x</div>\n'
    repo = RepoIndex({"repo": "t/h", "lang": "html", "files": [
        {"path": "index.html", "text": page},
        {"path": "main.css", "text": ".btn-primary {\n  color: red;\n}\n"}]})
    assert repo.hot_positions(0).tolist() == [page.index("btn-primary")]


def test_shard_files_and_heldout_loader(samples, tmp_path, tok_fim):
    from lbfim.eval.run_eval import LOADERS, set_kind

    tok, fim = tok_fim
    writer = ShardWriter(tmp_path, shard_samples=3)
    for s in samples[:5]:
        writer.add(s)
    writer.close()
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "00000.meta.jsonl", "00000.npz", "00001.meta.jsonl", "00001.npz"]
    with np.load(tmp_path / "00001.npz") as z:
        assert z["tokens"].dtype == np.int32 and z["offsets"].dtype == np.int64
        assert z["n_prompt"].dtype == np.int32
        assert z["offsets"].tolist() == [0, len(samples[3].tokens), len(samples[3].tokens) + len(samples[4].tokens)]
    meta = [json.loads(line) for line in (tmp_path / "00000.meta.jsonl").read_text().splitlines()]
    assert set(meta[0]) >= {"middle", "lang", "span_kind", "n_chunks", "text", "cursor"}

    assert set_kind(tmp_path) == "samples"
    examples = LOADERS["samples"](tmp_path, tok, fim)
    assert len(examples) == 5
    for ex, s in zip(examples, samples[:5]):
        assert ex["tokens"] == s.tokens[:s.n_prompt].tolist()
        assert ex["expected"] == s.middle and ex["text"] == s.text and ex["cursor"] == s.cursor
        assert ex["lang"] == s.lang


def _write_store(repo_dir, lang, repos, split="train"):
    shard = repo_dir / lang / split / "0000.jsonl"
    shard.parent.mkdir(parents=True, exist_ok=True)
    shard.write_text("".join(json.dumps({"repo": r, "lang": lang, "files": files}) + "\n"
                             for r, files in repos))


HTML_PAGE = ('<link rel="stylesheet" href="css/site.css">\n<main>\n'
             + "".join(f'  <div class="hero-banner">\n    <p>Item {i}</p>\n  </div>\n' for i in range(20))
             + "</main>\n")
SITE_CSS = ".hero-banner {\n  color: red;\n  padding: 4px;\n}\n"


def test_html_target_links_css_from_the_css_store(tmp_path):
    _write_store(tmp_path, "html", [("o/site", [{"path": "index.html", "text": HTML_PAGE},
                                                {"path": "about.html", "text": "<p>About</p>\n"}])])
    _write_store(tmp_path, "css", [("o/other", [{"path": "x.css", "text": ".x {}\n"}]),
                                   ("o/site", [{"path": "css/site.css", "text": SITE_CSS},
                                               {"path": "css/print.css", "text": "p {}\n"}])])
    stores = StoreIndex(tmp_path, "train")
    repo = stores.with_others(RepoIndex({"repo": "o/site", "lang": "html", "files": [
        {"path": "index.html", "text": HTML_PAGE}, {"path": "about.html", "text": "<p>About</p>\n"}]}))
    assert [repo.files[j]["path"] for j in repo.linked(0)] == ["css/site.css"]
    assert repo.targets == [0, 1]
    assert len(repo.hot_positions(0)) == 20


def test_vue_target_links_ts_from_the_typescript_store(tmp_path):
    vue = '<script setup lang="ts">\nimport { useCart } from "../stores/cart";\n</script>\n'
    _write_store(tmp_path, "vue", [("o/shop", [{"path": "src/views/Cart.vue", "text": vue},
                                               {"path": "src/App.vue", "text": "<template/>\n"}])])
    _write_store(tmp_path, "typescript", [("o/shop", [
        {"path": "src/stores/cart.ts", "text": "export function useCart() {}\n"},
        {"path": "src/main.ts", "text": "export const x = 1;\n"}])])
    stores = StoreIndex(tmp_path, "train")
    repo = stores.with_others(RepoIndex({"repo": "o/shop", "lang": "vue", "files": [
        {"path": "src/views/Cart.vue", "text": vue}, {"path": "src/App.vue", "text": "<template/>\n"}]}))
    assert [repo.files[j]["path"] for j in repo.linked(0)] == ["src/stores/cart.ts"]
    assert repo.targets == [0, 1]


def test_repo_without_files_in_other_stores_is_unchanged(tmp_path):
    _write_store(tmp_path, "c", [("o/c", REPOS[0]["files"])])
    _write_store(tmp_path, "css", [("o/other", [{"path": "x.css", "text": ".x {}\n"}])])
    repo = RepoIndex({"repo": "o/c", "lang": "c", "files": REPOS[0]["files"]})
    assert StoreIndex(tmp_path, "train").with_others(repo) is repo


def _store_through_stack(repo_dir, lang, name, files):
    from lbfim.data.stack import select_rows, write_repos

    rows = [{"content": f["text"], "max_stars_repo_name": name, "max_stars_repo_path": f["path"]} for f in files]
    return write_repos(select_rows(rows, lang, 1.0, repo_dir / f"{lang}.spill"), repo_dir, lang)


def test_generate_split_links_a_one_file_css_store_made_by_stack(tmp_path, tok_fim):
    from lbfim.data.stack import is_heldout

    tok, fim = tok_fim
    repos = tmp_path / "repos"
    name = next(f"acme/site{i}" for i in range(10000) if is_heldout(f"acme/site{i}"))
    assert _store_through_stack(repos, "html", name, [{"path": "index.html", "text": HTML_PAGE}])["heldout"] == 1
    assert _store_through_stack(repos, "css", name, [{"path": "css/site.css", "text": SITE_CSS}])["heldout"] == 1
    report = generate_split(tok, fim, repos, tmp_path / "out", "heldout", 60, 0, langs=("html",), log=None)
    assert report["langs"]["html"]["linked"] > 0
    meta = [json.loads(line) for p in sorted((tmp_path / "out" / "heldout").glob("*.meta.jsonl"))
            for line in p.read_text().splitlines()]
    assert len(meta) == 60 and all(m["lang"] == "html" for m in meta)
    assert not any(m["text"].startswith(".hero-banner") for m in meta)


def test_jsx_target_links_ts_from_the_typescript_store(tmp_path):
    jsx = 'import { formatDate } from "./lib/date";\nexport const D = () => formatDate(1);\n'
    _write_store(tmp_path, "typescript", [("o/app", [{"path": "src/lib/date.ts",
                                                      "text": "export function formatDate(t: number) {}\n"}])])
    stores = StoreIndex(tmp_path, "train")
    repo = stores.with_others(RepoIndex({"repo": "o/app", "lang": "jsx", "files": [
        {"path": "src/Date.jsx", "text": jsx}]}))
    assert [repo.files[j]["path"] for j in repo.linked(0)] == ["src/lib/date.ts"]
    assert repo.targets == [0]


def test_c_repos_get_no_files_from_other_stores(tmp_path):
    _write_store(tmp_path, "typescript", [("o/c", [{"path": "web/app.ts", "text": "export const a = 1;\n"}])])
    repo = RepoIndex({"repo": "o/c", "lang": "c", "files": REPOS[0]["files"]})
    assert StoreIndex(tmp_path, "train").with_others(repo) is repo


def test_with_others_reads_the_other_stores_once_per_repo(tmp_path, monkeypatch):
    _write_store(tmp_path, "css", [("o/site", [{"path": "css/site.css", "text": SITE_CSS}])])
    stores = StoreIndex(tmp_path, "train")
    calls = []
    real = stores.other_files
    monkeypatch.setattr(stores, "other_files", lambda *a: calls.append(a) or real(*a))
    repo = RepoIndex({"repo": "o/site", "lang": "html", "files": [{"path": "index.html", "text": HTML_PAGE}]})
    first = stores.with_others(repo)
    assert stores.with_others(repo) is first
    assert len(calls) == 1


def test_draw_profile_mix_is_70_long_30_short():
    from lbfim.data.samples import draw_profile

    rng = np.random.default_rng(5)
    got = Counter(draw_profile(rng, "mix") for _ in range(10000))
    assert set(got) == {"long", "short"}
    assert abs(got["long"] / 10000 - 0.70) <= 0.02
    assert all(draw_profile(rng, name) == name for name in ("short", "long", "eval16k"))


def test_samples_carry_their_profile(samples):
    assert {s.profile for s in samples} == {"short"}  # make_sample default
    assert samples[0].meta()["profile"] == "short"


BIG_C = [{"repo": "t/big", "lang": "c", "files": [
    {"path": f"src/m{k}.c", "text": _c_funcs(f"m{k}", 90)} for k in range(4)]}]


@pytest.mark.parametrize("profile,limit", [("long", 8192), ("eval16k", 16384)])
def test_long_profiles_make_longer_samples_within_n_ctx(tok_fim, profile, limit):
    from lbfim.vimreq import profile_tokens

    tok, fim = tok_fim
    rng = np.random.default_rng(3)
    repo = RepoIndex(BIG_C[0])
    out = [s for s in (make_sample(tok, fim, repo, rng, ("files", "lines"), profile=profile)
                       for _ in range(12)) if s is not None]
    assert out and all(s.profile == profile for s in out)
    assert max(len(s.tokens) for s in out) > 4096
    assert max(len(s.tokens) for s in out) <= limit
    s = make_sample(tok, fim, repo, rng, ("none", "lines"), profile=profile)
    assert s.tokens[:s.n_prompt].tolist() == profile_tokens(tok, fim, s.text, s.cursor, [], profile)


def test_generate_split_mix_stores_profiles_and_heldout16k_name(tmp_path, tok_fim):
    from lbfim.data.stack import is_heldout

    tok, fim = tok_fim
    repos = tmp_path / "repos"
    name = next(f"acme/site{i}" for i in range(10000) if is_heldout(f"acme/site{i}"))
    _store_through_stack(repos, "html", name, [{"path": "index.html", "text": HTML_PAGE}])
    _store_through_stack(repos, "css", name, [{"path": "css/site.css", "text": SITE_CSS}])
    report = generate_split(tok, fim, repos, tmp_path / "out", "heldout", 80, 0, langs=("html",), log=None)
    meta = [json.loads(line) for p in sorted((tmp_path / "out" / "heldout").glob("*.meta.jsonl"))
            for line in p.read_text().splitlines()]
    assert {m["profile"] for m in meta} == {"long", "short"}
    assert report["profile"] == "mix" and set(report["profiles"]) == {"long", "short"}

    report = generate_split(tok, fim, repos, tmp_path / "out", "heldout", 10, 2, langs=("html",), log=None,
                            profile="eval16k", out_name="heldout16k")
    meta = [json.loads(line) for p in sorted((tmp_path / "out" / "heldout16k").glob("*.meta.jsonl"))
            for line in p.read_text().splitlines()]
    assert len(meta) == 10 and {m["profile"] for m in meta} == {"eval16k"}
    assert report["split"] == "heldout16k" and (tmp_path / "out" / "heldout").is_dir()


def test_cli_heldout16k_reads_heldout_repos(monkeypatch, tmp_path):
    import lbfim.data.samples as samples_mod

    calls = []
    monkeypatch.setattr(samples_mod, "load_tokenizer", lambda: (None, None))
    monkeypatch.setattr(samples_mod, "generate_split",
                        lambda tok, fim, repos, out, split, n, seed, **kw: calls.append((split, n, seed, kw)) or {})
    samples_mod.main(["--split", "heldout16k", "--n", "500", "--profile", "eval16k", "--seed", "2",
                      "--out", str(tmp_path)])
    assert calls == [("heldout", 500, 2, {"profile": "eval16k", "out_name": "heldout16k"})]
    samples_mod.main(["--split", "train", "--n", "9", "--out", str(tmp_path)])
    assert calls[-1] == ("train", 9, 0, {"profile": "mix", "out_name": "train"})

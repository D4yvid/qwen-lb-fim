import json

import pytest

import lbfim.data.stack as stack
from lbfim.data.stack import is_heldout, is_selected, select_rows


def body(tag):
    return "\n".join(f"int {tag}_{i}(void) {{ return {i}; }}" for i in range(20))


def row(repo, path, content=None):
    return {"content": body(path.replace(".", "_")) if content is None else content,
            "max_stars_repo_name": repo, "max_stars_repo_path": path}


def spread_rows(n_repos=300, n_files=3):
    """File j of every repo comes before file j+1 of any repo. Rows of one repo are far apart."""
    return [row(f"org/r{i}", f"f{j}.c") for j in range(n_files) for i in range(n_repos)]


def as_map(repos):
    return {r["repo"]: [f["path"] for f in r["files"]] for r in repos}


def test_is_selected_is_independent_of_is_heldout():
    names = [f"org/r{i}" for i in range(20000)]
    selected = {n for n in names if is_selected(n, 0.02)}
    heldout = {n for n in names if is_heldout(n)}
    assert 300 < len(selected) < 500
    assert len(selected & heldout) < 30
    assert all(is_selected(n, 1.0) for n in names[:100])


def test_select_rows_keeps_all_files_of_selected_repos(tmp_path):
    rows = spread_rows()
    out = as_map(select_rows(rows, "c", 0.3, tmp_path / "c.spill"))
    expected = {f"org/r{i}" for i in range(300) if is_selected(f"org/r{i}", 0.3)}
    assert 50 < len(expected) < 150
    assert set(out) == expected
    assert all(paths == ["f0.c", "f1.c", "f2.c"] for paths in out.values())


def test_select_rows_drops_selected_repo_with_one_kept_file(tmp_path):
    name = next(f"org/r{i}" for i in range(1000) if is_selected(f"org/r{i}", 0.5))
    rows = [row(name, "a.c"), row(name, "b.c", "x" * 2000)]
    assert list(select_rows(rows, "c", 0.5, tmp_path / "s")) == []


def test_select_rows_spills_with_small_memory_budget(tmp_path):
    rows = spread_rows()
    spill_dir = tmp_path / "c.spill"
    in_memory = as_map(select_rows(rows, "c", 0.3, spill_dir))
    budget = len(body("f0_c").encode()) * 7
    stats = {}
    seen_spill_files = []

    def watched():
        for r in rows:
            seen_spill_files.extend(spill_dir.glob("*.jsonl"))
            yield r

    repos = list(select_rows(watched(), "c", 0.3, spill_dir, memory_budget_bytes=budget, buckets=4, stats=stats))
    assert stats["spills"] > 10
    assert stats["peak_memory_bytes"] <= budget + len(body("f0_c").encode())
    assert seen_spill_files
    assert as_map(repos) == in_memory
    assert all(r["lang"] == "c" for r in repos)
    assert not spill_dir.exists()


def test_select_rows_removes_spill_dir_on_error(tmp_path):
    spill_dir = tmp_path / "c.spill"

    def failing():
        yield from spread_rows(50)
        raise RuntimeError("network down")

    with pytest.raises(RuntimeError):
        list(select_rows(failing(), "c", 1.0, spill_dir, memory_budget_bytes=100))
    assert not spill_dir.exists()


def test_main_writes_repos_and_ends_process(tmp_path, monkeypatch):
    exits = []

    class Exited(Exception):
        pass

    def fake_exit(code):
        exits.append(code)
        raise Exited

    monkeypatch.setattr(stack, "require_login", lambda: None)
    monkeypatch.setattr(stack, "stream_rows", lambda lang: iter(spread_rows()))
    monkeypatch.setattr(stack.os, "_exit", fake_exit)
    with pytest.raises(Exited):
        stack.main(["--lang", "c", "--fraction", "0.3", "--out", str(tmp_path)])
    assert exits == [0]
    lines = [json.loads(l) for f in (tmp_path / "c").glob("*/*.jsonl") for l in f.open()]
    assert {r["repo"] for r in lines} == {f"org/r{i}" for i in range(300) if is_selected(f"org/r{i}", 0.3)}
    assert not (tmp_path / "c.spill").exists()


def test_main_exits_nonzero_on_error(monkeypatch, capsys):
    exits = []
    monkeypatch.setattr(stack, "require_login", lambda: (_ for _ in ()).throw(SystemExit("login needed")))
    monkeypatch.setattr(stack.os, "_exit", lambda code: exits.append(code))
    stack.main(["--lang", "c"])
    assert exits == [1]
    assert "login needed" in capsys.readouterr().err


def test_languages_and_default_fractions():
    langs = {"c", "typescript", "jsx", "vue", "html", "css"}
    assert set(stack.DEFAULT_FRACTION) == langs
    assert set(stack.DEFAULT_MAX_REPOS) == langs
    assert stack.DEFAULT_FRACTION == {"c": 0.08, "typescript": 0.15, "jsx": 0.15, "vue": 0.15, "html": 0.03, "css": 0.03}
    f = stack.DEFAULT_FRACTION
    assert f["css"] >= f["html"] and f["typescript"] >= max(f["vue"], f["jsx"])
    assert all(0 < f <= 1 for f in stack.DEFAULT_FRACTION.values())


@pytest.mark.parametrize("lang", ["typescript", "jsx", "vue", "html", "css"])
def test_main_uses_default_fraction_for_new_languages(lang, tmp_path, monkeypatch):
    seen = {}

    def fake_select(rows, lang_, fraction, spill_dir):
        seen["fraction"] = fraction
        return (r for r in [])

    monkeypatch.setattr(stack, "require_login", lambda: None)
    monkeypatch.setattr(stack, "stream_rows", lambda lang_: iter([]))
    monkeypatch.setattr(stack, "select_rows", fake_select)
    stack.run(["--lang", lang, "--out", str(tmp_path)])
    assert seen["fraction"] == stack.DEFAULT_FRACTION[lang]


@pytest.mark.parametrize("lang", ["elixir", "zig"])
def test_removed_languages_are_rejected(lang):
    with pytest.raises(SystemExit):
        stack.run(["--lang", lang])


@pytest.mark.parametrize("lang", ["typescript", "jsx", "vue", "html", "css"])
def test_select_rows_keeps_one_file_repos_for_web_languages(lang, tmp_path):
    name = next(f"org/r{i}" for i in range(1000) if is_selected(f"org/r{i}", 0.5))
    repos = list(select_rows([row(name, "style.css", ".a {\n  color: red;\n}\n")], lang, 0.5, tmp_path / "s"))
    assert [r["repo"] for r in repos] == [name]


def _write_parquet(path, rows):
    import pyarrow as pa
    import pyarrow.parquet as pq

    path.parent.mkdir(parents=True, exist_ok=True)
    cols = {k: [r[k] for r in rows] for k in ("content", "max_stars_repo_name", "max_stars_repo_path")}
    pq.write_table(pa.table(cols), path)


def test_local_rows_read_parquet_files(tmp_path):
    rows = [row("org/a", "a.css", ".a {\n  color: red;\n}\n"), row("org/b", "b.css", ".b {\n  margin: 0;\n}\n")]
    _write_parquet(tmp_path / "data" / "css" / "train-00000.parquet", rows[:1])
    _write_parquet(tmp_path / "data" / "css" / "train-00001.parquet", rows[1:])
    got = [{k: r[k] for k in ("content", "max_stars_repo_name", "max_stars_repo_path")}
           for r in stack.local_rows(tmp_path, "css")]
    assert got == rows


def test_local_rows_without_files_exit_with_the_path(tmp_path):
    with pytest.raises(SystemExit) as info:
        list(stack.local_rows(tmp_path, "html"))
    assert str(tmp_path / "data" / "html") in str(info.value)


def test_run_with_local_writes_repos_without_login(tmp_path, monkeypatch):
    monkeypatch.setattr(stack, "require_login", lambda: (_ for _ in ()).throw(AssertionError("login")))
    monkeypatch.setattr(stack, "stream_rows", lambda lang: (_ for _ in ()).throw(AssertionError("hub")))
    _write_parquet(tmp_path / "hf" / "data" / "css" / "train-00000.parquet",
                   [row("org/a", "a.css", ".a {\n  color: red;\n}\n")])
    counts = stack.run(["--lang", "css", "--local", str(tmp_path / "hf"), "--fraction", "1.0",
                        "--out", str(tmp_path / "repos")])
    assert counts["train"] + counts["heldout"] == 1

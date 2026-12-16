import json

import numpy as np
import pytest

from lbfim.eval.metrics import summarize
from lbfim.eval.run_eval import batches, load_cases, load_samples
from lbfim.infill import load_tokenizer
from lbfim.vimreq import profile_tokens


@pytest.fixture(scope="module")
def tok_fim():
    return load_tokenizer()


def _case(tmp_path):
    text = "".join(f"int v{i} = {i};\n" for i in range(800))
    case = {"id": "c1", "lang": "c", "file": "a.c", "text": text, "cursor": text.index("int v600"),
            "chunks": [[f"b{i}.c", "".join(f"int b{i}_{j};\n" for j in range(200))] for i in range(40)],
            "expected": "int v600 = 600;"}
    (tmp_path / "c1.json").write_text(json.dumps(case))
    return case


def test_cases_use_the_long_profile_by_default(tmp_path, tok_fim):
    tok, fim = tok_fim
    case = _case(tmp_path)
    chunks = [tuple(c) for c in case["chunks"]]
    ex = load_cases(tmp_path, tok, fim)[0]
    assert ex["profile"] == "long"
    assert ex["tokens"] == profile_tokens(tok, fim, case["text"], case["cursor"], chunks, "long")
    short = load_cases(tmp_path, tok, fim, profile="short")[0]
    assert short["profile"] == "short"
    assert short["tokens"] == profile_tokens(tok, fim, case["text"], case["cursor"], chunks, "short")


def test_samples_loader_reads_the_profile(tmp_path, tok_fim):
    tok, fim = tok_fim
    np.savez(tmp_path / "00000.npz", tokens=np.arange(6, dtype=np.int32),
             offsets=np.array([0, 3, 6], dtype=np.int64), n_prompt=np.array([2, 2], dtype=np.int32))
    lines = [{"middle": "a", "lang": "c", "text": "", "cursor": 0, "profile": "long"},
             {"middle": "b", "lang": "c", "text": "", "cursor": 0}]  # a shard made before Task 20
    (tmp_path / "00000.meta.jsonl").write_text("".join(json.dumps(m) + "\n" for m in lines))
    assert [e["profile"] for e in load_samples(tmp_path, tok, fim)] == ["long", None]


def test_summarize_reports_per_profile():
    rows = [{"lang": "c", "crossfile": False, "em": True, "em_raw": True, "es": 1.0, "profile": "long"},
            {"lang": "c", "crossfile": False, "em": False, "em_raw": False, "es": 0.5, "profile": "short"},
            {"lang": "c", "crossfile": False, "em": True, "em_raw": True, "es": 1.0, "profile": "long"}]
    by = summarize(rows)["by_profile"]
    assert by["long"] == {"n": 2, "em": 1.0, "em_raw": 1.0, "es": 1.0}
    assert by["short"]["n"] == 1 and by["short"]["es"] == 0.5
    assert "by_profile" not in summarize([{k: v for k, v in r.items() if k != "profile"} for r in rows])


def test_batches_respect_rows_and_token_budget():
    lengths = [100, 4000, 8000, 120, 16000, 8100]
    got = batches(lengths, batch_size=4, max_tokens=16384)
    assert sorted(i for b in got for i in b) == list(range(6))
    for b in got:
        assert len(b) <= 4
        assert len(b) == 1 or len(b) * max(lengths[i] for i in b) <= 16384
    assert batches(lengths, batch_size=2, max_tokens=None) == [[0, 3], [1, 2], [5, 4]]

import json
import re
from collections import Counter
from pathlib import Path

import pytest

from lbfim.data.links import linked_files
from lbfim.infill import load_tokenizer

CASES = [json.loads(p.read_text())
         for p in sorted(Path("evalsets/crossfile").glob("*.json"))]


def test_case_counts():
    langs = Counter(c["lang"] for c in CASES)
    assert len(CASES) >= 20
    assert set(langs) == {"c", "typescript", "vue", "jsx", "html", "css"}
    assert langs["c"] >= 7
    assert langs["typescript"] >= 5
    assert langs["vue"] >= 3
    assert langs["jsx"] >= 2
    assert langs["html"] + langs["css"] >= 2


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["id"])
def test_case_shape(case):
    assert set(case) == {"id", "lang", "file", "text", "cursor", "chunks", "expected"}
    assert 0 <= case["cursor"] <= len(case["text"])
    assert case["chunks"] and all(len(c) == 2 for c in case["chunks"])
    assert case["expected"].strip()
    assert 1 <= len(case["expected"].split("\n")) <= 8


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["id"])
def test_expected_needs_a_symbol_from_a_chunk(case):
    in_text = set(re.findall(r"\w+", case["text"]))
    in_chunks = set(re.findall(r"\w+", "".join(t for _, t in case["chunks"])))
    assert set(re.findall(r"\w+", case["expected"])) & (in_chunks - in_text)


def test_expected_fits_in_128_tokens():
    tok, _ = load_tokenizer()
    for case in CASES:
        assert len(tok.encode(case["expected"], add_special_tokens=False)) <= 128, case["id"]


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["id"])
def test_case_text_links_to_a_chunk_file(case):
    chunks = [{"path": p, "text": t} for p, t in case["chunks"]]
    assert linked_files(case["lang"], {"path": case["file"], "text": case["text"]}, chunks)

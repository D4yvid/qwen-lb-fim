import pytest

from lbfim.eval.metrics import edit_sim, exact_match, summarize


def test_exact_match_ignores_trailing_spaces():
    assert exact_match("a = 1;  \n  b = 2;\n\n", "a = 1;\n  b = 2;")


def test_exact_match_keeps_other_differences():
    assert not exact_match("a = 1;", "a = 2;")
    assert not exact_match("  a = 1;", "a = 1;")  # leading spaces count
    assert not exact_match("a = 1;\nb = 2;", "a = 1;")


def test_edit_sim_values():
    assert edit_sim("abc", "abd") == pytest.approx(2 / 3)
    assert edit_sim("", "") == 1.0
    assert edit_sim("abc", "abc") == 1.0
    assert edit_sim("", "abcd") == 0.0
    assert edit_sim("kitten", "sitting") == pytest.approx(1 - 3 / 7)


def test_summarize_per_language_and_total():
    rows = [
        {"lang": "c", "em": True, "em_raw": False, "es": 1.0, "crossfile": True},
        {"lang": "c", "em": False, "em_raw": False, "es": 0.5, "crossfile": True},
        {"lang": "typescript", "em": True, "em_raw": True, "es": 1.0, "crossfile": False},
    ]
    s = summarize(rows)
    assert s["by_lang"]["c"] == {"n": 2, "em": 0.5, "em_raw": 0.0, "es": 0.75}
    assert s["by_lang"]["typescript"] == {"n": 1, "em": 1.0, "em_raw": 1.0, "es": 1.0}
    assert s["total"] == {"n": 3, "em": pytest.approx(2 / 3), "em_raw": pytest.approx(1 / 3),
                          "es": pytest.approx(2.5 / 3)}
    assert s["crossfile_pass_rate"] == 0.5
    assert s["crossfile_pass_rate_raw"] == 0.0


def test_summarize_without_crossfile_rows():
    s = summarize([{"lang": "c", "em": True, "em_raw": True, "es": 1.0, "crossfile": False}])
    assert s["crossfile_pass_rate"] is None
    assert s["crossfile_pass_rate_raw"] is None

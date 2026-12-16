"""Scores for one FIM prediction, and the summary of a whole eval run."""


def _normalize(s: str) -> str:
    return "\n".join(line.rstrip() for line in s.split("\n")).rstrip()


def exact_match(pred: str, ref: str) -> bool:
    """True when pred and ref are equal after trailing whitespace is removed."""
    return _normalize(pred) == _normalize(ref)


def _levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def edit_sim(pred: str, ref: str) -> float:
    """1 - Levenshtein / max(len). Two empty strings give 1.0."""
    longest = max(len(pred), len(ref))
    if longest == 0:
        return 1.0
    return 1.0 - _levenshtein(pred, ref) / longest


def _mean(rows: list[dict]) -> dict:
    n = len(rows)
    return {"n": n,
            "em": sum(r["em"] for r in rows) / n,
            "em_raw": sum(r["em_raw"] for r in rows) / n,
            "es": sum(r["es"] for r in rows) / n}


def summarize(rows: list[dict]) -> dict:
    """Get EM and ES per language and in total, and the cross-file pass rate.

    Each row has "lang", "em" (bool), "em_raw" (bool), "es" (float) and
    "crossfile" (bool). "em" and "es" score the editor view. "em_raw" scores
    the raw model output. A cross-file case passes when "em" is true.
    When the rows have a "profile" that is not None, "by_profile" holds EM and
    ES per request profile (lbfim.vimreq.PROFILES).
    """
    by_lang = {}
    for lang in sorted({r["lang"] for r in rows}):
        by_lang[lang] = _mean([r for r in rows if r["lang"] == lang])
    cross = [r for r in rows if r["crossfile"]]

    def rate(key):
        return sum(r[key] for r in cross) / len(cross) if cross else None

    out = {
        "by_lang": by_lang,
        "total": _mean(rows),
        "crossfile_pass_rate": rate("em"),
        "crossfile_pass_rate_raw": rate("em_raw"),
    }
    profiles = sorted({r["profile"] for r in rows if r.get("profile") is not None})
    if profiles:
        out["by_profile"] = {p: _mean([r for r in rows if r.get("profile") == p]) for p in profiles}
    return out

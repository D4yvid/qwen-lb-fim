"""Make FIM samples from the repo store (lbfim.data.stack).

A sample is the token layout that llama.cpp builds for a llama.vim /infill
request (build_infill_tokens), then the middle tokens, then end-of-text.

Shards: {out}/{split}/{shard:05d}.npz with these arrays:
- tokens: int32, all samples joined.
- offsets: int64, n_samples + 1. Sample i is tokens[offsets[i]:offsets[i + 1]].
- n_prompt: int32, the prompt length of each sample. The middle starts there.
Each shard also has {shard:05d}.meta.jsonl with one JSON line for each sample.
"text" and "cursor" are the target file without the middle, and the cursor,
as lbfim.eval.editor.editor_view needs them. "profile" is the request profile
(lbfim.vimreq.PROFILES) of the sample.

Profiles (Task 20): train and heldout use the mix, 70% "long" (n_ctx 8192)
and 30% "short" (n_ctx 4096). heldout16k uses "eval16k" (n_ctx 16384) on the
held-out repos and goes to {out}/heldout16k.

Usage:
    uv run python -m lbfim.data.samples --split train --n <tokens> --seed S
    uv run python -m lbfim.data.samples --split heldout --n <samples> --seed S
    uv run python -m lbfim.data.samples --split heldout16k --n <samples> --profile eval16k --seed S
"""

import argparse
import json
import os
import re
import shutil
from collections import Counter, OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from lbfim.data.links import DEFAULT_NAME_PATTERN, NAME_PATTERNS, defined_names, file_lang, linked_files
from lbfim.eval.editor import vim_indent
from lbfim.infill import load_tokenizer
from lbfim.vimreq import get_profile, profile_tokens

LANGS = ("c", "typescript", "jsx", "vue", "html", "css")
# Fixed share of each language in a split (owner Ruling, 2026-12-16).
# Languages whose repos join the files of the same repo name from the other web
# stores (StoreIndex). C keeps its own files only.
WEB_LANGS = ("typescript", "jsx", "vue", "html", "css")
JOINED_CACHE = 32  # joined repos kept by StoreIndex, so a repo used again is not read again
LANG_SHARES = {"c": 0.40, "typescript": 0.30, "vue": 0.10, "html": 0.10, "jsx": 0.05, "css": 0.05}
CONTEXT_KINDS = ("chunks", "none", "files")
CONTEXT_WEIGHTS = (0.80, 0.10, 0.10)
SPAN_KINDS = ("line_rest", "lines", "block", "chars")
EMPTY_SHARE = 0.05
# A sample has at most n_ctx tokens of its profile. The train samples (8192 at most)
# fit lbfim.teacher.MAX_TOKENS.
MAX_MIDDLE_TOKENS = 127  # n_predict = 128, with end-of-text
LINKED_WEIGHT = 3  # cursor weight just before a name that a linked file defines
# Profile mix of train and heldout (owner decision 2026-12-16): "long" with LONG_SHARE, else "short".
PROFILE_MODES = ("mix", "short", "long", "eval16k")
LONG_SHARE = 0.70
CHUNK_LINES = (16, 32)
MAX_FILES = 5
MAX_LINES = 8
MAX_CHARS = 200
ATTEMPTS = 50
SHARD_SAMPLES = 256
MAX_FAILURES = 1000

_BLANK = re.compile(r"[ \t]*")
_BLOCK_END = re.compile(r"(?:\}|</)")  # C, TS and JSX braces, HTML and Vue closing tags


@dataclass
class Sample:
    tokens: np.ndarray  # int32: prompt, middle, end-of-text
    n_prompt: int
    middle: str
    lang: str
    span_kind: str  # line_rest, lines, block, chars or empty
    n_chunks: int  # items in input_extra (chunks or full files)
    context: str = "chunks"  # chunks, files or none
    n_linked: int = 0  # items in input_extra from linked files
    text: str = ""  # target file without the middle
    cursor: int = 0  # character offset of the middle in text
    profile: str = "short"  # request profile (lbfim.vimreq.PROFILES)

    def meta(self) -> dict:
        return {"middle": self.middle, "lang": self.lang, "span_kind": self.span_kind,
                "n_chunks": self.n_chunks, "context": self.context, "n_linked": self.n_linked,
                "text": self.text, "cursor": self.cursor, "profile": self.profile}


def _lead(s: str) -> int:
    return len(s) - len(s.lstrip(" \t"))


def _line_start(text: str, pos: int) -> int:
    return text.rfind("\n", 0, pos) + 1


def _line_end(text: str, pos: int) -> int:
    end = text.find("\n", pos)
    return len(text) if end == -1 else end


class RepoIndex:
    """One repo with caches for the links and the cursor weights of each file."""

    def __init__(self, repo: dict, other_files: list[dict] = ()):
        """other_files: files of the same repo from the stores of other languages.

        They can be linked files and context, but not targets.
        """
        self.name = repo["repo"]
        self.lang = repo["lang"]
        # Vim shows a CRLF file without the CR.
        own = [{"path": f["path"], "text": f["text"].replace("\r\n", "\n")} for f in repo["files"]]
        paths = {f["path"] for f in own}
        others = [{"path": f["path"], "text": f["text"].replace("\r\n", "\n")}
                  for f in other_files if f["path"] not in paths]
        self.files = own + others
        self.n_own = len(own)
        # A .d.ts file can be a linked file, but not a target.
        self.targets = [i for i, f in enumerate(own)
                        if f["text"].strip() and not f["path"].endswith(".d.ts")]
        self._linked: dict[int, list[int]] = {}
        self._hot: dict[int, np.ndarray] = {}
        self._defs: dict[int, set[str]] = {}

    def linked(self, i: int) -> list[int]:
        if i not in self._linked:
            pos = {f["path"]: j for j, f in enumerate(self.files)}
            self._linked[i] = [pos[f["path"]] for f in linked_files(self.lang, self.files[i], self.files)]
        return self._linked[i]

    def hot_positions(self, i: int) -> np.ndarray:
        """Positions in file i just before a name that a linked file defines."""
        if i not in self._hot:
            names = set()
            for j in self.linked(i):
                if j not in self._defs:
                    f = self.files[j]
                    self._defs[j] = defined_names(file_lang(f["path"]) or self.lang, f["text"])
                names |= self._defs[j]
            text = self.files[i]["text"]
            pattern = NAME_PATTERNS.get(self.lang, DEFAULT_NAME_PATTERN)
            hot = [m.start() for m in re.finditer(pattern, text) if m.group() in names] if names else []
            self._hot[i] = np.array(hot, dtype=np.int64)
        return self._hot[i]


_REPO_FIELD = re.compile(rb'^\{"repo": ("(?:[^"\\]|\\.)*")')


class StoreIndex:
    """Where each repo name is in the web stores of one split.

    The index keeps only (lang, shard path, byte offset) for each repo, so it
    is small. with_others reads the other-language files of one repo when that
    repo is sampled. The last JOINED_CACHE joined repos stay in memory.
    """

    def __init__(self, repo_dir: Path, split: str, langs=WEB_LANGS):
        self.where: dict[str, list[tuple[str, Path, int]]] = {}
        self._joined: OrderedDict[tuple[str, str], RepoIndex] = OrderedDict()
        for lang in langs:
            for path in sorted((Path(repo_dir) / lang / split).glob("*.jsonl")):
                with open(path, "rb") as fh:
                    offset = 0
                    for line in fh:
                        m = _REPO_FIELD.match(line)
                        if m:
                            self.where.setdefault(json.loads(m.group(1)), []).append((lang, path, offset))
                        offset += len(line)

    def other_files(self, name: str, lang: str) -> list[dict]:
        files = []
        for other, path, offset in self.where.get(name, []):
            if other == lang:
                continue
            with open(path, "rb") as fh:
                fh.seek(offset)
                files += json.loads(fh.readline())["files"]
        return files

    def with_others(self, repo: RepoIndex) -> RepoIndex:
        """repo with the files of the same repo name from the other stores.

        A C repo, or a repo without such files, is returned unchanged, with its caches.
        """
        if repo.lang not in WEB_LANGS:
            return repo
        key = (repo.lang, repo.name)
        if key in self._joined:
            self._joined.move_to_end(key)
            return self._joined[key]
        others = self.other_files(repo.name, repo.lang)
        joined = repo
        if others:
            own = {"repo": repo.name, "lang": repo.lang, "files": repo.files[:repo.n_own]}
            joined = RepoIndex(own, others)
        self._joined[key] = joined
        if len(self._joined) > JOINED_CACHE:
            self._joined.popitem(last=False)
        return joined


def _pick_cursor(rng, text: str, hot: np.ndarray) -> int:
    """Any position in text. Positions in hot have LINKED_WEIGHT, the others 1."""
    n = len(text) + 1
    u = int(rng.integers(0, n + (LINKED_WEIGHT - 1) * len(hot)))
    return u if u < n else int(hot[(u - n) // (LINKED_WEIGHT - 1)])


def _span(kind: str, text: str, c: int, rng) -> tuple[int, int] | None:
    """The middle (start, end) of one kind for cursor c, or None if the kind does not fit."""
    ls, le = _line_start(text, c), _line_end(text, c)
    if kind == "empty":
        # The cursor is at the end of a line with text. Nothing is to be added.
        return None if _BLANK.fullmatch(text[ls:le]) else (le, le)
    if kind == "line_rest":
        return (c, le) if c < le else None
    if kind == "lines":
        # Full lines from the start of the cursor line. The cursor line stays empty.
        end = ls
        for _ in range(int(rng.integers(1, MAX_LINES + 1))):
            nl = text.find("\n", end)
            if nl == -1:
                end = len(text)
                break
            end = nl + 1
        if end > ls and text[end - 1] == "\n":
            end -= 1  # the last new line stays, so the cursor line is empty
        return (ls, end) if text[ls:end].strip() else None
    if kind == "block":
        # The rest of the block, up to the line with the closing } or end.
        # That line stays in the suffix: the llama.cpp n_indent check stops there.
        line = text[ls:le]
        n = _lead(line)
        if not line.strip() or n == 0:
            return None
        end, pos = le, le + 1
        while pos <= len(text):
            ne = _line_end(text, pos)
            ln = text[pos:ne]
            if ln.strip():
                if _lead(ln) < n:
                    if not _BLOCK_END.match(ln.lstrip(" \t")):
                        return None
                    return (c, end) if end > c else None
                end = ne
            pos = ne + 1
        return None
    if kind == "chars":
        end = min(len(text), c + int(rng.integers(1, MAX_CHARS + 1)))
        return (c, end) if end > c else None
    raise ValueError(kind)


def _cursor_line(text: str, start: int, end: int) -> str:
    """The cursor line after the middle text[start:end] is removed."""
    return text[_line_start(text, start):start] + text[end:_line_end(text, end)]


def _fit_editor(text: str, start: int, end: int) -> tuple[int, int]:
    """Move the middle bounds to match what llama.vim and llama.cpp do.

    1. On a blank cursor line, llama.vim sends no text of that line. The middle
       then takes the full line, and the cursor goes to column 0.
    2. llama.cpp stops at a new line with less indent than the cursor line
       (n_indent). The middle stops before that line.
    """
    line = _cursor_line(text, start, end)
    if _BLANK.fullmatch(line) and line:
        start, end = _line_start(text, start), _line_end(text, end)
    n_indent = vim_indent(_cursor_line(text, start, end))
    if n_indent > 0:
        lines = text[start:end].split("\n")
        for i in range(1, len(lines)):
            last = i == len(lines) - 1
            if _lead(lines[i]) < n_indent and (lines[i].strip(" \t") or not last):
                end = start + len("\n".join(lines[:i]))
                break
    return start, end


def _cut_to_tokens(tok, middle: str) -> str:
    """The longest start of middle that has at most MAX_MIDDLE_TOKENS tokens."""
    ids = tok.encode(middle, add_special_tokens=False)
    if len(ids) <= MAX_MIDDLE_TOKENS:
        return middle
    n = MAX_MIDDLE_TOKENS
    while n > 0:
        head = tok.decode(ids[:n])
        if middle.startswith(head) and len(tok.encode(head, add_special_tokens=False)) <= MAX_MIDDLE_TOKENS:
            return head
        n -= 1
    return ""


def _middle_bounds(tok, kind: str, text: str, c: int, rng) -> tuple[int, int] | None:
    span = _span(kind, text, c, rng)
    if span is None:
        return None
    if kind == "empty":
        return span
    start, end = _fit_editor(text, *span)
    end = start + len(_cut_to_tokens(tok, text[start:end]))
    # A cut can make a new blank cursor line or a new indent stop. Such samples are not used.
    if end == start or _fit_editor(text, start, end) != (start, end):
        return None
    return start, end


def _chunk(rng, text: str) -> str:
    """A window of 16 to 32 lines, joined as llama.vim does."""
    lines = text.split("\n")
    if len(lines) > 1 and lines[-1] == "":
        lines.pop()
    n = int(rng.integers(CHUNK_LINES[0], CHUNK_LINES[1] + 1))
    s = int(rng.integers(0, len(lines) - n + 1)) if len(lines) > n else 0
    return "\n".join(lines[s:s + n]) + "\n"


def _context(rng, repo: RepoIndex, target: int, kind: str,
             max_chunks: int) -> tuple[list[tuple[str, str]], int]:
    """input_extra items and the number from linked files.

    Linked files are used first, then other files of the repo. Linked items go
    to the end, as in the llama.vim ring buffer, where the last used chunk is last.
    """
    if kind == "none":
        return [], 0
    linked = list(rng.permutation(repo.linked(target))) if repo.linked(target) else []
    rest = [j for j in range(len(repo.files)) if j != target and j not in set(linked)]
    rest = list(rng.permutation(rest)) if rest else []
    sources = [int(j) for j in linked + rest]
    if not sources:
        return [], 0
    linked_set = set(int(j) for j in linked)
    if kind == "chunks":
        picks = [sources[i % len(sources)] for i in range(int(rng.integers(1, max_chunks + 1)))]
        items = [(j, _chunk(rng, repo.files[j]["text"])) for j in picks]
    else:
        picks = sources[:int(rng.integers(1, MAX_FILES + 1))]
        items = [(j, repo.files[j]["text"]) for j in picks]
    ordered = [it for it in items if it[0] not in linked_set] + [it for it in items if it[0] in linked_set]
    n_linked = len(items) - sum(1 for it in items if it[0] not in linked_set)
    return [(repo.files[j]["path"], t) for j, t in ordered], n_linked


def draw_kinds(rng) -> tuple[str, str]:
    """A random (context kind, span kind) with the sample mix weights."""
    context = CONTEXT_KINDS[int(rng.choice(len(CONTEXT_KINDS), p=CONTEXT_WEIGHTS))]
    if rng.random() < EMPTY_SHARE:
        return context, "empty"
    return context, SPAN_KINDS[int(rng.integers(0, len(SPAN_KINDS)))]


def draw_profile(rng, mode: str) -> str:
    """The profile name of one sample. "mix" gives "long" with LONG_SHARE, else "short"."""
    if mode == "mix":
        return "long" if rng.random() < LONG_SHARE else "short"
    get_profile(mode)  # KeyError for an unknown name
    return mode


def make_sample(tok, fim, repo: RepoIndex, rng, kinds: tuple[str, str] | None = None,
                profile: str = "short") -> Sample | None:
    """One sample from repo with kinds = (context kind, span kind), or None.

    profile names the request shape and the token layout (lbfim.vimreq.PROFILES).
    A sample has at most n_ctx tokens of the profile.

    None means that the repo cannot make a sample of these kinds: no cursor
    fits after ATTEMPTS tries, or the context kind needs other files and the
    repo has only one file. To keep the mix, the caller tries the same kinds
    on another repo. Without kinds, make_sample draws them with draw_kinds.
    """
    context, kind = kinds if kinds is not None else draw_kinds(rng)
    prof = get_profile(profile)
    if not repo.targets or (context != "none" and len(repo.files) < 2):
        return None
    for _ in range(ATTEMPTS):
        target = repo.targets[int(rng.integers(0, len(repo.targets)))]
        text = repo.files[target]["text"]
        c = _pick_cursor(rng, text, repo.hot_positions(target))
        bounds = _middle_bounds(tok, kind, text, c, rng)
        if bounds is None:
            continue
        start, end = bounds
        middle = text[start:end]
        rest = text[:start] + text[end:]
        chunks, n_linked = _context(rng, repo, target, context, prof.max_chunks)
        prompt = profile_tokens(tok, fim, rest, start, chunks, prof)
        mid = tok.encode(middle, add_special_tokens=False)
        tokens = prompt + mid + [fim.eot]
        if len(mid) > MAX_MIDDLE_TOKENS or len(tokens) > prof.n_ctx:
            continue
        return Sample(np.array(tokens, dtype=np.int32), len(prompt), middle, repo.lang, kind,
                      len(chunks), context, n_linked, rest, start, prof.name)
    return None


class ShardWriter:
    """Write samples to {out_dir}/{shard:05d}.npz and .meta.jsonl. Each file is written atomically."""

    def __init__(self, out_dir, shard_samples: int = SHARD_SAMPLES):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.shard_samples = shard_samples
        self.shard = 0
        self._buf: list[Sample] = []

    def add(self, sample: Sample) -> None:
        self._buf.append(sample)
        if len(self._buf) >= self.shard_samples:
            self._flush()

    def close(self) -> None:
        if self._buf:
            self._flush()

    def _flush(self) -> None:
        lengths = [len(s.tokens) for s in self._buf]
        offsets = np.zeros(len(lengths) + 1, dtype=np.int64)
        offsets[1:] = np.cumsum(lengths)
        stem = f"{self.shard:05d}"
        tmp = self.out_dir / f"{stem}.tmp.npz"
        np.savez(tmp, tokens=np.concatenate([s.tokens for s in self._buf]).astype(np.int32),
                 offsets=offsets, n_prompt=np.array([s.n_prompt for s in self._buf], dtype=np.int32))
        os.replace(tmp, self.out_dir / f"{stem}.npz")
        tmp = self.out_dir / f"{stem}.meta.jsonl.tmp"
        tmp.write_text("".join(json.dumps(s.meta(), ensure_ascii=False) + "\n" for s in self._buf),
                       encoding="utf-8")
        os.replace(tmp, self.out_dir / f"{stem}.meta.jsonl")
        self.shard += 1
        self._buf = []


def language_budgets(total: int, langs=LANGS) -> dict[str, int]:
    """Split total over langs with the fixed LANG_SHARES.

    For a subset of the languages, the shares of the subset are scaled to sum to 1.
    The budgets sum to total. The rounding rest goes to the language with the largest share.
    """
    weight = sum(LANG_SHARES[lang] for lang in langs)
    budgets = {lang: round(total * LANG_SHARES[lang] / weight) for lang in langs}
    largest = max(langs, key=lambda lang: LANG_SHARES[lang])
    budgets[largest] += total - sum(budgets.values())
    return budgets


def repo_stream(repo_dir: Path, lang: str, split: str, rng):
    """RepoIndex objects of one language and split, in a random order, without end.

    One shard is in memory at a time. A language with one shard keeps it loaded.
    Raises ValueError when the shards of the language have no repos.
    """
    paths = sorted((repo_dir / lang / split).glob("*.jsonl"))
    loaded = (None, [])
    while paths:
        n_repos = 0
        for k in rng.permutation(len(paths)):
            if loaded[0] != paths[k]:
                with open(paths[k], encoding="utf-8") as fh:
                    loaded = (paths[k], [RepoIndex(json.loads(line)) for line in fh if line.strip()])
            repos = loaded[1]
            n_repos += len(repos)
            for i in rng.permutation(len(repos)):
                yield repos[i]
        if n_repos == 0:
            raise ValueError(f"No repos in the shards of {repo_dir / lang / split}")


def generate_split(tok, fim, repo_dir: Path, out_dir: Path, split: str, n: int, seed: int,
                   langs=LANGS, log=print, profile: str = "mix", out_name: str | None = None) -> dict:
    """Write the sample shards of one split. Return the stats.

    split names the repo split (train or heldout). n counts tokens for train and
    samples for heldout. Each language gets a budget from language_budgets.
    Small languages use their repos again. Every language in langs must have
    repos in the split. profile is a PROFILE_MODES item (see draw_profile).
    The shards go to a temporary directory first, which then replaces
    out_dir/out_name (default: out_dir/split).
    """
    out_name = out_name or split
    rng = np.random.default_rng(seed)
    missing = [lang for lang in langs
               if not any(p.stat().st_size for p in (repo_dir / lang / split).glob("*.jsonl"))]
    if missing:
        raise SystemExit(f"No repos for {', '.join(missing)} in {repo_dir}/<lang>/{split}. "
                         "Download these languages with lbfim.data.stack first.")
    budgets = language_budgets(n, langs)
    streams = {lang: repo_stream(repo_dir, lang, split, rng) for lang in budgets}
    stores = StoreIndex(repo_dir, split)  # links and context can use files of other languages
    final, tmp = out_dir / out_name, out_dir / f"{out_name}.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    writer = ShardWriter(tmp)
    done = dict.fromkeys(budgets, 0)
    stats = {lang: Counter() for lang in budgets}
    failures = Counter()
    profiles = Counter()
    pending = {}  # lang -> (kinds, profile) that no repo could make yet. They stay until a repo makes them.
    while True:
        open_langs = [lang for lang in budgets if done[lang] < budgets[lang]]
        if not open_langs:
            break
        lang = min(open_langs, key=lambda x: done[x] / budgets[x])
        kinds, prof = pending.pop(lang, None) or (draw_kinds(rng), draw_profile(rng, profile))
        sample = make_sample(tok, fim, stores.with_others(next(streams[lang])), rng, kinds, prof)
        if sample is None:
            pending[lang] = (kinds, prof)
            failures[lang] += 1
            if failures[lang] > MAX_FAILURES:
                raise RuntimeError(f"{lang}: {MAX_FAILURES} repos in a row gave no sample")
            continue
        failures[lang] = 0
        writer.add(sample)
        profiles[sample.profile] += 1
        done[lang] += len(sample.tokens) if split == "train" else 1
        st = stats[lang]
        st["samples"] += 1
        st["tokens"] += len(sample.tokens)
        st["middle_tokens"] += len(sample.tokens) - sample.n_prompt
        st[f"span_{sample.span_kind}"] += 1
        st[f"context_{sample.context}"] += 1
        st["linked"] += sample.n_linked > 0
        if sum(s["samples"] for s in stats.values()) % 1000 == 0 and log:
            log(f"{out_name}: {sum(s['samples'] for s in stats.values())} samples, {dict(done)}")
    writer.close()
    report = {"split": out_name, "repo_split": split, "n": n, "seed": seed, "profile": profile,
              "profiles": dict(profiles), "budgets": budgets,
              "langs": {lang: dict(c) for lang, c in stats.items()}, "shards": writer.shard}
    (tmp / "stats.json").write_text(json.dumps(report, indent=2) + "\n")
    shutil.rmtree(final, ignore_errors=True)
    tmp.rename(final)
    return report


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", required=True, choices=["train", "heldout", "heldout16k"],
                    help="heldout16k: held-out repos, written to <out>/heldout16k")
    ap.add_argument("--n", type=int, required=True, help="tokens for train, samples for heldout and heldout16k")
    ap.add_argument("--profile", choices=PROFILE_MODES, default="mix",
                    help="request profile: mix (70%% long, 30%% short) or one profile for all samples")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--repos", type=Path, default=Path("data/repos"))
    ap.add_argument("--out", type=Path, default=Path("data/samples"))
    args = ap.parse_args(argv)
    tok, fim = load_tokenizer()
    repo_split = "heldout" if args.split == "heldout16k" else args.split
    report = generate_split(tok, fim, args.repos, args.out, repo_split, args.n, args.seed,
                            profile=args.profile, out_name=args.split)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

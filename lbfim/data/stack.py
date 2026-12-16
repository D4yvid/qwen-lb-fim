"""Download The Stack v1 (dedup) for one language and write the repo store.

Repo store: data/repos/{lang}/{split}/{shard:04d}.jsonl
Each line: {"repo": str, "lang": str, "files": [{"path": str, "text": str}]}
"""

import argparse
import hashlib
import json
import os
import shutil
import sys
import traceback
from collections import OrderedDict
from collections.abc import Iterable, Iterator
from pathlib import Path

from lbfim.data.filters import keep_file

DATASET = "bigcode/the-stack-dedup"
# The Stack folder of each language key is data/<key>. File extensions:
# c (.c, .h), typescript (.ts, .tsx), jsx (.jsx), vue (.vue), html (.html, .htm), css (.css).
LANGS = ("c", "typescript", "jsx", "vue", "html", "css")
DEFAULT_MAX_REPOS = dict.fromkeys(LANGS)
# Share of repos to select by repo-name hash. The stream reads the full folder for each
# fraction, so a fraction sets the disk and memory use, not the download time.
# A repo selected at a small fraction is also selected at each larger fraction (same hash).
# Sample generation joins the stores of one repo name over the languages, so a linked
# language has a fraction at least as large as each language that links to it:
# css >= html, typescript >= vue and jsx. Then each selected html repo has its css
# files, and each selected vue or jsx repo has its ts files.
# The controller uses these values for the 2026-12-16 downloads.
DEFAULT_FRACTION = {
    # Measured in Task 4b: 0.08 gives 33,277 repos and 3.8 GB for a 40 percent budget.
    "c": 0.08,
    # Linked from vue and jsx, so at least their 0.15.
    "typescript": 0.15,
    # Folder of a few GB in fewer repos. 0.15 gives enough repos for a 5 percent budget.
    "jsx": 0.15,
    # Folder of a few GB. 0.15 gives enough repos for a 10 percent budget.
    "vue": 0.15,
    # Largest folder. The filters drop much minified and generated HTML.
    # 0.03 gives enough repos for a 10 percent budget.
    "html": 0.03,
    # Linked from html, so at least its 0.03.
    "css": 0.03,
}
SELECT_SALT = "lbfim-select:"  # different from is_heldout, so the two hashes are independent
SELECT_MODULUS = 1_000_000
MEMORY_BUDGET_BYTES = 2**30
SPILL_BUCKETS = 64
# Minimum kept files of a repo in one language store. C keeps 2 (its store is downloaded).
# Web stores keep 1: a site with 1 style.css or an app with 1 ts file is a linked file
# for the html, vue or jsx files of the same repo (lbfim.data.samples.StoreIndex).
MIN_FILES = {"c": 2}
WEB_MIN_FILES = 1
SHARD_SIZE = 1000
PENDING_BUDGET_BYTES = 2 * 2**30
LOGIN_MESSAGE = (
    f"Cannot read {DATASET}. Accept the terms at https://huggingface.co/datasets/{DATASET} "
    "and run `uvx hf auth login`."
)


def is_heldout(repo: str) -> bool:
    return int(hashlib.sha1(repo.encode()).hexdigest(), 16) % 50 == 0


def repo_hash(repo: str) -> int:
    return int(hashlib.sha1((SELECT_SALT + repo).encode()).hexdigest(), 16)


def is_selected(repo: str, fraction: float) -> bool:
    return repo_hash(repo) % SELECT_MODULUS < round(fraction * SELECT_MODULUS)


def select_rows(
    rows: Iterable[dict],
    lang: str,
    fraction: float,
    spill_dir: Path,
    memory_budget_bytes: int = MEMORY_BUDGET_BYTES,
    buckets: int = SPILL_BUCKETS,
    stats: dict | None = None,
) -> Iterator[dict]:
    """Keep every kept file of every selected repo. Yield repos with at least MIN_FILES kept files.

    A repo is selected when is_selected(repo, fraction) is True. The arrival order has no effect.
    The function reads the full stream. Files stay in memory until their text is more than
    `memory_budget_bytes`. Then all files in memory go to bucket files in `spill_dir`
    (bucket = repo hash % `buckets`), and memory is cleared. At the end, the function reads
    one bucket at a time and groups its files by repo. `spill_dir` is removed at the end.
    If `stats` is a dict, it gets `peak_memory_bytes` and `spills`.
    """
    if stats is None:
        stats = {}
    min_files = MIN_FILES.get(lang, WEB_MIN_FILES)
    stats["peak_memory_bytes"] = 0
    stats["spills"] = 0
    shutil.rmtree(spill_dir, ignore_errors=True)
    repos: dict[str, list[dict]] = {}
    held = 0
    handles: dict[int, object] = {}

    def spill() -> None:
        spill_dir.mkdir(parents=True, exist_ok=True)
        for name, files in repos.items():
            bucket = repo_hash(name) % buckets
            if bucket not in handles:
                handles[bucket] = open(spill_dir / f"{bucket:04d}.jsonl", "a", encoding="utf-8")
            handles[bucket].write(json.dumps({"repo": name, "files": files}, ensure_ascii=False) + "\n")
        repos.clear()
        stats["spills"] += 1

    try:
        for row in rows:
            name = row["max_stars_repo_name"]
            if not is_selected(name, fraction):
                continue
            content = row["content"]
            raw = content.encode("utf-8") if isinstance(content, str) else content
            path = row["max_stars_repo_path"]
            if not keep_file(path, raw):
                continue
            repos.setdefault(name, []).append({"path": path, "text": raw.decode("utf-8")})
            held += len(raw)
            stats["peak_memory_bytes"] = max(stats["peak_memory_bytes"], held)
            if held > memory_budget_bytes:
                spill()
                held = 0
        if not handles:
            for name, files in repos.items():
                if len(files) >= min_files:
                    yield {"repo": name, "lang": lang, "files": files}
            return
        spill()
        for handle in handles.values():
            handle.close()
        for bucket in sorted(handles):
            bucket_path = spill_dir / f"{bucket:04d}.jsonl"
            grouped: dict[str, list[dict]] = {}
            with open(bucket_path, encoding="utf-8") as handle:
                for line in handle:
                    part = json.loads(line)
                    grouped.setdefault(part["repo"], []).extend(part["files"])
            bucket_path.unlink()
            for name, files in grouped.items():
                if len(files) >= min_files:
                    yield {"repo": name, "lang": lang, "files": files}
            del grouped
    finally:
        for handle in handles.values():
            handle.close()
        shutil.rmtree(spill_dir, ignore_errors=True)


def group_rows(
    rows: Iterable[dict],
    lang: str,
    max_repos: int | None = None,
    pending_budget_bytes: int = PENDING_BUDGET_BYTES,
    stats: dict | None = None,
) -> Iterator[dict]:
    """Group Stack rows by repo. Yield repos that have at least 2 kept files.

    Rows of one repo may be far apart in the stream. A repo with one kept file is "pending".
    Pending files use at most `pending_budget_bytes` of text. When over budget, the oldest
    pending repos are dropped. If a dropped repo shows up again, it starts over.
    Repos with 2 or more files are kept. With `max_repos`, reading stops when that many
    repos have 2 kept files. Later files of those repos are not read.
    If `stats` is a dict, it gets `peak_pending_bytes`.
    """
    pending: OrderedDict[str, dict] = OrderedDict()
    pending_bytes = 0
    repos: dict[str, list[dict]] = {}
    if stats is not None:
        stats["peak_pending_bytes"] = 0
    for row in rows:
        content = row["content"]
        raw = content.encode("utf-8") if isinstance(content, str) else content
        path = row["max_stars_repo_path"]
        if not keep_file(path, raw):
            continue
        name = row["max_stars_repo_name"]
        entry = {"path": path, "text": raw.decode("utf-8")}
        if name in repos:
            repos[name].append(entry)
            continue
        if name in pending:
            first = pending.pop(name)
            pending_bytes -= len(first["text"].encode("utf-8"))
            repos[name] = [first, entry]
            if max_repos is not None and len(repos) >= max_repos:
                break
            continue
        pending[name] = entry
        pending_bytes += len(raw)
        while pending_bytes > pending_budget_bytes and pending:
            _, dropped = pending.popitem(last=False)
            pending_bytes -= len(dropped["text"].encode("utf-8"))
        if stats is not None:
            stats["peak_pending_bytes"] = max(stats["peak_pending_bytes"], pending_bytes)
    for name, files in repos.items():
        yield {"repo": name, "lang": lang, "files": files}


def write_repos(repos: Iterable[dict], out_dir: Path, lang: str, shard_size: int = SHARD_SIZE) -> dict:
    """Write repos to {out_dir}/{lang}/{split}/{shard:04d}.jsonl. Return repo counts per split.

    Shards go to a temporary directory first. The old language directory is replaced at the end.
    If `repos` raises, the old shards stay unchanged.
    """
    counts = {"train": 0, "heldout": 0}
    final_dir = out_dir / lang
    tmp_dir = out_dir / f"{lang}.tmp"
    old_dir = out_dir / f"{lang}.old"
    for stale in (tmp_dir, old_dir):
        shutil.rmtree(stale, ignore_errors=True)
    handles: dict[str, object] = {}
    try:
        for split in counts:
            (tmp_dir / split).mkdir(parents=True)
        for repo in repos:
            split = "heldout" if is_heldout(repo["repo"]) else "train"
            if counts[split] % shard_size == 0:
                if split in handles:
                    handles[split].close()
                shard = counts[split] // shard_size
                handles[split] = open(tmp_dir / split / f"{shard:04d}.jsonl", "w", encoding="utf-8")
            handles[split].write(json.dumps(repo, ensure_ascii=False) + "\n")
            counts[split] += 1
    except BaseException:
        for handle in handles.values():
            handle.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
    for handle in handles.values():
        handle.close()
    if final_dir.exists():
        final_dir.rename(old_dir)
    tmp_dir.rename(final_dir)
    shutil.rmtree(old_dir, ignore_errors=True)
    return counts


def require_login(get_token=None) -> None:
    if get_token is None:
        from huggingface_hub import get_token
    if not get_token():
        raise SystemExit(LOGIN_MESSAGE)


def stream_rows(lang: str) -> Iterator[dict]:
    from datasets import load_dataset

    try:
        yield from load_dataset(DATASET, data_dir=f"data/{lang}", split="train", streaming=True)
    except (FileNotFoundError, PermissionError) as error:
        raise SystemExit(f"{LOGIN_MESSAGE} ({type(error).__name__}: {error})") from error
    except Exception as error:
        status = getattr(getattr(error, "response", None), "status_code", None)
        if status in (401, 403) or type(error).__name__ in ("GatedRepoError", "RepositoryNotFoundError"):
            raise SystemExit(f"{LOGIN_MESSAGE} ({type(error).__name__})") from error
        raise


def local_rows(local_dir: Path, lang: str) -> Iterator[dict]:
    """Rows from parquet files of `hf download` in {local_dir}/data/{lang}/*.parquet."""
    from datasets import load_dataset

    folder = Path(local_dir) / "data" / lang
    files = sorted(str(p) for p in folder.glob("*.parquet"))
    if not files:
        raise SystemExit(f"No parquet files in {folder}. Download them with `hf download {DATASET} "
                         f'--repo-type dataset --include "data/{lang}/*" --local-dir {local_dir}`.')
    yield from load_dataset("parquet", data_files=files, split="train", streaming=True)


def run(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lang", required=True, choices=LANGS)
    limit = parser.add_mutually_exclusive_group()
    limit.add_argument("--max-repos", type=int, default=None, help="stop after this many repos (arrival order)")
    limit.add_argument(
        "--fraction",
        type=float,
        default=None,
        help="share of repos to select by repo-name hash, from 0 to 1 (default: %s)" % DEFAULT_FRACTION,
    )
    parser.add_argument("--out", type=Path, default=Path("data/repos"))
    parser.add_argument("--local", type=Path, default=None,
                        help="read {LOCAL}/data/{lang}/*.parquet (from hf download), not the Hub stream")
    args = parser.parse_args(argv)
    fraction = args.fraction
    if fraction is None and args.max_repos is None:
        fraction = DEFAULT_FRACTION[args.lang]
    if fraction is not None and not 0 < fraction <= 1:
        parser.error("--fraction must be more than 0 and at most 1")
    if args.local is not None:
        rows = local_rows(args.local, args.lang)  # local files need no Hub login
    else:
        require_login()
        rows = stream_rows(args.lang)
    if fraction is not None:
        repos = select_rows(rows, args.lang, fraction, args.out / f"{args.lang}.spill")
    else:
        max_repos = args.max_repos if args.max_repos is not None else DEFAULT_MAX_REPOS[args.lang]
        repos = group_rows(rows, args.lang, max_repos)
    try:
        counts = write_repos(repos, args.out, args.lang)
    finally:
        repos.close()  # removes the spill directory if write_repos failed
    print(f"{args.lang}: {counts}")
    return counts


def main(argv: list[str] | None = None) -> None:
    """Run the download, then end the process.

    The datasets streaming threads can keep the process alive after the work is done.
    os._exit stops them. Output is flushed first.
    """
    code = 0
    try:
        run(argv)
    except SystemExit as error:
        if isinstance(error.code, int) or error.code is None:
            code = error.code or 0
        else:
            print(error.code, file=sys.stderr)
            code = 1
    except KeyboardInterrupt:
        code = 130
    except BaseException:
        traceback.print_exc()
        code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


if __name__ == "__main__":
    main()

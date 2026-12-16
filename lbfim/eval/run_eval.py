"""Run a FIM model on an eval set and write EM and ES scores as JSON.

Usage:
    uv run python -m lbfim.eval.run_eval --model <path or hf id> \\
        --set <dir or shard> --out runs/<name>/eval.json

Each set kind has one loader. A loader gets the set path and the tokenizer,
and returns examples: dicts with "id", "lang", "tokens", "expected",
"crossfile", "text", "cursor" and "profile". The editor view needs "text" and
"cursor". To add a set kind, add a loader and a rule in set_kind().

Cross-file cases build their prompt with the "long" profile (n_ctx 8192) by
default. --profile sets another profile. Sample shards keep the prompt of
their own profile. The JSON has EM and ES per profile ("by_profile").

EM, ES and the cross-file pass rate score the editor view (lbfim.eval.editor).
"em_raw" scores the raw model output.
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from lbfim.eval.editor import editor_view
from lbfim.eval.generate import generate_pieces_batch, load_model
from lbfim.eval.metrics import edit_sim, exact_match, summarize
from lbfim.vimreq import PROFILES, profile_tokens

CASES_PROFILE = "long"
# Prompt tokens in one generation batch (rows x longest prompt). The CUDA value
# keeps the 4096-token batch of 32 rows from before Task 20. Longer prompts get
# fewer rows, so a 16k batch uses about the same KV cache memory.
CUDA_BATCH_TOKENS = 32 * 4096
OTHER_BATCH_TOKENS = 4 * 4096


def load_cases(path: Path, tok, fim, profile: str | None = None, **_) -> list[dict]:
    """Load a directory of hand-made cross-file case JSON files. profile default: CASES_PROFILE."""
    profile = profile or CASES_PROFILE
    examples = []
    for f in sorted(path.glob("*.json")):
        case = json.loads(f.read_text())
        chunks = [tuple(c) for c in case["chunks"]]
        examples.append({
            "id": case["id"],
            "lang": case["lang"],
            "profile": profile,
            "tokens": profile_tokens(tok, fim, case["text"], case["cursor"], chunks, profile),
            "expected": case["expected"],
            "crossfile": True,
            "text": case["text"],
            "cursor": case["cursor"],
        })
    return examples


def load_samples(path: Path, tok, fim, **_) -> list[dict]:
    """Load sample shards from lbfim.data.samples: one .npz file or a directory of them.

    The tokens are the stored prompt. The expected text is the stored middle.
    The profile is None for a shard from before Task 20.
    """
    shards = [path] if path.suffix == ".npz" else sorted(path.glob("*.npz"))
    examples = []
    for shard in shards:
        with np.load(shard) as z:
            tokens, offsets, n_prompt = z["tokens"], z["offsets"], z["n_prompt"]
        meta_path = shard.with_name(shard.name.removesuffix(".npz") + ".meta.jsonl")
        metas = [json.loads(line) for line in meta_path.read_text(encoding="utf-8").splitlines()]
        if len(metas) != len(n_prompt):
            raise ValueError(f"{meta_path} has {len(metas)} lines, {shard} has {len(n_prompt)} samples")
        for i, meta in enumerate(metas):
            lo = int(offsets[i])
            examples.append({
                "id": f"{shard.stem}/{i}",
                "lang": meta["lang"],
                "profile": meta.get("profile"),
                "tokens": tokens[lo:lo + int(n_prompt[i])].tolist(),
                "expected": meta["middle"],
                "crossfile": False,
                "text": meta["text"],
                "cursor": meta["cursor"],
            })
    return examples


LOADERS = {"cases": load_cases, "samples": load_samples}


def set_kind(path: Path) -> str:
    if path.suffix == ".npz" or (path.is_dir() and any(path.glob("*.npz"))):
        return "samples"
    if path.is_dir() and any(path.glob("*.json")):
        return "cases"
    raise ValueError(f"Unknown eval set kind: {path}")


def default_batch_size() -> int:
    """32 on a CUDA device. 4 on other devices, such as a Mac with the 8 GiB limit."""
    import mlx.core as mx

    return 32 if mx.cuda.is_available() else 4


def default_batch_tokens() -> int:
    """CUDA_BATCH_TOKENS on a CUDA device, else OTHER_BATCH_TOKENS."""
    import mlx.core as mx

    return CUDA_BATCH_TOKENS if mx.cuda.is_available() else OTHER_BATCH_TOKENS


def batches(lengths: list[int], batch_size: int, max_tokens: int | None = None) -> list[list[int]]:
    """Index batches in the order of length. Each batch has at most batch_size rows.

    With max_tokens, rows x longest length stays at max_tokens or less. A row that
    is longer than max_tokens goes in a batch of its own.
    """
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    out, cur = [], []
    for i in order:
        # The order is by length, so lengths[i] is the longest length of cur + [i].
        if cur and (len(cur) == batch_size or (max_tokens is not None and (len(cur) + 1) * lengths[i] > max_tokens)):
            out.append(cur)
            cur = []
        cur.append(i)
    if cur:
        out.append(cur)
    return out


def run_eval(model, tok, fim, examples: list[dict], batch_size: int = 1,
             max_batch_tokens: int | None = None) -> dict:
    """Generate for each example in batches and score the output.

    The batches hold examples of near length (sorted by prompt length) to
    limit the padding. max_batch_tokens limits rows x longest prompt (see batches).
    The rows keep the order of examples.
    """
    all_pieces = [None] * len(examples)
    for idx in batches([len(ex["tokens"]) for ex in examples], batch_size, max_batch_tokens):
        for i, pieces in zip(idx, generate_pieces_batch(model, tok, fim, [examples[i]["tokens"] for i in idx])):
            all_pieces[i] = pieces
    rows = []
    for ex, pieces in zip(examples, all_pieces):
        raw = b"".join(pieces).decode("utf-8", errors="replace")
        view = editor_view(pieces, ex["text"], ex["cursor"])
        rows.append({
            "id": ex["id"],
            "lang": ex["lang"],
            "crossfile": ex["crossfile"],
            "profile": ex.get("profile"),
            "em": exact_match(view, ex["expected"]),
            "em_raw": exact_match(raw, ex["expected"]),
            "es": edit_sim(view, ex["expected"]),
            "view": view,
            "pred": raw,
            "expected": ex["expected"],
        })
    return {**summarize(rows), "results": rows}


def main(argv=None):
    from lbfim.memlimits import apply_memory_limits

    apply_memory_limits()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, help="Local path or Hugging Face ID")
    ap.add_argument("--set", required=True, dest="eval_set",
                    help="Directory of case JSON files, or sample shards (.npz file or directory)")
    ap.add_argument("--out", required=True, help="Output JSON path")
    ap.add_argument("--batch-size", type=int, default=None,
                    help="Prompts in one generation batch (default: 32 on CUDA, 4 on other devices)")
    ap.add_argument("--batch-tokens", type=int, default=None,
                    help="Limit of rows x longest prompt in one batch "
                         f"(default: {CUDA_BATCH_TOKENS} on CUDA, {OTHER_BATCH_TOKENS} on other devices)")
    ap.add_argument("--profile", choices=sorted(PROFILES), default=None,
                    help=f"Request profile of cross-file cases (default: {CASES_PROFILE}). Samples keep their own.")
    args = ap.parse_args(argv)

    set_path = Path(args.eval_set)
    batch_size = default_batch_size() if args.batch_size is None else args.batch_size
    if batch_size < 1:
        raise ValueError(f"--batch-size must be 1 or more, not {batch_size}")
    batch_tokens = default_batch_tokens() if args.batch_tokens is None else args.batch_tokens
    model, tok, fim = load_model(args.model)
    examples = LOADERS[set_kind(set_path)](set_path, tok, fim, profile=args.profile)
    report = {"model": args.model, "set": str(set_path),
              **run_eval(model, tok, fim, examples, batch_size, batch_tokens)}

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n")
    os.replace(tmp, out)  # a kill during the write leaves no partial JSON at out

    for lang, s in report["by_lang"].items():
        print(f"{lang:8} n={s['n']:3}  EM={s['em']:.3f}  EM_raw={s['em_raw']:.3f}  ES={s['es']:.3f}")
    for name, s in report.get("by_profile", {}).items():
        print(f"{name:8} n={s['n']:3}  EM={s['em']:.3f}  EM_raw={s['em_raw']:.3f}  ES={s['es']:.3f}  (profile)")
    t = report["total"]
    print(f"{'total':8} n={t['n']:3}  EM={t['em']:.3f}  EM_raw={t['em_raw']:.3f}  ES={t['es']:.3f}")
    if report["crossfile_pass_rate"] is not None:
        print(f"cross-file pass rate: {report['crossfile_pass_rate']:.3f}"
              f" (raw {report['crossfile_pass_rate_raw']:.3f})")


if __name__ == "__main__":
    main()

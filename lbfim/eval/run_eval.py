"""Run a FIM model on an eval set and write EM and ES scores as JSON.

Usage:
    uv run python -m lbfim.eval.run_eval --model <path or hf id> \\
        --set <dir or shard> --out runs/<name>/eval.json

Each set kind has one loader. A loader gets the set path and the tokenizer,
and returns examples: dicts with "id", "lang", "tokens", "expected",
"crossfile", "text" and "cursor". The editor view needs "text" and "cursor".
To add a set kind, add a loader and a rule in set_kind().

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
from lbfim.infill import build_infill_tokens
from lbfim.vimreq import make_request


def load_cases(path: Path, tok, fim) -> list[dict]:
    """Load a directory of hand-made cross-file case JSON files."""
    examples = []
    for f in sorted(path.glob("*.json")):
        case = json.loads(f.read_text())
        req = make_request(case["text"], case["cursor"],
                           [tuple(c) for c in case["chunks"]])
        examples.append({
            "id": case["id"],
            "lang": case["lang"],
            "tokens": build_infill_tokens(tok, fim, req),
            "expected": case["expected"],
            "crossfile": True,
            "text": case["text"],
            "cursor": case["cursor"],
        })
    return examples


def load_samples(path: Path, tok, fim) -> list[dict]:
    """Load sample shards from lbfim.data.samples: one .npz file or a directory of them.

    The tokens are the stored prompt. The expected text is the stored middle.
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


def run_eval(model, tok, fim, examples: list[dict], batch_size: int = 1) -> dict:
    """Generate for each example in batches and score the output.

    The batches hold examples of near length (sorted by prompt length) to
    limit the padding. The rows keep the order of examples.
    """
    order = sorted(range(len(examples)), key=lambda i: len(examples[i]["tokens"]))
    all_pieces = [None] * len(examples)
    for lo in range(0, len(order), batch_size):
        idx = order[lo:lo + batch_size]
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
    args = ap.parse_args(argv)

    set_path = Path(args.eval_set)
    batch_size = default_batch_size() if args.batch_size is None else args.batch_size
    if batch_size < 1:
        raise ValueError(f"--batch-size must be 1 or more, not {batch_size}")
    model, tok, fim = load_model(args.model)
    examples = LOADERS[set_kind(set_path)](set_path, tok, fim)
    report = {"model": args.model, "set": str(set_path), **run_eval(model, tok, fim, examples, batch_size)}

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n")
    os.replace(tmp, out)  # a kill during the write leaves no partial JSON at out

    for lang, s in report["by_lang"].items():
        print(f"{lang:8} n={s['n']:3}  EM={s['em']:.3f}  EM_raw={s['em_raw']:.3f}  ES={s['es']:.3f}")
    t = report["total"]
    print(f"{'total':8} n={t['n']:3}  EM={t['em']:.3f}  EM_raw={t['em_raw']:.3f}  ES={t['es']:.3f}")
    if report["crossfile_pass_rate"] is not None:
        print(f"cross-file pass rate: {report['crossfile_pass_rate']:.3f}"
              f" (raw {report['crossfile_pass_rate_raw']:.3f})")


if __name__ == "__main__":
    main()

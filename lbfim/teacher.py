"""Stored top-k teacher logits.

The teacher runs once over the sample shards. For each token it stores the top-k
vocabulary ids and their logits. Training reads these files instead of running the teacher.
"""

import argparse
import os
from pathlib import Path

import mlx.core as mx
import numpy as np

from lbfim.memlimits import apply_memory_limits
from lbfim.train.pad import pad_id_for, pad_to_multiple

# The longest training sample: n_ctx of the "long" profile (lbfim.vimreq.PROFILES, Task 20).
MAX_TOKENS = 8192
CHUNK = 512


def topk_kl(student_logits, ids, t_logits):
    """KL(teacher || student) over the teacher top-k set. Returns one value per position.

    The teacher top-k logits are renormalized with a softmax. The student uses the
    log-softmax over the full vocabulary, gathered at `ids`.
    """
    student = student_logits.astype(mx.float32)
    teacher = t_logits.astype(mx.float32)
    log_s = student - mx.logsumexp(student, axis=-1, keepdims=True)
    log_s = mx.take_along_axis(log_s, ids.astype(mx.int32), axis=-1)
    log_t = teacher - mx.logsumexp(teacher, axis=-1, keepdims=True)
    return mx.sum(mx.exp(log_t) * (log_t - log_s), axis=-1)


def write_shard(path, ids, logits):
    """Write one teacher shard atomically: temp file first, then rename."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, ids=ids.astype(np.int32), logits=logits.astype(np.float16))
    os.replace(tmp, path)


class TeacherShard:
    """Reader for one teacher shard. `offsets` comes from the sample shard of the same index."""

    def __init__(self, path, offsets):
        with np.load(path) as z:
            self.ids = z["ids"]
            self.logits = z["logits"]
        self.offsets = np.asarray(offsets)
        if self.ids.shape[0] != int(self.offsets[-1]):
            raise ValueError(
                f"teacher shard {path} has {self.ids.shape[0]} rows, sample shard has {int(self.offsets[-1])} tokens"
            )

    @property
    def n_samples(self):
        return len(self.offsets) - 1

    def topk(self, sample_index):
        lo, hi = int(self.offsets[sample_index]), int(self.offsets[sample_index + 1])
        return self.ids[lo:hi], self.logits[lo:hi]


def _teacher_rows(model, tokens, k):
    if len(tokens) > MAX_TOKENS:
        raise ValueError(f"sample has {len(tokens)} tokens, the limit is {MAX_TOKENS}")
    # Pad the input to a multiple of 128 (lbfim.train.pad). Keep the real positions only.
    padded, n = pad_to_multiple(tokens, pad_id=pad_id_for(model))
    logits = model(mx.array(padded)[None])[0, :n]
    all_ids, all_top = [], []
    # Work on a chunk of positions at a time, so the full-vocabulary temporaries stay small.
    for lo in range(0, logits.shape[0], CHUNK):
        chunk = logits[lo : lo + CHUNK]
        ids = mx.argpartition(-chunk, k - 1, axis=-1)[:, :k]
        top = mx.take_along_axis(chunk, ids, axis=-1)
        order = mx.argsort(-top, axis=-1)
        ids = mx.take_along_axis(ids, order, axis=-1)
        top = mx.take_along_axis(top, order, axis=-1)
        mx.eval(ids, top)
        all_ids.append(np.array(ids).astype(np.int32))
        all_top.append(np.array(top.astype(mx.float16)))
    return np.concatenate(all_ids), np.concatenate(all_top)


def run_split(model, data_dir, split, k, log=None, teacher_dir=None):
    """Write teacher shards for every sample shard of `split`. Skips shards with an output file.

    The shards go to <teacher_dir>/<split>. When teacher_dir is None, they go to
    <data_dir>/teacher/<split>. Returns the list of output paths written in this run.
    """
    data_dir = Path(data_dir)
    out_dir = (Path(teacher_dir) if teacher_dir is not None else data_dir / "teacher") / split
    written = []
    for sample_path in sorted((data_dir / "samples" / split).glob("*.npz")):
        out = out_dir / sample_path.name
        if out.exists():
            continue
        with np.load(sample_path) as z:
            tokens, offsets = z["tokens"], z["offsets"]
        ids = np.empty((len(tokens), k), dtype=np.int32)
        logits = np.empty((len(tokens), k), dtype=np.float16)
        for lo, hi in zip(offsets[:-1], offsets[1:]):
            ids[lo:hi], logits[lo:hi] = _teacher_rows(model, tokens[lo:hi], k)
        write_shard(out, ids, logits)
        written.append(out)
        if log:
            log(f"wrote {out}")
        mx.clear_cache()
    return written


def build_parser():
    p = argparse.ArgumentParser(description="Store top-k teacher logits for the sample shards.")
    p.add_argument("--teacher", required=True, help="path or Hugging Face id of the teacher model")
    p.add_argument("--split", required=True)
    p.add_argument("--k", type=int, default=32)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--teacher-dir", default=None,
                   help="output folder of the teacher shards. Default: <data-dir>/teacher (data/teacher)")
    return p


def main():
    apply_memory_limits()
    from mlx_lm.utils import load

    args = build_parser().parse_args()
    model, _ = load(args.teacher)
    model.set_dtype(mx.float16)
    model.eval()
    run_split(model, args.data_dir, args.split, args.k, log=print, teacher_dir=args.teacher_dir)


if __name__ == "__main__":
    main()

"""Peak memory and speed of end-to-end training at sequence --seq (default 8192), on the real model.

The sample is the longest training sample, filled to --seq tokens with the
start of the second longest one (tokens and stored teacher rows). The script
runs --micro micro-steps with gradient accumulation and one optimizer update,
as train_e2e does, and prints mx.get_peak_memory() and tok/s.

Usage:
    uv run python scripts/e2e_memory.py --from runs/smoke [--seq 8192] [--dtype float32] [--chunk 512] [--l2l]
"""

import argparse
import time

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_map
from mlx_lm.utils import load

from lbfim.convert import convert_model, freeze_non_littlebit
from lbfim.infill import MODEL_ID
from lbfim.memlimits import apply_memory_limits
from lbfim.teacher import TeacherShard
from lbfim.train import e2e
from lbfim.train.checkpoint import load_latest

SEQ = 8192  # the longest training sample (lbfim.teacher.MAX_TOKENS). --seq sets it.
GB = 2**30


def _sample(stream, i):
    shard = int(np.searchsorted(stream.samples.starts, i, side="right")) - 1
    path = stream.samples.paths[shard]
    with np.load(path) as z:
        offsets = z["offsets"]
    ids, logits = TeacherShard(stream.teacher_dir / path.name, offsets).topk(i - int(stream.samples.starts[shard]))
    return stream.samples[i], ids, logits


def long_sample(stream, seq=SEQ):
    """(tokens, ids, logits) of exactly seq positions from the two longest samples."""
    order = sorted(range(len(stream)), key=lambda i: len(stream.samples[i]))
    a, b = _sample(stream, order[-1]), _sample(stream, order[-2])
    n = seq - len(a[0])
    return tuple(np.concatenate([x, y[:n]]) for x, y in zip(a, b))


def main():
    apply_memory_limits()
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--from", dest="run", required=True, help="run folder with a finished block-wise run")
    p.add_argument("--eff-bit", type=float, default=1.0)
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    p.add_argument("--chunk", type=int, default=e2e.CHUNK)
    p.add_argument("--micro", type=int, default=3, help="micro-steps before the optimizer update")
    p.add_argument("--l2l", action="store_true")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--seq", type=int, default=SEQ, help="sequence length of the measured sample")
    args = p.parse_args()
    dtype = getattr(mx, args.dtype)
    e2e.CHUNK = args.chunk

    tokens, ids, logits = long_sample(e2e.DistillStream(args.data_dir, "train"), args.seq)
    assert len(tokens) == args.seq
    student, _ = load(MODEL_ID)
    student.set_dtype(mx.float32)
    convert_model(student, args.eff_bit, init=False)
    freeze_non_littlebit(student)
    optimizer = optim.AdamW(learning_rate=e2e.LR)
    if load_latest(f"{args.run}/e2e", student, optimizer) is None:
        e2e.load_blockwise(student, f"{args.run}/checkpoints")
    teacher = None
    if args.l2l:
        teacher, _ = load(MODEL_ID)
        teacher.set_dtype(mx.float16)
        teacher.eval()
    mx.eval(student.parameters(), optimizer.state)
    mx.clear_cache()
    mx.reset_peak_memory()

    grad_sum = None
    tic = time.monotonic()
    for k in range(args.micro):
        target = e2e.teacher_hidden(teacher, tokens) if teacher is not None else None
        with e2e.compute_dtype(student, dtype):
            loss, grads = e2e.loss_and_grads(student, tokens, ids, logits, target, dtype)
            grad_sum = grads if grad_sum is None else tree_map(mx.add, grad_sum, grads)
            del grads
            mx.eval(loss, grad_sum)
        print(f"micro {k} loss {loss.item():.5g} peak {mx.get_peak_memory() / GB:.2f} GB", flush=True)
    optimizer.update(student, tree_map(lambda g: g / args.micro, grad_sum))
    del grad_sum
    mx.eval(student.trainable_parameters(), optimizer.state)
    speed = args.micro * args.seq / (time.monotonic() - tic)
    print(f"dtype {args.dtype} chunk {args.chunk} l2l {args.l2l}: peak {mx.get_peak_memory() / GB:.2f} GB, {speed:.0f} tok/s")


if __name__ == "__main__":
    main()

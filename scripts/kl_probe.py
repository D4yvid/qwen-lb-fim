"""Mean top-k KL of a student on fixed samples, no training.

Usage:
    uv run python scripts/kl_probe.py --run runs/<name> --eff-bit 4.0 --weights blockwise|final|dense [--n 8]

The weights are the last block-wise checkpoint, runs/<name>/final, or the dense
base model (dense: the KL must be near 0, so it checks the data and the loss). The
samples are the same for each call, so the start and end KL of an end-to-end
run compare.
"""

import argparse

import mlx.core as mx

from lbfim.convert import convert_model
from lbfim.infill import MODEL_ID
from lbfim.memlimits import apply_memory_limits
from lbfim.train.e2e import COMPUTE_DTYPE, DistillStream, compute_dtype, e2e_loss, load_blockwise, load_final


def main():
    apply_memory_limits()
    from mlx_lm.utils import load

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", required=True)
    p.add_argument("--eff-bit", type=float, required=True)
    p.add_argument("--weights", choices=["blockwise", "final", "dense"], required=True)
    p.add_argument("--n", type=int, default=8, help="number of samples")
    p.add_argument("--data-dir", default="data")
    args = p.parse_args()

    if args.weights == "dense":
        model, _ = load(MODEL_ID)
        model.set_dtype(mx.float32)
    elif args.weights == "final":
        model, _ = load_final(args.run)
    else:
        model, _ = load(MODEL_ID)
        model.set_dtype(mx.float32)
        convert_model(model, args.eff_bit, init=False)
        load_blockwise(model, f"{args.run}/checkpoints")
    model.eval()
    stream = DistillStream(args.data_dir, "train")
    total = 0.0
    for pos in range(args.n):
        tokens, ids, t_logits = stream.sample(pos, 123)
        with compute_dtype(model, COMPUTE_DTYPE):
            loss = e2e_loss(model, tokens, ids, t_logits, dtype=COMPUTE_DTYPE)
            mx.eval(loss)
        total += loss.item()
    print(f"kl {total / args.n:.5g} over {args.n} samples, weights {args.weights}, run {args.run}")


if __name__ == "__main__":
    main()

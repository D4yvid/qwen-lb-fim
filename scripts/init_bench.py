"""Time LittleBitLinear.from_dense for two linears of Qwen2.5-Coder-0.5B layer 0.

Usage: uv run python scripts/init_bench.py [--eff-bit 2.0] [--model Qwen/Qwen2.5-Coder-0.5B]
"""

import argparse
import glob
import time
from pathlib import Path

import mlx.core as mx
from huggingface_hub import snapshot_download

import lbfim.littlebit as lb

NAMES = ("mlp.down_proj", "self_attn.q_proj")


def load_weights(model_id, names):
    path = Path(snapshot_download(model_id, allow_patterns=["*.safetensors"]))
    weights = {}
    for f in sorted(glob.glob(str(path / "*.safetensors"))):
        weights.update(mx.load(f))
    return {n: weights[f"model.layers.0.{n}.weight"].astype(mx.float32) for n in names}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-0.5B")
    ap.add_argument("--eff-bit", type=float, default=2.0)
    args = ap.parse_args()
    weights = load_weights(args.model, NAMES)
    mx.eval(list(weights.values()))
    print(f"device {mx.default_device()}", flush=True)
    for name, w in weights.items():
        lb.reset_itq_fallbacks()
        start = time.perf_counter()
        layer = lb.LittleBitLinear.from_dense(w, None, args.eff_bit)
        mx.eval(layer.parameters())
        secs = time.perf_counter() - start
        print(
            f"{name} {tuple(w.shape)} eff_bit {args.eff_bit}: {secs:.2f} s, "
            f"itq fallbacks {lb.itq_fallbacks()}",
            flush=True,
        )


if __name__ == "__main__":
    main()

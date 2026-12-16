"""Export a finished run to the .lbf file for the Swift runner.

The layout is in docs/lbf-format.md. The exporter reads runs/<name>/final
(model.safetensors and config.json from write_final). It packs the sign factors
as binary_packer.py of the LittleBit reference does, and casts the other
tensors to fp16.
"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import mlx.core as mx
import numpy as np

from lbfim.infill import load_tokenizer

MAGIC = b"LBFIM\x00\x00\x01"
ALIGN = 256
PACKED = ("U", "V", "U_R", "V_R")
EMBED_BITS = 4
EMBED_GROUP = 64
CONFIG_ARGS = (
    "hidden_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
    "intermediate_size",
    "rope_theta",
    "rope_traditional",
    "rope_scaling",
    "rms_norm_eps",
    "vocab_size",
    "max_position_embeddings",
    "tie_word_embeddings",
)


def pack_signs(x):
    """Pack the signs of a (rows, cols) array into (rows, ceil(cols / 32)) uint32 words.

    Bit 1 means a negative value (-1). Bit 0 means +1. The first column is bit 0 of word 0.
    Padding bits are 0.
    """
    rows, cols = x.shape
    words = (cols + 31) // 32
    bits = np.zeros((rows, words * 32), dtype=np.uint8)
    bits[:, :cols] = x < 0
    packed = np.packbits(bits, axis=1, bitorder="little")
    return np.ascontiguousarray(packed).view("<u4")


def _align(n):
    return (n + ALIGN - 1) // ALIGN * ALIGN


def _convert(name, value):
    """Return (array, dtype name, extra header fields) for one tensor of the final folder."""
    leaf = name.rsplit(".", 1)[-1]
    arr = np.array(value)
    if leaf in PACKED:
        return pack_signs(arr), "u32", {"cols": int(arr.shape[1])}
    if ".embed_tokens." in name and leaf == "weight":
        if arr.dtype != np.uint32:
            raise ValueError(f"{name} is not a packed 4-bit embedding")
        return np.ascontiguousarray(arr), "u32", {}
    arr = np.ascontiguousarray(arr.reshape(-1) if arr.ndim == 2 and arr.shape[0] == 1 else arr)
    return arr.astype("<f2"), "f16", {}


def _config(final, cfg):
    _, fim = load_tokenizer()
    args = cfg["model_args"]
    if not args.get("tie_word_embeddings", True):
        raise NotImplementedError("the exporter supports tied embeddings only")
    model_args = {k: args[k] for k in CONFIG_ARGS if k in args}
    model_args["head_dim"] = args["hidden_size"] // args["num_attention_heads"]
    return {
        "format_version": 1,
        "model_args": model_args,
        "eff_bit": cfg["eff_bit"],
        "split_dims": cfg["split_dims"],
        "embedding": {"bits": EMBED_BITS, "group_size": EMBED_GROUP},
        "fim_tokens": asdict(fim),
        "git_commit": cfg.get("git_commit"),
    }


def export(run_dir: Path, out: Path) -> None:
    """Write run_dir/final (or run_dir, when it is the final folder) to the file out."""
    run_dir = Path(run_dir)
    final = run_dir / "final" if (run_dir / "final" / "config.json").exists() else run_dir
    cfg = json.loads((final / "config.json").read_text())
    weights = mx.load(str(final / "model.safetensors"))

    arrays = {}
    meta = {}
    for name in sorted(weights):
        arr, dtype, extra = _convert(name, weights[name])
        arrays[name] = arr
        meta[name] = {"dtype": dtype, "shape": list(arr.shape), "nbytes": int(arr.nbytes), **extra}
    del weights

    config = _config(final, cfg)
    base = ALIGN
    while True:
        offset = base
        tensors = {}
        for name, m in meta.items():
            tensors[name] = {**m, "offset": offset}
            offset = _align(offset + m["nbytes"])
        header = json.dumps({"config": config, "tensors": tensors}).encode()
        if 16 + len(header) <= base:
            break
        base += ALIGN
    header = header.ljust(base - 16, b" ")

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(MAGIC)
        f.write(len(header).to_bytes(8, "little"))
        f.write(header)
        for name, arr in arrays.items():
            f.seek(tensors[name]["offset"])
            f.write(arr.tobytes())
        f.truncate(offset)
    tmp.replace(out)


def main(argv=None):
    p = argparse.ArgumentParser(description="Export runs/<name>/final to a .lbf file.")
    p.add_argument("run", type=Path, help="run folder, runs/<name>")
    p.add_argument("out", type=Path, help="output file, for example runs/final/model.lbf")
    args = p.parse_args(argv)
    export(args.run, args.out)
    mb = args.out.stat().st_size / 1e6
    print(f"wrote {args.out}: {mb:.1f} MB")


if __name__ == "__main__":
    main()

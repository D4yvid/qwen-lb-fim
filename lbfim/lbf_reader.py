"""Read a .lbf file with np.memmap. The layout is in docs/lbf-format.md."""

import json
from pathlib import Path

import numpy as np

MAGIC = b"LBFIM\x00\x00\x01"
DTYPES = {"u32": "<u4", "f16": "<f2", "u8": "u1"}


def read_lbf(path: Path) -> tuple[dict, dict[str, np.ndarray]]:
    """Return (config, tensors). Each tensor is a read-only np.memmap view of the file."""
    path = Path(path)
    with open(path, "rb") as f:
        if f.read(8) != MAGIC:
            raise ValueError(f"{path} is not an LBF file")
        length = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(length))
    tensors = {}
    for name, m in header["tensors"].items():
        tensors[name] = np.memmap(
            path, dtype=DTYPES[m["dtype"]], mode="r", offset=m["offset"], shape=tuple(m["shape"])
        )
    return header["config"], tensors


def unpack_signs(packed, cols):
    """Unpack (rows, words) uint32 words to a (rows, cols) float32 array of -1 and +1."""
    packed = np.ascontiguousarray(packed, dtype="<u4")
    bits = np.unpackbits(packed.view(np.uint8), axis=1, bitorder="little")[:, :cols]
    return 1.0 - 2.0 * bits.astype(np.float32)


def dequantize_embedding(weight, scales, biases, group_size=64, bits=4):
    """Dequantize the MLX packed embedding to a (rows, cols) float32 array."""
    per_word = 32 // bits
    w = np.ascontiguousarray(weight, dtype="<u4")
    shifts = np.arange(per_word, dtype=np.uint32) * bits
    q = (w[:, :, None] >> shifts) & ((1 << bits) - 1)
    q = q.reshape(w.shape[0], -1).astype(np.float32)
    s = np.repeat(np.asarray(scales, dtype=np.float32), group_size, axis=1)
    b = np.repeat(np.asarray(biases, dtype=np.float32), group_size, axis=1)
    return q * s + b

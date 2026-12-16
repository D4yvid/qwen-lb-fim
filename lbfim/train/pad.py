"""Pad a training sequence to a multiple of PAD_MULTIPLE (Task 21).

MLX CUDA uses its memory-efficient attention only when the sequence length is
a multiple of 128. Other lengths take a fallback path that makes the full score
matrix: 0.5B, RTX 5090, 4096 tokens use 13.1 GB, 4104 tokens use 28.5 GB.
The padding goes at the end. In a causal model, end padding does not change
the outputs at the real positions. The callers use the real positions only.
"""

import numpy as np

PAD_MULTIPLE = 128
# <|endoftext|> in the Qwen2.5-Coder tokenizer.
EOT_ID = 151643


def pad_id_for(model):
    """EOT_ID when the model vocabulary has it, else 0 (the tiny test models)."""
    return EOT_ID if EOT_ID < model.args.vocab_size else 0


def pad_to_multiple(tokens, multiple=None, pad_id=EOT_ID):
    """(padded_tokens, n_real). The length of padded_tokens is a multiple of `multiple`.

    multiple None means PAD_MULTIPLE. The pad tokens go after the real tokens.
    """
    multiple = PAD_MULTIPLE if multiple is None else multiple
    tokens = np.asarray(tokens)
    n = len(tokens)
    n_pad = -n % multiple
    if n_pad == 0:
        return tokens, n
    return np.concatenate([tokens, np.full(n_pad, pad_id, dtype=tokens.dtype)]), n

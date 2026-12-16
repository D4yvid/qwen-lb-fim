"""Block-wise training (stage 2).

Each student block learns to copy the output of the same teacher block. The
input to student block i is the teacher hidden state into block i (not the
student's), so the blocks train independently. Only the LittleBit layers of
the current block are trainable.
"""

import argparse
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx_lm.models.base import create_attention_mask

from lbfim.convert import convert_model
from lbfim.littlebit import LittleBitLinear
from lbfim.memlimits import apply_memory_limits
from lbfim.train.pad import pad_id_for, pad_to_multiple
from lbfim.train.checkpoint import latest_checkpoint, load_latest, save_checkpoint

LR = 4e-5
WARMUP = 0.02
# A Metal error stops the run and loses the steps after the last checkpoint.
SAVE_EVERY_S = 10 * 60
LOG_EVERY = 10


class SampleStream:
    """The samples of one split, in shard order. Index p gives sample p modulo the sample count."""

    def __init__(self, data_dir, split):
        self.paths = sorted((Path(data_dir) / "samples" / split).glob("*.npz"))
        counts = []
        for path in self.paths:
            with np.load(path) as z:
                counts.append(len(z["offsets"]) - 1)
        self.starts = np.cumsum([0, *counts])
        if len(self) == 0:
            raise FileNotFoundError(f"no samples in {Path(data_dir) / 'samples' / split}")
        self._shard = None
        self._data = None

    def __len__(self):
        return int(self.starts[-1])

    def __getitem__(self, pos):
        pos = int(pos) % len(self)
        shard = int(np.searchsorted(self.starts, pos, side="right")) - 1
        if shard != self._shard:
            with np.load(self.paths[shard]) as z:
                self._data = (z["tokens"], z["offsets"])
            self._shard = shard
        tokens, offsets = self._data
        i = pos - int(self.starts[shard])
        return tokens[offsets[i] : offsets[i + 1]]


def teacher_block_io(teacher, tokens, block):
    """Teacher hidden state into `block` and out of it, for one sample of L tokens.

    The input is padded at the end to P tokens, a multiple of 128
    (lbfim.train.pad). The hidden state into the block has shape (1, P, hidden).
    The block output has the real positions only: shape (1, L, hidden).
    """
    padded, n = pad_to_multiple(np.asarray(tokens), pad_id=pad_id_for(teacher))
    h = teacher.model.embed_tokens(mx.array(padded)[None])
    mask = create_attention_mask(h, None)
    for layer in teacher.model.layers[:block]:
        h = layer(h, mask)
    return h, teacher.model.layers[block](h, mask)[:, :n]


def block_mse(student, block, h_in, target):
    """MSE between the student block output (for the teacher input h_in) and the teacher block output.

    h_in can have more positions than target (end padding). The MSE uses the
    first target.shape[1] positions only.
    """
    out = student.model.layers[block](h_in, create_attention_mask(h_in, None))[:, : target.shape[1]]
    return mx.mean(mx.square(out.astype(mx.float32) - target.astype(mx.float32)))


def _set_trainable_block(student, block):
    student.freeze()
    for _, module in student.model.layers[block].named_modules():
        if isinstance(module, LittleBitLinear):
            module.unfreeze(recurse=False)


def train_blockwise(
    student, teacher, stream, ckpt_dir, tokens_per_block, lr=LR, save_every_s=SAVE_EVERY_S, max_steps=None, log=print
):
    """Train the student blocks in order, each on `tokens_per_block` tokens. Return the final state.

    The run continues from the latest checkpoint in ckpt_dir. It saves a
    checkpoint each `save_every_s` seconds, at the end of each block, and when
    it stops after `max_steps` steps (None: no step limit).
    """
    n_blocks = len(student.model.layers)
    optimizer = optim.AdamW(learning_rate=lr)
    state = load_latest(ckpt_dir, student, optimizer)
    if state is None:
        state = {"step": 0, "stage": "blockwise", "block": 0, "block_tokens": 0, "data_pos": 0}
    saved_step = state["step"]
    last_save = time.monotonic()
    steps_run = 0
    warmup_tokens = WARMUP * tokens_per_block

    def save():
        nonlocal saved_step, last_save
        if state["step"] != saved_step:
            save_checkpoint(ckpt_dir, student, optimizer, state)
            saved_step = state["step"]
        last_save = time.monotonic()

    while state["block"] < n_blocks:
        block = state["block"]
        _set_trainable_block(student, block)
        loss_and_grad = nn.value_and_grad(student, lambda h, t: block_mse(student, block, h, t))
        tic, tokens_seen = time.monotonic(), 0
        while state["block_tokens"] < tokens_per_block:
            if max_steps is not None and steps_run >= max_steps:
                save()
                return state
            tokens = stream[state["data_pos"]]
            h_in, target = teacher_block_io(teacher, tokens, block)
            optimizer.learning_rate = lr * min(1.0, (state["block_tokens"] + len(tokens)) / warmup_tokens)
            loss, grads = loss_and_grad(h_in, target)
            optimizer.update(student, grads)
            mx.eval(loss, student.trainable_parameters(), optimizer.state)
            state["step"] += 1
            state["block_tokens"] += len(tokens)
            state["data_pos"] += 1
            steps_run += 1
            tokens_seen += len(tokens)
            if log and state["step"] % LOG_EVERY == 0:
                speed = tokens_seen / (time.monotonic() - tic)
                peak = mx.get_peak_memory() / 2**30
                log(
                    f"step {state['step']} block {block} tokens {state['block_tokens']}/{tokens_per_block} "
                    f"mse {loss.item():.5g} tok/s {speed:.0f} peak {peak:.2f} GB"
                )
            # The end-of-block save below covers the last step of the block.
            done = state["block_tokens"] >= tokens_per_block
            if not done and time.monotonic() - last_save >= save_every_s:
                save()
        state["block"] = block + 1
        state["block_tokens"] = 0
        optimizer = optim.AdamW(learning_rate=lr)
        save()
        if log:
            log(f"block {block} done at step {state['step']}")
        mx.clear_cache()
    return state


def main():
    apply_memory_limits()
    from mlx_lm.utils import load

    p = argparse.ArgumentParser(description="Block-wise LittleBit training (stage 2).")
    p.add_argument("--teacher", required=True, help="path or Hugging Face id of the dense model")
    p.add_argument("--eff-bit", type=float, required=True)
    p.add_argument("--run", required=True, help="run folder, for example runs/<name>")
    p.add_argument("--tokens-per-block", type=int, required=True)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--split", default="train")
    args = p.parse_args()

    ckpt_dir = Path(args.run) / "checkpoints"
    stream = SampleStream(args.data_dir, args.split)
    teacher, _ = load(args.teacher)
    teacher.set_dtype(mx.float16)
    student, _ = load(args.teacher)
    student.set_dtype(mx.float32)
    # A checkpoint supplies all student weights, so skip the slow SVD initialization.
    convert_model(student, args.eff_bit, init=latest_checkpoint(ckpt_dir) is None)
    state = train_blockwise(student, teacher, stream, ckpt_dir, args.tokens_per_block)
    print(f"done: {state}")


if __name__ == "__main__":
    main()

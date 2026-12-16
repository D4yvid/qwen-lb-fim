"""Fine-tune the teacher on FIM samples (Task 6b).

The base model is weak at cross-file completion and often does not stop. This
stage trains the dense model with cross-entropy on the middle and end-of-text
tokens only (the positions from n_prompt). The prompt tokens give no loss.

Memory: the weights stay bf16, and the tied embedding (also the head) is
frozen. AdamW keeps its state (m and v) in float32. A bf16 weight cannot hold
an update of lr 1e-5 (its step is near 2**-8 of the value), so the optimizer
computes the new weight in float32 and rounds it to bf16 stochastically. The
rounding is correct on average, thus small updates are not lost. Each block is
checkpointed (mx.checkpoint), and the head runs on the middle positions only.
The gradient sum over the accum samples is float32 by default. With
--grad-sum-dtype bfloat16 it is bf16, which halves its memory (1.5B: 6.2 GB to
3.1 GB) but rounds each addition to bf16.

Folders:
- <work>/checkpoints: checkpoints, each 10 minutes and at the end.
- <out>: the trained model as an mlx-lm folder (mlx_lm.load can read it).

Usage (in lbfim.retry, a Metal error starts the command again, and the run
continues from the last checkpoint):
    uv run python -m lbfim.retry python -m lbfim.train.finetune_teacher --tokens 20000000
"""

import argparse
import os
import shutil
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_map

from lbfim.infill import MODEL_ID
from lbfim.memlimits import apply_memory_limits
from lbfim.train.checkpoint import load_latest, save_checkpoint
from lbfim.train.e2e import DistillStream, _head, _layers
from lbfim.train.blockwise import SampleStream
from lbfim.train.pad import pad_id_for, pad_to_multiple

LR = 1e-5
WARMUP = 0.02
ACCUM = 8
SAVE_EVERY_S = 10 * 60
LOG_EVERY = 10
STAGE = "teacher-ft"
GRAD_SUM_DTYPES = {"float32": mx.float32, "bfloat16": mx.bfloat16}
_LOW_HALF = 1 << 16
_HIGH_MASK = 0xFFFF0000


class FimStream(DistillStream):
    """Train samples and their prompt lengths, in the seeded order of DistillStream.

    The order is a function of (seed, position) only, so a resume is exact.
    This stream needs no teacher shards. The heldout split is not permitted.
    """

    def __init__(self, data_dir, split="train"):
        if split == "heldout":
            raise ValueError("do not train on the heldout split")
        # Do not call DistillStream.__init__: it needs the teacher shards.
        self.samples = SampleStream(data_dir, split)
        self.counts = np.diff(self.samples.starts)
        self._perm = (None, None)
        self._n_prompt = (None, None)

    def sample(self, pos, seed):
        """(tokens, n_prompt) for training position pos."""
        i = self.index(pos, seed)
        shard = int(np.searchsorted(self.samples.starts, i, side="right")) - 1
        if self._n_prompt[0] != shard:
            with np.load(self.samples.paths[shard]) as z:
                self._n_prompt = (shard, z["n_prompt"])
        return self.samples[i], int(self._n_prompt[1][i - int(self.samples.starts[shard])])


def middle_loss(model, tokens, n_prompt, checkpoint=False):
    """Sum of the cross-entropy on the tokens from n_prompt (middle and end-of-text), and their count.

    The logits at position p predict token p + 1, so the head runs on positions
    n_prompt - 1 to len(tokens) - 2 only. The activations use the dtype of the
    embedding weight. The cross-entropy uses float32. The forward input is
    padded at the end to a multiple of 128 (lbfim.train.pad). The padded
    positions are after n - 1, so they give no loss.
    """
    n = len(tokens)
    if not 1 <= n_prompt < n:
        raise ValueError(f"n_prompt {n_prompt} must be in [1, {n})")
    dtype = model.model.embed_tokens.weight.dtype
    padded, _ = pad_to_multiple(tokens, pad_id=pad_id_for(model))
    hidden = _layers(model, mx.array(padded)[None], checkpoint, dtype)
    out = model.model.norm(hidden[-1][0, n_prompt - 1 : n - 1])
    logits = _head(model, out).astype(mx.float32)
    targets = mx.array(tokens[n_prompt:])
    return nn.losses.cross_entropy(logits, targets, reduction="sum"), n - n_prompt


def stochastic_round_bf16(x):
    """Round float32 x to bf16. Round up with a probability equal to the cut fraction.

    A bf16 value is the high 16 bits of a float32. Add a random number below
    2**16 to the bits, then clear the low 16 bits.
    """
    bits = x.astype(mx.float32).view(mx.uint32)
    noise = mx.random.randint(0, _LOW_HALF, x.shape, dtype=mx.uint32)
    bits = (bits + noise) & mx.array(_HIGH_MASK, dtype=mx.uint32)
    return bits.view(mx.float32).astype(mx.bfloat16)


class Fp32AdamW(optim.AdamW):
    """AdamW with float32 state (m and v) for parameters of all dtypes.

    The update uses float32. The new value of a bf16 parameter is rounded
    stochastically. Parameters of other dtypes get a normal cast.
    """

    def init_single(self, parameter, state):
        state["m"] = mx.zeros(parameter.shape, mx.float32)
        state["v"] = mx.zeros(parameter.shape, mx.float32)

    def apply_single(self, gradient, parameter, state):
        lr = self.learning_rate.astype(mx.float32)
        b1, b2 = self.betas
        g = gradient.astype(mx.float32)
        p = parameter.astype(mx.float32) * (1 - lr * self.weight_decay)
        m = b1 * state["m"] + (1 - b1) * g
        v = b2 * state["v"] + (1 - b2) * mx.square(g)
        state["m"], state["v"] = m, v
        if self.bias_correction:
            step = self.step.astype(mx.float32)
            p = p - lr / (1 - b1**step) * m / (mx.sqrt(v) * mx.rsqrt(1 - b2**step) + self.eps)
        else:
            p = p - lr * m / (mx.sqrt(v) + self.eps)
        if parameter.dtype == mx.bfloat16:
            return stochastic_round_bf16(p)
        return p.astype(parameter.dtype)


def prepare(model):
    """Freeze the embedding. It is tied, so the head is frozen too. All other weights train."""
    model.unfreeze()
    model.model.embed_tokens.freeze()
    return model


def finetune(
    model,
    work_dir,
    stream,
    total_tokens,
    lr=LR,
    accum=ACCUM,
    seed=0,
    save_every_s=SAVE_EVERY_S,
    max_steps=None,
    log=print,
    grad_sum_dtype=mx.float32,
):
    """Fine-tune model on total_tokens sample tokens (prompt and middle). Return the final state.

    The run continues from the latest checkpoint in work_dir/checkpoints, with
    its stored seed. One step is accum samples (micro-batch 1). The step loss is
    the mean cross-entropy over all middle tokens of the step. The learning rate
    rises linearly over the first WARMUP part of the tokens. The run saves a
    checkpoint each save_every_s seconds, at the end, and when it stops after
    max_steps steps (None: no step limit). The gradient sum of a step uses
    grad_sum_dtype. The optimizer computes its update in float32.
    """
    ckpt_dir = Path(work_dir) / "checkpoints"
    prepare(model)
    optimizer = Fp32AdamW(learning_rate=lr)
    state = load_latest(ckpt_dir, model, optimizer)
    if state is None:
        state = {"step": 0, "stage": STAGE, "tokens": 0, "targets": 0, "data_pos": 0, "seed": seed}
    elif state.get("stage") != STAGE:
        raise ValueError(f"checkpoint in {ckpt_dir} has stage {state.get('stage')!r}, expected {STAGE!r}")
    saved_step = state["step"]
    last_save = time.monotonic()
    steps_run = 0
    warmup_tokens = max(1.0, WARMUP * total_tokens)
    tic, tokens_seen = time.monotonic(), 0

    def save():
        nonlocal saved_step, last_save
        if state["step"] != saved_step:
            save_checkpoint(ckpt_dir, model, optimizer, state)
            saved_step = state["step"]
        last_save = time.monotonic()

    def loss_and_grads(tokens, n_prompt):
        def loss_fn():
            return middle_loss(model, tokens, n_prompt, checkpoint=True)[0]

        return nn.value_and_grad(model, loss_fn)()

    while state["tokens"] < total_tokens:
        if max_steps is not None and steps_run >= max_steps:
            break
        grad_sum, loss_sum, n_tokens, n_targets, longest = None, 0.0, 0, 0, 0
        for j in range(accum):
            tokens, n_prompt = stream.sample(state["data_pos"] + j, state["seed"])
            loss, grads = loss_and_grads(tokens, n_prompt)
            # Sum the bf16 gradients in grad_sum_dtype. Only the graph holds the
            # old sum and the new gradients, so mx.eval can free them early.
            if grad_sum is None:
                grad_sum = tree_map(lambda g: g.astype(grad_sum_dtype), grads)
            else:
                grad_sum = tree_map(lambda s, g: s + g.astype(grad_sum_dtype), grad_sum, grads)
            del grads
            mx.eval(loss, grad_sum)
            loss_sum += loss.item()
            n_tokens += len(tokens)
            n_targets += len(tokens) - n_prompt
            longest = max(longest, len(tokens))
        optimizer.learning_rate = lr * min(1.0, (state["tokens"] + n_tokens) / warmup_tokens)
        scale = 1.0 / n_targets
        optimizer.update(model, tree_map(lambda g: g * scale, grad_sum))
        del grad_sum
        mx.eval(model.trainable_parameters(), optimizer.state)
        state["step"] += 1
        state["tokens"] += n_tokens
        state["targets"] += n_targets
        state["data_pos"] += accum
        steps_run += 1
        tokens_seen += n_tokens
        if log and state["step"] % LOG_EVERY == 0:
            speed = tokens_seen / (time.monotonic() - tic)
            peak = mx.get_peak_memory() / 2**30
            log(
                f"step {state['step']} tokens {state['tokens']}/{total_tokens} "
                f"loss {loss_sum / n_targets:.5g} longest {longest} tok/s {speed:.0f} peak {peak:.2f} GB"
            )
        if time.monotonic() - last_save >= save_every_s:
            save()
    save()
    return state


def write_model(model, out_dir, config, tokenizer):
    """Write model, config.json and the tokenizer to out_dir as an mlx-lm folder. Return out_dir.

    The writer fills <out_dir>.tmp first and then renames it. Thus a stop
    during the write does not leave a partial model in out_dir.
    """
    from mlx_lm.utils import save_config, save_model

    out = Path(out_dir)
    tmp, old = out.with_name(out.name + ".tmp"), out.with_name(out.name + ".old")
    for path in (tmp, old):
        if path.exists():
            shutil.rmtree(path)
    save_model(tmp, model)
    save_config(dict(config), config_path=tmp / "config.json")
    tokenizer.save_pretrained(str(tmp))
    if out.exists():
        os.replace(out, old)
    os.replace(tmp, out)
    if old.exists():
        shutil.rmtree(old)
    return out


def build_parser():
    p = argparse.ArgumentParser(description="Fine-tune the teacher on the middle and end-of-text tokens.")
    p.add_argument("--tokens", type=int, required=True, help="training tokens in total (prompt and middle)")
    p.add_argument("--base", default=MODEL_ID, help="model to fine-tune")
    p.add_argument("--out", default="runs/teacher-ft", help="output mlx-lm model folder")
    p.add_argument("--work", default="runs/teacher-ft-train", help="folder for the checkpoints")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--split", default="train")
    p.add_argument("--lr", type=float, default=LR)
    p.add_argument("--accum", type=int, default=ACCUM)
    p.add_argument("--seed", type=int, default=0, help="seed of the data order (a resume uses the stored seed)")
    p.add_argument("--max-steps", type=int, default=None, help="stop after this many steps in this process")
    p.add_argument("--grad-sum-dtype", choices=sorted(GRAD_SUM_DTYPES), default="float32",
                   help="dtype of the gradient sum over the accum samples. Default: float32")
    return p


def main():
    apply_memory_limits()
    from mlx_lm.utils import load
    from transformers import AutoTokenizer

    args = build_parser().parse_args()

    stream = FimStream(args.data_dir, args.split)
    model, _, config = load(args.base, return_config=True)
    model.set_dtype(mx.bfloat16)
    state = finetune(
        model,
        args.work,
        stream,
        args.tokens,
        lr=args.lr,
        accum=args.accum,
        seed=args.seed,
        max_steps=args.max_steps,
        grad_sum_dtype=GRAD_SUM_DTYPES[args.grad_sum_dtype],
        # lbfim.retry reads the output through a pipe. Flush each line.
        log=lambda line: print(line, flush=True),
    )
    if state["tokens"] < args.tokens:
        print(f"stopped at {state}. Run the command again to continue.")
        return
    # Copy the tokenizer of the base model, not of the default model.
    tok = AutoTokenizer.from_pretrained(args.base)
    out = write_model(model, args.out, config, tok)
    print(f"done: {state}, wrote {out}")


if __name__ == "__main__":
    main()

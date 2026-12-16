"""End-to-end distillation (stage 3).

The student starts from the weights of a finished block-wise run. It learns the
stored top-k teacher logits for all positions (KL). With --l2l, it also learns
the hidden state of each layer of an online dense teacher (MSE, weight 10).
Only the LittleBit layers are trainable. The run writes its checkpoints to
runs/<name>/e2e and the trained model to runs/<name>/final.
"""

import argparse
import json
import os
import shutil
import subprocess
import time
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten, tree_map
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.qwen2 import Model, ModelArgs

from lbfim.convert import convert_model, freeze_non_littlebit
from lbfim.infill import MODEL_ID, load_tokenizer
from lbfim.littlebit import LittleBitLinear
from lbfim.memlimits import apply_memory_limits
from lbfim.teacher import TeacherShard, topk_kl
from lbfim.train.blockwise import SampleStream
from lbfim.train.checkpoint import latest_checkpoint, load_latest, save_checkpoint
from lbfim.train.pad import pad_id_for, pad_to_multiple

LR = 4e-5
WARMUP = 0.02
ACCUM = 8
L2L_WEIGHT = 10.0
# A Metal error stops the run and loses the steps after the last checkpoint.
SAVE_EVERY_S = 10 * 60
LOG_EVERY = 10
# Activation dtype of the student in training. The weights stay float32.
COMPUTE_DTYPE = mx.bfloat16
# Positions per piece of the vocabulary head. One piece of 128 positions makes
# float32 logits of about 78 MB for the Qwen vocabulary. Larger pieces raise the
# peak memory at sequence 4096 (512: 9.65 GB, 256: 8.10 GB, 128: 6.96 GB in bf16, Mac
# smoke run). Training samples are up to 8192 tokens since Task 20 (lbfim.teacher.MAX_TOKENS).
CHUNK = 128


class DistillStream:
    """Samples and their stored teacher top-k rows, in an order that comes from a seed.

    Each epoch visits the shards in a random order, and the samples of each
    shard in a random order. Thus only one shard is in memory at a time. The
    order is a function of (seed, position) only, so a resume is exact.
    """

    def __init__(self, data_dir, split, teacher_dir=None):
        """The teacher shards come from <teacher_dir>/<split>. Default: <data_dir>/teacher/<split>."""
        self.samples = SampleStream(data_dir, split)
        root = Path(teacher_dir) if teacher_dir is not None else Path(data_dir) / "teacher"
        self.teacher_dir = root / split
        missing = [p.name for p in self.samples.paths if not (self.teacher_dir / p.name).exists()]
        if missing:
            raise FileNotFoundError(f"no teacher shard in {self.teacher_dir} for {missing}")
        self.counts = np.diff(self.samples.starts)
        self._perm = (None, None)
        self._teacher = (None, None)

    def __len__(self):
        return len(self.samples)

    def index(self, pos, seed):
        """Global sample index for training position pos."""
        epoch, p = divmod(int(pos), len(self))
        order = np.random.default_rng([seed, epoch]).permutation(len(self.counts))
        ends = np.cumsum(self.counts[order])
        k = int(np.searchsorted(ends, p, side="right"))
        shard = int(order[k])
        within = p - (int(ends[k - 1]) if k else 0)
        key = (seed, epoch, shard)
        if self._perm[0] != key:
            self._perm = (key, np.random.default_rng([seed, epoch, shard]).permutation(int(self.counts[shard])))
        return int(self.samples.starts[shard]) + int(self._perm[1][within])

    def sample(self, pos, seed):
        """(tokens, top-k ids, top-k logits) for training position pos."""
        i = self.index(pos, seed)
        shard = int(np.searchsorted(self.samples.starts, i, side="right")) - 1
        if self._teacher[0] != shard:
            path = self.samples.paths[shard]
            with np.load(path) as z:
                offsets = z["offsets"]
            self._teacher = (shard, TeacherShard(self.teacher_dir / path.name, offsets))
        ids, logits = self._teacher[1].topk(i - int(self.samples.starts[shard]))
        return self.samples[i], ids, logits


def _layers(model, tokens, checkpoint, dtype=mx.float32):
    """Run the decoder layers on activations of the given dtype. Return the output of each layer."""
    h = model.model.embed_tokens(tokens).astype(dtype)
    mask = create_attention_mask(h, None)
    hidden = []
    for layer in model.model.layers:
        if checkpoint:
            h = nn.utils.checkpoint(layer, lambda x, layer=layer: layer(x, mask))(h)
        else:
            h = layer(h, mask)
        hidden.append(h)
    return hidden


def _head(model, x):
    if model.args.tie_word_embeddings:
        return model.model.embed_tokens.as_linear(x)
    return model.lm_head(x)


def hidden_states(model, tokens, checkpoint=False):
    """Logits (1, L, vocab) and the output of each layer, for tokens of shape (1, L)."""
    hidden = _layers(model, tokens, checkpoint)
    return _head(model, model.model.norm(hidden[-1])), hidden


def teacher_hidden(teacher, tokens):
    """Output of each teacher layer for one sample, evaluated. No gradients.

    The input is padded to a multiple of 128 (lbfim.train.pad). The outputs
    have the real positions only.
    """
    padded, n = pad_to_multiple(tokens, pad_id=pad_id_for(teacher))
    hidden = [h[:, :n] for h in _layers(teacher, mx.array(padded)[None], checkpoint=False)]
    mx.eval(hidden)
    return hidden


def _mean_topk_kl(model, out, ids, t_logits, checkpoint):
    """Mean top-k KL over all positions. Computes the head on CHUNK positions at a time."""
    n = out.shape[1]
    total = mx.array(0.0)
    for lo in range(0, n, CHUNK):
        i, t = ids[lo : lo + CHUNK], t_logits[lo : lo + CHUNK]

        def piece(x, i=i, t=t):
            return mx.sum(topk_kl(_head(model, x), i, t))

        if checkpoint:
            piece = mx.checkpoint(piece)
        total = total + piece(out[0, lo : lo + CHUNK])
    return total / n


def e2e_loss(model, tokens, ids, t_logits, t_hidden=None, checkpoint=False, dtype=mx.float32):
    """Mean top-k KL over all positions. With t_hidden, add L2L_WEIGHT * sum of per-layer MSE.

    dtype is the activation dtype. For a dtype other than float32, use the
    model inside compute_dtype(model, dtype). The KL and the MSE use float32.
    The forward input is padded at the end to a multiple of 128
    (lbfim.train.pad). The KL and the MSE use the real positions only. The
    teacher rows (ids, t_logits) and t_hidden have the real positions only.
    """
    padded, n = pad_to_multiple(tokens, pad_id=pad_id_for(model))
    hidden = [h[:, :n] for h in _layers(model, mx.array(padded)[None], checkpoint, dtype)]
    out = model.model.norm(hidden[-1])
    loss = _mean_topk_kl(model, out, mx.array(ids), mx.array(t_logits), checkpoint)
    if t_hidden is not None:
        mse = [
            mx.mean(mx.square(h.astype(mx.float32) - t[:, :n].astype(mx.float32))) for h, t in zip(hidden, t_hidden)
        ]
        loss = loss + L2L_WEIGHT * sum(mse)
    return loss


@contextmanager
def compute_dtype(model, dtype):
    """Cast the RMSNorm weights of the model to dtype. Restore them at exit.

    The norm weights are frozen and come from a bf16 checkpoint. A float32 norm
    weight would turn bf16 activations back into float32. Keep the gradient
    computation and its mx.eval inside the block: the backward pass recomputes
    the checkpointed layers with the weights that the model holds at that time.
    """
    norms = [m for _, m in model.named_modules() if isinstance(m, nn.RMSNorm)]
    saved = [m.weight for m in norms]
    try:
        for m in norms:
            m.weight = m.weight.astype(dtype)
        yield
    finally:
        for m, w in zip(norms, saved):
            m.weight = w


def loss_and_grads(model, tokens, ids, t_logits, t_hidden=None, dtype=COMPUTE_DTYPE):
    """Loss and gradients (lazy) of one sample, with per-block checkpointing. Call it inside compute_dtype."""

    def loss_fn():
        return e2e_loss(model, tokens, ids, t_logits, t_hidden, checkpoint=True, dtype=dtype)

    return nn.value_and_grad(model, loss_fn)()


def load_blockwise(model, ckpt_dir):
    """Load the model weights of the latest block-wise checkpoint. Return its step.

    The block-wise run must be complete: all blocks trained.
    """
    path = latest_checkpoint(ckpt_dir)
    if path is None:
        raise FileNotFoundError(f"no block-wise checkpoint in {ckpt_dir}")
    state = json.loads((path / "state.json").read_text())
    n_blocks = len(model.model.layers)
    if state.get("stage") != "blockwise" or state.get("block", 0) < n_blocks:
        raise ValueError(f"the block-wise run in {path} is not complete (state {state}, {n_blocks} blocks)")
    model.load_weights(str(path / "model.safetensors"))
    return state["step"]


def train_e2e(
    student,
    run_dir,
    stream,
    total_tokens,
    teacher=None,
    lr=LR,
    accum=ACCUM,
    seed=0,
    save_every_s=SAVE_EVERY_S,
    max_steps=None,
    log=print,
    dtype=COMPUTE_DTYPE,
):
    """Train the student end to end on total_tokens tokens. Return the final state.

    The run continues from the latest checkpoint in run_dir/e2e. Without one, it
    starts from the latest block-wise checkpoint in run_dir/checkpoints, with a
    new optimizer. The seed of the data order goes into the state, and a resume
    uses the stored seed. One step is accum samples (micro-batch 1). With a
    teacher model, the loss also has the per-layer hidden-state MSE. The run
    saves a checkpoint each save_every_s seconds, at the end, and when it stops
    after max_steps steps (None: no step limit). The activations use dtype. The
    weights, the gradients and the optimizer state stay float32.
    """
    run_dir = Path(run_dir)
    ckpt_dir = run_dir / "e2e"
    freeze_non_littlebit(student)
    optimizer = optim.AdamW(learning_rate=lr)
    state = load_latest(ckpt_dir, student, optimizer)
    if state is None:
        blockwise_step = load_blockwise(student, run_dir / "checkpoints")
        state = {"step": 0, "stage": "e2e", "tokens": 0, "data_pos": 0, "seed": seed, "blockwise_step": blockwise_step}
    elif state.get("stage") != "e2e":
        raise ValueError(f"checkpoint in {ckpt_dir} has stage {state.get('stage')!r}, expected 'e2e'")
    saved_step = state["step"]
    last_save = time.monotonic()
    steps_run = 0
    warmup_tokens = max(1.0, WARMUP * total_tokens)
    tic, tokens_seen = time.monotonic(), 0

    def save():
        nonlocal saved_step, last_save
        if state["step"] != saved_step:
            save_checkpoint(ckpt_dir, student, optimizer, state)
            saved_step = state["step"]
        last_save = time.monotonic()

    while state["tokens"] < total_tokens:
        if max_steps is not None and steps_run >= max_steps:
            break
        grad_sum, loss_sum, n_tokens = None, 0.0, 0
        for j in range(accum):
            tokens, ids, t_logits = stream.sample(state["data_pos"] + j, state["seed"])
            target = teacher_hidden(teacher, tokens) if teacher is not None else None
            with compute_dtype(student, dtype):
                loss, grads = loss_and_grads(student, tokens, ids, t_logits, target, dtype)
                # Only the graph holds the old sum and the new gradients, so
                # mx.eval can free them (or reuse their buffers) early. This
                # lowers the peak by 0.7 GB at sequence 4096.
                grad_sum = grads if grad_sum is None else tree_map(mx.add, grad_sum, grads)
                del grads
                mx.eval(loss, grad_sum)
            loss_sum += loss.item()
            n_tokens += len(tokens)
        optimizer.learning_rate = lr * min(1.0, (state["tokens"] + n_tokens) / warmup_tokens)
        optimizer.update(student, tree_map(lambda g: g / accum, grad_sum))
        mx.eval(student.trainable_parameters(), optimizer.state)
        state["step"] += 1
        state["tokens"] += n_tokens
        state["data_pos"] += accum
        steps_run += 1
        tokens_seen += n_tokens
        if log and state["step"] % LOG_EVERY == 0:
            speed = tokens_seen / (time.monotonic() - tic)
            peak = mx.get_peak_memory() / 2**30
            log(
                f"step {state['step']} tokens {state['tokens']}/{total_tokens} "
                f"loss {loss_sum / accum:.5g} tok/s {speed:.0f} peak {peak:.2f} GB"
            )
        if time.monotonic() - last_save >= save_every_s:
            save()
    save()
    return state


def _git_commit():
    out = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, capture_output=True, text=True, check=True
    )
    return out.stdout.strip()


def _split_dims(model):
    return {name: m.split_dim for name, m in model.named_modules() if isinstance(m, LittleBitLinear)}


def write_final(model, run_dir, eff_bit):
    """Write run_dir/final: model.safetensors and config.json. Return the final folder.

    The writer fills final.tmp first and then renames it, as the checkpoints do.
    """
    final = Path(run_dir) / "final"
    tmp = final.with_name("final.tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    mx.save_safetensors(str(tmp / "model.safetensors"), dict(tree_flatten(model.parameters())))
    config = {
        "eff_bit": eff_bit,
        "split_dims": _split_dims(model),
        "git_commit": _git_commit(),
        "model_args": asdict(model.args),
    }
    (tmp / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    if final.exists():
        shutil.rmtree(final)
    os.replace(tmp, final)
    return final


def _final_dir(path):
    path = Path(path)
    return path / "final" if (path / "final" / "config.json").exists() else path


def is_final_dir(path):
    """True when path (a run folder or its final folder) holds a model from write_final."""
    config = _final_dir(path) / "config.json"
    return config.exists() and "eff_bit" in json.loads(config.read_text())


def load_final(run_dir):
    """Load the model of write_final, and the base tokenizer. run_dir is the run folder or its final folder."""
    final = _final_dir(run_dir)
    config = json.loads((final / "config.json").read_text())
    model = Model(ModelArgs.from_dict(config["model_args"]))
    convert_model(model, config["eff_bit"], init=False)
    if _split_dims(model) != config["split_dims"]:
        raise ValueError(f"split dims for eff_bit {config['eff_bit']} do not match {final / 'config.json'}")
    model.load_weights(str(final / "model.safetensors"))
    mx.eval(model.parameters())
    model.eval()
    tok, _ = load_tokenizer()
    return model, tok


def build_parser():
    p = argparse.ArgumentParser(description="End-to-end distillation from stored top-k teacher logits (stage 3).")
    p.add_argument("--from", dest="run", required=True, help="run folder of a finished block-wise run, runs/<name>")
    p.add_argument("--eff-bit", type=float, required=True)
    p.add_argument("--tokens", type=int, required=True, help="training tokens in total")
    p.add_argument("--l2l", action="store_true", help="add the hidden-state MSE against an online teacher")
    p.add_argument("--teacher", default=MODEL_ID, help="dense base model: student shapes and the --l2l teacher")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--split", default="train")
    p.add_argument("--seed", type=int, default=0, help="seed of the data order (a resume uses the stored seed)")
    p.add_argument("--teacher-dir", default=None,
                   help="folder of the stored teacher shards. Default: <data-dir>/teacher (data/teacher)")
    return p


def main():
    apply_memory_limits()
    from mlx_lm.utils import load

    args = build_parser().parse_args()
    stream = DistillStream(args.data_dir, args.split, teacher_dir=args.teacher_dir)
    student, _ = load(args.teacher)
    student.set_dtype(mx.float32)
    # A checkpoint supplies all student weights, so skip the slow SVD initialization.
    convert_model(student, args.eff_bit, init=False)
    teacher = None
    if args.l2l:
        teacher, _ = load(args.teacher)
        teacher.set_dtype(mx.float16)
        teacher.eval()
    state = train_e2e(student, args.run, stream, args.tokens, teacher=teacher, seed=args.seed)
    final = write_final(student, args.run, args.eff_bit)
    print(f"done: {state}, wrote {final}")


if __name__ == "__main__":
    main()

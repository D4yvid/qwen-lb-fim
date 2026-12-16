"""Atomic training checkpoints.

A checkpoint is a folder `step-<n>` with `model.safetensors`, `optimizer.safetensors`
and `state.json`. The writer fills `tmp-<n>` first and then renames it to `step-<n>`.
Thus a stop during a write does not damage the last good checkpoint.
"""

import json
import os
import re
import shutil
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten

KEEP = 2  # checkpoints kept by default. LBFIM_CKPT_KEEP sets another count.
KEEP_ENV = "LBFIM_CKPT_KEEP"
_STEP_NAME = re.compile(r"step-(\d+)")


def _fsync(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _step_dirs(dir):
    """The step-<n> folders in dir, oldest first."""
    found = []
    for path in Path(dir).glob("step-*"):
        match = _STEP_NAME.fullmatch(path.name)
        if match and path.is_dir():
            found.append((int(match.group(1)), path))
    return [path for _, path in sorted(found)]


def keep_count():
    """The number of checkpoints to keep: LBFIM_CKPT_KEEP, else KEEP. It must be 1 or more."""
    raw = os.environ.get(KEEP_ENV)
    if raw is None or raw == "":
        return KEEP
    try:
        n = int(raw)
    except ValueError:
        n = 0
    if n < 1:
        raise ValueError(f"{KEEP_ENV} must be an integer of 1 or more, not {raw!r}")
    return n


def latest_checkpoint(dir):
    """Path of the newest step-<n> folder, or None."""
    dirs = _step_dirs(dir)
    return dirs[-1] if dirs else None


def save_checkpoint(dir, model, optimizer, state):
    """Write model, optimizer and state to dir/step-<state["step"]>. Keep only the last keep_count() checkpoints."""
    keep = keep_count()
    dir = Path(dir)
    n = int(state["step"])
    tmp, final, old = dir / f"tmp-{n}", dir / f"step-{n}", dir / f"old-{n}"
    for path in (tmp, old):
        if path.exists():
            shutil.rmtree(path)
    tmp.mkdir(parents=True)
    mx.save_safetensors(str(tmp / "model.safetensors"), dict(tree_flatten(model.parameters())))
    mx.save_safetensors(str(tmp / "optimizer.safetensors"), dict(tree_flatten(optimizer.state)))
    (tmp / "state.json").write_text(json.dumps(state))
    for path in tmp.iterdir():
        _fsync(path)
    _fsync(tmp)
    # A second save at the same step: move the old copy away, because rename cannot replace a full folder.
    if final.exists():
        os.replace(final, old)
    os.replace(tmp, final)
    _fsync(dir)
    for path in [*_step_dirs(dir)[:-keep], *dir.glob("tmp-*"), *dir.glob("old-*")]:
        shutil.rmtree(path)


def load_latest(dir, model, optimizer):
    """Load the newest checkpoint in dir into model and optimizer. Return its state, or None when there is no checkpoint.

    Leftover tmp-<n> folders (from a stop during a write) are ignored.
    """
    path = latest_checkpoint(dir)
    if path is None:
        return None
    model.load_weights(str(path / "model.safetensors"))
    opt_state = mx.load(str(path / "optimizer.safetensors"))
    if opt_state:
        optimizer.state = tree_unflatten(list(opt_state.items()))
    return json.loads((path / "state.json").read_text())

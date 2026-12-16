import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten

from conftest import write_sample_shards
from lbfim.train.blockwise import SampleStream, train_blockwise
from lbfim.train.checkpoint import load_latest, save_checkpoint

LENGTH = 16
BLOCK_STEPS = 15


def _params(model):
    return {k: np.array(v) for k, v in tree_flatten(model.parameters())}


def _train(student, teacher, stream, ckpt, max_steps):
    return train_blockwise(
        student, teacher, stream, ckpt, BLOCK_STEPS * LENGTH, lr=1e-3, max_steps=max_steps, log=None
    )


def test_resume_equals_uninterrupted(tmp_path, tiny_teacher, make_student):
    stream = SampleStream(write_sample_shards(tmp_path / "data", length=LENGTH), "train")
    # 20 steps cross the end of block 0 (15 steps). The stop at step 10 is in the middle of block 0.
    full = make_student()
    state = _train(full, tiny_teacher, stream, tmp_path / "full", 20)
    assert state["step"] == 20 and state["block"] == 1

    first = make_student()
    _train(first, tiny_teacher, stream, tmp_path / "split", 10)
    resumed = make_student()
    state = _train(resumed, tiny_teacher, stream, tmp_path / "split", 10)
    assert state["step"] == 20 and state["block"] == 1

    want, got, start = _params(full), _params(resumed), _params(make_student())
    assert want.keys() == got.keys()
    for k in want:
        assert np.allclose(got[k], want[k], rtol=0, atol=1e-6), k
    assert any(not np.array_equal(want[k], start[k]) for k in want)


def _toy():
    model = nn.Linear(4, 4)
    mx.eval(model.parameters())
    return model


def _step(model, optimizer):
    loss_and_grad = nn.value_and_grad(model, lambda x: mx.sum(model(x) ** 2))
    _, grads = loss_and_grad(mx.ones((2, 4)))
    optimizer.update(model, grads)
    mx.eval(model.parameters(), optimizer.state)


def test_partial_write_is_ignored(tmp_path):
    model, optimizer = _toy(), optim.AdamW(learning_rate=1e-2)
    for step in (5, 10):
        _step(model, optimizer)
        save_checkpoint(tmp_path, model, optimizer, {"step": step, "stage": "test"})
    want = _params(model)
    # A stop during the write of step 15 leaves a partial tmp folder.
    tmp = tmp_path / "tmp-15"
    tmp.mkdir()
    (tmp / "model.safetensors").write_bytes(b"partial")

    fresh, fresh_opt = _toy(), optim.AdamW(learning_rate=1e-2)
    state = load_latest(tmp_path, fresh, fresh_opt)
    assert state == {"step": 10, "stage": "test"}
    got = _params(fresh)
    for k in want:
        assert np.array_equal(got[k], want[k]), k
    assert int(fresh_opt.state["step"]) == 2


def test_keeps_last_two(tmp_path):
    model, optimizer = _toy(), optim.AdamW(learning_rate=1e-2)
    for step in (1, 2, 3):
        _step(model, optimizer)
        save_checkpoint(tmp_path, model, optimizer, {"step": step})
    assert sorted(p.name for p in tmp_path.iterdir()) == ["step-2", "step-3"]


def test_keep_comes_from_the_environment(tmp_path, monkeypatch):
    import pytest

    model, optimizer = _toy(), optim.AdamW(learning_rate=1e-2)
    monkeypatch.setenv("LBFIM_CKPT_KEEP", "1")
    for step in (1, 2, 3):
        _step(model, optimizer)
        save_checkpoint(tmp_path / "one", model, optimizer, {"step": step})
    assert sorted(p.name for p in (tmp_path / "one").iterdir()) == ["step-3"]
    monkeypatch.setenv("LBFIM_CKPT_KEEP", "3")
    for step in (1, 2, 3, 4):
        save_checkpoint(tmp_path / "three", model, optimizer, {"step": step})
    assert sorted(p.name for p in (tmp_path / "three").iterdir()) == ["step-2", "step-3", "step-4"]
    for bad in ("0", "x"):
        monkeypatch.setenv("LBFIM_CKPT_KEEP", bad)
        with pytest.raises(ValueError, match="LBFIM_CKPT_KEEP"):
            save_checkpoint(tmp_path / "bad", model, optimizer, {"step": 9})


def test_no_checkpoint_returns_none(tmp_path):
    assert load_latest(tmp_path / "missing", _toy(), optim.AdamW(learning_rate=1e-2)) is None

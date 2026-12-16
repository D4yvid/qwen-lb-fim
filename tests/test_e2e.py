import json

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
import pytest
from mlx.utils import tree_flatten

from conftest import write_sample_shards
from lbfim.eval.generate import load_model
from lbfim.teacher import run_split
from lbfim.train.checkpoint import latest_checkpoint, save_checkpoint
from lbfim.convert import freeze_non_littlebit
from lbfim.train.e2e import (
    DistillStream,
    compute_dtype,
    e2e_loss,
    hidden_states,
    load_final,
    loss_and_grads,
    teacher_hidden,
    train_e2e,
    write_final,
)

LENGTH = 16
K = 8
EFF_BIT = 4.0
# The production rate (4e-5) moves the sign latents too little in 50 steps.
LR = 1e-3
ACCUM = 2


def _params(model):
    return {k: np.array(v) for k, v in tree_flatten(model.parameters())}


@pytest.fixture
def data_dir(tmp_path, tiny_teacher):
    root = write_sample_shards(tmp_path / "data", length=LENGTH)
    run_split(tiny_teacher, root, "train", K)
    return root


def _blockwise_run(run_dir, student, block=2):
    """A run folder with one block-wise checkpoint that holds the weights of student."""
    state = {"step": 7, "stage": "blockwise", "block": block, "block_tokens": 0, "data_pos": 7}
    save_checkpoint(run_dir / "checkpoints", student, optim.AdamW(learning_rate=LR), state)
    return run_dir


def _blank_student(make_student):
    """A student with the converted shapes and random LittleBit weights. The run supplies the weights."""
    student = make_student(EFF_BIT)
    for _, module in student.named_modules():
        if hasattr(module, "split_dim"):
            module.update({k: mx.random.normal(v.shape) for k, v in module.parameters().items()})
    return student


def _mean_loss(model, stream, n=4):
    total = 0.0
    for pos in range(n):
        tokens, ids, logits = stream.sample(pos, seed=0)
        total += e2e_loss(model, tokens, ids, logits).item()
    return total / n


def _train(student, run_dir, stream, max_steps, **kw):
    total = 1000 * LENGTH
    return train_e2e(student, run_dir, stream, total, lr=LR, accum=ACCUM, max_steps=max_steps, log=None, **kw)


def test_loss_goes_down_and_final_loads_back(tmp_path, data_dir, make_student):
    stream = DistillStream(data_dir, "train")
    run_dir = _blockwise_run(tmp_path / "run", make_student(EFF_BIT))
    before = _mean_loss(make_student(EFF_BIT), stream)

    student = _blank_student(make_student)
    state = _train(student, run_dir, stream, 50)
    assert state["step"] == 50 and state["stage"] == "e2e"
    assert state["data_pos"] == 50 * ACCUM and state["tokens"] == 50 * ACCUM * LENGTH
    after = _mean_loss(student, stream)
    assert after < before, (before, after)

    final = write_final(student, run_dir, EFF_BIT)
    config = json.loads((final / "config.json").read_text())
    assert config["eff_bit"] == EFF_BIT
    assert config["split_dims"]["model.layers.0.self_attn.q_proj"] == student.model.layers[0].self_attn.q_proj.split_dim
    assert len(config["split_dims"]) == 2 * 7
    assert len(config["git_commit"]) == 40

    tokens = mx.array(stream.sample(0, seed=0)[0])[None]
    want = student(tokens)
    for path in (run_dir, final):
        loaded, tok = load_final(path)
        assert mx.array_equal(loaded(tokens), want).item()
    assert tok.convert_tokens_to_ids("<|fim_middle|>") is not None


def test_run_eval_loads_final_dir(tmp_path, make_student):
    student = make_student(EFF_BIT)
    final = write_final(student, tmp_path / "run", EFF_BIT)
    model, tok, fim = load_model(str(final))
    tokens = mx.arange(10)[None] % 64
    assert mx.array_equal(model(tokens), student(tokens)).item()
    assert fim.mid == tok.convert_tokens_to_ids("<|fim_middle|>")


def test_starts_from_blockwise_weights(tmp_path, data_dir, make_student):
    stream = DistillStream(data_dir, "train")
    run_dir = _blockwise_run(tmp_path / "run", make_student(EFF_BIT))
    student = _blank_student(make_student)
    state = _train(student, run_dir, stream, 0)
    assert state == {"step": 0, "stage": "e2e", "tokens": 0, "data_pos": 0, "seed": 0, "blockwise_step": 7}
    want = _params(make_student(EFF_BIT))
    got = _params(student)
    for k in want:
        assert np.array_equal(got[k], want[k]), k
    # The block-wise checkpoint stays. No e2e checkpoint is written before the first step.
    assert latest_checkpoint(run_dir / "checkpoints").name == "step-7"
    assert latest_checkpoint(run_dir / "e2e") is None


def test_unfinished_blockwise_run_is_an_error(tmp_path, data_dir, make_student):
    stream = DistillStream(data_dir, "train")
    run_dir = _blockwise_run(tmp_path / "run", make_student(EFF_BIT), block=1)
    with pytest.raises(ValueError, match="block-wise"):
        _train(_blank_student(make_student), run_dir, stream, 1)
    with pytest.raises(FileNotFoundError):
        _train(_blank_student(make_student), tmp_path / "missing", stream, 1)


def test_resume_equals_uninterrupted(tmp_path, data_dir, make_student):
    stream = DistillStream(data_dir, "train")
    full = _blank_student(make_student)
    state = _train(full, _blockwise_run(tmp_path / "full", make_student(EFF_BIT)), stream, 10, seed=3)
    assert state["step"] == 10

    split_run = _blockwise_run(tmp_path / "split", make_student(EFF_BIT))
    _train(_blank_student(make_student), split_run, stream, 4, seed=3)
    resumed = _blank_student(make_student)
    # The stored seed wins over the seed argument on resume.
    state = _train(resumed, split_run, stream, 6, seed=99)
    assert state["step"] == 10 and state["seed"] == 3 and state["data_pos"] == 10 * ACCUM

    want, got = _params(full), _params(resumed)
    for k in want:
        assert np.allclose(got[k], want[k], rtol=0, atol=1e-6), k


def test_data_order_is_a_seeded_permutation(data_dir):
    stream = DistillStream(data_dir, "train")
    n = len(stream)
    assert n == 16

    def order(seed, epoch):
        return [stream.index(epoch * n + p, seed) for p in range(n)]

    assert sorted(order(0, 0)) == list(range(n))
    assert order(0, 0) == order(0, 0)
    assert order(0, 0) != order(1, 0)
    assert order(0, 0) != order(0, 1)
    tokens, ids, logits = stream.sample(5, seed=0)
    assert ids.shape == (len(tokens), K) and logits.shape == (len(tokens), K)
    assert np.array_equal(tokens, stream.samples[stream.index(5, 0)])


def test_checkpointed_gradients_match(monkeypatch, data_dir, tiny_teacher, make_student):
    import mlx.nn as nn

    import lbfim.train.e2e as e2e

    # Several head pieces per sample.
    monkeypatch.setattr(e2e, "CHUNK", 5)
    student = make_student(EFF_BIT)
    tokens, ids, logits = DistillStream(data_dir, "train").sample(0, seed=0)
    target = teacher_hidden(tiny_teacher, tokens)

    def loss(checkpoint):
        def fn():
            return e2e_loss(student, tokens, ids, logits, target, checkpoint=checkpoint)

        return nn.value_and_grad(student, fn)()

    (a, ga), (b, gb) = loss(False), loss(True)
    assert mx.allclose(a, b).item()
    for (k, x), (_, y) in zip(tree_flatten(ga), tree_flatten(gb)):
        assert mx.allclose(x, y, atol=1e-5).item(), k


def test_l2l_adds_hidden_state_mse(tmp_path, data_dir, tiny_teacher, make_student):
    stream = DistillStream(data_dir, "train")
    student = make_student(EFF_BIT)
    tokens, ids, logits = stream.sample(0, seed=0)
    target = teacher_hidden(tiny_teacher, tokens)
    assert len(target) == 2
    kl = e2e_loss(student, tokens, ids, logits).item()
    both = e2e_loss(student, tokens, ids, logits, target).item()
    _, hidden = hidden_states(student, mx.array(tokens)[None])
    mse = sum(mx.mean(mx.square(h - t.astype(mx.float32))).item() for h, t in zip(hidden, target))
    assert both == pytest.approx(kl + 10 * mse, rel=1e-4)
    state = _train(_blank_student(make_student), _blockwise_run(tmp_path / "run", student), stream, 2, teacher=tiny_teacher)
    assert state["step"] == 2


@pytest.mark.parametrize("l2l", [False, True])
def test_bf16_gradients_close_to_fp32(data_dir, tiny_teacher, make_student, l2l):
    """The bf16 activation path gives gradients close to the float32 path.

    Tolerance: relative L2 error of all gradients together at most 0.05, cosine
    similarity of each gradient tensor at least 0.99, and loss within 1 percent.
    Measured: errors 0.010 to 0.017, cosines from 0.998.
    """
    student = make_student(EFF_BIT)
    freeze_non_littlebit(student)
    stream = DistillStream(data_dir, "train")
    for pos in range(3):
        tokens, ids, logits = stream.sample(pos, seed=0)
        target = teacher_hidden(tiny_teacher, tokens) if l2l else None
        result = {}
        for dtype in (mx.float32, mx.bfloat16):
            with compute_dtype(student, dtype):
                loss, grads = loss_and_grads(student, tokens, ids, logits, target, dtype)
                mx.eval(loss, grads)
            result[dtype] = loss.item(), dict(tree_flatten(grads))
        (loss32, g32), (loss16, g16) = result[mx.float32], result[mx.bfloat16]
        assert loss16 == pytest.approx(loss32, rel=1e-2)
        assert g32.keys() == g16.keys()
        assert all(g.dtype == mx.float32 for g in g16.values())
        a = np.concatenate([np.array(g32[k]).ravel() for k in g32])
        b = np.concatenate([np.array(g16[k]).ravel() for k in g32])
        assert np.linalg.norm(a - b) <= 0.05 * np.linalg.norm(a)
        for k in g32:
            x, y = np.array(g32[k]).ravel(), np.array(g16[k]).ravel()
            assert np.dot(x, y) >= 0.99 * np.linalg.norm(x) * np.linalg.norm(y), k


def test_compute_dtype_restores_the_norm_weights(make_student):
    student = make_student(EFF_BIT)
    norm = student.model.norm
    before = norm.weight
    with pytest.raises(RuntimeError):
        with compute_dtype(student, mx.bfloat16):
            assert norm.weight.dtype == mx.bfloat16
            assert student.model.layers[0].input_layernorm.weight.dtype == mx.bfloat16
            raise RuntimeError("stop")
    assert norm.weight is before and norm.weight.dtype == mx.float32
    assert all(v.dtype == mx.float32 for _, v in tree_flatten(student.parameters()) if v.dtype != mx.uint32)


def test_distill_stream_reads_teacher_dir(tmp_path, tiny_teacher):
    root = write_sample_shards(tmp_path / "data", length=LENGTH)
    other = tmp_path / "teacher-1.5b"
    run_split(tiny_teacher, root, "train", K, teacher_dir=other)
    with pytest.raises(FileNotFoundError, match="no teacher shard"):
        DistillStream(root, "train")
    stream = DistillStream(root, "train", teacher_dir=other)
    tokens, ids, logits = stream.sample(0, seed=0)
    assert ids.shape == (len(tokens), K) and logits.shape == (len(tokens), K)


def test_e2e_parser_defaults_and_teacher_dir():
    from lbfim.infill import MODEL_ID
    from lbfim.train.e2e import build_parser

    base = ["--from", "runs/x", "--eff-bit", "1.0", "--tokens", "10"]
    args = build_parser().parse_args(base)
    assert args.teacher_dir is None and args.data_dir == "data" and args.teacher == MODEL_ID
    args = build_parser().parse_args(base + ["--teacher-dir", "data/teacher-1.5b"])
    assert args.teacher_dir == "data/teacher-1.5b"


def test_final_round_trip_keeps_a_non_default_shape(tmp_path):
    """The student shape comes from the base model args, not from fixed 0.5B sizes (Task 19)."""
    from mlx_lm.models.qwen2 import Model, ModelArgs

    from lbfim.convert import convert_model

    args = ModelArgs(model_type="qwen2", hidden_size=128, num_hidden_layers=3, intermediate_size=160,
                     num_attention_heads=4, num_key_value_heads=2, rms_norm_eps=1e-6, vocab_size=64,
                     tie_word_embeddings=True)
    mx.random.seed(3)
    model = Model(args)
    convert_model(model, 1.0)
    write_final(model, tmp_path, 1.0)
    loaded, _ = load_final(tmp_path)
    assert len(loaded.model.layers) == 3
    assert loaded.model.layers[0].mlp.gate_proj.out_features == 160
    tokens = mx.array([[1, 2, 3, 4]])
    model.eval()
    np.testing.assert_allclose(np.array(loaded(tokens)), np.array(model(tokens)), atol=1e-5)

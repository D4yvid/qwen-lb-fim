from dataclasses import asdict

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten
from mlx_lm.models.qwen2 import Model
from mlx_lm.utils import load as mlx_lm_load

from conftest import _tiny_args, write_sample_shards
from lbfim.eval.generate import load_model
from lbfim.infill import load_tokenizer
from lbfim.train.checkpoint import latest_checkpoint, load_latest
from lbfim.train.finetune_teacher import (
    Fp32AdamW,
    FimStream,
    finetune,
    middle_loss,
    prepare,
    stochastic_round_bf16,
    write_model,
)

LENGTH = 16
# The production rate (1e-5) moves a tiny model too little in a few steps.
LR = 1e-2
ACCUM = 2


@pytest.fixture
def data_dir(tmp_path):
    return write_sample_shards(tmp_path / "data", length=LENGTH)


def _model(tiny_teacher, dtype=mx.bfloat16):
    model = Model(_tiny_args())
    model.load_weights(tree_flatten(tiny_teacher.parameters()))
    model.set_dtype(dtype)
    mx.eval(model.parameters())
    return model


def _mean_loss(model, stream, n=8):
    total, count = 0.0, 0
    for pos in range(n):
        tokens, n_prompt = stream.sample(pos, seed=0)
        loss, k = middle_loss(model, tokens, n_prompt)
        total += loss.item()
        count += k
    return total / count


def _train(model, work, stream, max_steps, **kw):
    return finetune(model, work, stream, 1000 * LENGTH, lr=LR, accum=ACCUM, max_steps=max_steps, log=None, **kw)


def test_loss_goes_down(tmp_path, data_dir, tiny_teacher):
    stream = FimStream(data_dir)
    model = _model(tiny_teacher)
    before = _mean_loss(model, stream)
    _train(model, tmp_path / "work", stream, 40)
    assert _mean_loss(model, stream) < 0.8 * before


def test_loss_covers_only_the_middle(data_dir, tiny_teacher):
    stream = FimStream(data_dir)
    model = _model(tiny_teacher, mx.float32)
    tokens, n_prompt = stream.sample(0, seed=0)
    loss, count = middle_loss(model, tokens, n_prompt, checkpoint=True)
    assert count == len(tokens) - n_prompt == LENGTH // 2
    logits = model(mx.array(tokens)[None])[0].astype(mx.float32)
    logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    ref = -sum(logp[p - 1, int(tokens[p])].item() for p in range(n_prompt, len(tokens)))
    assert loss.item() == pytest.approx(ref, rel=1e-4)
    full = -sum(logp[p - 1, int(tokens[p])].item() for p in range(1, len(tokens)))
    assert abs(full - ref) > 1e-3


def test_output_folder_loads_back_with_the_same_logits(tmp_path, data_dir, tiny_teacher):
    stream = FimStream(data_dir)
    model = _model(tiny_teacher)
    _train(model, tmp_path / "work", stream, 3)
    tok, _ = load_tokenizer()
    out = write_model(model, tmp_path / "teacher-ft", asdict(model.args), tok)
    assert not (tmp_path / "teacher-ft.tmp").exists()
    tokens, _ = stream.sample(0, seed=0)
    x = mx.array(tokens)[None]
    want = np.array(model(x).astype(mx.float32))
    loaded, _ = mlx_lm_load(str(out))
    np.testing.assert_array_equal(np.array(loaded(x).astype(mx.float32)), want)
    from_eval, _, _ = load_model(str(out))
    np.testing.assert_array_equal(np.array(from_eval(x).astype(mx.float32)), want)
    # A second write replaces the folder.
    write_model(model, out, asdict(model.args), tok)
    assert (out / "config.json").exists() and not (tmp_path / "teacher-ft.old").exists()


def test_resume_continues_the_step_count(tmp_path, data_dir, tiny_teacher):
    stream = FimStream(data_dir)
    work = tmp_path / "work"
    trained = _model(tiny_teacher)
    state = _train(trained, work, stream, 3, seed=5)
    assert state["step"] == 3 and latest_checkpoint(work / "checkpoints").name == "step-3"
    saved = {k: np.array(v.astype(mx.float32)) for k, v in tree_flatten(trained.parameters())}
    # The restored weights are equal to the saved weights.
    model = _model(tiny_teacher)
    assert _train(model, work, stream, 0, seed=99)["step"] == 3
    restored = dict(tree_flatten(model.parameters()))
    assert restored.keys() == saved.keys()
    for k, want in saved.items():
        np.testing.assert_array_equal(np.array(restored[k].astype(mx.float32)), want, err_msg=k)
    # The restored AdamW state has the stored step.
    opt = Fp32AdamW(learning_rate=LR)
    assert load_latest(work / "checkpoints", prepare(_model(tiny_teacher)), opt)["step"] == 3
    assert int(opt.state["step"].item()) == 3
    state = _train(model, work, stream, 2, seed=99)
    assert state["step"] == 5
    assert state["data_pos"] == 5 * ACCUM
    assert state["seed"] == 5
    assert state["tokens"] == 5 * ACCUM * LENGTH
    assert latest_checkpoint(work / "checkpoints").name == "step-5"


def test_embedding_is_frozen_and_the_rest_trains(tmp_path, data_dir, tiny_teacher):
    stream = FimStream(data_dir)
    model = _model(tiny_teacher)
    emb = np.array(model.model.embed_tokens.weight.astype(mx.float32))
    q = np.array(model.model.layers[0].self_attn.q_proj.weight.astype(mx.float32))
    _train(model, tmp_path / "work", stream, 2)
    np.testing.assert_array_equal(np.array(model.model.embed_tokens.weight.astype(mx.float32)), emb)
    assert not np.array_equal(np.array(model.model.layers[0].self_attn.q_proj.weight.astype(mx.float32)), q)
    assert model.model.embed_tokens.weight.dtype == mx.bfloat16


def test_optimizer_state_is_float32_for_bf16_weights(tiny_teacher):
    model = prepare(_model(tiny_teacher))
    opt = Fp32AdamW(learning_rate=LR)
    opt.init(model.trainable_parameters())
    for key, value in tree_flatten(opt.state):
        if key.endswith(".m") or key.endswith(".v"):
            assert value.dtype == mx.float32, key
    assert not any("embed_tokens" in k for k, _ in tree_flatten(opt.state))


def test_stochastic_rounding_keeps_small_updates():
    # 1.0 - 1e-4 is not a bf16 value. Round to nearest gives 1.0 and loses the update.
    x = mx.full((200_000,), 1.0 - 1e-4, dtype=mx.float32)
    assert mx.all(x.astype(mx.bfloat16) == 1.0).item()
    r = stochastic_round_bf16(x)
    assert r.dtype == mx.bfloat16
    vals = set(np.unique(np.array(r.astype(mx.float32))).tolist())
    assert vals <= {1.0, 1.0 - 2**-8}
    assert mx.mean(r.astype(mx.float32)).item() == pytest.approx(1.0 - 1e-4, abs=2e-5)
    # bf16 values stay the same.
    y = mx.array([0.5, -3.0, 0.0, 1.0 - 2**-8], dtype=mx.float32)
    assert np.array_equal(np.array(stochastic_round_bf16(y).astype(mx.float32)), np.array(y))


def test_heldout_split_is_refused(tmp_path):
    root = write_sample_shards(tmp_path / "data", split="heldout")
    with pytest.raises(ValueError, match="heldout"):
        FimStream(root, "heldout")


def test_stream_returns_n_prompt_and_seeded_order(data_dir):
    stream = FimStream(data_dir)
    seen = sorted(stream.index(p, seed=3) for p in range(len(stream)))
    assert seen == list(range(len(stream)))
    tokens, n_prompt = stream.sample(0, seed=3)
    assert len(tokens) == LENGTH and n_prompt == LENGTH // 2


def test_finetune_uses_activation_checkpointing(monkeypatch, tmp_path, data_dir, tiny_teacher):
    import lbfim.train.finetune_teacher as ft

    seen = []
    real = ft.middle_loss

    def spy(model, tokens, n_prompt, checkpoint=False):
        seen.append(checkpoint)
        return real(model, tokens, n_prompt, checkpoint=checkpoint)

    monkeypatch.setattr(ft, "middle_loss", spy)
    _train(_model(tiny_teacher), tmp_path / "work", FimStream(data_dir), 1)
    assert seen and all(seen)


@pytest.mark.parametrize("name,dtype", [(None, mx.float32), ("float32", mx.float32), ("bfloat16", mx.bfloat16)])
def test_grad_sum_dtype(monkeypatch, tmp_path, data_dir, tiny_teacher, name, dtype):
    seen = set()
    real = Fp32AdamW.apply_single

    def spy(self, gradient, parameter, state):
        seen.add(gradient.dtype)
        return real(self, gradient, parameter, state)

    monkeypatch.setattr(Fp32AdamW, "apply_single", spy)
    kw = {} if name is None else {"grad_sum_dtype": getattr(mx, name)}
    _train(_model(tiny_teacher), tmp_path / "work", FimStream(data_dir), 1, **kw)
    assert seen == {dtype}


def test_bf16_grad_sum_loss_goes_down(tmp_path, data_dir, tiny_teacher):
    stream = FimStream(data_dir)
    model = _model(tiny_teacher)
    before = _mean_loss(model, stream)
    _train(model, tmp_path / "work", stream, 20, grad_sum_dtype=mx.bfloat16)
    assert _mean_loss(model, stream) < before


def test_finetune_parser_grad_sum_dtype():
    from lbfim.train.finetune_teacher import build_parser

    args = build_parser().parse_args(["--tokens", "10"])
    assert args.grad_sum_dtype == "float32"
    assert (args.out, args.work, args.data_dir) == ("runs/teacher-ft", "runs/teacher-ft-train", "data")
    args = build_parser().parse_args(["--tokens", "10", "--grad-sum-dtype", "bfloat16"])
    assert args.grad_sum_dtype == "bfloat16"
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--tokens", "10", "--grad-sum-dtype", "float16"])

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx.utils import tree_flatten

from lbfim.convert import convert_model, freeze_non_littlebit, littlebit_bits
from lbfim.littlebit import LittleBitLinear
from lbfim.memlimits import apply_memory_limits

mlx_lm = pytest.importorskip("mlx_lm")

apply_memory_limits()

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


@pytest.fixture(scope="module")
def converted():
    model, _ = mlx_lm.load("Qwen/Qwen2.5-Coder-0.5B")
    tokens = mx.array([[1, 2, 3, 4, 5, 6, 7, 8]])
    base_shape = model(tokens).shape
    n_weights = sum(
        m.weight.size
        for layer in model.model.layers
        for _, m in layer.named_modules()
        if isinstance(m, nn.Linear)
    )
    convert_model(model, 1.0)
    freeze_non_littlebit(model)
    return model, tokens, base_shape, n_weights


def test_logits_shape_matches_base(converted):
    model, tokens, base_shape, _ = converted
    out = model(tokens)
    mx.eval(out)
    assert out.shape == base_shape
    assert not mx.any(mx.isnan(out)).item()


def test_no_linear_left_in_layers(converted):
    model, *_ = converted
    for layer in model.model.layers:
        for name, m in layer.named_modules():
            assert not isinstance(m, nn.Linear), name
    attn = model.model.layers[0].self_attn
    assert isinstance(attn.q_proj, LittleBitLinear)
    assert "bias" in attn.q_proj
    assert isinstance(model.model.embed_tokens, nn.QuantizedEmbedding)
    assert model.model.embed_tokens.bits == 4
    assert model.model.embed_tokens.group_size == 64


def test_bits_per_weight(converted):
    model, _, _, n_weights = converted
    bits = littlebit_bits(model)
    assert 0.9 < bits["total"] / n_weights < 1.1
    assert bits["total"] == sum(v for k, v in bits.items() if k != "total")


def test_only_littlebit_parameters_train(converted):
    model, *_ = converted
    names = [k for k, _ in tree_flatten(model.trainable_parameters())]
    assert names
    for name in names:
        parts = name.split(".")
        assert parts[-2] in TARGETS, name
        assert parts[-1] in {"U", "V", "u1", "u2", "v1", "v2", "U_R", "V_R", "u1_R", "u2_R", "v1_R", "v2_R", "bias"}, name

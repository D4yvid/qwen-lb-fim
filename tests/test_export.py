import json

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.qwen2 import Model, ModelArgs

from conftest import _tiny_args
from lbfim.convert import convert_model
from lbfim.export import export, pack_signs
from lbfim.lbf_reader import dequantize_embedding, read_lbf, unpack_signs
from lbfim.train.e2e import write_final

EFF_BIT = 1.0
SIZE_LIMIT_MB = 140


@pytest.fixture(scope="module")
def exported(tmp_path_factory, make_student):
    run = tmp_path_factory.mktemp("run")
    student = make_student(EFF_BIT)
    write_final(student, run, EFF_BIT)
    out = run / "model.lbf"
    export(run, out)
    config, tensors = read_lbf(out)
    return student, out, config, tensors


def test_roundtrip_bits(exported):
    student, _, _, tensors = exported
    n = 0
    for name, value in tree_flatten(student.parameters()):
        if name.rsplit(".", 1)[-1] not in ("U", "V", "U_R", "V_R"):
            continue
        expected = np.where(np.array(value) < 0, -1.0, 1.0)
        got = unpack_signs(tensors[name], value.shape[1])
        np.testing.assert_array_equal(got, expected)
        n += 1
    assert n == 2 * 7 * 4


def test_pack_matches_reference_packer():
    import importlib.util

    import torch

    spec = importlib.util.spec_from_file_location(
        "binary_packer", "vendor/LittleBit/quantization/utils/binary_packer.py"
    )
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)

    rng = np.random.default_rng(0)
    signs = np.where(rng.standard_normal((5, 70)) < 0, -1, 1).astype(np.int8)
    expected = ref.binary_packer(torch.from_numpy(signs)).numpy().view(np.uint32)
    np.testing.assert_array_equal(pack_signs(signs.astype(np.float32)), expected)


ALIGN = 256


def test_alignment(exported):
    _, out, _, _ = exported
    with open(out, "rb") as f:
        assert f.read(8) == b"LBFIM\x00\x00\x01"
        length = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(length))
    assert 16 + length <= min(m["offset"] for m in header["tensors"].values())
    for name, m in header["tensors"].items():
        assert m["offset"] % ALIGN == 0, name
    assert out.stat().st_size % ALIGN == 0


def test_config(exported):
    _, _, config, tensors = exported
    args = config["model_args"]
    assert args["hidden_size"] == 64
    assert args["head_dim"] == 16
    assert args["num_key_value_heads"] == 2
    assert args["tie_word_embeddings"] is True
    assert config["eff_bit"] == EFF_BIT
    assert set(config["fim_tokens"]) == {"rep", "sep", "pre", "suf", "mid", "eot"}
    assert config["split_dims"]["model.layers.0.self_attn.q_proj"] == 8
    assert tensors["model.embed_tokens.weight"].dtype == np.uint32
    assert tensors["model.embed_tokens.scales"].dtype == np.float16
    assert tensors["model.layers.0.self_attn.q_proj.u1"].shape == (64,)


def _rms(x, w, eps):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * w


def _linear(t, prefix, x):
    """LittleBit linear from file tensors: y = branch + residual branch + bias."""
    y = 0
    for sfx in ("", "_R"):
        v2, v1 = t[f"{prefix}.v2{sfx}"].astype(np.float32), t[f"{prefix}.v1{sfx}"].astype(np.float32)
        u2, u1 = t[f"{prefix}.u2{sfx}"].astype(np.float32), t[f"{prefix}.u1{sfx}"].astype(np.float32)
        V = unpack_signs(t[f"{prefix}.V{sfx}"], v2.shape[0])
        U = unpack_signs(t[f"{prefix}.U{sfx}"], u2.shape[0])
        y = y + ((((x * v2) @ V.T) * (v1 * u2)) @ U.T) * u1
    if f"{prefix}.bias" in t:
        y = y + t[f"{prefix}.bias"].astype(np.float32)
    return y


def _rope(x, base):
    """Non-traditional rotary embedding. x has shape (heads, L, head_dim)."""
    d = x.shape[-1]
    freq = base ** (-np.arange(0, d, 2) / d)
    ang = np.arange(x.shape[1])[:, None] * freq[None, :]
    cos, sin = np.cos(ang), np.sin(ang)
    x1, x2 = x[..., : d // 2], x[..., d // 2 :]
    return np.concatenate([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1)


def _block0(config, t, tokens):
    a = config["model_args"]
    emb = config["embedding"]
    h = dequantize_embedding(
        t["model.embed_tokens.weight"][tokens],
        t["model.embed_tokens.scales"][tokens],
        t["model.embed_tokens.biases"][tokens],
        emb["group_size"],
        emb["bits"],
    )
    p = "model.layers.0"
    n_heads, n_kv, hd = a["num_attention_heads"], a["num_key_value_heads"], a["head_dim"]
    length = len(tokens)
    x = _rms(h, t[f"{p}.input_layernorm.weight"].astype(np.float32), a["rms_norm_eps"])
    q = _linear(t, f"{p}.self_attn.q_proj", x).reshape(length, n_heads, hd).transpose(1, 0, 2)
    k = _linear(t, f"{p}.self_attn.k_proj", x).reshape(length, n_kv, hd).transpose(1, 0, 2)
    v = _linear(t, f"{p}.self_attn.v_proj", x).reshape(length, n_kv, hd).transpose(1, 0, 2)
    q, k = _rope(q, a["rope_theta"]), _rope(k, a["rope_theta"])
    k, v = np.repeat(k, n_heads // n_kv, axis=0), np.repeat(v, n_heads // n_kv, axis=0)
    scores = q @ k.transpose(0, 2, 1) / np.sqrt(hd)
    scores = np.where(np.tril(np.ones((length, length), dtype=bool)), scores, -np.inf)
    scores = np.exp(scores - scores.max(-1, keepdims=True))
    att = (scores / scores.sum(-1, keepdims=True)) @ v
    att = att.transpose(1, 0, 2).reshape(length, n_heads * hd)
    h = h + _linear(t, f"{p}.self_attn.o_proj", att)
    x = _rms(h, t[f"{p}.post_attention_layernorm.weight"].astype(np.float32), a["rms_norm_eps"])
    gate = _linear(t, f"{p}.mlp.gate_proj", x)
    mlp = gate / (1 + np.exp(-gate)) * _linear(t, f"{p}.mlp.up_proj", x)
    return h + _linear(t, f"{p}.mlp.down_proj", mlp)


def test_reference_forward_from_file(exported):
    student, _, config, tensors = exported
    tokens = np.array([3, 17, 5, 60, 22, 9, 41, 0])
    ids = mx.array(tokens)[None]
    h = student.model.embed_tokens(ids)
    expected = np.array(student.model.layers[0](h, create_attention_mask(h, None)))[0]
    got = _block0(config, tensors, tokens)
    np.testing.assert_allclose(got, expected, atol=1e-2)


@pytest.mark.slow
def test_file_size(tmp_path):
    """The real 0.5B model at eff_bit 1.0 fits in 140 MB. The conversion takes about 6 minutes."""
    from mlx_lm.utils import load

    from lbfim.infill import MODEL_ID

    model, _ = load(MODEL_ID)
    model.set_dtype(mx.float32)
    convert_model(model, 1.0)
    write_final(model, tmp_path, 1.0)
    del model
    out = tmp_path / "model.lbf"
    export(tmp_path, out)
    size_mb = out.stat().st_size / 1e6
    print(f"file size: {size_mb:.1f} MB")
    assert size_mb < SIZE_LIMIT_MB

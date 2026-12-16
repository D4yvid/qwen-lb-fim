import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vendor" / "LittleBit"))
import quantization.utils  # noqa: E402,F401  (import order avoids a circular import)
from quantization.functions.binary import SmoothSign  # noqa: E402
from quantization.modules.littlebit import LittleBitLinear as RefLB  # noqa: E402

from lbfim.littlebit import LittleBitLinear  # noqa: E402


def _decaying_weight(n=896, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((n, n)).astype(np.float32)
    b = rng.standard_normal((n, n)).astype(np.float32)
    spec = (0.97 ** np.arange(n)).astype(np.float32)
    return (a * spec) @ b / np.sqrt(n)


def _what_mine(layer):
    total = 0
    for sfx in ("", "_R") if layer.residual else ("",):
        U = mx.where(getattr(layer, "U" + sfx) < 0, -1.0, 1.0)
        V = mx.where(getattr(layer, "V" + sfx) < 0, -1.0, 1.0)
        u1, u2 = getattr(layer, "u1" + sfx), getattr(layer, "u2" + sfx)
        v1, v2 = getattr(layer, "v1" + sfx), getattr(layer, "v2" + sfx)
        total = total + (U * u1.T * u2) @ (V * (v1.T * v2))
    return np.array(total)


def _what_ref(ref):
    total = 0
    for sfx in ("", "_R") if ref.residual else ("",):
        U = torch.where(getattr(ref, "U" + sfx) < 0, -1.0, 1.0)
        V = torch.where(getattr(ref, "V" + sfx) < 0, -1.0, 1.0)
        u1, u2 = getattr(ref, "u1" + sfx), getattr(ref, "u2" + sfx)
        v1, v2 = getattr(ref, "v1" + sfx), getattr(ref, "v2" + sfx)
        total = total + (U * (u1.t() @ u2)) @ (V * (v1.t() @ v2))
    return total.detach().numpy()


def _rel_err(w, w_hat):
    return float(np.linalg.norm(w - w_hat) / np.linalg.norm(w))


@pytest.mark.parametrize("eff_bit", [1.0, 0.3])
def test_init_error_close_to_reference(eff_bit):
    w = _decaying_weight()
    torch.manual_seed(0)
    lin = torch.nn.Linear(896, 896, bias=False)
    lin.weight.data = torch.tensor(w)
    lin.__class__ = RefLB
    lin.__quant_convert__(
        do_train=True, quant_func=SmoothSign, eff_bit=eff_bit, residual=True, use_itq=True
    )
    err_ref = _rel_err(w, _what_ref(lin))

    mine = LittleBitLinear.from_dense(mx.array(w), None, eff_bit, residual=True)
    assert mine.split_dim == lin.split_dim
    err_mine = _rel_err(w, _what_mine(mine))
    assert err_mine <= 1.05 * err_ref


def test_itq_lowers_error():
    w = _decaying_weight(n=256, seed=1)
    with_itq = LittleBitLinear.from_dense(mx.array(w), None, 1.0, itq_iters=50)
    no_itq = LittleBitLinear.from_dense(mx.array(w), None, 1.0, itq_iters=0)
    assert _rel_err(w, _what_mine(with_itq)) < _rel_err(w, _what_mine(no_itq))


def test_from_dense_keeps_bias_and_caps_split_dim():
    w = _decaying_weight(n=64, seed=2)[:, :32]
    bias = mx.arange(64).astype(mx.float32)
    layer = LittleBitLinear.from_dense(mx.array(w), bias, 2.0)
    assert layer.split_dim <= 32
    assert np.array_equal(np.array(layer.bias), np.array(bias))

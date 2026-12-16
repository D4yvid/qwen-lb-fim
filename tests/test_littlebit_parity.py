import sys
from contextlib import nullcontext
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vendor" / "LittleBit"))
import quantization.utils  # noqa: E402,F401  (import order avoids a circular import)
from quantization.functions.binary import SmoothSign  # noqa: E402
from quantization.modules.littlebit import LittleBitLinear as RefLB  # noqa: E402

from lbfim.littlebit import (  # noqa: E402
    LittleBitLinear,
    compute_eff_bits,
    estimate_split_dim,
    finalize_split_dim,
)

NAMES = ["U", "V", "u1", "u2", "v1", "v2"]


@pytest.mark.parametrize("a,b", [(896, 896), (896, 128), (896, 4864), (4864, 896)])
@pytest.mark.parametrize("eff_bit", [2.0, 1.0, 0.55, 0.3, 0.1])
@pytest.mark.parametrize("residual", [True, False])
def test_split_dim_matches_reference(a, b, eff_bit, residual):
    f = estimate_split_dim(a, b, eff_bit, residual)
    assert f == RefLB._estimate_split_dim(a, b, eff_bit, residual)
    s = finalize_split_dim(f)
    assert s == RefLB._finalize_split_dim(f, 1024, 8)
    assert compute_eff_bits(a, b, s, residual) == RefLB._compute_eff_bits(a, b, s, residual)
    assert s % 8 == 0 and s >= 8
    # The reference caps the final value at min(a, b).
    layer = torch.nn.Linear(a, b, bias=False, device="meta")
    layer.__class__ = RefLB
    with pytest.warns(UserWarning) if s > min(a, b) else nullcontext():
        layer.__quant_convert__(
            do_train=False, quant_func=SmoothSign, eff_bit=eff_bit, residual=residual
        )
    assert layer.split_dim == min(s, a, b)


def _make_pair(in_f, out_f, split, residual=True, seed=0):
    ref = torch.nn.Linear(in_f, out_f, bias=False, device="meta")
    ref.__class__ = RefLB
    ref.__quant_convert__(
        do_train=False, quant_func=SmoothSign, split_dim=split, residual=residual
    )
    assert ref.split_dim == split
    rng = np.random.default_rng(seed)
    mine = LittleBitLinear(in_f, out_f, split, bias=False, residual=residual)
    sfxs = ["", "_R"] if residual else [""]
    for sfx in sfxs:
        for n in NAMES:
            shape = tuple(getattr(ref, n + sfx).shape)
            arr = rng.standard_normal(shape).astype(np.float32)
            if n in ("u1", "u2", "v1", "v2"):
                arr = np.abs(arr) * 0.1 + 0.05
            setattr(ref, n + sfx, torch.nn.Parameter(torch.tensor(arr)))
            setattr(mine, n + sfx, mx.array(arr))
    return ref, mine, sfxs


def test_forward_matches_reference():
    ref, mine, _ = _make_pair(896, 640, 64)
    x = np.random.default_rng(1).standard_normal((3, 896)).astype(np.float32)
    y_ref = ref(torch.tensor(x)).detach().numpy()
    y = np.array(mine(mx.array(x)))
    np.testing.assert_allclose(y, y_ref, atol=1e-4, rtol=1e-4)


def test_backward_matches_reference():
    # Small alpha-sensitive inputs: keep |x| small so tanh does not saturate everywhere.
    ref, mine, _ = _make_pair(96, 80, 16, seed=3)
    for n in ("U", "V"):
        for sfx in ("", "_R"):
            p = getattr(ref, n + sfx)
            small = (p.detach() * 0.01).clone()
            setattr(ref, n + sfx, torch.nn.Parameter(small))
            setattr(mine, n + sfx, mx.array(small.numpy()))
    x = np.random.default_rng(2).standard_normal((3, 96)).astype(np.float32)
    w = np.random.default_rng(4).standard_normal((3, 80)).astype(np.float32)

    (ref(torch.tensor(x)) * torch.tensor(w)).sum().backward()

    def loss(params):
        mine.update(params)
        return (mine(mx.array(x)) * mx.array(w)).sum()

    grads = mx.grad(loss)(mine.trainable_parameters())
    for n in ["V", "U", "v1", "u1"]:
        g_ref = getattr(ref, n).grad.numpy()
        g = np.array(grads[n])
        assert np.abs(g_ref).max() > 0
        np.testing.assert_allclose(g, g_ref, rtol=1e-3, atol=1e-5 * np.abs(g_ref).max())

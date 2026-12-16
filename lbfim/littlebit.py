"""LittleBit linear layer and SmoothSign in MLX.

Same math as SamsungLabs/LittleBit `quantization/modules/littlebit.py` and
`quantization/functions/binary.py`.
"""

from functools import lru_cache

import mlx.core as mx
import mlx.nn as nn
import numpy as np


@lru_cache(maxsize=None)
def _smooth_sign_fn(alpha: float):
    @mx.custom_function
    def f(x):
        return mx.where(x < 0, -1.0, 1.0).astype(x.dtype)

    @f.vjp
    def f_vjp(primals, cotangent, output):
        x = primals[0] if isinstance(primals, (tuple, list)) else primals
        return cotangent * alpha * (1 - mx.tanh(alpha * x) ** 2)

    return f


def smooth_sign(x: mx.array, alpha: float = 100.0) -> mx.array:
    """Forward: +1 where x >= 0, else -1. Backward: g * alpha * (1 - tanh(alpha * x)^2)."""
    return _smooth_sign_fn(float(alpha))(x)


def estimate_split_dim(a, b, eff_bit, residual):
    """Initial (float) split dim for a bit target. None when there is no target."""
    if eff_bit is None or a * b == 0:
        return None
    base = a + b + 16
    if residual:
        numerator = a * b * eff_bit - 32 * (a + b)
        denominator = 2 * base
    else:
        numerator = a * b * eff_bit - 16 * (a + b)
        denominator = base
    return numerator / denominator if denominator else None


def finalize_split_dim(f, default=1024, min_dim=8):
    """Round down to a multiple of 8, with a minimum."""
    cand = f if f is not None else default
    cand = int(cand) if cand is not None else 0
    cand = (cand // 8) * 8
    if cand == 0:
        cand = min_dim
    return max(cand, min_dim)


def split_dim_for(in_features, out_features, eff_bit, residual=True):
    """Split dim for a bit target: multiple of 8, minimum 8, cap min(in, out)."""
    split = finalize_split_dim(estimate_split_dim(in_features, out_features, eff_bit, residual))
    return min(split, in_features, out_features)


def compute_eff_bits(a, b, s, residual):
    """Effective bits per weight for split dim s."""
    if a * b == 0:
        return float("inf")
    if residual:
        num = s * 2 * (a + b + 16) + 32 * (a + b)
    else:
        num = s * (a + b + 16) + 16 * (a + b)
    return num / (a * b)


class LittleBitLinear(nn.Module):
    """y = ((((x * v2) @ sign(V).T) * (v1 * u2)) @ sign(U).T) * u1, plus residual and bias."""

    def __init__(self, in_features, out_features, split_dim, bias=False, residual=True, alpha=100.0):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.split_dim = split_dim
        self.residual = residual
        self.alpha = alpha
        self._init_branch("", in_features, out_features, split_dim)
        if residual:
            self._init_branch("_R", in_features, out_features, split_dim)
        if bias:
            self.bias = mx.zeros((out_features,))

    @classmethod
    def from_dense(cls, W, bias, eff_bit, residual=True, itq_iters=50, seed=0):
        """Initialize from a dense (out, in) weight: SVD, ITQ, rank-one scales, then the residual branch."""
        return _build_from_dense(cls, W, bias, eff_bit, residual, itq_iters, seed)

    def _init_branch(self, sfx, a, b, s):
        setattr(self, "U" + sfx, mx.random.normal((b, s)))
        setattr(self, "V" + sfx, mx.random.normal((s, a)))
        setattr(self, "u1" + sfx, mx.ones((1, b)))
        setattr(self, "u2" + sfx, mx.ones((1, s)))
        setattr(self, "v1" + sfx, mx.ones((1, s)))
        setattr(self, "v2" + sfx, mx.ones((1, a)))

    def _branch(self, x, sfx):
        # The layer computes in the dtype of x. The sign and its surrogate
        # gradient use the stored (master) dtype of the latent weights.
        dt = x.dtype
        V = smooth_sign(getattr(self, "V" + sfx), self.alpha).astype(dt)
        U = smooth_sign(getattr(self, "U" + sfx), self.alpha).astype(dt)
        v2, v1 = getattr(self, "v2" + sfx).astype(dt), getattr(self, "v1" + sfx).astype(dt)
        u2, u1 = getattr(self, "u2" + sfx).astype(dt), getattr(self, "u1" + sfx).astype(dt)
        return ((((x * v2) @ V.T) * (v1 * u2)) @ U.T) * u1

    def __call__(self, x):
        y = self._branch(x, "")
        if self.residual:
            y = y + self._branch(x, "_R")
        if "bias" in self:
            y = y + self.bias.astype(x.dtype)
        return y


def _sign(x):
    return mx.where(x < 0, -1.0, 1.0).astype(x.dtype)


# Linear algebra for the init. MLX CPU linear algebra is slow on Linux and
# uses one core, so the init uses numpy (multi-threaded BLAS) for SVD and QR,
# and GPU matmuls (Newton-Schulz) for the ITQ Procrustes step.

_NS_TOL = 1e-5
_NS_CHECK_EVERY = 8
_NS_MAX_ITERS = 104  # 100 rounded up to a multiple of _NS_CHECK_EVERY
_itq_fallback_count = 0


def itq_fallbacks():
    """Number of ITQ Procrustes steps that used the numpy SVD because Newton-Schulz did not converge."""
    return _itq_fallback_count


def reset_itq_fallbacks():
    """Set the ITQ fallback count to zero."""
    global _itq_fallback_count
    _itq_fallback_count = 0


def _np32(x):
    return np.array(x.astype(mx.float32), dtype=np.float32)


def _svd(x):
    """Thin SVD with numpy on a float32 copy. Returns mx arrays u, s, vt."""
    u, s, vt = np.linalg.svd(_np32(x), full_matrices=False)
    return mx.array(u), mx.array(s), mx.array(vt)


def _qr(x):
    """QR with numpy on a float32 copy. Returns mx arrays q, r."""
    q, r = np.linalg.qr(_np32(x))
    return mx.array(q), mx.array(r)


@mx.compile
def _ns_block(y):
    """_NS_CHECK_EVERY Newton-Schulz steps, then max|Y^T Y - I| of the result."""
    for _ in range(_NS_CHECK_EVERY):
        y = 1.5 * y - 0.5 * (y @ (y.T @ y))
    err = mx.max(mx.abs(y.T @ y - mx.eye(y.shape[1], dtype=y.dtype)))
    return y, err


def _procrustes_newton_schulz(m):
    """Return (vt.T @ u.T, True) for svd(m) = u s vt, or (None, False) if Newton-Schulz does not converge.

    vt.T @ u.T is the transpose of the orthogonal polar factor of m. Newton-Schulz
    finds the polar factor with matmuls only, on the default stream in float32.
    The convergence check runs once per block of _NS_CHECK_EVERY steps, so there
    is one GPU-to-CPU sync per block.
    """
    y = m.astype(mx.float32)
    # A zero matrix stays zero, does not converge, and goes to the fallback.
    y = y / mx.maximum(mx.sqrt(mx.sum(y * y)), 1e-30)
    for _ in range(_NS_MAX_ITERS // _NS_CHECK_EVERY):
        y, err = _ns_block(y)
        if err.item() < _NS_TOL:
            return y.T, True
    return None, False


def _procrustes(m):
    """vt.T @ u.T for svd(m) = u s vt. Newton-Schulz first, numpy SVD as the fallback (counted)."""
    global _itq_fallback_count
    r, ok = _procrustes_newton_schulz(m)
    if ok:
        return r
    _itq_fallback_count += 1
    u, _, vt = _svd(m)
    return vt.T @ u.T


def _itq_rotation(x, iters, key):
    """Rotation R that makes sign(x @ R) close to x @ R. Orthogonal start, then Procrustes steps."""
    dim = x.shape[1]
    r, _ = _qr(mx.random.normal((dim, dim), key=key))
    for _ in range(iters):
        b = _sign(x @ r)
        r = _procrustes(b.T @ x)
        mx.eval(r)
    return r


def _rank_one(x):
    """Rank-one factors (1, rows) and (1, cols) of x, split evenly by sqrt of the top singular value."""
    u, s, vt = _svd(x)
    root = mx.sqrt(s[0])
    a, b = u[:, 0] * root, vt[0] * root
    flip = mx.where(mx.sum(a) < 0, -1.0, 1.0)
    return (a * flip)[None, :], (b * flip)[None, :]


def _decompose(w, split_dim, itq_iters, key):
    """Return U, V, u1, u2, v1, v2 for one branch, in the order of the reference _decompose_matrix."""
    u, s, vt = _svd(w)
    root = mx.sqrt(s[:split_dim])
    U = u[:, :split_dim] * root
    V = root[:, None] * vt[:split_dim]
    if itq_iters > 0:
        r = _itq_rotation(mx.concatenate([U, V.T], axis=0), itq_iters, key)
        U, V = U @ r, r.T @ V
    v1, v2 = _rank_one(mx.abs(V))
    u1, u2 = _rank_one(mx.abs(U))
    return U, V, u1, u2, v1, v2


def _build_from_dense(cls, W, bias, eff_bit, residual, itq_iters, seed):
    out_f, in_f = W.shape
    split = split_dim_for(in_f, out_f, eff_bit, residual)
    layer = cls(in_f, out_f, split, bias=bias is not None, residual=residual)
    keys = mx.random.split(mx.random.key(seed), 2)
    rest = W.astype(mx.float32)
    for i, sfx in enumerate(("", "_R") if residual else ("",)):
        U, V, u1, u2, v1, v2 = _decompose(rest, split, itq_iters, keys[i])
        for name, val in zip(("U", "V", "u1", "u2", "v1", "v2"), (U, V, u1, u2, v1, v2)):
            setattr(layer, name + sfx, val)
        if residual and sfx == "":
            approx = (_sign(U) * u1.T * u2) @ (_sign(V) * (v1.T * v2))
            rest = rest - approx
    if bias is not None:
        layer.bias = bias
    mx.eval(layer.parameters())
    return layer


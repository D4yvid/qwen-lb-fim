"""Tests for the fast LittleBit init: Newton-Schulz Procrustes on the GPU, numpy SVD and QR."""

import time

import mlx.core as mx
import numpy as np
import pytest

import lbfim.littlebit as lb
from lbfim.littlebit import LittleBitLinear, split_dim_for

# The old init (MLX CPU SVD and QR). It is the reference for the error test.


def _old_itq_rotation(x, iters, key):
    dim = x.shape[1]
    r, _ = mx.linalg.qr(mx.random.normal((dim, dim), key=key), stream=mx.cpu)
    for _ in range(iters):
        b = lb._sign(x @ r)
        u, _, vt = mx.linalg.svd(b.T @ x, stream=mx.cpu)
        r = vt.T @ u.T
        mx.eval(r)
    return r


def _old_rank_one(x):
    u, s, vt = mx.linalg.svd(x, stream=mx.cpu)
    root = mx.sqrt(s[0])
    a, b = u[:, 0] * root, vt[0] * root
    flip = mx.where(mx.sum(a) < 0, -1.0, 1.0)
    return (a * flip)[None, :], (b * flip)[None, :]


def _old_decompose(w, split_dim, itq_iters, key):
    u, s, vt = mx.linalg.svd(w, stream=mx.cpu)
    root = mx.sqrt(s[:split_dim])
    U = u[:, :split_dim] * root
    V = root[:, None] * vt[:split_dim]
    if itq_iters > 0:
        r = _old_itq_rotation(mx.concatenate([U, V.T], axis=0), itq_iters, key)
        U, V = U @ r, r.T @ V
    v1, v2 = _old_rank_one(mx.abs(V))
    u1, u2 = _old_rank_one(mx.abs(U))
    return U, V, u1, u2, v1, v2


def _old_from_dense(W, eff_bit, residual=True, itq_iters=50, seed=0):
    out_f, in_f = W.shape
    split = split_dim_for(in_f, out_f, eff_bit, residual)
    keys = mx.random.split(mx.random.key(seed), 2)
    rest = W.astype(mx.float32)
    total = mx.zeros_like(rest)
    for i in range(2 if residual else 1):
        U, V, u1, u2, v1, v2 = _old_decompose(rest, split, itq_iters, keys[i])
        approx = (lb._sign(U) * u1.T * u2) @ (lb._sign(V) * (v1.T * v2))
        total = total + approx
        rest = rest - approx
    mx.eval(total)
    return np.array(total)


def _what(layer):
    total = 0
    for sfx in ("", "_R") if layer.residual else ("",):
        U, V = lb._sign(getattr(layer, "U" + sfx)), lb._sign(getattr(layer, "V" + sfx))
        u1, u2 = getattr(layer, "u1" + sfx), getattr(layer, "u2" + sfx)
        v1, v2 = getattr(layer, "v1" + sfx), getattr(layer, "v2" + sfx)
        total = total + (U * u1.T * u2) @ (V * (v1.T * v2))
    return np.array(total)


def _rel_err(w, w_hat):
    return float(np.linalg.norm(w - w_hat) / np.linalg.norm(w))


@pytest.mark.parametrize("n", [64, 512])
def test_newton_schulz_matches_svd_procrustes(n):
    rng = np.random.default_rng(n)
    q1, _ = np.linalg.qr(rng.standard_normal((n, n)))
    q2, _ = np.linalg.qr(rng.standard_normal((n, n)))
    s = np.linspace(1.0, 10.0, n)
    m = ((q1 * s) @ q2).astype(np.float32)
    u, _, vt = np.linalg.svd(m)
    expected = vt.T @ u.T
    r, ok = lb._procrustes_newton_schulz(mx.array(m))
    assert ok
    assert np.abs(np.array(r) - expected).max() < 1e-4


def test_newton_schulz_checks_every_8_iterations_and_matches_svd(monkeypatch):
    assert lb._NS_CHECK_EVERY == 8
    assert lb._NS_MAX_ITERS % 8 == 0 and lb._NS_MAX_ITERS >= 100
    checks = []
    real_block = lb._ns_block
    monkeypatch.setattr(lb, "_ns_block", lambda y: checks.append(1) or real_block(y))
    rng = np.random.default_rng(7)
    q1, _ = np.linalg.qr(rng.standard_normal((256, 256)))
    q2, _ = np.linalg.qr(rng.standard_normal((256, 256)))
    m = ((q1 * np.linspace(0.5, 20.0, 256)) @ q2).astype(np.float32)
    u, _, vt = np.linalg.svd(m)
    r, ok = lb._procrustes_newton_schulz(mx.array(m))
    assert ok
    assert 1 <= len(checks) <= lb._NS_MAX_ITERS // 8
    assert np.abs(np.array(r) - vt.T @ u.T).max() < 1e-4


def test_newton_schulz_reports_no_convergence_for_singular_matrix():
    m = np.zeros((16, 16), dtype=np.float32)
    m[0, 0] = 1.0
    _, ok = lb._procrustes_newton_schulz(mx.array(m))
    assert not ok


def test_procrustes_falls_back_to_svd_and_counts(monkeypatch):
    monkeypatch.setattr(lb, "_procrustes_newton_schulz", lambda m: (None, False))
    lb.reset_itq_fallbacks()
    m = np.random.default_rng(0).standard_normal((8, 8)).astype(np.float32)
    r = lb._procrustes(mx.array(m))
    u, _, vt = np.linalg.svd(m)
    assert np.abs(np.array(r) - vt.T @ u.T).max() < 1e-5
    assert lb.itq_fallbacks() == 1
    lb.reset_itq_fallbacks()
    assert lb.itq_fallbacks() == 0


def test_from_dense_error_close_to_old_cpu_init():
    w = np.random.default_rng(0).standard_normal((256, 512)).astype(np.float32) / 16
    err_old = _rel_err(w, _old_from_dense(mx.array(w), 2.0))
    err_new = _rel_err(w, _what(LittleBitLinear.from_dense(mx.array(w), None, 2.0)))
    assert abs(err_new - err_old) <= 0.01 * err_old


@pytest.mark.slow
def test_from_dense_mlp_linear_time_guard():
    w = mx.array(np.random.default_rng(0).standard_normal((896, 4864)).astype(np.float32) / 30)
    start = time.perf_counter()
    LittleBitLinear.from_dense(w, None, 2.0)
    assert time.perf_counter() - start < 120


def test_convert_model_logs_itq_fallbacks_once_per_layer(capsys):
    from mlx_lm.models.qwen2 import Model, ModelArgs

    from lbfim.convert import convert_model

    args = ModelArgs(
        model_type="qwen2", hidden_size=64, num_hidden_layers=2, intermediate_size=128,
        num_attention_heads=4, num_key_value_heads=2, rms_norm_eps=1e-6, vocab_size=64,
        tie_word_embeddings=True,
    )
    convert_model(Model(args), 1.0)
    lines = [ln for ln in capsys.readouterr().out.splitlines() if "itq fallbacks" in ln]
    assert lines == ["layer 0: itq fallbacks 0", "layer 1: itq fallbacks 0"]

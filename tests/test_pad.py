"""Task 21: each training forward pass pads the sequence to a multiple of 128.

MLX CUDA uses its memory-efficient attention only for such lengths. The
reference for each test is the same stage with PAD_MULTIPLE set to 1 (no
padding). A spy on nn.Embedding records the forward lengths, so a test fails
when a stage does not pad.
"""

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten
from mlx_lm.models.qwen2 import Model

from conftest import VOCAB, _tiny_args
from lbfim import teacher
from lbfim.train import pad
from lbfim.train.blockwise import block_mse, teacher_block_io
from lbfim.train.e2e import e2e_loss, teacher_hidden
from lbfim.train.finetune_teacher import middle_loss
from lbfim.train.pad import EOT_ID, pad_id_for, pad_to_multiple

LENGTHS = [100, 128, 129, 300]
K = 8


def _tokens(n, seed=0):
    return np.random.default_rng([seed, n]).integers(0, VOCAB, size=n).astype(np.int32)


@pytest.fixture
def lengths_seen(monkeypatch):
    """The sequence length of each embedding call (dense and 4-bit student embeddings)."""
    seen = []
    for cls in (nn.Embedding, nn.QuantizedEmbedding):

        def spy(self, x, real=cls.__call__):
            seen.append(x.shape[-1])
            return real(self, x)

        monkeypatch.setattr(cls, "__call__", spy)
    return seen


def _unpadded(monkeypatch, fn):
    with monkeypatch.context() as m:
        m.setattr(pad, "PAD_MULTIPLE", 1)
        return fn()


@pytest.mark.parametrize("n", [1, 100, 127, 128, 129, 300, 8191, 8192])
def test_padded_length_is_a_multiple_of_128(n):
    padded, n_real = pad_to_multiple(np.arange(n, dtype=np.int32) % 7, pad_id=5)
    assert n_real == n
    assert len(padded) % 128 == 0
    assert n <= len(padded) < n + 128
    assert np.array_equal(padded[:n], np.arange(n) % 7)
    assert np.all(padded[n:] == 5)


def test_pad_id_is_end_of_text_when_the_vocab_has_it(tiny_teacher):
    assert EOT_ID == 151643
    assert pad_id_for(tiny_teacher) == 0  # the tiny vocab (64) has no id 151643
    big = Model(_tiny_args())
    big.args.vocab_size = 151936
    assert pad_id_for(big) == EOT_ID


@pytest.mark.parametrize("n", LENGTHS)
def test_middle_loss_is_the_same_with_padding(monkeypatch, lengths_seen, tiny_teacher, n):
    model = Model(_tiny_args())
    model.load_weights(tree_flatten(tiny_teacher.parameters()))
    model.set_dtype(mx.float32)
    tokens, n_prompt = _tokens(n), n // 2
    ref, ref_count = _unpadded(monkeypatch, lambda: middle_loss(model, tokens, n_prompt, checkpoint=True))
    lengths_seen.clear()
    got, count = middle_loss(model, tokens, n_prompt, checkpoint=True)
    assert lengths_seen and all(L % 128 == 0 for L in lengths_seen)
    assert count == ref_count == n - n_prompt
    assert np.allclose(got.item(), ref.item(), rtol=1e-4)


@pytest.mark.parametrize("n", LENGTHS)
def test_teacher_rows_are_the_same_with_padding(monkeypatch, lengths_seen, tiny_teacher, n):
    tokens = _tokens(n)
    ref_ids, ref_top = _unpadded(monkeypatch, lambda: teacher._teacher_rows(tiny_teacher, tokens, K))
    lengths_seen.clear()
    ids, top = teacher._teacher_rows(tiny_teacher, tokens, K)
    assert lengths_seen and all(L % 128 == 0 for L in lengths_seen)
    assert ids.shape == ref_ids.shape == (n, K)
    assert top.dtype == np.float16
    assert np.allclose(top.astype(np.float32), ref_top.astype(np.float32), atol=1e-2)


@pytest.mark.parametrize("n", LENGTHS)
@pytest.mark.parametrize("l2l", [False, True])
def test_e2e_loss_is_the_same_with_padding(monkeypatch, lengths_seen, tiny_teacher, make_student, n, l2l):
    student = make_student(4.0)
    tokens = _tokens(n)
    ids, t_logits = teacher._teacher_rows(tiny_teacher, tokens, K)

    def loss():
        target = teacher_hidden(tiny_teacher, tokens) if l2l else None
        if l2l:
            assert all(t.shape[1] == n for t in target)
        return e2e_loss(student, tokens, ids, t_logits, target, checkpoint=True)

    ref = _unpadded(monkeypatch, loss)
    lengths_seen.clear()
    got = loss()
    assert lengths_seen and all(L % 128 == 0 for L in lengths_seen)
    assert np.allclose(got.item(), ref.item(), rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("n", LENGTHS)
def test_block_mse_is_the_same_with_padding(monkeypatch, lengths_seen, tiny_teacher, make_student, n):
    student = make_student(4.0)
    tokens = _tokens(n)

    def loss():
        h_in, target = teacher_block_io(tiny_teacher, tokens, 1)
        assert target.shape[1] == n
        return block_mse(student, 1, h_in, target)

    ref = _unpadded(monkeypatch, loss)
    lengths_seen.clear()
    got = loss()
    assert lengths_seen and all(L % 128 == 0 for L in lengths_seen)
    assert np.allclose(got.item(), ref.item(), rtol=1e-3)

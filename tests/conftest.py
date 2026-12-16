import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten
from mlx_lm.models.qwen2 import Model, ModelArgs

from lbfim.convert import convert_model

VOCAB = 64


def _tiny_args():
    return ModelArgs(
        model_type="qwen2",
        hidden_size=64,
        num_hidden_layers=2,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        rms_norm_eps=1e-6,
        vocab_size=VOCAB,
        tie_word_embeddings=True,
    )


@pytest.fixture(scope="module")
def tiny_teacher():
    """Tiny dense Qwen2 teacher in fp16."""
    mx.random.seed(0)
    model = Model(_tiny_args())
    model.set_dtype(mx.float16)
    mx.eval(model.parameters())
    return model


@pytest.fixture(scope="module")
def make_student(tiny_teacher):
    """Factory for converted students. Students with the same eff_bit start from the same weights."""
    converted = {}

    def make(eff_bit=1.0):
        if eff_bit not in converted:
            first = Model(_tiny_args())
            first.load_weights(tree_flatten(tiny_teacher.parameters()))
            first.set_dtype(mx.float32)
            convert_model(first, eff_bit)
            converted[eff_bit] = tree_flatten(first.parameters())
        model = Model(_tiny_args())
        model.set_dtype(mx.float32)
        convert_model(model, eff_bit, init=False)
        model.load_weights(converted[eff_bit])
        mx.eval(model.parameters())
        return model

    return make


def write_sample_shards(root, split="train", n_shards=2, per_shard=8, length=16, seed=0):
    """Fake sample shards: fixed-length random samples."""
    rng = np.random.default_rng(seed)
    d = root / "samples" / split
    d.mkdir(parents=True, exist_ok=True)
    for shard in range(n_shards):
        offsets = np.arange(per_shard + 1, dtype=np.int64) * length
        tokens = rng.integers(0, VOCAB, size=int(offsets[-1])).astype(np.int32)
        n_prompt = np.full(per_shard, length // 2, dtype=np.int32)
        np.savez(d / f"{shard:05d}.npz", tokens=tokens, offsets=offsets, n_prompt=n_prompt)
    return root

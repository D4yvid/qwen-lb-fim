import mlx.core as mx
import numpy as np
from mlx_lm.models.qwen2 import Model, ModelArgs

from lbfim.teacher import TeacherShard, run_split, topk_kl, write_shard

VOCAB = 64


def _tiny_model():
    args = ModelArgs(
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
    model = Model(args)
    mx.eval(model.parameters())
    return model


def _fake_sample_shard(root, split, shard, lengths, seed=0):
    rng = np.random.default_rng(seed)
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    tokens = rng.integers(0, VOCAB, size=int(offsets[-1])).astype(np.int32)
    n_prompt = np.array([max(1, n // 2) for n in lengths], dtype=np.int32)
    d = root / "samples" / split
    d.mkdir(parents=True, exist_ok=True)
    np.savez(d / f"{shard:05d}.npz", tokens=tokens, offsets=offsets, n_prompt=n_prompt)
    return tokens, offsets


def _full_kl(student, teacher):
    log_t = teacher - mx.logsumexp(teacher, axis=-1, keepdims=True)
    log_s = student - mx.logsumexp(student, axis=-1, keepdims=True)
    return mx.sum(mx.exp(log_t) * (log_t - log_s), axis=-1)


def test_topk_kl_zero_when_equal():
    t = mx.random.normal((5, VOCAB)) * 3
    ids = mx.broadcast_to(mx.arange(VOCAB), (5, VOCAB))
    assert float(mx.abs(topk_kl(t, ids, t)).max()) < 1e-5


def test_topk_kl_zero_when_student_is_renormalized_teacher_topk():
    t = mx.random.normal((4, VOCAB))
    k = 8
    ids = mx.argsort(-t, axis=-1)[:, :k]
    t_top = mx.take_along_axis(t, ids, axis=-1)
    # Student that gives only the top-k set the teacher's relative weights.
    student = mx.full((4, VOCAB), -1e4)
    rows = mx.broadcast_to(mx.arange(4)[:, None], ids.shape)
    student[rows, ids] = t_top
    assert float(mx.abs(topk_kl(student, ids, t_top)).max()) < 1e-5


def test_topk_kl_full_k_equals_full_kl():
    t = mx.random.normal((6, VOCAB)) * 2
    s = mx.random.normal((6, VOCAB)) * 2
    ids = mx.broadcast_to(mx.arange(VOCAB), (6, VOCAB))
    # Shuffle the id order to check the gather.
    perm = mx.array(np.random.default_rng(1).permutation(VOCAB))
    ids = ids[:, perm]
    t_top = mx.take_along_axis(t, ids, axis=-1)
    got = topk_kl(s, ids, t_top)
    assert float(mx.abs(got - _full_kl(s, t)).max()) < 1e-4


def test_writer_reader_round_trip(tmp_path):
    tokens, offsets = _fake_sample_shard(tmp_path, "train", 0, [5, 3, 7])
    n = int(offsets[-1])
    ids = np.random.default_rng(2).integers(0, VOCAB, size=(n, 32)).astype(np.int32)
    logits = np.random.default_rng(3).normal(size=(n, 32)).astype(np.float16)
    out = tmp_path / "teacher" / "train" / "00000.npz"
    write_shard(out, ids, logits)
    assert not list(out.parent.glob("*.tmp*"))
    shard = TeacherShard(out, offsets)
    assert shard.n_samples == 3
    for i in range(3):
        a, b = shard.topk(i)
        lo, hi = offsets[i], offsets[i + 1]
        assert a.dtype == np.int32 and b.dtype == np.float16
        np.testing.assert_array_equal(a, ids[lo:hi])
        np.testing.assert_array_equal(b, logits[lo:hi])


def test_run_split_ignores_stale_temp_file(tmp_path):
    lengths = [6, 4]
    _, offsets = _fake_sample_shard(tmp_path, "train", 0, lengths)
    out_dir = tmp_path / "teacher" / "train"
    out_dir.mkdir(parents=True)
    stale = out_dir / "00000.tmp.npz"
    stale.write_bytes(b"half written")
    done = run_split(_tiny_model(), tmp_path, "train", 8)
    assert done == [out_dir / "00000.npz"]
    shard = TeacherShard(out_dir / "00000.npz", offsets)
    assert shard.topk(0)[0].shape == (6, 8)
    assert not stale.exists()
    assert [p.name for p in out_dir.glob("*.npz")] == ["00000.npz"]


def test_chunked_topk_matches_unchunked(monkeypatch):
    import lbfim.teacher as teacher

    model = _tiny_model()
    tokens = np.random.default_rng(5).integers(0, VOCAB, size=23).astype(np.int32)
    ref = teacher._teacher_rows(model, tokens, 8)
    monkeypatch.setattr(teacher, "CHUNK", 5)
    got = teacher._teacher_rows(model, tokens, 8)
    np.testing.assert_array_equal(ref[0], got[0])
    np.testing.assert_array_equal(ref[1], got[1])


def test_run_split_aligns_and_resumes(tmp_path):
    lengths = [6, 4, 9]
    tokens, offsets = _fake_sample_shard(tmp_path, "train", 0, lengths)
    _fake_sample_shard(tmp_path, "train", 1, [5], seed=1)
    model = _tiny_model()
    k = 8
    done = run_split(model, tmp_path, "train", k)
    assert len(done) == 2
    out0 = tmp_path / "teacher" / "train" / "00000.npz"
    shard = TeacherShard(out0, offsets)
    # Compare against a direct forward pass on the second sample.
    lo, hi = offsets[1], offsets[2]
    ref = model(mx.array(tokens[lo:hi])[None])[0].astype(mx.float16).astype(mx.float32)
    ids, logits = shard.topk(1)
    assert ids.shape == (hi - lo, k) and logits.shape == (hi - lo, k)
    ref_top = mx.sort(ref, axis=-1)[:, -k:]
    got = mx.sort(mx.array(logits.astype(np.float32)), axis=-1)
    assert float(mx.abs(ref_top - got).max()) < 0.05
    # The ids point at the logits in the reference.
    gathered = mx.take_along_axis(ref, mx.array(ids), axis=-1)
    assert float(mx.abs(gathered - mx.array(logits.astype(np.float32))).max()) < 0.05
    # Second run skips existing shards and leaves files untouched.
    mtime = out0.stat().st_mtime_ns
    assert run_split(model, tmp_path, "train", k) == []
    assert out0.stat().st_mtime_ns == mtime


def test_run_split_writes_to_teacher_dir(tmp_path):
    _, offsets = _fake_sample_shard(tmp_path, "train", 0, [6, 4])
    out_root = tmp_path / "teacher-1.5b"
    done = run_split(_tiny_model(), tmp_path, "train", 8, teacher_dir=out_root)
    assert done == [out_root / "train" / "00000.npz"]
    assert TeacherShard(done[0], offsets).topk(1)[0].shape == (4, 8)
    assert not (tmp_path / "teacher").exists()


def test_teacher_parser_defaults_and_teacher_dir():
    from lbfim.teacher import build_parser

    args = build_parser().parse_args(["--teacher", "t", "--split", "train"])
    assert args.teacher_dir is None and args.data_dir == "data" and args.k == 32
    args = build_parser().parse_args(["--teacher", "t", "--split", "train", "--teacher-dir", "data/teacher-1.5b"])
    assert args.teacher_dir == "data/teacher-1.5b"


def test_teacher_takes_8192_token_samples():
    import pytest

    import lbfim.teacher as teacher
    from lbfim.vimreq import PROFILES

    assert teacher.MAX_TOKENS == PROFILES["long"].n_ctx == 8192
    model = _tiny_model()
    ids, top = teacher._teacher_rows(model, np.zeros(8192, dtype=np.int32), 4)
    assert ids.shape == (8192, 4) and top.shape == (8192, 4)
    with pytest.raises(ValueError, match="limit is 8192"):
        teacher._teacher_rows(model, np.zeros(8193, dtype=np.int32), 4)

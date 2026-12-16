from dataclasses import replace

import mlx.core as mx
import numpy as np
import pytest

from lbfim.eval.generate import generate_ids, generate_ids_batch, generate_pieces, generate_pieces_batch
from lbfim.eval.run_eval import run_eval
from lbfim.infill import load_tokenizer

VOCAB = 64


@pytest.fixture(scope="module")
def tok_fim():
    return load_tokenizer()


def _prompts(n, seed=0, lo=3, hi=40):
    rng = np.random.default_rng(seed)
    return [rng.integers(0, VOCAB, size=int(rng.integers(lo, hi))).tolist() for _ in range(n)]


@pytest.mark.parametrize("which", ["teacher", "student"])
def test_batch_equals_unbatched(tiny_teacher, make_student, tok_fim, which):
    model = tiny_teacher if which == "teacher" else make_student(1.0)
    tok, fim = tok_fim
    prompts = _prompts(9)
    assert len({len(p) for p in prompts}) > 4
    want = [generate_ids(model, fim, p, max_new=24) for p in prompts]
    assert generate_ids_batch(model, fim, prompts, max_new=24) == want
    # A small prefill step makes the prefill run in many chunks.
    assert generate_ids_batch(model, fim, prompts, max_new=24, prefill_step=5) == want
    want_pieces = [generate_pieces(model, tok, fim, p, max_new=24) for p in prompts]
    assert generate_pieces_batch(model, tok, fim, prompts, max_new=24) == want_pieces


def test_batch_mixed_stop_at_once_and_max_new(tiny_teacher, tok_fim):
    tok, fim = tok_fim
    prompts = _prompts(20, seed=1)
    # Make the first greedy token of prompt 0 a stop token. Then find a
    # prompt that never makes that token in 128 steps.
    stop_id = mx.argmax(tiny_teacher(mx.array(prompts[0])[None])[0, -1]).item()
    fim_s = replace(fim, eot=stop_id)
    long = None
    for p in prompts[1:]:
        if len(generate_pieces(tiny_teacher, tok, fim_s, p, max_new=128)) == 128:
            long = p
            break
    assert long is not None
    got = generate_ids_batch(tiny_teacher, fim_s, [prompts[0], long], max_new=128)
    assert got[0] == [stop_id]
    assert got[1] == generate_ids(tiny_teacher, fim_s, long, max_new=128)
    assert len(got[1]) == 128
    pieces = generate_pieces_batch(tiny_teacher, tok, fim_s, [prompts[0], long], max_new=128)
    assert pieces[0] == [b""]
    assert pieces[1] == generate_pieces(tiny_teacher, tok, fim_s, long, max_new=128)


def test_run_eval_same_json_for_batch_sizes(tiny_teacher, tok_fim):
    tok, fim = tok_fim
    examples = [{
        "id": f"ex{i}", "lang": "python" if i % 2 else "go", "tokens": p,
        "expected": "x = 1", "crossfile": i % 3 == 0,
        "text": "def f():\n    \n", "cursor": 13,
    } for i, p in enumerate(_prompts(7, seed=2))]
    one = run_eval(tiny_teacher, tok, fim, examples, batch_size=1)
    four = run_eval(tiny_teacher, tok, fim, examples, batch_size=4)
    assert one == four
    assert [r["id"] for r in four["results"]] == [e["id"] for e in examples]

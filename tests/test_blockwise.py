import mlx.core as mx

from conftest import write_sample_shards
from lbfim.train.blockwise import SampleStream, block_mse, teacher_block_io, train_blockwise

LENGTH = 16
STEPS = 50
# At 1 bit, the 64-wide tiny layers get the minimum split dim (8). The fit then stops near
# 0.55 of the start MSE. 4 bits give the tiny layers enough rank to show the 2x drop.
EFF_BIT = 4.0
# The production rate (4e-5) moves the sign latents too little in 50 steps.
LR = 1e-3


def test_blockwise_loss_goes_down(tmp_path, tiny_teacher, make_student):
    stream = SampleStream(write_sample_shards(tmp_path / "data", length=LENGTH), "train")
    student = make_student(EFF_BIT)
    h_in, target = teacher_block_io(tiny_teacher, stream[0], 0)
    before = block_mse(student, 0, h_in, target).item()
    state = train_blockwise(
        student, tiny_teacher, stream, tmp_path / "ckpt", STEPS * LENGTH, lr=LR, max_steps=STEPS, log=None
    )
    assert state["step"] == STEPS and state["block"] == 1
    after = block_mse(student, 0, h_in, target).item()
    assert after < 0.5 * before, (before, after)


def test_teacher_input_is_teacher_hidden_state(tiny_teacher):
    tokens = mx.arange(10) % 64
    h_in, target = teacher_block_io(tiny_teacher, tokens, 1)
    h = tiny_teacher.model.embed_tokens(tokens[None])
    h0 = tiny_teacher.model.layers[0](h, "causal")
    # h_in is padded to 128 positions (lbfim.train.pad). Compare the real positions.
    assert h_in.shape[1] == 128
    assert mx.allclose(h_in[:, :10], h0).item()
    assert mx.allclose(target, tiny_teacher.model.layers[1](h0, "causal")).item()


def test_sample_stream_wraps(tmp_path):
    stream = SampleStream(write_sample_shards(tmp_path, n_shards=2, per_shard=3, length=4), "train")
    assert len(stream) == 6
    assert (stream[6] == stream[0]).all()
    assert len(stream[4]) == 4

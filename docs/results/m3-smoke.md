# M3: smoke run at eff_bit 1.0

Date: 2026-12-16. Hardware: Apple M2 Pro, 16 GB. Script: `scripts/smoke.sh`.
Logs: `runs/logs/smoke-*.log`. Run folders: `runs/smoke`, `runs/smoke-l2l`.

## Data warning

The data is Zig std only (1074 samples, 3.0M tokens, 5 shards). There is no Stack
data and no heldout split. So the **loss and the cross-file scores are provisional**.
The **speed and memory numbers are valid**, because they do not depend on the data
mix (the longest sample has 3969 tokens, close to the 4096 limit).

## Result (before Task 12b)

| Stage | Setting | Tokens | Wall time | tok/s | Peak memory |
|---|---|---:|---:|---:|---:|
| Block-wise | 24 blocks, 20k tokens per block | about 490k | 7.4 min (with model load) | about 1170 (wall) | 4.62 GB |
| End-to-end | 500k tokens, 23 steps | 505,552 | about 18 min | 465 | **9.67 GB** |
| End-to-end `--l2l` | 21 steps, copy of the block-wise run | 462,921 | about 21 min | 353 | **10.75 GB** |

The tok/s of the block-wise log is a running mean that includes the per-block
setup. It fell from 12.5k to 4.1k over the run. Use the wall-time figure above.

- Block-wise MSE per block: it fell to about 0.03 for blocks 7 to 12 and rose to 0.6 to 1.3
  for blocks 21 to 23. The last blocks have large hidden states.
- End-to-end loss: 6.907 (step 10), 6.639 (step 20). It goes down, but it stays high.
- `--l2l` loss (KL plus 10 times the hidden-state MSE): 411.8 (step 10), 374.0 (step 20).
  It is not comparable with the loss without `--l2l`.

## Cross-file score (21 cases, editor view)

| Model | Pass rate | EM | ES |
|---|---:|---:|---:|
| Teacher (fp16 base, `runs/m0/NOTES.md`) | 9/21 = 0.429 | 0.429 | 0.656 |
| Student after smoke run | 0/21 = 0.000 | 0.000 | 0.007 |

The student produces no useful output. This is expected after 490k block-wise tokens and
500k end-to-end tokens, with the loss still near 6.6. The score is provisional and it says
nothing about the final quality. The heldout eval did not run (no heldout split).

## Problems found

1. **Peak memory is above 8 GB in end-to-end training.** The run uses 9.67 GB, and 10.75 GB
   with `--l2l`. The call `mx.set_memory_limit(8 * 2**30)` is a soft limit, so the run did not stop.
   The owner uses the Mac for daily work, so this needs a fix before the full sweep.
   Candidates: a bf16 student, a smaller sequence length, or more recomputation. The
   block-wise stage uses 4.62 GB and is safe.
2. **The first end-to-end run crashed.** Error: `[METAL] Command buffer execution failed:
   Impacting Interactivity`. The macOS GPU watchdog stopped a long command buffer. A second run
   with the same command finished. The sweep must resume from checkpoints after such a crash.
   The `--l2l` run also finished without this error.
3. The 30-minute checkpoint did not trigger in the end-to-end smoke runs (they are shorter),
   so the final write was the only checkpoint test here.

## Time estimate for the full sweep (before Task 12b, superseded by the estimate below)

Assumptions: speeds above, one run at a time, the Mac not used for other heavy work.

| Part | Per bit target | 4 targets (1.0, 0.55, 0.3, 0.1) |
|---|---:|---:|
| Block-wise, 2M tokens per block (100 times the smoke run) | about 12 h | about 49 h |
| End-to-end, 100M tokens at 465 tok/s | about 60 h | about 239 h |
| Total, without `--l2l` | about 72 h (3 days) | about 288 h (12 days) |
| End-to-end with `--l2l` at 353 tok/s: 79 h | about 91 h | about 364 h (15 days) |

The end-to-end stage is 80 percent of the time. The speeds may change at other bit targets,
because the split dimension changes. Options to cut the time: fewer end-to-end tokens (for
example 20M for the first test at 1.0 bit), and `--l2l` only if it gives a better score.
Because there are more tokens per run than Zig data (3.0M), the full run needs the Stack data
and it repeats the Zig data many times if the Stack data is not there.

## Fix for problems 1 to 3 (Task 12b)

Changes:

- The student computes in bf16 activations. The weights, the gradients and the AdamW state stay float32.
  The frozen RMSNorm weights are cast to bf16 during each micro-step only (`compute_dtype`).
- The vocabulary head runs on 128 positions at a time (it was 512).
- The gradient sum drops its references to the per-sample gradients before `mx.eval`.
- A failed stage with a Metal command-buffer error runs again, at most 5 more times
  (`lbfim/retry.py`, used by `lbfim/sweep.py` and `scripts/smoke.sh`). It resumes from its latest checkpoint.
- Block-wise and end-to-end runs save a checkpoint every 10 minutes (it was 30).

Measurements at sequence 4096 (`scripts/e2e_memory.py --from runs/smoke`: the longest
sample filled to 4096 tokens, 3 micro-steps and one optimizer update):

| Setting | Peak memory | tok/s |
|---|---:|---:|
| Before: float32, head 512 | 9.83 GB | 494 |
| After: bf16, head 128 | **6.96 GB** | 576 |
| After, `--l2l` | 8.07 GB | 414 |

Measurements with the real CLI and real data (`lbfim.train.e2e`, 250k tokens, copy of
`runs/smoke`, logs `runs/logs/mem-test-e2e*.log`):

| Setting | Peak memory | tok/s | Loss at step 10 |
|---|---:|---:|---:|
| Before (smoke run above) | 9.67 GB | 457 | 6.9072 |
| After | **7.00 GB** | 618 | 6.9103 |
| Before, `--l2l` | 10.75 GB | 353 | 411.8 |
| After, `--l2l` | 8.07 GB | 475 | 411.61 |

The `--l2l` speed after the fix is low by an unknown amount: the test suite ran at the same time.

## Smoke run after Task 12b (one run of `scripts/smoke.sh`)

Command: `RUN=runs/smoke2 bash scripts/smoke.sh`, one invocation, fresh run folder, exit code 0.
Logs: `runs/logs/smoke.log` and `runs/logs/smoke-*.log`. The data is still Zig std only (see Data warning).
**No retry happened**: the log has no `retry:` line.

| Stage | Wall time | tok/s | Peak memory | Gate (at most 8 GB) |
|---|---:|---:|---:|---|
| Block-wise, 20k tokens per block | 7.3 min | about 1170 (wall) | 4.62 GB | pass |
| End-to-end, 505,552 tokens | 13.8 min | 614 | **7.01 GB** | **pass** |
| End-to-end `--l2l`, 462,921 tokens | 14.6 min | 532 | 8.07 GB | not gated (above 8 GB) |

- End-to-end loss: 6.9103 (step 10), 6.6406 (step 20). This is the same as before Task 12b (6.9072, 6.6385).
- Cross-file pass rate: 0/21 (teacher 9/21). EM 0.000, ES 0.001.
- Heldout: skipped, no split.

## Sanity check at 4 bits

All KL values in the table come from `scripts/kl_probe.py`: pure KL (no `--l2l`) on the same 8 fixed samples.
The 4-bit end-to-end run lasted only 3 steps (50k tokens). The 1-bit run lasted 23 steps.

The question: does 0/21 at 1 bit mean "undertrained" or "pipeline bug"? I ran the same
recipe at `--eff-bit 4.0` (block-wise 20k tokens per block, then end-to-end 50k tokens, 3 steps).
`scripts/kl_probe.py` measures the mean top-k KL on 8 fixed samples.

| Model | KL on 8 fixed samples | Cross-file pass rate | ES |
|---|---:|---:|---:|
| Dense base model (check of data and loss) | 0.066 | 9/21 (teacher, m0) | 0.656 |
| 4 bits, after block-wise (start of end-to-end) | 3.731 | not measured | not measured |
| 4 bits, after only 3 end-to-end steps (`runs/bit4/final`) | 3.310 | 0/21 | 0.096 |
| 1 bit, after 23 end-to-end steps (`runs/smoke2/final`) | 6.08 | 0/21 | 0.001 |

Result: **inconclusive, with a warning.** The data and the loss are correct: the dense model has KL 0.066
on the stored teacher logits. The 4-bit student is better than the 1-bit student (KL 3.31 against 6.08 on the same 8 fixed samples, ES 0.096
against 0.001), so the bit target has the expected direction. But the 4-bit student is **not** close to the
teacher: 0/21 and KL 3.3. A correct pipeline at 4 bits with this much compression headroom should be much
closer. Two causes fit the numbers, and this test cannot tell them apart:

1. 20k tokens per block is too few, and the errors of the 24 blocks add up. The block-wise MSE
   of the last blocks is high (0.29 at block 22 at 4 bits, 1.33 at block 23 at 1 bit).
2. A bug in the LittleBit conversion or in the block-wise stage, in the student only.

Next check (not done here): the KL of the converted student before any training (init only), and the block-wise MSE
of block 0 against the quantization error of its weights. If a 4-bit block with init only has a large MSE,
the conversion is the cause. The 4-bit block-wise run peaked at 7.30 GB and was slower than at 1 bit
(a larger split dimension).

## Sweep time estimate with the measured speeds after Task 12b

Speeds: end-to-end 614 tok/s (`--l2l` 532 tok/s). Block-wise 7.3 min per 490k tokens (1 bit).

| Part | Per bit target | 4 targets (1.0, 0.55, 0.3, 0.1) |
|---|---:|---:|
| Block-wise, 2M tokens per block | about 12 h | about 49 h |
| End-to-end, 100M tokens at 614 tok/s | about 45 h | about 181 h |
| Total, without `--l2l` | about 57 h (2.4 days) | about 230 h (9.6 days) |
| Total, with `--l2l` (end-to-end 52 h) | about 64 h | about 258 h (10.8 days) |

The block-wise time is measured at 1 bit only. At 4 bits it was slower. Targets with a larger split
dimension take more time.

## Investigation of the 4-bit result

Source: `.superpowers/sdd/2026-12-16-littlebit-fim-training/investigation-1.md`. The KL values are the
`scripts/kl_probe.py` metric (8 fixed samples).

- **No bug found.** The LittleBit init of the MLX port matches the reference class within 0.01 in the relative
  weight error, for 28 layer cases. The compute paths agree.
- **The block-wise stage is undertrained.** 20k tokens per block gives only 7 to 8 optimizer steps per block.
  At eff 4.0 the KL is 9.69 at init, 3.73 at 20k tokens per block, and 1.53 at 100k tokens per block.
  The only change in the last run was 5 times more block-wise tokens.
- **eff 4.0 is not 4 bits per weight.** The split dimension is capped at min(in, out). The gate, up and down
  layers get 2.42 bits and the k and v layers get 2.61 bits. Only q and o get 4.00 bits. The mean is about 2.6 bits.

So the 0/21 score at 4 bits comes from too few block-wise tokens. The full sweep (2M tokens per block) uses 100 times more.

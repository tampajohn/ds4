# Two or three passes on the M5 Max

## Protocol

The [transition predictor](../README.md#predicting-the-value-of-one-more-loop) uses 96 original training examples plus 128 additional CRUXEval tasks. It reuses the 32 validation tasks. The previous held-out tasks remain excluded. The new live set has 20 unused CRUXEval and 12 unused LiveCodeBench execution v2 tasks. The first 24 alternate sources and the last eight are CRUXEval. All 320 task keys and prompt strings are unique. The added training tasks shift the source mix toward CRUXEval. These short direct-answer adaptations of published test sets are internal diagnostics. They do not establish performance on long coding sessions.

The third loop fixed 25 training examples and spoiled 13. On 186 of 224 it left correctness unchanged. The training mean gain was 0.054 per task, close to the 0.05 policy cost. On validation it fixed eight and spoiled one. Epoch 24 minimized validation cross-entropy. The free policy assigned 31 of 32 validation tasks to three passes and the packed policy assigned all 32. Both scored 19, equal to fixed three.

Core AI and PyTorch agreed on all 256 independent training and validation choices. Maximum logit difference was 0.00198. An isolated 5,729-call probe measured 0.517 ms median and 0.591 ms p95. Device-wide ANE power averaged 0.00070 W idle, 0.892 W active and 0.00071 W after. This supports ANE use in the probe. We did not measure whole-system energy savings.

## Live trial

Each policy sees the first C prompts twice, reversing order on the second run. The clock starts after tokenization and includes prefix processing, any Core AI and host scheduling, and GPU generation. The two fixed controls use the standard MLX path. Individual is the prior five-depth student. Free and packed use the same transition predictor with different scheduling rules. Correct/min divides total correct by total elapsed minutes over both runs. The repetitions measure the same tasks and C values overlap.

| C | Policy | Groups | Mean loops | Correct per run | Mean wall s | Correct/min |
|---:|:---|---:|---:|:---|---:|---:|
| 8 | 2 | 1 | 2.00 | 2, 2 | 1.84 | 65.3 |
| 8 | 3 | 1 | 3.00 | 3, 3 | 2.43 | 74.1 |
| 8 | individual | 3 | 2.12 | 3, 3 | 2.15 | 83.9 |
| 8 | free | 2 | 2.88 | 3, 3 | 2.40 | 74.9 |
| 8 | packed | 1 | 3.00 | 3, 3 | 2.71 | 66.5 |
| 16 | 2 | 1 | 2.00 | 3, 3 | 3.89 | 46.3 |
| 16 | 3 | 1 | 3.00 | 6, 6 | 4.72 | 76.3 |
| 16 | individual | 4 | 2.62 | 6, 6 | 4.44 | 81.1 |
| 16 | free | 2 | 2.94 | 6, 6 | 5.09 | 70.7 |
| 16 | packed | 1 | 3.00 | 6, 6 | 4.78 | 75.3 |
| 32 | 2 | 1 | 2.00 | 9, 9 | 7.20 | 75.0 |
| 32 | 3 | 1 | 3.00 | 16, 16 | 9.19 | 104.4 |
| 32 | individual | 5 | 2.56 | 15, 15 | 8.79 | 102.4 |
| 32 | free | 2 | 2.97 | 16, 16 | 9.24 | 103.9 |
| 32 | packed | 1 | 3.00 | 16, 16 | 9.33 | 102.9 |

At C=32 the third loop fixed 7 examples and spoiled 0. The fixes ranked 1, 4, 7, 10, 14, 30, 31 by predicted gain, highest first.

## Interpretation

Packing kept every batch together by sending every request through three loops. Free routing sent only one request per batch through two loops. Neither demonstrated a repeatable efficiency gain over fixed three. The prior five-depth controller had the highest observed correct/min at C=8 and C=16, with substantial timing variation. At C=32 the three-loop control scored highest by a narrow margin. Two runs do not establish a reliable speed ranking.

On the recorded fixed outputs, allocating a third loop to the highest-ranked 16 would have recovered five of seven improvements, yielding 14/32. Recovering all seven by rank would require 31 third passes. This is a retrospective calculation. The live outputs may change if regrouped. For a follow-up, prioritize training examples where depth actually changes correctness and calibrate on a representative sample before changing the scheduler. Retain fixed three as the control.

[Live timings and scores](pair_live.jsonl) · [Training and validation](pair_fit.json) · [Isolated power probe](pair_power.json)

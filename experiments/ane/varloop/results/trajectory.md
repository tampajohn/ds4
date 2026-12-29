# Adaptive loop experiments on an M5 Max, 128 GB

[Protocol, scheduler, assumptions and reproduction](../TRAJECTORY.md)

## Does the next-state forecast work?

The 192 training prompts include 16 improvements, eight regressions and 168 unchanged outcomes at three loops versus two. On 64 validation prompts the corresponding counts were seven, three and 54. A low-error latent forecast can coexist with poor prediction of final answer quality.

| Validation metric | Classification alone | With latent forecast loss |
|:---|---:|---:|
| Epoch selected | 1 | 14 |
| Three-way cross-entropy | 0.5247 | 0.5272 |
| Projected change MSE | 1.7922 | 0.2653 |
| Largest Core AI vs PyTorch output difference across 256 examples | 0.00181 | 0.00298 |
| Changed class winners | 0 | 0 |

The mean training change predicts the projected target at MSE 0.9498. Copying the previous state gives 1.4636. The trained forecast cuts error by 72% against the mean change. Classification did not improve. Each label refers to a full answer, while each example supplies 16 change vectors.

The isolated Core AI test recorded 5,834 calls at 0.510 ms median and 0.564 ms p95. Device-wide ANE power averaged 0.00059 W idle, 0.909 W active and 0.00071 W after. This supports ANE use and cannot prove exclusive placement or net system energy savings. Resuming the GPU after loop two matched uninterrupted logits exactly at admission and one more token on three prompts at both depths.

## Trial A — cost-based scheduling

Three distinct batches per C. C=8 and C=16 reuse prefixes of the C=32 batches. Individual and packed refer to the earlier students. The new control and coach see the same 4-bit model. Each fixed-depth baseline uses the corresponding precision. Times are measured after tokenization.

| Dense bits | C | Mode | Correct | Mean loops | Mean batch s | Correct/min |
|---:|---:|:---|---:|---:|---:|---:|
| 4 | 8 | 2 | 10/24 | 2.00 | 1.67 | 119.9 |
| 4 | 8 | 3 | 14/24 | 3.00 | 2.04 | 137.3 |
| 4 | 8 | control | 10/24 | 2.00 | 1.61 | 123.9 |
| 4 | 8 | coach | 10/24 | 2.00 | 1.64 | 121.9 |
| 4 | 16 | 2 | 18/48 | 2.00 | 3.13 | 114.9 |
| 4 | 16 | 3 | 24/48 | 3.00 | 4.13 | 116.3 |
| 4 | 16 | control | 18/48 | 2.00 | 3.07 | 117.2 |
| 4 | 16 | coach | 18/48 | 2.00 | 3.19 | 112.9 |
| 4 | 32 | 2 | 39/96 | 2.00 | 5.70 | 136.9 |
| 4 | 32 | 3 | 49/96 | 3.00 | 7.62 | 128.5 |
| 4 | 32 | control | 39/96 | 2.00 | 5.71 | 136.5 |
| 4 | 32 | coach | 39/96 | 2.00 | 5.86 | 133.2 |
| 6 | 8 | 2 | 12/24 | 2.00 | 1.75 | 137.5 |
| 6 | 8 | 3 | 14/24 | 3.00 | 2.45 | 114.5 |
| 6 | 8 | individual | 12/24 | 2.25 | 2.04 | 117.7 |
| 6 | 8 | packed | 14/24 | 3.00 | 2.48 | 112.9 |
| 6 | 16 | 2 | 20/48 | 2.00 | 3.19 | 125.4 |
| 6 | 16 | 3 | 25/48 | 3.00 | 4.43 | 112.8 |
| 6 | 16 | individual | 21/48 | 2.42 | 4.20 | 100.0 |
| 6 | 16 | packed | 25/48 | 3.00 | 4.40 | 113.6 |
| 6 | 32 | 2 | 42/96 | 2.00 | 5.74 | 146.3 |
| 6 | 32 | 3 | 50/96 | 3.00 | 7.77 | 128.7 |
| 6 | 32 | individual | 39/96 | 2.30 | 7.29 | 107.0 |
| 6 | 32 | packed | 50/96 | 3.00 | 7.65 | 130.8 |

The cost penalty suppressed every third pass for the new predictors. Both reproduced fixed two's outcome counts. The earlier packed student always chose three. At C=32 switching from six-bit to four-bit gained two and lost five solves at fixed two, and gained two and lost three at fixed three. Small timing differences between precision blocks are inconclusive.

## Trial B — matched loop budgets, shared GPU batch

A second, untouched set of 96 requests was run in three batches of 32. Each adaptive policy spends 16 third passes per batch. Fixed two and three use the same split-prefill and shared-decode harness as the adaptive policies. Shuffle allocates the extra passes randomly. Control uses the classification-only network. Coach uses the forecast loss. Observe adds asynchronous Core AI updates during decode. Serial runs the ranked allocation in separate GPU batches.

| Policy | Correct | Mean loops | Mean batch s | Decode s | Correct/min |
|:---|---:|---:|---:|---:|---:|
| 2 | 39/96 | 2.00 | 5.63 | 1.83 | 138.5 |
| 3 | 42/96 | 3.00 | 7.43 | 2.42 | 113.1 |
| shuffle | 42/96 | 2.50 | 7.01 | 2.46 | 119.8 |
| control | 39/96 | 2.50 | 6.60 | 2.14 | 118.2 |
| coach | 38/96 | 2.50 | 6.88 | 2.19 | 110.4 |
| observe | 38/96 | 2.50 | 6.77 | 2.25 | 112.2 |
| serial | 38/96 | 2.50 | 7.78 | 3.07 | 97.6 |

* Against 2, the coach policy gained 2 and lost 3 correct answers.
* Against 3, the coach policy gained 3 and lost 7 correct answers.
* Against shuffle, the coach policy gained 4 and lost 8 correct answers.
* Against control, the coach policy gained 3 and lost 4 correct answers.

All 96 coach assignments and per-task correctness flags matched serial and observe. Across the three batches the mixed coach used 6.56 s for decode versus 9.22 s serial, 28.8% less. Total time fell from 23.35 to 20.65 s, 11.6% less. Pipelined Core AI admission left 1.07–1.20 ms per batch waiting for results and ranking after the final submission. The observer made 93 additional calls across all batches. Its timing is within run-to-run variability. The observation stream has no feedback path to the current request.

These are different numerical execution paths. The initial eight-row test comparing mixed to two four-row runs had a maximum logit difference of 1.65 despite identical top choices. To isolate batch size, we ran two full eight-row homogeneous references with identical input tokens and selected the matching depth for each row. Against this reference the mixed batch differed by at most 0.184, and the serial split by 1.683. Both matched 32/32 greedy decisions over four steps. Full generations differed in length, with 1,054 output tokens for the coach versus 1,069 serial. The speed comparison includes those differences. No claim of identical distributions follows from this check.

## Trial C — ordered prediction and more weight for rare changes

The final controller uses ordered features and inverse-square-root class weights. Training selected epoch four. Validation projected MSE was 0.426 and cross-entropy 0.5285. Maximum Core AI difference was 0.00284 with no class changes. This trial uses a third disjoint set of 96 prompts. Hindsight is an offline diagnostic using labels, timed only for its final rerun. It cannot be deployed.

| Policy | Correct | Mean loops | Mean batch s | Decode s | Correct/min |
|:---|---:|---:|---:|---:|---:|
| 2 | 48/96 | 2.00 | 6.16 | 2.07 | 155.7 |
| 3 | 54/96 | 3.00 | 8.51 | 2.91 | 126.9 |
| shuffle | 49/96 | 2.50 | 7.83 | 2.86 | 125.1 |
| coach | 48/96 | 2.50 | 7.69 | 2.71 | 124.9 |
| sequence | 52/96 | 2.50 | 7.46 | 2.60 | 139.3 |
| hindsight | 56/96 | 2.50 | 7.62 | 2.63 | 147.0 |

* Against 2, the sequence policy gained 6 and lost 2 correct answers.
* Against 3, the sequence policy gained 3 and lost 5 correct answers.
* Against shuffle, the sequence policy gained 7 and lost 4 correct answers.
* Against coach, the sequence policy gained 5 and lost 1 correct answers.

The ordered policy produced 9.8% more correct answers per minute than fixed three while giving up two correct answers. Fixed two still had higher throughput. The ordered policy's three-answer advantage over random allocation has only 11 discordant pairs. An exploratory two-sided exact sign test on those pairs gives p = 0.549, assuming independent tasks. Shared batches can also couple results. The earlier coach failed to beat shuffle on either matched set. These trials do not establish general routing superiority. Hindsight shows some room to improve selection but itself fell short of fixed two on correct answers per minute at this budget.

## Identical-history decode timing

Each timed arm includes two repetitions on each of the three trial B batches. Both consume the same fixed inputs for 12 steps per row, including after end markers. This checks cost per position, independent of output length, with prefill and cache merging excluded. The serial path supplies the reference choices.

| Decoder | Timed positions | Total s | Positions/s | Top choice differences |
|:---|---:|---:|---:|---:|
| serial | 2304 | 13.498 | 170.7 | 0 |
| mixed | 2304 | 11.318 | 203.6 | 38 |

With input histories held fixed, the mixed decoder processed 19.3% more positions per second and took 16.2% less time. It was faster in each of the three batches. Its top choice differed from serial at 19 of 1,152 unique positions (1.65%), repeated twice. Batch shape and cache padding affect numerical behavior, so this requires separate quality evaluation. The matched result isolates decoder implementation performance. It does not attribute the speedup to ANE inference.

## Decision

Keep the shared mixed-depth decoder available as an experimental scheduler. Fixed two remains a strong throughput control and fixed three a strong quality control. The learned policy should stay opt-in. The last new trial left only 28 unused prompts in the pinned filtered output-prediction pool, too few for another disjoint C=32 batch. Further claims about task selection need an independent corpus with many more examples that change correctness across depths.

[Fit](trajectory_fit.json) · [4-bit cost trial](bench4_0.jsonl) · [6-bit cost trial](bench6_0.jsonl) · [Mixed trial](mixed.jsonl) · [Ordered fit](sequence_fit.json) · [Confirmation](sequence.jsonl) · [Fixed-work measurements](equal_work.json)

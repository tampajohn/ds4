# Continuous loop scheduling on M5 Max

[Protocol and reproduction](../../STREAM.md) · [Classifier fit](fit.json) · [Latent prediction](latent.json) · [Unit comparison](units.jsonl) · [Static pilot](pilot.jsonl)

## Does predicting the next latent state help?

Three paired seeds, evaluated on the same 256 validation prompts. The latent target is a sketch of the third pass. Copying the second-pass sketch directly gives a normalized mean squared error of 0.2275.

| Training objective | Latent MSE | Two-pass correctness log loss | Losses at 48 skips per seed |
|---|---:|---:|---:|
| Decision only | 1.0320 | 0.4630 | 1, 1, 0 |
| Decision plus latent prediction | 0.1901 | 0.4509 | 0, 1, 0 |

The auxiliary objective lowered latent error by 16.4% relative to copying. The unconstrained decision-only representation can change scale freely, making the copy baseline more informative. No seed gained an answer from skipping. The one-answer difference across repeated seeds is insufficient evidence of a reliable quality improvement. The live controller uses the separate supervised safety heads.

## Hardware controls

Median round trip in milliseconds, including input padding and IPC. All 12 configurations made identical decisions at the 0.9 gate on the microbenchmark. CPU uses PyTorch FP16 after Core AI failed CPU specialization.

| C | Competing worker | Core AI ANE preference | Core AI GPU preference | CPU |
|---:|---|---:|---:|---:|
| 8 | Off | 0.618 | 1.215 | 1.264 |
| 8 | On | 0.666 | 0.995 | 1.302 |
| 16 | Off | 0.612 | 1.007 | 1.262 |
| 16 | On | 0.668 | 1.236 | 1.315 |

## Static pilot

Correct answers per minute on the same 32 previously used tasks. Each configuration solved the same 24. The pressure-based cutoff offered little consistent gain over the fixed ANE policy. The predictor alone is a small part of wall time. There are only four paired batches at C=8 and two at C=16.

| C | Worker | Upstream stock | Fixed ANE | Dynamic ANE | Fixed GPU | Fixed CPU |
|---:|---|---:|---:|---:|---:|---:|
| 8 | Off | 178.11 | 181.17 | 182.71 | 178.08 | 174.43 |
| 8 | On | 83.03 | 93.00 | 93.14 | 90.05 | 96.44 |
| 16 | Off | 142.29 | 150.90 | 149.64 | 153.47 | 141.96 |
| 16 | On | 62.58 | 67.02 | 67.32 | 68.75 | 68.60 |

## [Continuous serving on 1,024 new prompts](stream.jsonl)

Each concurrency level received eight disjoint 64-request backlogs. There was no synthetic load. Stock here is three-pass MLX in the same continuous scheduler. Fixed means a 0.9 score cutoff at admission. Token adds a check after each decode step with eligible deep requests. Wins and losses compare individual grades to stock.

| C | Mode | Correct | Wins / losses | Seconds | Correct/min | vs stock | Faster queues |
|---:|---|---:|---:|---:|---:|---:|---:|
| 8 | Stock | 423/512 | — | 176.30 | 143.96 | — | — |
| 8 | Fixed | 420/512 | 1 / 4 | 169.23 | 148.91 | +3.44% | 7/8 |
| 8 | Token | 420/512 | 1 / 4 | 170.39 | 147.89 | +2.73% | 7/8 |
| 16 | Stock | 434/512 | — | 162.32 | 160.43 | — | — |
| 16 | Fixed | 432/512 | 1 / 3 | 155.52 | 166.67 | +3.89% | 8/8 |
| 16 | Token | 432/512 | 1 / 3 | 156.85 | 165.25 | +3.01% | 6/8 |

Across the two workload partitions, fixed skipped a third pass for 265 prompts. It solved 852 versus 857 for stock, gaining two answers and losing seven. It delivered 157.41 versus 151.85 correct answers per minute (+3.66%). The 10% gain and zero net accuracy loss targets were both missed.

Token made 1,451 controller calls versus 393 for fixed, retiring 15 additional requests during generation. That removed 176 third-pass decode positions (6,181 versus 6,357). All grades matched fixed, and total time grew by 2.49 seconds. With these short outputs the extra checks cost more than they saved. Prompt-trained heads may behave differently on rolling histories. Re-entry after an exit remains unsupported.

The small hardware pilot does not establish an ANE-specific end-to-end advantage. Both tested routing modes use the same ANE preference on the full continuous workload. Latent supervision was evaluated offline only. Treat the live results as evidence for admission-time savings on short Python tasks, with a measurable accuracy cost. Stock remains the accuracy reference.

Run `python3 experiments/ane/varloop/stream_report.py experiments/ane/varloop/results/stream` to audit aggregate records and replay comparisons. The script verifies row and depth accounting from completion lengths and exit positions. Raw prompts, generated answers and weights stay local.

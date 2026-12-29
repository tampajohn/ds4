# Adaptive six-bit loop budgets on M5 Max

[Protocol and reproduction](../../ADAPTIVE.md) · [Validation sweep](validation.json) · [First trial](live.jsonl)

## First trial

Eight matched batches of 32, 192 PyX and 64 MBPP tasks, 80–362 prompt tokens. Wins and losses count changes in grading relative to stock. Faster counts batches with lower wall time. Rates divide all correct answers by total minutes, including the GPU probe and scheduling.

| Worker | Policy | Correct /256 | Wins / losses | Skips | Seconds | Correct/min | vs stock | Faster /8 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Off | Stock | 203 | — | 0 | 76.48 | 159.25 | — | — |
| Off | Mixed, three loops | 203 | 0 / 0 | 0 | 77.16 | 157.85 | −0.9% | 1 |
| Off | Half quota | 197 | 1 / 7 | 128 | 66.18 | 178.61 | +12.2% | 8 |
| Off | Adaptive | 203 | 0 / 0 | 47 | 73.52 | 165.66 | +4.0% | 5 |
| On | Stock | 203 | — | 0 | 166.23 | 73.27 | — | — |
| On | Mixed, three loops | 203 | 0 / 0 | 0 | 164.38 | 74.10 | +1.1% | 5 |
| On | Half quota | 197 | 1 / 7 | 128 | 144.28 | 81.92 | +11.8% | 8 |
| On | Adaptive | 202 | 0 / 1 | 72 | 156.97 | 77.21 | +5.4% | 6 |

Median probe slowdown rose from 1.095× to 1.604×. All eight loaded batches reached the most permissive cutoff. One unforced batch did too. The additional skips cost one answer, despite zero observed losses at 0.960 in validation. Half quota had the highest aggregate rate and lost six net answers.

## [Queued trial](queued.jsonl)

The next 256 PyX tasks had 85–407 prompt tokens. We raised the cutoffs and queued up to eight submissions. The queued three-loop control matched every stock grading outcome. Adaptive finished faster in seven of eight batches per condition but lost three answers.

| Worker | Policy | Correct /256 | Wins / losses | Skips | Seconds | Correct/min | vs stock | Faster /8 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Off | Stock | 214 | — | 0 | 71.20 | 180.35 | — | — |
| Off | Queued, three loops | 214 | 0 / 0 | 0 | 72.09 | 178.11 | −1.2% | 5 |
| Off | Adaptive | 211 | 0 / 3 | 47 | 69.19 | 182.97 | +1.5% | 7 |
| On | Stock | 214 | — | 0 | 149.22 | 86.05 | — | — |
| On | Queued, three loops | 214 | 0 / 0 | 0 | 147.91 | 86.81 | +0.9% | 7 |
| On | Adaptive | 211 | 0 / 3 | 47 | 140.83 | 89.90 | +4.5% | 7 |

Median probe slowdown was 1.644× without the worker and 2.443× with it. The 0.985 floor applied in 15 of 16 batches. All prompt decisions repeated. A single startup calibration can lose sensitivity as the device changes speed. The throughput gain here provides no evidence for the incremental value of contention sensing.

The three losses had convergence scores of 0.990, 0.989 and 0.993. Requiring the improvement score to be below 0.05 would have vetoed two of those skips and kept only 26 of 47. That observation motivated the next test.

## [Improvement guard](guard.jsonl)

A third disjoint set of 256 PyX tasks had 85–368 prompt tokens. The guarded policy ran faster than stock on 15 of 16 matched batches and lost the same single answer in both conditions.

| Worker | Policy | Correct /256 | Wins / losses | Skips | Seconds | Correct/min | vs stock | Faster /8 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Off | Stock | 203 | — | 0 | 64.13 | 189.93 | — | — |
| Off | Guarded | 202 | 0 / 1 | 41 | 62.32 | 194.48 | +2.4% | 7 |
| On | Stock | 203 | — | 0 | 123.07 | 98.97 | — | — |
| On | Guarded | 202 | 0 / 1 | 41 | 115.58 | 104.86 | +6.0% | 8 |

Leaving out any one matched batch kept the useful throughput change positive, between +1.57% and +4.18% without the competing process and +5.16% to +6.76% with it. This sensitivity check does not provide a confidence interval. The miss had a convergence score of 0.9893 and predicted improvement of 0.0393. Both predictors can be confident about a harmful skip.

Median probe slowdown moved from 1.524× to 2.016×. All 256 decisions repeated across load conditions, as in the queued trial. Only the first policy changed decisions under stress (25 of 256). The guard's gains are consistent with skipping GPU work. The specific contribution of dynamic pressure sensing remains unproven. A fixed-cutoff control on the same tasks would help isolate it.

## Interpretation

Each policy beat its paired stock baseline in correct answers per minute, with occasional accuracy losses. The first trial without the worker was the only adaptive comparison to preserve every stock grading outcome. Each policy had a different task set. Comparisons across trials mix workload, device conditions and scheduler changes. These short Python answers cannot establish long-context agent throughput, energy savings or an advantage over running the small predictor on another compute unit. Keep stock for accuracy-sensitive use.

Replay all grading comparisons, thresholds, decisions and rates from the recorded rows with the standard library.

```sh
cd experiments/ane/varloop
python3 budget_report.py results/adaptive/{live,queued,guard}.jsonl
```

# Six-bit specialists on the M5 Max

[Protocol and controls](../../PRECISION.md) · [Training record](fit.json) · [Paired training labels](labels.json) · [Four-bit runs](live4.jsonl) · [Six-bit runs](live6.jsonl)

## What precision changed

We regenerated all 8,192 training trajectories on the same 4,096 prompts. Two-loop correctness changed on 378 prompts and three-loop correctness changed on 353. The six-bit model solved 2,570 and 3,040 respectively, up from 2,410 and 2,921. The change in correctness between depths switched category for 594 prompts. Rows below are four-bit labels and columns are six-bit labels.

| From / to | Regression | Tie | Improvement |
|:---|---:|---:|---:|
| Regression | 48 | 70 | 4 |
| Tie | 47 | 3,089 | 205 |
| Improvement | 9 | 259 | 365 |

## Training and deployment

| Predictor | Training positives /4096 | Validation positives /256 | Constant log loss | Learned log loss |
|:---|---:|---:|---:|---:|
| Improvement | 574 | 38 | 0.4203 | 0.4177 |
| Regression | 104 | 9 | 0.1540 | 0.1554 |
| Convergence | 2,879 | 174 | 0.6284 | 0.4751 |

The convergence proxy improved most. Regression prediction was slightly worse than the constant training frequency on validation. Core AI and PyTorch produced the same top-half assignments on all 256 validation rows. Maximum absolute output difference was 0.00091. A 5,209-call Core AI probe measured 0.550 ms median and 0.750 ms p95. Device-wide ANE power averaged 0.981 W during the probe and 0.00071 W in adjacent idle windows. This indicates ANE activity without proving exclusive placement or energy savings for the whole system.

## Fresh live test

Eight closed batches of 32, alternating PyX and MBPP. Stock6 is the upstream six-bit batch generator. Specialist6 combines the three newly trained heads. Transfer retains their four-bit-trained predecessors on the same six-bit GPU model. Convergence prioritizes the rows with the lowest predicted stability. The original specialist and stock4 rows use four-bit GPU weights. Every adaptive row spends exactly 16 third passes per batch. Higher correct/min is better.

| Policy | PyX /128 | MBPP /128 | Total /256 | Mean batch s | Correct/min |
|:---|---:|---:|---:|---:|---:|
| stock4 | 102 | 81 | 183 | 9.77 | 140.4 |
| specialist | 98 | 74 | 172 | 8.50 | 151.7 |
| stock6 | 105 | 90 | 195 | 9.90 | 147.7 |
| 2 | 92 | 71 | 163 | 7.46 | 164.0 |
| 3 | 105 | 90 | 195 | 9.97 | 146.7 |
| shuffle | 98 | 75 | 173 | 8.75 | 148.3 |
| transfer | 104 | 80 | 184 | 8.72 | 158.2 |
| convergence | 105 | 80 | 185 | 8.74 | 158.8 |
| specialist6 | 106 | 81 | 187 | 8.65 | 162.1 |

| Retrained specialists vs | Gained | Lost | Paired p |
|:---|---:|---:|---:|
| stock4 | 17 | 13 | 0.5847 |
| specialist | 23 | 8 | 0.01067 |
| stock6 | 2 | 10 | 0.03857 |
| 2 | 27 | 3 | 8.43e-06 |
| 3 | 2 | 10 | 0.03857 |
| shuffle | 16 | 2 | 0.001312 |
| transfer | 4 | 1 | 0.375 |
| convergence | 4 | 2 | 0.6875 |

With the recorded six-bit fixed outputs, uniform allocation averages 179/256. The best hindsight allocation reaches 199/256.

| Ranking | Replay /256 | Fixes selected | Regressions selected | Random matches or beats |
|:---|---:|---:|---:|---:|
| transfer | 183 | 24/36 | 4/4 | 11.93% |
| convergence | 184 | 25/36 | 4/4 | 6.46% |
| specialist6 | 186 | 26/36 | 3/4 | 1.38% |

## Interpretation

The six-bit specialists took 69.21 s versus 79.22 s for stock6. All eight batches finished faster. The system delivered 9.8% more correct answers per minute while losing eight answers, or 3.1 percentage points of accuracy. Fixed two was slightly faster in correct/min, but gave up 24 correct answers against the specialists. These are single-run results on one Mac. The speed difference includes reducing the number of GPU passes and cannot be attributed to the ANE alone.

The six-bit specialists solved 14 more tasks than a single seeded shuffle at the same loop budget. On fixed-output replay, the ranking solved seven more tasks than the average random allocation. Only 1.38% of uniform allocations matched or exceeded it. The replay and live results can differ because the composition of each GPU batch affects numerics.

Switching GPU precision with the original controller increased the score from 172 to 184. Retraining on matching hidden states added three more, with four wins and one loss against transfer. Evidence for the incremental benefit of retraining is weak. Convergence alone came within two answers of the full controller. Only four fixed-depth regressions occurred on the holdout. The full policy still selected three of them.

For accuracy on these short tasks, keep stock6. For a half-batch third-loop budget the six-bit specialists were the strongest measured choice here. This experiment cannot establish long-context agent performance or energy savings.

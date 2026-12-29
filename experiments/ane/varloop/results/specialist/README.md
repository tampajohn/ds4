# Specialist routing versus stock MLX

[Brief](../../BRIEF.md) · [Method](../../SPECIALISTS.md) · [Training](fit.json) · [Stock first run](live6.jsonl) · [Stock repeat](repeat6.jsonl) · [Four-bit trial](live4.jsonl)

## Validation and export

| Head | Training positives /4096 | Validation positives /256 | Constant log loss | Learned log loss |
|:---|---:|---:|---:|---:|
| Improvement | 633 | 31 | 0.3737 | 0.3569 |
| Regression | 122 | 10 | 0.1663 | 0.1633 |
| Convergence | 2,693 | 180 | 0.6129 | 0.4883 |

The constant predicts training prevalence. The largest improvement is on the stability proxy. Validation has only ten regression events. Core AI matched PyTorch on all 256 top-half assignments, with maximum absolute output difference 0.00080. The probe recorded 3,802 calls, median 0.752 ms and p95 1.093 ms. Device-wide ANE power averaged 0.591 W during continuous calls and about 0.00066 W in adjacent idle windows. This supports ANE activity. The probe overlapped the first stock block and cannot establish exclusive placement or system energy savings.

## Live comparison

Each row covers the same 256 prompts in eight batches. Stock6 is the initial stock pass. Repeat6 is the second stock pass, run after training and primary baseline. Stock4 uses the stock generator with four-bit dense weights. Numbered rows use the shared decoder at a fixed depth. All adaptive rows use the same half-batch quota. Higher correct/min is better.

| Policy | PyX /128 | MBPP /128 | Total /256 | Batch s | Correct/min |
|:---|---:|---:|---:|---:|---:|
| stock6 | 103 | 81 | 184 | 7.06 | 195.6 |
| repeat6 | 103 | 81 | 184 | 8.75 | 157.7 |
| stock4 | 100 | 76 | 176 | 9.32 | 141.6 |
| 2 | 88 | 64 | 152 | 6.58 | 173.2 |
| 3 | 100 | 76 | 176 | 9.01 | 146.4 |
| shuffle | 93 | 70 | 163 | 8.08 | 151.4 |
| scaled | 99 | 73 | 172 | 8.19 | 157.6 |
| temporal | 98 | 69 | 167 | 8.29 | 151.0 |
| specialist | 98 | 70 | 168 | 8.24 | 153.0 |

| Specialist vs | Gained | Lost | Paired p |
|:---|---:|---:|---:|
| repeat6 | 9 | 25 | 0.0090 |
| stock4 | 3 | 11 | 0.0574 |
| 2 | 20 | 4 | 0.0015 |
| 3 | 3 | 11 | 0.0574 |
| shuffle | 15 | 10 | 0.4244 |
| scaled | 6 | 10 | 0.4545 |
| temporal | 7 | 6 | 1.0000 |

| Offline rule | Fixed-output replay /256 | Fixes selected | Regressions selected |
|:---|---:|---:|---:|
| Improvement only | 167 | 19/31 | 4/7 |
| Avoid regression | 163 | 14/31 | 3/7 |
| Avoid convergence | 170 | 22/31 | 4/7 |
| Improvement minus regression | 167 | 19/31 | 4/7 |
| Full Core AI score | 168 | 20/31 | 4/7 |

Uniform allocations average 164 on replay. 12.10% match or exceed the full score. The hindsight maximum is 183.

## Interpretation

The specialists lost 16 solves to stock six-bit MLX, eight to the four-bit upstream control and four to scaled. The five-answer advantage over shuffle is inconclusive. At the same precision as the specialists, stock4 had higher accuracy and lower observed correct/min. Across precisions the two six-bit timings varied more than the small differences between the adaptive arms. The data establish no throughput gain over stock six-bit. The same model passes through different numerical paths and group sizes, so the stock gap cannot be assigned entirely to the controller or the accelerator.

On replay, avoiding high predicted convergence selected two more improvements than the combined score, with the same number of regressions. This is an exploratory observation rather than an independently validated controller. Only seven regressions occurred between the fixed four-bit controls. Their fixed-output replay ceiling of 183 is below the six-bit stock result of 184. This bound applies to those recorded outputs under the half-batch quota, not all possible live generations. A useful next control would retain six-bit projections in the mixed decoder and retrain the specialists on matching hidden states.

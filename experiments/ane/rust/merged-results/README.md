# Merged decode and early n-gram reads

[Reproduce](../../README.md#balanced-live-trials). Each run restores an 8,192-token prefix on the M5 Max. Every session performs three two-turn synthetic repairs. Both passes use the same prompts. The baseline decodes two banks separately. The second GPU control compacts all active sessions into one batch. The hybrid uses the same compaction and runs the two INT4 Core AI graphs for block zero. It starts host n-gram gathering after submitting the tail. All arms retain the original forced eviction policy.

At C=16 the hybrid won both comparisons against merged GPU-only on throughput, correct repairs per minute, p95 tool return and mean gap. Against the two-bank control it lost on p95 in both passes. At C=32 it won both throughput comparisons against the merged control but lost once on p95 and once on gap. The C=8 ordering reversed.

Each arm ran in a fresh process on a shared machine. The order within each pass appears below. The second pass reverses the first, so the hybrid is always in the middle. The changes are medians of two paired percentages. Run-to-run variability was large enough to reverse conclusions. This does not establish a general acceleration.

All repairs passed and the admission top token matched GPU-only throughout. Relative to the two-bank control, hybrid median relative L2 score error ranged from 14.5% to 14.8%. Three first-line responses differed in both C=32 passes. Decode compaction alone also changed scores at C=16.

| C | Pass | Schedule | Tok/s | Correct/min | Tool p95 s | Mean gap ms | Passed | Decode s | Admission s |
|---:|---:|:---|---:|---:|---:|---:|---:|---:|---:|
| 8 | 1 | gpu_merge | 19.61 | 83.1 | 1.860 | 249.6 | 24/24 | 4.76 | 10.29 |
| 8 | 1 | early | 18.74 | 79.4 | 2.115 | 262.4 | 24/24 | 4.56 | 10.31 |
| 8 | 1 | gpu | 16.43 | 69.6 | 2.953 | 314.7 | 24/24 | 5.38 | 10.31 |
| 8 | 2 | gpu | 40.00 | 169.4 | 0.990 | 112.0 | 24/24 | 2.68 | 5.25 |
| 8 | 2 | early | 38.20 | 161.8 | 0.998 | 114.5 | 24/24 | 2.30 | 5.52 |
| 8 | 2 | gpu_merge | 35.53 | 150.5 | 1.007 | 128.0 | 24/24 | 2.59 | 6.31 |
| 16 | 1 | gpu_merge | 20.07 | 85.0 | 2.644 | 544.0 | 48/48 | 7.25 | 25.18 |
| 16 | 1 | early | 21.18 | 89.7 | 2.365 | 521.8 | 48/48 | 7.83 | 23.11 |
| 16 | 1 | gpu | 20.88 | 88.4 | 2.195 | 563.1 | 48/48 | 9.75 | 22.13 |
| 16 | 2 | gpu | 33.38 | 141.4 | 1.515 | 313.6 | 48/48 | 5.89 | 14.00 |
| 16 | 2 | early | 35.43 | 150.0 | 2.384 | 290.2 | 48/48 | 4.03 | 14.81 |
| 16 | 2 | gpu_merge | 34.48 | 146.0 | 2.529 | 291.9 | 48/48 | 4.25 | 15.01 |
| 32 | 1 | gpu_merge | 23.82 | 99.1 | 4.220 | 932.0 | 96/96 | 10.10 | 47.41 |
| 32 | 1 | early | 25.79 | 107.3 | 8.262 | 781.1 | 96/96 | 9.72 | 43.42 |
| 32 | 1 | gpu | 42.72 | 177.8 | 2.017 | 477.2 | 96/96 | 7.28 | 24.58 |
| 32 | 2 | gpu | 38.09 | 158.5 | 2.494 | 591.4 | 96/96 | 8.26 | 27.53 |
| 32 | 2 | early | 41.19 | 171.4 | 2.409 | 533.7 | 96/96 | 5.81 | 27.23 |
| 32 | 2 | gpu_merge | 39.41 | 164.0 | 4.572 | 526.7 | 96/96 | 6.08 | 28.68 |

| C | Comparison | Wins on all metrics | Tok/s | Correct/min | Tool p95 | Mean gap |
|---:|:---|---:|---:|---:|---:|---:|
| 8 | early vs gpu | 1/2 | +4.8% | +4.8% | -13.8% | -7.2% |
| 8 | early vs gpu_merge | 1/2 | +1.5% | +1.5% | +6.4% | -2.7% |
| 16 | early vs gpu | 0/2 | +3.8% | +3.8% | +32.5% | -7.4% |
| 16 | early vs gpu_merge | 2/2 | +4.1% | +4.1% | -8.1% | -2.3% |
| 32 | early vs gpu | 1/2 | -15.8% | -15.8% | +153.2% | +27.0% |
| 32 | early vs gpu_merge | 0/2 | +6.4% | +6.4% | +24.2% | -7.4% |

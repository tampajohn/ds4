# Resident Qwen4 trials on M5 Max

[Build, run and schedule codes](../../README.md#resident-trials-and-per-token-front-cache). The model stays loaded throughout each sequence. The benchmark restores the 8,192-token repository prefix into all sessions and resets the cases and token table before timing. The workload has three two-turn synthetic repairs per session, including 150 ms of simulated tool delay. Synchronization, host reads, projection work and queuing are inside the timer. Fresh-ticket p95 measures the time from a ticket becoming ready until the first emitted token. Tool p95 measures the corresponding interval after a tool result becomes available.

Each comparison pairs the first half with its reverse. A win requires higher aggregate tokens and correct repairs per minute, lower p95 tool return and lower mean token gap, with no fewer correct repairs. The two throughput measures are correlated because most schedules produce the same total tokens. There are only two observations per schedule at each width. The workload repeats heavily and includes left padding. The results do not establish general model fidelity or a hardware speedup on unseen prompts.

## Full-width admission

The winning configuration admits up to C suffixes immediately, merges GPU decode across both banks, preserves 128-token split-K arithmetic in batched narrow projections and caches token-local front projections from the INT4 Core AI graph. Metal handles the remaining model work. The original control admits up to C/2 and decodes in two banks. The full-width GPU control uses the same admission, decode and projection batching as the hybrid, with the whole model on Metal. All arms use the same workspace size at each C. At C=32 the shared transient workspace was 1.98 GiB.

The hybrid won all four target metrics in six of six comparisons against the original GPU schedule. The matched full-width GPU control was within 0.4% of hybrid throughput on average at each concurrency. The hybrid had lower tool p95 than the matched control in all six comparisons but won all four metrics together just once. These measurements support full-width scheduling. They do not establish a general throughput advantage from the Neural Engine. The matched control also lacks the token cache, so this comparison measures the cache and front placement together.

The two hybrid passes at each width produced byte-identical admission scores and text. All repairs passed, the first token matched the baseline at all admissions, and generated text matched after trimming whitespace. Scores differed, with median relative L2 error of 13.1–13.5%. Only 124 distinct token IDs appeared at each concurrency. Including padding, the hybrid projected 512 of 6,144 rows at C=8, 384 of 12,288 at C=16 and 256 of 24,576 at C=32. More varied prompts may have much lower reuse.

| C | Trial | Arm | Tok/s | Correct/min | Tool p95 s | Ticket p95 s | Gap ms | Passed | Changed top 1 | Median relative L2 |
|---:|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 1 | gpu | 32.60 | 138.1 | 1.143 | 1.082 | 137.8 | 24/24 | 0 | 0.00% |
| 8 | 2 | cache_full | 35.71 | 151.2 | 0.945 | 0.930 | 115.5 | 24/24 | 0 | 13.10% |
| 8 | 3 | gpu_full | 35.37 | 149.8 | 0.963 | 0.947 | 115.7 | 24/24 | 0 | 0.00% |
| 8 | 4 | gpu_full | 36.00 | 152.5 | 0.979 | 0.942 | 113.6 | 24/24 | 0 | 0.00% |
| 8 | 5 | cache_full | 35.90 | 152.0 | 0.966 | 0.967 | 114.1 | 24/24 | 0 | 13.10% |
| 8 | 6 | gpu | 33.37 | 141.4 | 1.036 | 1.090 | 134.9 | 24/24 | 0 | 0.00% |
| 16 | 1 | gpu | 36.70 | 155.4 | 1.999 | 1.942 | 291.9 | 48/48 | 0 | 0.00% |
| 16 | 2 | cache_full | 41.41 | 175.4 | 1.757 | 1.856 | 223.9 | 48/48 | 0 | 13.06% |
| 16 | 3 | gpu_full | 41.43 | 175.5 | 1.810 | 1.828 | 223.7 | 48/48 | 0 | 7.72% |
| 16 | 4 | gpu_full | 41.62 | 176.3 | 1.785 | 1.790 | 223.8 | 48/48 | 0 | 7.72% |
| 16 | 5 | cache_full | 41.77 | 176.9 | 1.772 | 1.752 | 224.2 | 48/48 | 0 | 13.06% |
| 16 | 6 | gpu | 37.02 | 156.8 | 1.945 | 2.012 | 289.0 | 48/48 | 0 | 0.00% |
| 32 | 1 | gpu | 44.04 | 183.3 | 3.849 | 3.728 | 481.0 | 96/96 | 0 | 0.00% |
| 32 | 2 | cache_full | 49.32 | 205.3 | 3.520 | 3.493 | 363.8 | 96/96 | 0 | 13.50% |
| 32 | 3 | gpu_full | 49.36 | 205.4 | 3.567 | 3.456 | 362.4 | 96/96 | 0 | 0.00% |
| 32 | 4 | gpu_full | 49.59 | 206.4 | 3.566 | 3.411 | 358.5 | 96/96 | 0 | 0.00% |
| 32 | 5 | cache_full | 49.35 | 205.4 | 3.485 | 3.559 | 362.7 | 96/96 | 0 | 13.50% |
| 32 | 6 | gpu | 44.06 | 183.4 | 3.724 | 3.797 | 480.8 | 96/96 | 0 | 0.00% |

| C | Comparison | Wins on all four metrics |
|---:|:---|---:|
| 8 | cache_full vs gpu | 2/2 |
| 8 | cache_full vs gpu_full | 1/2 |
| 16 | cache_full vs gpu | 2/2 |
| 16 | cache_full vs gpu_full | 0/2 |
| 32 | cache_full vs gpu | 2/2 |
| 32 | cache_full vs gpu_full | 0/2 |

## Merged decode with batched Metal projections

The original GPU control decodes two banks separately. The optimized GPU control compacts all active rows and dispatches narrow dense projections across the entire prefill batch. It computes the split-K factor for 128 tokens to preserve the reduction order. The hybrid adds INT4 Core AI front and tail projections with early n-gram gathering. All three retain the same deadlines and admission cap. Trial numbers give the actual order.

The hybrid improved throughput and mean gap against the original GPU baseline in all six pairs. Tool p95 narrowly regressed in one C=8 pair and regressed by 95 ms in one C=32 pair. Against optimized GPU-only, it won all four metrics once in six comparisons.

| C | Trial | Arm | Tok/s | Correct/min | Tool p95 s | Ticket p95 s | Gap ms | Passed | Changed top 1 | Median relative L2 |
|---:|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 1 | gpu | 32.47 | 137.5 | 1.100 | 1.115 | 138.0 | 24/24 | 0 | 0.00% |
| 8 | 2 | early | 33.86 | 143.4 | 1.100 | 1.110 | 132.1 | 24/24 | 0 | 14.48% |
| 8 | 3 | gpu_fused | 34.24 | 145.0 | 1.081 | 1.079 | 131.0 | 24/24 | 0 | 0.00% |
| 8 | 4 | gpu_fused | 33.79 | 143.1 | 1.083 | 1.153 | 133.8 | 24/24 | 0 | 0.00% |
| 8 | 5 | early | 33.65 | 142.5 | 1.059 | 1.134 | 133.3 | 24/24 | 0 | 14.48% |
| 8 | 6 | gpu | 32.22 | 136.4 | 1.115 | 1.167 | 142.1 | 24/24 | 0 | 0.00% |
| 16 | 1 | gpu | 35.29 | 149.5 | 2.100 | 2.039 | 304.9 | 48/48 | 0 | 0.00% |
| 16 | 2 | early | 38.09 | 161.3 | 2.029 | 2.280 | 262.9 | 48/48 | 0 | 14.67% |
| 16 | 3 | gpu_fused | 37.47 | 158.7 | 2.151 | 2.144 | 272.0 | 48/48 | 0 | 7.72% |
| 16 | 4 | gpu_fused | 37.01 | 156.7 | 2.049 | 2.203 | 273.4 | 48/48 | 0 | 7.72% |
| 16 | 5 | early | 35.38 | 149.9 | 2.117 | 2.254 | 290.6 | 48/48 | 0 | 14.46% |
| 16 | 6 | gpu | 31.50 | 133.4 | 2.243 | 2.343 | 338.4 | 48/48 | 0 | 0.00% |
| 32 | 1 | gpu | 36.13 | 150.4 | 4.589 | 4.352 | 596.8 | 96/96 | 0 | 0.00% |
| 32 | 2 | early | 39.58 | 164.7 | 4.684 | 4.392 | 527.5 | 96/96 | 0 | 14.67% |
| 32 | 3 | gpu_fused | 40.56 | 168.8 | 4.210 | 4.477 | 515.1 | 96/96 | 0 | 0.00% |
| 32 | 4 | gpu_fused | 42.25 | 175.8 | 4.282 | 3.933 | 496.0 | 96/96 | 0 | 0.00% |
| 32 | 5 | early | 42.09 | 175.2 | 4.126 | 4.148 | 497.0 | 96/96 | 0 | 14.67% |
| 32 | 6 | gpu | 38.88 | 161.8 | 4.133 | 4.151 | 547.2 | 96/96 | 0 | 0.00% |

| C | Comparison | Wins on all four metrics |
|---:|:---|---:|
| 8 | early vs gpu_fused | 0/2 |
| 8 | early vs gpu | 1/2 |
| 16 | early vs gpu_fused | 1/2 |
| 16 | early vs gpu | 2/2 |
| 32 | early vs gpu_fused | 0/2 |
| 32 | early vs gpu | 1/2 |

## Exploratory C=8 checks

The first sweep checks the merged decoder, then the narrow projection dispatch. The two GPU implementations with merged decode produced byte-identical admission scores and text in this sweep. A separate front-cache sweep compares each cached arm to its own uncached version. These are single passes in fixed order.

| C | Trial | Arm | Tok/s | Correct/min | Tool p95 s | Ticket p95 s | Gap ms | Passed | Changed top 1 | Median relative L2 |
|---:|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 1 | gpu | 32.34 | 137.0 | 1.155 | 1.061 | 139.2 | 24/24 | 0 | 0.00% |
| 8 | 2 | gpu_merge | 33.37 | 141.3 | 1.103 | 1.160 | 133.6 | 24/24 | 0 | 0.00% |
| 8 | 3 | gpu_fused | 34.10 | 144.4 | 1.056 | 1.076 | 131.8 | 24/24 | 0 | 0.00% |
| 8 | 4 | front | 33.67 | 142.6 | 1.066 | 1.052 | 133.8 | 24/24 | 0 | 13.10% |
| 8 | 5 | early | 33.89 | 143.5 | 1.064 | 1.132 | 132.8 | 24/24 | 0 | 14.48% |

| C | Trial | Arm | Tok/s | Correct/min | Tool p95 s | Ticket p95 s | Gap ms | Passed | Changed top 1 | Median relative L2 |
|---:|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 1 | gpu | 30.54 | 129.3 | 1.129 | 1.241 | 147.2 | 24/24 | 0 | 0.00% |
| 8 | 2 | front | 31.13 | 131.9 | 1.232 | 1.199 | 145.7 | 24/24 | 0 | 13.10% |
| 8 | 3 | cached_front | 32.16 | 136.2 | 1.141 | 1.175 | 139.4 | 24/24 | 0 | 13.10% |
| 8 | 4 | early | 31.96 | 135.4 | 1.110 | 1.173 | 139.7 | 24/24 | 0 | 14.48% |
| 8 | 5 | cached | 31.85 | 134.9 | 1.152 | 1.150 | 140.7 | 24/24 | 0 | 14.48% |

Both cached arms found 124 distinct token IDs in 6,144 rows. Fixed 128-row calls projected 768 rows including padding. Front call time fell from 188 to 24 ms for front-only and from 179 to 23 ms for the full hybrid. The direct Core AI probe found byte-identical projected rows after reordering and deduplication. Live responses were byte-identical to each corresponding uncached run, but admission score files differed. Live grouping also differed. Even repeated uncached schedules sometimes changed score files, so the comparison does not isolate the cause.

## Smaller fresh-ticket batches

The scheduler caps new work at one quarter of concurrency when the oldest request is a fresh ticket. A returning tool result at the head retains the prior half-concurrency cap. The hybrid caches only the front projection. The tail runs on Metal. The matched GPU control uses the same scheduler, merged decoder and batched narrow projections. Both start every trial with the same session state.

The hybrid improved throughput against the original GPU implementation in all six pairs. At C=8 it lost on both latency measures. At C=16 it won all four target metrics twice, though ticket latency increased. At C=32 tool p95 improved by 1.08 s in the first pair and regressed by 6 ms in the second. The hybrid won all four metrics once against the same scheduling changes on GPU alone.

| C | Trial | Arm | Tok/s | Correct/min | Tool p95 s | Ticket p95 s | Gap ms | Passed | Changed top 1 | Median relative L2 |
|---:|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 1 | gpu | 32.12 | 136.0 | 1.071 | 1.128 | 139.7 | 24/24 | 0 | 0.00% |
| 8 | 2 | stagger | 33.13 | 140.3 | 1.087 | 1.342 | 144.1 | 24/24 | 0 | 13.10% |
| 8 | 3 | gpu_stagger | 33.31 | 141.1 | 1.143 | 1.282 | 141.8 | 24/24 | 0 | 0.00% |
| 8 | 4 | gpu_stagger | 33.46 | 141.7 | 1.139 | 1.311 | 140.6 | 24/24 | 0 | 0.00% |
| 8 | 5 | stagger | 33.28 | 141.0 | 1.126 | 1.337 | 141.4 | 24/24 | 0 | 13.10% |
| 8 | 6 | gpu | 32.86 | 139.2 | 1.073 | 1.108 | 139.6 | 24/24 | 0 | 0.00% |
| 16 | 1 | gpu | 35.88 | 152.0 | 2.034 | 2.005 | 298.7 | 48/48 | 0 | 0.00% |
| 16 | 2 | stagger | 39.56 | 167.6 | 2.003 | 2.247 | 264.8 | 48/48 | 0 | 13.06% |
| 16 | 3 | gpu_stagger | 39.19 | 166.0 | 2.002 | 2.280 | 266.9 | 48/48 | 0 | 7.94% |
| 16 | 4 | gpu_stagger | 38.93 | 164.9 | 2.071 | 2.260 | 268.4 | 48/48 | 0 | 7.94% |
| 16 | 5 | stagger | 38.95 | 165.0 | 2.032 | 2.272 | 268.7 | 48/48 | 0 | 13.06% |
| 16 | 6 | gpu | 34.34 | 145.5 | 2.049 | 2.207 | 310.9 | 48/48 | 0 | 0.00% |
| 32 | 1 | gpu | 40.77 | 169.7 | 4.034 | 4.011 | 522.7 | 96/96 | 0 | 0.00% |
| 32 | 2 | stagger | 43.97 | 183.0 | 2.958 | 4.164 | 511.8 | 96/96 | 0 | 13.06% |
| 32 | 3 | gpu_stagger | 44.22 | 184.1 | 3.042 | 3.991 | 509.6 | 96/96 | 0 | 0.00% |
| 32 | 4 | gpu_stagger | 45.08 | 187.6 | 3.932 | 4.089 | 491.4 | 96/96 | 0 | 0.00% |
| 32 | 5 | stagger | 45.79 | 190.6 | 3.898 | 3.987 | 483.3 | 96/96 | 0 | 13.21% |
| 32 | 6 | gpu | 42.50 | 176.9 | 3.893 | 3.903 | 498.1 | 96/96 | 0 | 0.00% |

| C | Comparison | Wins on all four metrics |
|---:|:---|---:|
| 8 | stagger vs gpu | 0/2 |
| 8 | stagger vs gpu_stagger | 0/2 |
| 16 | stagger vs gpu | 2/2 |
| 16 | stagger vs gpu_stagger | 0/2 |
| 32 | stagger vs gpu | 1/2 |
| 32 | stagger vs gpu_stagger | 1/2 |

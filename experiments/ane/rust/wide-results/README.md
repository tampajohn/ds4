# Two groups of eight on the M5 Max

[Reproduce](../../README.md#two-groups-of-eight-at-c32) · [Matched cycles](match.json) · [Live measurements](summary.json)

The [earlier depth sweep](../depth-results/README.md) suggested rejoining after block 1. This run uses that point for both split schedules, with Qwen4-35B-A3B and the same [paired INT4 Core AI graphs](../block-results/README.md). All four schedules have the same 16-request admission limit, a shared 8,192-token repository prefix and 128 new tokens per request.

Each matched cycle restores 16 incoming requests and 16 incumbent decoders. It includes front preparation, one incumbent decode step and full admission. The first quartet warms the graphs. Eight more rotate the four schedules through all positions. Score and state checks run outside the timed cycle. Percentages use paired changes, so they can differ from ratios of column medians.

For the concurrent schedule, Core AI runs the block 0 tail for A while Metal scans B and the host gathers n-gram embeddings. The tail for B can overlap Metal running A's routed experts and block 1. B finishes those same operations before both groups enter block 2 together. Serial splitting uses identical groups and fences but waits for each tail before starting the independent work. Measured overlap intersects Metal execution timestamps with Core AI call intervals. It does not establish exclusive ANE residency or independent memory bandwidth.

Live runs admit the oldest ready requests without waiting to fill a group. Packs of 9–16 split after request eight. Smaller packs stay together. Each schedule runs once on 96 synthetic two-turn repairs. Live arrival times depend on previous completions.

## Findings

Concurrent execution reduced the split interval in all eight pairs. Median time waiting for both tails fell from 62.2 to 19.9 ms. Beyond the Metal overlap shown below, host gathering overlapped an average of 18.2 ms of tail A. All three full-cycle ranges crossed zero. The median paired cycle was 1.86% slower than GPU-only and won three of eight comparisons.

All three hybrid schedules agreed byte for byte on checked layer 0 and 1 recurrent state, convolution histories, PLE history and full score vectors at admission and after one more step. GPU-only selected the same top token in all 256 measured comparisons, though its state and score vectors differed.

In both live split runs, four full pairs and two partial pairs (8+1 and 8+2) covered 83 of 192 turns. The other 109 turns arrived in groups of eight or fewer. The serial split spent 0.876 s inside those six intervals, only 2.47% of its 35.51 s total. Overlap reduced that to 0.620 s. Holding everything else fixed, that would save 0.72% of wall time. The observed 1.66 s difference between the two runs therefore largely came from outside those intervals. With one run per schedule in a fixed order, we cannot attribute the full difference to scheduling.

The unsplit hybrid led the live trial by 5.9% over GPU-only. The concurrent split was within 0.2% of GPU-only. All four schedules passed all 96 repairs. Hybrid admission scores and generated text matched across schedules. Against GPU-only, all 192 admission argmax choices matched, median relative L2 score error was 14.67%, and 24 responses differed, three after trimming whitespace. These synthetic repairs do not establish general quality parity.

The separate `wide_probe.py` check runs the final Swift library with the plane capacity supplied explicitly by C callers. For every pack size from 9 through 16, it compares tail outputs with an unsplit reference and checks the unused rows. The timed build selected the same capacity from the benchmark environment.

## Measurements

| C=32 interval | Control ms | Concurrent ms | Paired time change | Faster | Range |
|:---|---:|---:|---:|---:|:---|
| Scan through experts vs split serial | 133.24 | 86.40 | -34.97% | 8/8 | -37.53% to -28.96% |
| Cycle vs Split serial | 1428.77 | 1432.45 | -2.50% | 6/8 | -6.12% to +3.54% |
| Cycle vs Whole hybrid | 1423.23 | 1432.45 | -1.17% | 5/8 | -6.48% to +3.99% |
| Cycle vs GPU | 1406.30 | 1432.45 | +1.86% | 3/8 | -3.18% to +7.11% |

| C=32 overlap window | Metal ms | Core AI ms | Overlap ms | Core AI covered |
|:---|---:|---:|---:|---:|
| Tail A with scan B | 1.612 | 30.223 | 1.612 | 5.3% |
| Tail B with experts A and layer 1 | 20.391 | 29.474 | 19.175 | 65.1% |

| C=32 schedule | Tokens/s | Correct/min | Repairs | Tool p95 (s) | Mean gap (ms) | Split packs | Overlap ms |
|:---|---:|---:|---:|---:|---:|---:|---:|
| GPU | 40.83 | 169.9 | 96/96 | 2.495 | 544.6 | 0 | 0.0 |
| Whole hybrid | 43.22 | 179.9 | 96/96 | 2.103 | 520.8 | 0 | 0.0 |
| Split serial | 38.97 | 162.2 | 96/96 | 2.421 | 581.3 | 6 | 0.0 |
| Split concurrent | 40.89 | 170.2 | 96/96 | 2.139 | 549.4 | 6 | 92.8 |

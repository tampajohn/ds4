# Double buffering Qwen4 block zero on M5 Max

[Build and run](../../README.md#double-buffered-block-zero) · [Matched cycles](match.json) · [Continuous batching](summary.json)

## Scheduling

The [first block split](../block-results/README.md) runs the input mixer and projections through Core AI, scans each session's recurrent state on Metal, then runs a second Core AI graph before Metal routes the experts. That second call stalled Metal.

The new schedule divides the incoming pack at a session boundary. Group A gets the first half rounded down and B gets the rest. Each owns disjoint rows within the existing host and Metal allocations. The same Swift worker processes the two tails in order. Metal reuses temporary buffers only after completing its previous command buffer. A single-session pack uses the original path. All other layers receive the original full pack.

| Step | Core AI | Metal |
|---|---|---|
| 1 | Front for both groups | Incumbent decode when available |
| 2 | | Scan A |
| 3 | Tail A | Scan B |
| 4 | Tail B | Routed experts A |
| 5 | | Routed experts B |
| 6 | | Rejoined pack through layers 1–39 |

Four arms use the same Rust scheduler, the same Qwen4-35B-A3B GGUF and the same 8,192-token repository prefix. GPU runs ordinary Metal inference. Whole hybrid uses the unsplit paired INT4 graphs. Split serial and split concurrent use the same views, copies, Metal fences and per-session Core AI calls. Only the placement of waits changes. The production server does not use this experiment.

## Method

C=16 restores identical snapshots for eight incumbents and eight incoming 128-token suffixes. A cycle covers preparation, one incumbent decode step and the entire packed admission. It excludes snapshot restoration and subsequent correctness checks. The narrower interval covers the split work from creation of the views through both expert batches. One four-arm warmup is excluded. The next eight repetitions balance order and predecessor across arms. Durations are medians. Paired changes are medians of the eight ratios. The range is the smallest and largest observed change.

For each tail, the runner intersects the individual Core AI inference call windows with the other group's actual Metal command-buffer start and end timestamps on the uptime clock. The overlap table reports means over eight repetitions. Input conversion, output copies and gaps between calls are excluded from Core AI time. The calls include framework overhead. These measurements do not establish exclusive ANE placement. The serial control waits for completion before submitting Metal work, so its overlap is zero by construction.

C=32 uses the [continuous repair workload](../LIVE.md). Each arm ran once in the order whole hybrid, split concurrent, split serial, GPU. Rates include all warm admissions, decode, simulated tool waits and checkpoint traffic. Tool p95 measures the time from a scheduled tool return to completion of the first decode step. Mean gap is the average interval between steps within turns. The overlap column sums intersections across all split packs in that run.

## Results

| C=16 interval | Control ms | Concurrent ms | Paired time change | Faster | Range |
|:---|---:|---:|---:|---:|:---|
| Scan through experts vs split serial | 40.69 | 35.15 | -13.54% | 8/8 | -28.27% to -1.20% |
| Cycle vs Split serial | 970.33 | 959.84 | -0.32% | 6/8 | -3.23% to +3.21% |
| Cycle vs Whole hybrid | 957.55 | 959.84 | +0.93% | 2/8 | -3.23% to +2.39% |
| Cycle vs GPU | 955.92 | 959.84 | +0.66% | 4/8 | -4.26% to +4.05% |

| C=16 overlap window | Metal ms | Core AI ms | Overlap ms | Core AI covered |
|:---|---:|---:|---:|---:|
| Tail A with scan B | 0.885 | 14.455 | 0.885 | 6.1% |
| Tail B with experts A | 2.727 | 14.242 | 2.663 | 18.7% |

| C=32 schedule | Tokens/s | Correct/min | Repairs | Tool p95 (s) | Mean gap (ms) | Split packs | Overlap ms |
|:---|---:|---:|---:|---:|---:|---:|---:|
| GPU | 35.78 | 148.9 | 96/96 | 2.629 | 647.7 | 0 | 0.0 |
| Whole hybrid | 39.21 | 163.2 | 96/96 | 2.369 | 592.5 | 0 | 0.0 |
| Split serial | 36.07 | 150.1 | 96/96 | 2.581 | 644.8 | 36 | 0.0 |
| Split concurrent | 36.77 | 153.0 | 96/96 | 2.706 | 633.5 | 36 | 133.6 |

## Interpretation

The split stage got faster in all eight matched repetitions. Metal had only 0.9 ms of scan and 2.7 ms of expert work available to hide two roughly 14 ms tails. Most of each tail still ran alone. Double buffering recovered some of the split overhead without beating the original unsplit hybrid across the full matched cycle.

The concurrent path matched both hybrid controls byte-for-byte for the first block's convolution history and recurrent state in all eight measured repetitions. All 128 score vectors per control matched, covering eight incoming sessions at admission and after one more decode step, repeated eight times. GPU-only produced different scores on all 128 comparisons but selected the same greedy tokens.

At C=32 both split runs processed 36 multi-session packs (23,296 rows) and ten singletons. The split interval fell from 1.223 s to 0.959 s. Warm wall time fell from 38.37 s to 37.64 s. Only 134 ms of Core AI calls coincided with the measured Metal work. Other timing differences cannot be attributed to that overlap. Each live schedule was measured once, and initial GPU prefix creation outside the timed interval varied from 7.06 to 8.34 seconds. This does not establish a repeatable serving gain over GPU-only.

The three hybrid runs produced identical live admission scores and generated text. Relative to GPU-only, all 192 first-token choices matched, three repairs differed beyond whitespace, and median relative score error was 14.77%. The split introduced no additional measured numerical drift. All paths passed the 96 synthetic repairs.

The raw traces use modes 0 through 3 in table order. The pipeline GPU array records scan A, scan B, experts A and experts B. The core, overlap and wait arrays are in A then B order. Pipeline counters cover split packs only. Singletons retain the original block counters. The shared harness keeps its legacy PLE field names for the block front.

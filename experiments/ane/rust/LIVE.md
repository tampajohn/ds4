# Qwen4 continuous batching on M5 Max

[Reproduction](../README.md#continuous-batching-with-rust-and-core-ai) · [Session traces](summary.json) · [Matched snapshot samples](matched.json)

## What ran

This experiment uses the real Qwen4-35B-A3B Q4_K-Routed-BF16 bundle in DS4 on the 128 GB Mac. Both arms use Rust for oldest-ready admission and compacting active sessions before each Metal decode step. The C harness retains the event loop, sessions, checkpoint policy, tokenization and model execution. Rust owns a bounded background queue for the hybrid arm. The existing DS4 server and its request API are unchanged.

The hybrid reserves up to one upcoming pack of suffixes. The worker gathers n-gram rows and runs the paired INT4 key and value projections of the layer-1 per-layer embedding (PLE) through Swift Core AI, requesting the Neural Engine. Both results return in FP32 and are copied to Metal buffers. The target checks the staged n-gram IDs before skipping the corresponding GPU gather and matrix products. A mismatched ID or incomplete row count aborts the run. The rest of prefill, including attention and experts, still competes with decode for Metal execution. No speculative decoding runs. The worker timing includes reads and conversion. Overlap measures the part of that host interval inside a decode call window. No hardware placement or bandwidth counters were collected.

C is the number of independent sessions. Two banks of C/2 slots each compact live rows on every tick. A tick admits at most min(C/2, 8) ready suffixes, reserves the next pack if available, then advances each active session once. Sessions can finish and re-enter independently. Each handles three synthetic repairs with a file lookup and a tool return per repair. Tool delay is 150 ms. Each turn adds 128 prompt tokens after an initial shared 8,192-token prefix. The timer starts after prefix creation, initial cloning and worker warmup. It covers all turns, including tool waits, temporary checkpoint eviction, read-ahead and restore. Two fewer parked sessions than bank width may remain resident in each bank.

## Measurements

Tokens/s counts generated tokens over the warm interval. Tool p95 measures scheduled tool readiness through completion of the first generated step. Mean gap divides total within-turn time after the first step by the number of within-turn intervals. Maximum gap is the longest such interval. Output changes count tickets where either generated response differs byte-for-byte. Line changes compare stripped first lines, and top-1 changes compare the greedy score winner at each admission. Relative L2 compares the complete score vectors against the GPU run at the same concurrency, including any differences in prior generated history.

Each live configuration ran once. The order was GPU then hybrid at C=8, hybrid then GPU at C=16 and GPU then hybrid at C=32. The separate C=16 matched experiment restores identical snapshots for each side, starts eight admissions alongside one decode step for eight incumbents, and alternates which path runs first. It excludes snapshot restoration and the first warmup pair. It measures a single cycle with all eight admissions ready, so it cannot capture variability in session arrivals over an entire conversation.

| C | Path | Tokens/s | Repairs/min | Passed | Tool p95 (s) | Mean gap (ms) | Max gap (s) | Admission (s) | Decode (s) |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | GPU | 35.07 | 148.5 | 24/24 | 1.097 | 129.9 | 0.613 | 6.09 | 2.90 |
| 8 | Hybrid | 35.29 | 149.5 | 24/24 | 1.032 | 129.5 | 0.558 | 6.22 | 2.96 |
| 16 | GPU | 34.52 | 146.2 | 48/48 | 2.163 | 311.4 | 1.132 | 13.73 | 5.63 |
| 16 | Hybrid | 37.45 | 158.6 | 48/48 | 2.012 | 286.3 | 1.041 | 12.65 | 5.21 |
| 32 | GPU | 38.12 | 158.7 | 96/96 | 2.391 | 612.8 | 1.322 | 27.69 | 8.16 |
| 32 | Hybrid | 36.25 | 150.9 | 96/96 | 2.510 | 642.8 | 1.381 | 28.98 | 8.75 |

| C | Rows replaced | Worker ms | Gather ms | Core AI ms | Overlap | Wait ms | Changed outputs | Changed lines | Top-1 changes | Median relative L2 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 6,144 | 308 | 249 | 46 | 51.6% | 146 | 3/24 | 0/24 | 0/48 | 14.39% |
| 16 | 12,288 | 482 | 374 | 87 | 57.8% | 204 | 3/48 | 0/48 | 0/96 | 12.96% |
| 32 | 24,576 | 967 | 737 | 192 | 83.2% | 162 | 9/96 | 0/96 | 0/192 | 13.22% |

After warmup the median matched cycle took 1093.0 ms on GPU and 1114.2 ms with the hybrid. The hybrid finished first in 2 of 10 pairs. Median paired time change was +1.7%, ranging from -1.3% to +6.6%. First-token choices differed on 0 of 80 comparisons.

## Interpretation

The hybrid improved warm throughput by 0.6% at C=8 and 8.5% at C=16, then lost 4.9% at C=32. The C=16 live time difference exceeded the entire hybrid worker interval. The alternating snapshot experiment did not reproduce the apparent advantage. The six live runs establish feasibility and expose contention, but do not isolate a Rust speedup or show a stable serving benefit.

Both arms solved all 168 repairs. All 15 output differences disappeared after stripping leading and trailing whitespace. The admission score vectors still moved considerably. These short greedy tasks cannot establish parity on longer code generation.

At C=32, 28.98 of 38.18 warm seconds went to admission. Only 0.19 seconds were inside Core AI, with another 0.74 seconds gathering inputs. Most of the worker time already overlapped decode. Keep this path opt-in. The larger target is the remaining Metal suffix prefill, particularly how long an admission blocks the next decode step.

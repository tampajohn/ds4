# Splitting Qwen4 block zero across Core AI and Metal

[Build and run](../../README.md#splitting-qwen4-block-zero) · [Live traces](summary.json) · [Front cycles](match-front.json) · [Two-stage cycles](match-pair.json) · [INT4 probes](probe-pair.json) · [FP16 probes](probe-half.json)

## What moved

This test runs the Qwen4-35B-A3B Q4_K-Routed-BF16 model on a 128 GB M5 Max. It splits the first transformer block into two static Core AI graphs around the stateful Metal scan. It is a partial block offload. Only incoming 128-token suffixes take this path. The initial repository prefix, all other layers, the per-layer embeddings (PLE) and all decode steps use ordinary DS4 Metal execution.

1. The Rust queue collects the next pack's token embeddings. The front graph replicates the four residual streams, performs grouped RMS normalization and low-rank mixing, and projects QKV, the output gate, beta, alpha and residual injection. These operations use no prior session state and can run while Metal decodes other requests. The handoff checks the token IDs, lengths and packed offsets against each session.
2. Metal consumes the staged projections, advances each session's convolution history and DeltaNet recurrent state, and applies gated output normalization. Each state stays in its original DS4 allocation. Metal also stages the normal token embedding for the residual path.
3. In the two-stage variant, the host drains Metal and passes the normalized scan result to Core AI. The tail graph computes the output projection, residual combination, second normalization and mixing, and shared SwiGLU expert. This call is synchronous. Metal retains the router, top-k selection, routed experts and final reduction. The front-only control leaves this entire tail on Metal.
4. The benchmark checks exact row counts at each replacement site and fails if the shared expert takes an unsupported execution path. The shared trace format retains the historical keys `ple_rows` and `ple_s` for the incoming worker. In this binary they count front rows and front service time. The prior PLE worker is disabled.

Both graphs request the Neural Engine through Core AI. The INT4 variant sums two per-output INT4 products for each large matrix, with the second fitted to the weight residual. Small injection and beta/alpha matrices use FP16. The FP16 comparison uses the same graph geometry. Both use FP16 activations, a 128 MiB reusable host mapping and explicit FP32 transfers at the Metal boundary. Pre-summing the four injection outputs in Core AI allows the first of 32 Metal partial vectors to carry the sum while the other 31 remain zero. There is no zero-copy claim.

## How to read the measurements

Each live arm ran once, in the order recorded in the traces. Both paths use the same [continuous scheduler and synthetic repair workload](../LIVE.md). C counts live sessions across two banks. Each session has three two-turn repairs after an 8,192-token shared prefix. Warm throughput includes suffix admission, tool waits, session checkpoint traffic and decode. Tool p95 measures scheduled tool return to first completed step. Mean gap counts within-turn intervals. Score error is median relative L2 over full next-token score vectors compared with the same-C GPU run, including any earlier history divergence.

The second table sums times over all admissions. Front includes token lookup and output conversion. Overlap measures the fraction of that host interval inside a decode window. Front wait measures blocking at collection and may overlap front service. Fence includes finishing prior Metal work and reading the scan output. Tail includes the second inference and conversion. Upload sums transfers into Metal buffers. These columns cannot be added to infer hardware utilization.

The two matched tests each restore the same snapshots for eight incumbents and eight incoming sessions, alternate GPU and hybrid order, and discard one warmup pair. Each cycle covers preparing one incoming pack, one incumbent decode step and the packed admission. Times are medians and paired changes use the median of individual time ratios.

The isolated probes compare nine outputs from two consecutive 128-row chunks with FP32 calculations using source weights. Inputs are sampled real token embeddings and synthetic normalized scan outputs. The probe checks data layout and dense arithmetic independently of the session recurrence. Each graph runs repeatedly for two seconds with macmon sampling at 100 ms. The first half second is discarded. System-wide ANE power is evidence about device activity and cannot confirm exclusive placement or per-request energy savings.

## Results

| C | Placement | Tokens/s | vs GPU | Passed | Tool p95 (s) | Mean gap (ms) | Score error | Top-1 changes |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
| 8 | GPU | 42.28 | +0.0% | 24/24 | 0.907 | 104.2 | 0.00% | 0/48 |
| 8 | Front INT4 | 39.29 | -7.1% | 24/24 | 1.201 | 109.7 | 13.36% | 0/48 |
| 8 | Both INT4 | 40.02 | -5.3% | 24/24 | 1.032 | 111.1 | 14.22% | 0/48 |
| 8 | Both FP16 | 36.06 | -14.7% | 24/24 | 1.567 | 116.2 | 13.52% | 0/48 |
| 16 | GPU | 18.28 | +0.0% | 48/48 | 2.969 | 610.5 | 0.00% | 0/96 |
| 16 | Both INT4 | 26.94 | +47.4% | 48/48 | 1.745 | 409.9 | 14.76% | 0/96 |
| 32 | GPU | 27.95 | +0.0% | 96/96 | 3.429 | 836.1 | 0.00% | 0/192 |
| 32 | Both INT4 | 27.39 | -2.0% | 96/96 | 3.597 | 847.5 | 14.77% | 0/192 |

| C | Placement | Front rows | Tail rows | Front (ms) | Overlap | Front wait (ms) | Fence (ms) | Tail (ms) | Upload (ms) |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | Both INT4 | 6,144 | 6,144 | 194.2 | 52.1% | 93.1 | 24.9 | 200.5 | 11.2 |
| 8 | Front INT4 | 6,144 | 0 | 204.2 | 52.7% | 96.7 | 0.0 | 0.0 | 6.4 |
| 8 | Both FP16 | 6,144 | 6,144 | 170.5 | 54.7% | 77.4 | 32.7 | 187.1 | 13.4 |
| 16 | Both INT4 | 12,288 | 12,288 | 423.5 | 40.5% | 252.4 | 60.1 | 456.4 | 30.7 |
| 32 | Both INT4 | 24,576 | 24,576 | 880.4 | 86.5% | 118.7 | 117.9 | 927.7 | 60.5 |

| Matched C=16 | GPU (ms) | Hybrid (ms) | Paired time change | Hybrid wins | First-token changes |
|:---|---:|---:|---:|---:|---:|
| Front INT4 | 1467.3 | 1482.5 | +3.8% | 4/10 | 0/80 |
| Both INT4 | 1519.7 | 1501.9 | -2.7% | 7/10 | 0/80 |

| Probe | Idle ANE W | Front ANE W | Tail ANE W | QKV error | Gate error | Residual error | Shared expert error |
|:---|---:|---:|---:|---:|---:|---:|---:|
| Both INT4 | 0.001 | 2.175 | 1.978 | 1.507% | 0.998% | 2.931% | 8.683% |
| Both FP16 | 0.001 | 2.438 | 0.968 | 0.056% | 0.047% | 0.426% | 3.796% |

## Interpretation

The two-stage hybrid won seven of ten matched cycles. Its median paired latency fell 2.7%, with individual changes from −19.2% to +5.1%. This is a small, noisy result for a specific cycle. The 47.4% C=16 live difference is unreliable. Building the same GPU-only prefix before the warm timer already took 14.33 s in the GPU run and 7.35 s in the hybrid run. That difference predates the block split. The C=8 and C=32 live controls both beat the hybrid.

At C=32, the front overlapped 86.5% of its host time with decode. The tail required a second handoff and ran synchronously for 928 ms. The 1,023 ms overall difference cannot be attributed solely to this handoff because the GPU control also performs the replaced work. A useful next experiment would overlap the tail of one pack with the scan of another using separate workspaces, then test whether the extra staging and smaller Metal batches erase the benefit.

All 168 repairs passed on both the two-stage INT4 and GPU paths. There were no first-token changes across 336 admissions. After whitespace stripping, three C=32 repairs swapped the order of the arguments to the same maximum operation. This is weaker evidence than exact token equivalence. Score error remained substantial even with FP16 at C=8, despite the improved intermediate arithmetic. The experiments do not establish equivalence for general code generation.

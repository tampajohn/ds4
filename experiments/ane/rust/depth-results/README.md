# Cross-request overlap on the M5 Max

[Build and run](../../README.md#cross-request-overlap-through-multiple-layers) · [Matched trials](match.json) · [Rejoin sweep](match-depth.json) · [Live measurements](summary.json)

## Schedule

This experiment uses Qwen4-35B-A3B on the 128 GB Mac with the [paired INT4 Core AI graphs](../block-results/README.md). It extends the [block-zero pipeline](../pipe-results/README.md) through the two following recurrent layers. Each incoming request contributes a 128-token suffix to an 8,192-token shared repository prefix. For a pack of at least two requests, group A gets the first half rounded down and B gets the rest. Single requests use the unsplit hybrid path.

| Order | Core AI | Metal and host |
|---|---|---|
| 1 | Front for both groups | Decode incumbent requests when available |
| 2 | | Scan A |
| 3 | Tail A | Scan B, then gather the pack's n-gram embeddings on the host |
| 4 | Tail B | Route experts for A in layer 0, then execute layers 1 and 2 for A |
| 5 | | Route experts for B in layer 0, then execute layers 1 and 2 for B |
| 6 | | Rejoin before layer 3, the first full-attention layer |

Both groups have independent session state and disjoint residual, embedding and scan rows. The schedule reuses Metal scratch only after the previous command buffer completes. The host checks the suffix IDs and the number of replaced rows. Each recurrent layer updates the original session's convolution and DeltaNet state. There is no extra model replica. Core AI still executes only the two static portions of block zero, with the Neural Engine requested as the preferred device.

## Controls and timing

The primary C=16 trial compares GPU-only, unsplit hybrid, split serial and split concurrent. Split serial uses the same row ranges, n-gram read placement, Metal fences and two additional layers as split concurrent. It waits before submitting the independent work. A second C=16 trial compares the unsplit hybrid with concurrent schedules that rejoin before layers 1, 2 or 3. The original rejoin before layer 1 leaves n-gram gathering until after rejoining. The other two schedules include the earlier read, so their difference from the original measures both changes.

Each trial restores identical snapshots for eight incoming requests and eight incumbent decoders. The four arms rotate position and predecessor. The first quartet warms the graphs. Eight measured quartets follow. A cycle includes front preparation, one incumbent decode step and the entire packed admission. It excludes snapshot restoration and correctness checks. The narrower split interval starts at creation of the row views and ends after both groups finish the last split layer. Reported times are medians. Paired changes use the median of individual time ratios, so they can differ from a ratio of medians.

Metal overlap uses command-buffer start and end timestamps intersected with individual Core AI call windows. The second Metal window includes the routed experts in layer 0 and both following layers. Lookup overlap is the intersection with the host n-gram gather and staging interval after scan B. The two windows for tail A are disjoint. Wait measures blocking at the two completion fences. Core AI calls include framework overhead. These measurements establish concurrent execution windows, without establishing exclusive accelerator placement or separate memory channels.

The C=32 [live workload](../LIVE.md) ran once per arm in the order whole hybrid, split concurrent, split serial, GPU. Each session handled three two-turn synthetic repairs. The timer includes admissions, decode, simulated tool delays and temporary checkpoint traffic. Tool p95 runs from tool readiness to the first completed decode step. Mean gap uses within-turn intervals only. The live overlap column counts Metal overlap across all split packs, excluding lookup overlap.

## Results

| C=16 interval | Control ms | Concurrent ms | Paired time change | Faster | Range |
|:---|---:|---:|---:|---:|:---|
| Scan through experts vs split serial | 135.90 | 104.04 | -21.21% | 7/8 | -58.03% to +4.30% |
| Cycle vs Split serial | 983.91 | 1011.21 | -0.72% | 5/8 | -11.16% to +11.55% |
| Cycle vs Whole hybrid | 1000.42 | 1011.21 | -1.51% | 4/8 | -8.40% to +14.02% |
| Cycle vs GPU | 957.82 | 1011.21 | +4.07% | 2/8 | -7.55% to +14.67% |

| C=16 overlap window | Metal ms | Core AI ms | Overlap ms | Core AI covered |
|:---|---:|---:|---:|---:|
| Tail A with scan B | 0.909 | 29.040 | 0.884 | 3.0% |
| Tail B with experts A and layers 1–2 | 21.656 | 26.808 | 20.380 | 76.0% |

| C=32 schedule | Tokens/s | Correct/min | Repairs | Tool p95 (s) | Mean gap (ms) | Split packs | Overlap ms |
|:---|---:|---:|---:|---:|---:|---:|---:|
| GPU | 35.18 | 146.4 | 96/96 | 2.964 | 655.7 | 0 | 0.0 |
| Whole hybrid | 33.54 | 139.6 | 96/96 | 2.789 | 693.7 | 0 | 0.0 |
| Split serial | 34.58 | 143.9 | 96/96 | 3.038 | 670.3 | 35 | 0.0 |
| Split concurrent | 33.18 | 138.1 | 96/96 | 3.126 | 704.9 | 35 | 577.4 |

| Matched split schedule | Median wait (ms) | Mean Metal overlap (ms) | Mean lookup overlap (ms) | Core AI covered by either |
|:---|---:|---:|---:|---:|
| Split serial | 51.99 | 0.00 | 0.00 | 0.0% |
| Split concurrent | 4.18 | 21.26 | 26.51 | 85.5% |

| Rejoin sweep | Median cycle ms | Tail B covered by Metal | Paired time vs unsplit | Faster | Range |
|:---|---:|---:|---:|---:|:---|
| Unsplit hybrid | 1150.45 | — | — | — | — |
| Before layer 1 | 1162.88 | 13.2% | -0.02% | 4/8 | -7.25% to +7.30% |
| Before layer 2 | 1102.33 | 62.5% | -3.94% | 6/8 | -8.57% to +8.40% |
| Before layer 3 | 1107.95 | 91.7% | -3.07% | 7/8 | -7.78% to +5.58% |

## Interpretation

In the primary matched trial, the longer Metal window covered 76.0% of tail B. The early n-gram lookup and scan B covered most of tail A. Together these intervals accounted for 85.5% of Core AI call time. The median time blocked at both completion fences fell from 52.0 ms to 4.2 ms. The split interval improved by 21.2% in paired comparisons. The complete cycle improved only 0.7% versus serial splitting and trailed GPU-only by 4.1%.

The separate rejoin sweep found that continuing through both recurrent layers covered 91.7% of tail B, up from 13.2% when rejoining immediately after block zero. Rejoining before layer 2 gave the largest median paired time reduction against the unsplit hybrid, while rejoining before layer 3 won the most pairs. All ranges crossed zero. These are separate trials with different baseline times. Only the two-extra-layer schedule went through C=32 live testing in this study.

At C=32, both split paths handled 35 multi-session packs (23,168 rows) and eleven singletons. The measured split interval fell from 5.83 to 4.34 seconds. The rest of admission took about 2.63 seconds longer and decode took about 0.47 seconds longer. The live runs provide no evidence of a throughput advantage. They do not isolate the cause of variation elsewhere in the model.

All hybrid schedules matched byte-for-byte on convolution history and recurrent state for layers 0–2, embedding history and score vectors at admission and after one additional decode step in both matched trials. The three live hybrid paths also produced identical admission scores and responses. Relative to GPU-only, the extended schedule kept all 192 first-token choices, changed three repairs beyond whitespace and had a 14.77% median relative score error. All 96 repairs passed in every live arm. This validates the scheduling change on the tested inputs, without establishing general model equivalence.

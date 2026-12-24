# Qwen4-35B-A3B Q4_K-Routed-BF16 on M5 Max, 128 GB

macOS 27.2.1, Xcode 27.3, coreai-torch 0.4.4. [Individual runs](results.json) exclude prompt and generated token IDs. This is a feasibility study on source code with greedy decoding. Power mode, temperature and background load were uncontrolled. The computer was on battery during part of testing. Rebenchmark on AC with randomized ordering before making serving decisions.

## MTP

A single stock CLI run with 1,221 prompt tokens and a 96-token generation limit went from 60.48 to 92.30 generated tokens/s with Metal MTP. It accepted 45 of 50 drafts. Output files matched byte for byte. This measures the value of MTP on one prompt.

Below are aggregate generated tokens/s for two alternating cohorts, 24 measured cycles after two warmups. Each cell lists Metal BF16 then Core AI INT4 for the same 32,768 draft candidates. Run 2 reversed their order. Both paths verify against the full target. These times include the last drain.

| Sessions | Run 1 | Run 2 | Run 3 | Accepted drafts, Metal / Core AI |
|---|---|---|---|---|
| 8 | 191.4 / 191.7 | 105.7 / 137.4 | 121.8 / 115.5 | 164 / 162 of 192 |
| 16 | 295.0 / 289.9 | 184.4 / 179.0 | 188.0 / 187.2 | 283 / 277 of 384 |
| 32 | 389.3 / 349.0 | 260.2 / 224.0 | 218.3 / 76.0 | 560 / 553 of 768 |

There is no consistent throughput gain from moving the draft projection. High variance includes an unexplained final C=32 slowdown. The shortlist itself is worth testing further. In the initial sweep C=32 plain, stock adaptive MTP and forced full-vocabulary Metal MTP achieved 337.6, 308.5 and 295.2 tokens/s respectively. Only shortlist arms were repeated. A fixed token-ID prefix can lose coverage on multilingual or tool-heavy prompts.

All 35 runs matched their corresponding plain 26-token prefixes including warmup. All nine paired shortlist comparisons matched for every session up to the shorter generation. This checks greedy verification over short samples. It says little about long-context task quality. The experiment uses fixed cycles so accepted drafts can change output length. Only the profile mode synchronizes between the Metal body and head. Other head times include command submission or pending Metal work. ANE wait measures exposed collection time.

## Prefill and state

- A Metal-only returning session resumed a 256-token prefix with 2,048 more tokens while C−1 sessions each decoded 16 times. At C=32, chunk 512 reduced time to the returning session's first token from 3.11 to 1.64 s versus chunk 128. The largest incumbent gap grew from 212 to 428 ms. The adaptive rule (chunk 0 in JSON) starts at 256, halves above 100 ms and doubles below 70 ms within 128–512. It shrank immediately and took 3.19 s. All three schedules matched for 32 returning tokens at C=8, 16 and 32. One pass in fixed order. The returning session waits after its first token during incumbent timing.
- At 8,192 tokens, DS4 saved 282,273,888 bytes in 41 ms with fsync and restored in 29 ms after recreating the session. The OS file cache was warm. After a 128-token suffix, 32 greedy tokens matched. Initial prefill took 6.38 s with default PLE overlap and prefetch versus 7.80 s with both disabled in a separate run. Neither cold NVMe latency nor a causal prefetch gain is established.
- A 256-row layer-1 PLE key/value projection took 0.80 ms with W4. Relative L2 error was 0.051% against matched quantized MLX arithmetic and 15.45% against original weights. Inputs were sampled table rows. Keep it isolated until accuracy improves.
- On one Earth fixture, vision embedding cosine against native DS4 was 0.737 at W4 and 0.999 at W8. Explicit attention and normalization layout changes did not resolve placement. The worker still showed about 30 W GPU and 0.18 W ANE. Treat vision as GPU-heavy.

Isolated macmon windows showed about 1.5 W ANE for draft scoring and 7.6 W for PLE versus 0 W idle. These system-wide samples support ANE activity. They cannot prove exclusive placement, simultaneous execution, independent memory bandwidth or energy savings.

## MTP transformer projections

A follow-up single pass on battery used 32,768 draft candidates, two cohorts and the same 24 measured cycles. [Projection runs](body-results.json) include the C=8 ablations. All throughput values are aggregate verified tokens/s. The Metal control here also uses the shortlist.

| Sessions | Metal | Core AI head | Core AI head + seven corrected-path projections | Accepted, head → extended | Blocking projection time per cohort step |
|---|---:|---:|---:|---:|---:|
| 8 | 188.5 | 190.5 | 167.1 | 162 → 149 of 192 | 2.88 ms |
| 16 | 300.8 | 302.6 | 258.0 | 277 → 251 of 384 | 5.06 ms |
| 32 | 380.7 | 327.7 | 287.4 | 553 → 494 of 768 | 8.55 ms |

The extended path replaces seven Metal matrix multiplications at three synchronous boundaries. It loses throughput through both lower acceptance and longer cycles. At C=32 the three boundaries together occupied 410 ms of 4.39 s, excluding the preceding Metal drains. That time includes computation that would otherwise run on Metal. It is not a measurement of pure overhead. The timing order was fixed and power conditions were uncontrolled.

The input projection was particularly sensitive. In the hidden-state half of its 2,048 × 4,096 matrix, the largest absolute weight was on the diagonal in 97.95% of rows. Per-row INT4 scaling with these outliers cost most of the draft acceptance. Excluding the diagonal from quantization and restoring it with 2,048 FP16 coefficients (4 KiB) raised C=8 acceptance from 34 to 158 for input projection alone and from 27 to 149 with all seven projections. The head-only baseline accepted 162. All comparisons check the common greedy prefix against the Metal shortlist, including warmup. This is a short coding sample with a full target verifier.

Isolated width-8 zero-input loops measured 0.855 W ANE for QKV and indexers, 0.901 W for output and 0.539 W for corrected input versus 0.001 W idle. GPU power stayed within 0.5 W of idle. CPU package activity increased during the loops. These short system-wide readings support ANE use and do not establish end-to-end energy savings.

## Independent predictor on AC power

The independent worker receives the verifier's committed trunk states through two shared mappings of a single temporary file. After Metal seeds the prompt KV cache, one notification starts the entire draft step, including attention, the shared expert, all routed expert banks and shortlisted output scoring. There are no intermediate calls back into DS4. See the [setup and limitations](README.md#independent-draft-worker) and [per-run measurements](pipeline-results.json).

Each arm ran two cohorts for 24 timed cycles on different 128-token slices of DS4 source code. Both the Metal and Core AI arms use the same draft vocabulary prefix, with full-vocabulary Metal verification. The serial arm uses exactly the same worker and waits immediately. Overlap is the share of worker wall time inside the other cohort's Metal verification interval, measured on the host. It includes host work. Throughput is verified tokens/s.

| Sessions | Metal | Core AI head only | Serial worker | Pipelined worker | Overlap | Serial → pipelined wait |
|---|---:|---:|---:|---:|---:|---:|
| 8 | 188.3 | 186.6 | 133.4 | 182.8 | 97.0% | 575 → 12 ms |
| 16 | 292.1 | 242.1 | 214.7 | 273.8 | 95.7% | 608 → 12 ms |
| 32 | 283.2 | 256.9 | 235.7 | 247.5 | 93.6% | 574 → 14 ms |

Pipelining hid most of the wait. The single-pass INT4 worker lost drafts relative to Metal at every concurrency. At C=16, it completed 48 cohort steps in 2.15 s versus Metal's 2.28 s but accepted 204 versus 283 proposals. Fewer tokens per step outweighed the saved time.

The isolated worker with zero inputs measured 1.62 W ANE and 2.29 W GPU compared with 0.001 W and 1.97 W idle over 13 system-wide macmon samples per arm. This supports ANE activity. It cannot establish exclusive placement of every operator, physically independent memory bandwidth or energy savings.

### Recovering acceptance

A second sweep used two INT4 matrices for each dense projection, with one approximating the first matrix's quantization error. The 256 routed experts and shortlisted output head kept their original INT4 graphs. Each row below was measured in order with a new Metal control between two corrected runs. Machine throughput changed considerably between sweeps. Compare within a row and treat small differences as inconclusive.

| Sessions | Corrected run 1 | Metal control | Corrected run 2 | Accepted, single → corrected → Metal |
|---|---:|---:|---:|---|
| 8 | 107.8 | 115.6 | 106.5 | 127 → 156 → 164 of 192 |
| 16 | 175.6 | 177.1 | 186.9 | 204 → 267 → 283 of 384 |
| 32 | 250.0 | 254.2 | 248.4 | 406 → 541 → 560 of 768 |

The second INT4 pass closed most of the acceptance gap. At C=32 it recovered 135 of the 154 lost accepts. Worker overlap was 93.9–97.0% across the corrected runs. The isolated corrected worker drew 1.64 W ANE versus 0.001 W idle, with GPU power near 1.92 W in both windows. The pipeline has no consistent throughput advantage over Metal in these runs.

All 21 runs matched the Metal shortlist control over each session's common greedy prefix including warmup. The serial and pipelined single-pass arms matched through their entire outputs, as did the two corrected arms. This tests the fixed text benchmark only. Sustained long-context serving, sparse attention, randomized arrivals and generated answer quality on agent tasks remain unmeasured.

## Verifier placement, expert scheduling and storage

The following tests used AC power, two cohorts, the corrected worker and the same 24-cycle greedy workload. [All measurements](placement-results.json) include the other controls and timings. These short single passes are useful for finding avoidable work. Performance drift was substantial, including 316.4 then 139.9 tokens/s on two separate C=16 runs of the same GPU-reduction configuration. Some runs overlapped compilation of a later benchmark binary. Small throughput differences need controlled replication.

| Sessions | Original tok/s | Shared CPU tok/s | Metal reduction tok/s | Host commit time in the same order |
|---|---:|---:|---:|---|
| 16 | 298.9 | 316.7 | 316.4 | 54.1 / 8.5 / 0.16 ms |
| 32 | 208.4 | 216.5 | 218.3 | 99.8 / 12.2 / 0.24 ms |

The CPU can scan completed Metal buffers directly. Alternatively, Metal can reduce all target rows to token IDs in the verification command buffer. Both avoid copying the full logits into session storage and rescanning the chosen row to start the next step. At C=32 with two verified rows per session, full readback alone is 60.625 MiB per cycle, versus 256 bytes of IDs. These are logical transfer sizes in unified memory. Metal still reads the logits and performs the reduction. That work is included in throughput and excluded from the host commit timer.

| Sessions | Inactive banks out of 768 | Skippable calls |
|---|---:|---:|
| 8 | 121 | 15.8% |
| 16 | 36 | 4.7% |
| 32 | 11 | 1.4% |

At C=8 the worker spent 432 ms in expert banks with all calls enabled and 339 ms with empty banks skipped. At C=32 the corresponding figures were 419 and 404 ms. The C=32 baseline exposed only 13.5 ms of worker wait across the run. Sparsity per token does not imply sparsity across the union of a cohort's experts. Whole-bank skipping offers limited benefit at high concurrency. The C=16 no-skip repeat lost its optional stage log during a script change. The count for C=16 comes from the skip run.

### RAM versus file-backed n-grams

At C=16, demand mapping alone achieved 298.7 tokens/s versus 298.9 for explicit reads. At C=32 we bracketed a full preload with ordinary file-backed runs, using Metal reduction and the same corrected ANE predictor in all three.

| Storage | Engine open | Timed n-gram calls | Verified tokens/s |
|---|---:|---:|---:|
| File-backed before | 0.57 s | 229 ms | 212.1 |
| 38.15 GiB host preload | 4.46 s | 26 ms | 198.1 |
| File-backed after | 0.55 s | 245 ms | 211.5 |

RAM made lookups roughly nine times faster. This did not improve aggregate throughput here. The timer sums blocked lookup durations, some of which overlap GPU work. The OS page cache was uncontrolled. Prefer file-backed storage for this workload and retain RAM for reusable context state. A three-run sequence cannot isolate the cause of the throughput change.

Across 20 runs, all independent-worker variants produced identical complete greedy outputs at each concurrency. The three Metal draft controls matched through the shorter common prefixes. At C=32, Metal drafting with Metal reduction reached 213.3 tokens/s versus 211.5–218.3 for the corresponding file-backed pipeline runs without skipping. This does not establish an ANE speedup.

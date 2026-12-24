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

## Prompt history for the independent Qwen4 worker

For this non-streaming Qwen4 bundle, DS4's default auto policy starts with a cold MTP history. Most historical K/V entries are zero. The prior independent worker inherited that default. Explicitly preparing the predictor history changes proposal quality without changing the target model. The following arms all use the same corrected Core AI decode worker and full target verification. Metal always runs the target prompt. The ANE arm processes each session's draft history while Metal admits the following session.

| Sessions | Accepted with cold history | Accepted with Metal / ANE history | Group admission seconds, cold / Metal / ANE | ANE seed work / exposed wait |
|---|---:|---:|---:|---:|
| 8 | 156 / 192 | 163 / 163 | 1.26 / 1.49 / 0.97 | 53 / 6 ms |
| 16 | 267 / 384 | 297 / 297 | 2.94 / 3.11 / 2.90 | 112 / 6 ms |
| 32 | 541 / 768 | 593 / 593 | 6.64 / 6.69 / 6.58 | 250 / 8 ms |

Metal and ANE preparation produced identical complete greedy outputs on these short text slices. At C=32 both raised acceptance from 70.4% to 77.2%. About 97% of worker seed time intersected the next session's admission window. This is a host-side overlap measurement. The three configurations ran once per width. Changes in background load and power state limit timing comparisons, particularly at C=8. The acceptance gains come from populating history. No exclusive advantage over Metal preparation is established.

## Read-ahead and early restore

One session of C returns to an 8,192-token checkpoint and appends 128 tokens. The other C−1 sessions generate six batches while the scheduler anticipates the return. These are medians in ms over six samples per cell, two at each of C=8, 16 and 32. Compare against the demand arm within each sweep. The two sweeps had different baseline speeds.

| Sweep | Prediction | Exposed read or correction wait | Time to first token | Largest incumbent gap |
|---|---|---:|---:|---:|
| Read ahead | Demand | 31.1 | 222.1 | 77.4 |
| Read ahead | Hit | 0.02 | 220.1 | 67.8 |
| Read ahead | Miss | 32.4 | 231.2 | 71.0 |
| Early restore | Demand | 31.7 | 292.2 | 103.5 |
| Early restore | Hit | 0.0 | 265.8 | 115.9 |
| Early restore | Miss | 41.1 | 307.4 | 109.9 |

Hiding the file read alone did little for time to first token. Staging the live session before the request saved 26 ms on a hit, with a 12 ms increase in the median worst gap for existing streams. A miss spent an extra 175 MB reading the stale version. Every trial matched the uninterrupted continuation for 32 tokens. These controlled hits and misses do not estimate actual prediction accuracy. Reserve early restoration for a credible return signal and enough slack in the incumbent stream.

## Selective speculative verification

[Per-run measurements](options.json) cover the prompt-history, restore and confidence experiments. The confidence test used the default cold draft history, the corrected Core AI worker, a 32,768-token shortlist and a full Metal target. The heuristic compares the top two block scores. At C=16 without filtering, the verifier accepted 11 of 63 proposals with gaps under 0.5 and 145 of 148 with gaps of at least 4. There is useful information in these scores. Filtering weak proposals changes how far each session gets during 24 cycles, so later proposals can differ.

The table gives verified tokens/s in the first and reverse-order passes. Compare arms within each pass. Speeds changed considerably between passes. There were two warmups, and measurement includes the final worker drain.

| Sessions | No filter | Minimum gap 0.5 | Minimum gap 1 |
|---|---|---|---|
| 8 | 195.0 / 92.2 | 188.4 / 91.5 | 195.0 / 92.9 |
| 16 | 304.8 / 142.2 | 312.7 / 142.7 | 308.1 / 150.3 |
| 32 | 400.5 / 202.3 | 352.6 / 209.8 | 340.1 / 207.4 |

At C=32 a threshold of 1 removed 210 of 768 speculative rows but reduced accepted drafts from 541 to 460. That is 13.7% fewer total target rows, including the mandatory first row per session, and 6.2% fewer generated tokens. The throughput effect changed sign in reverse order. Keep the gate optional. Every repeated threshold produced identical complete greedy tokens for its own two runs. All 27 gate and prompt-history trials matched the previous Metal control over their common output lengths. This is a short code sample, with no claim about behavior on a broad task suite.

## Three waves of file requests and repairs

[Workload measurements](workload.json) and [run instructions](README.md#multi-turn-repair-workload). The primary metric is correct repairs per minute over six consecutive turns. Warm time includes prompt admission, tool lookup, generation and worker drain. The prefix-inclusive rate also charges once for building the prefix and cloning it across the sessions. Both exclude engine startup, worker startup and offline scoring. Aggregate tokens/s includes extra generation while waiting for the slowest stream to finish a line. It excludes input tokens.

| Prefix | Sessions | Draft | Passed | Repairs/min | With prefix | Aggregate tok/s | Decode tok/s | Admission (s) | Decode (s) |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 8192 | 8 | None | 24/24 | 107.3 | 69.6 | 34.0 | 115.6 | 9.48 | 3.95 |
| 8192 | 8 | Metal | 24/24 | 105.6 | 69.5 | 34.9 | 123.3 | 9.78 | 3.86 |
| 8192 | 8 | Core AI | 24/24 | 112.6 | 73.3 | 36.7 | 121.6 | 8.93 | 3.86 |
| 8192 | 16 | None | 48/48 | 120.0 | 92.5 | 40.0 | 136.9 | 17.00 | 7.01 |
| 8192 | 16 | Metal | 48/48 | 119.3 | 92.2 | 40.5 | 192.8 | 19.06 | 5.07 |
| 8192 | 16 | Core AI | 48/48 | 121.1 | 93.0 | 40.2 | 187.2 | 18.67 | 5.11 |
| 8192 | 32 | None | 96/96 | 101.6 | 87.0 | 35.6 | 177.4 | 45.32 | 11.37 |
| 8192 | 32 | Metal | 96/96 | 108.1 | 93.1 | 39.1 | 235.3 | 44.43 | 8.86 |
| 8192 | 32 | Core AI | 96/96 | 106.5 | 90.5 | 37.6 | 223.4 | 45.00 | 9.11 |
| 16384 | 8 | Metal | 24/24 | 82.8 | 39.9 | 27.7 | 95.8 | 12.36 | 5.02 |
| 16384 | 8 | Core AI | 24/24 | 86.2 | 40.7 | 28.2 | 94.8 | 11.73 | 4.98 |

At 8,192 tokens every arm passed 168/168 tickets across the three concurrency levels. File requests and repair expressions matched the plain control after stripping first-line whitespace. These are repeated tests of eight templates. They establish narrow functional agreement, with no test of repository recall or open-ended agent quality.

At C=32 the Core AI pipeline took 54.11 seconds, including 45.00 seconds admitting 192 chunks of 128 tokens. The worker spent 1.20 seconds on decode proposals, of which 1.11 seconds intersected host verification windows for the other cohort. This is wall-clock overlap, with no inference about physical bandwidth isolation. Metal accepted 900/992 proposals and the independent worker accepted 851/992. Different draft histories and quantization both affect that comparison.

A 10% cut in the 45 seconds spent admitting chunks would save 4.5 seconds, twice the observed 2.26-second decode saving over plain Metal. This is a sensitivity calculation. The next optimization to test is batching independent 128-token suffixes while keeping each session's recurrent state, attention positions and cache writes separate. Start with shared dense projections and per-session sequence operations. Keep the full target verifier on Metal. Check per-session logits and greedy continuations against sequential admission before measuring throughput.

One run per configuration on AC power. Order at C=8 was Core AI, Metal, plain. C=16 used plain, Metal, Core AI. C=32 used Metal, Core AI, plain. The longer C=8 comparison used Metal followed by Core AI. Run order, background work and power state can affect small differences. No evidence here establishes a consistent advantage over native Metal drafting.

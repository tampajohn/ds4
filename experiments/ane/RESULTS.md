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

## Packed suffixes and continuous scheduling

[Reproduction instructions](README.md#packed-suffixes-continuous-admission-and-session-residency), [numerical controls](pack-controls.json) and [per-run measurements](schedule.json). The target remains Qwen4 on Metal. All these measurements use an 8,192-token base prefix on AC power.

### Preserving the sequential computation

The first packed implementation selected a different Metal split-K reduction order on narrow dense products. At eight sessions the worst relative logit L2 error reached 13.16% and 228 of 256 greedy continuation tokens matched. Running the experts separately still produced 13.48% error. Disabling split-K on both sides lowered it below 0.000001 and restored all 256 matches.

The final experiment keeps the ordinary sequential reference unchanged. At 128 input rows, Metal dispatches four groups along the token dimension and needs 32 output tiles to fill its target of 128 groups. Products up through 992 outputs have at most 31 tiles, so we run these products in 128-row views to preserve the reduction order. Wider products still share work. This is specific to the current Metal kernel and suffix size.

| Sessions per pack | Serial / packed ms, first | Serial / packed ms, repeat | Matching tokens per pass |
|---:|---:|---:|---:|
| 1 | 284 / 178 | 213 / 173 | 32/32 |
| 2 | 395 / 503 | 391 / 475 | 64/64 |
| 4 | 1,080 / 689 | 931 / 635 | 128/128 |
| 8 | 2,097 / 1,259 | 1,858 / 1,101 | 256/256 |

The maximum relative logit L2 error was 3.78 × 10⁻⁷ in both passes. All 480 tokens matched per pass. Eight suffixes reduced admission time by 40–41%. Two cost more than independent calls in both passes. The reference always ran first. The width-one case shows meaningful path and warmup differences even without batching. Avoid interpreting the entire difference as an effect of shared matrix work.

### Four tool returns during ongoing generation

Each cell gives elapsed time / longest incumbent gap in milliseconds. The last three modes evicted two suspended sessions to storage. They admitted one request per tick when the previous gap exceeded 85 ms. Otherwise they admitted both together.

| Peak sessions | Serial, RAM | Paired, RAM | Demand | Two predicted hits | Miss then hit |
|---:|---:|---:|---:|---:|---:|
| 8 | 1747 / 491 | 1730 / 489 | 1653 / 473 | 1605 / 446 | 1732 / 484 |
| 16 | 2327 / 572 | 2078 / 483 | 2092 / 468 | 2215 / 522 | 2225 / 499 |
| 32 | 2737 / 555 | 2909 / 593 | 2950 / 382 | 2839 / 352 | 3114 / 392 |

All four alternatives matched the serial output across 800 token positions each. At C=32 the adaptive modes admitted one request at a time. Two correct predictions reduced exposed read wait from 67.7 to 0.037 ms total. Loading the sessions still took 43.5 ms. The longest incumbent gap fell 37% against serial RAM, but elapsed time increased 3.7% before counting 59.6 ms of spill writes. The worst returning request waited 571 ms for logits. Reducing incumbent stalls can push latency onto waiting requests.

The two cold payloads totaled 565,388,096 bytes. The staging buffer uses half that size. These are payload sizes, with no RSS claim. Keep active state in memory when possible. Read ahead on credible return signals under pressure. A hit did not consistently improve total time at C=16. Each mode ran once per concurrency in table order with synthetic arrivals.

### Isolating admission pacing at C=32

A separate run kept every session resident. The order was serial, paired, paced, paced, paired, serial. Each row averages two runs. The paced policy chose a single return per tick throughout both runs. Every comparison matched the reference 480-token sequence.

| Admission | Elapsed ms | Largest incumbent gap ms | Slowest return to logits ms |
|---|---:|---:|---:|
| Serial | 2814 | 585 | 454 |
| Paired | 2677 | 511 | 383 |
| Paced | 2649 | 330 | 536 |

Pacing reduced the mean of the worst incumbent gaps by 44% versus serial and 35% versus paired. The slowest returning session waited 153 ms longer than with pairs. Prefer pacing when keeping existing streams responsive matters more than immediately admitting the second arrival. These measurements isolate the scheduling choice from storage traffic.

### Packed repair workload and draft placement

The same tasks and warm timing boundaries as the three-wave repair test above, with eight suffixes per pack. The routed arm starts on Metal and enables the Core AI draft worker after a turn averaging at least 100 ms per two-cohort round.

| Sessions | Draft policy | Worker turns | Correct / attempted | Repairs/min | Total tok/s | Decode tok/s | Admission s | Decode s |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 8 | None | 0/6 | 24/24 | 123.4 | 39.1 | 102.0 | 7.20 | 4.47 |
| 8 | Metal | 0/6 | 24/24 | 121.0 | 40.0 | 115.8 | 7.79 | 4.11 |
| 8 | Core AI | 6/6 | 24/24 | 119.9 | 39.0 | 106.1 | 7.59 | 4.42 |
| 8 | Routed | 0/6 | 24/24 | 121.1 | 38.3 | 99.0 | 7.29 | 4.61 |
| 32 | None | 0/6 | 96/96 | 148.3 | 51.9 | 178.4 | 27.53 | 11.30 |
| 32 | Metal | 0/6 | 96/96 | 145.4 | 52.6 | 238.5 | 30.88 | 8.74 |
| 32 | Core AI | 6/6 | 96/96 | 158.5 | 56.0 | 240.4 | 27.87 | 8.47 |
| 32 | Routed | 5/6 | 96/96 | 163.3 | 57.5 | 242.6 | 26.91 | 8.37 |

The router left the worker idle at C=8. At C=32 the first GPU-only turn averaged 169 ms per round. It enabled the worker for the remaining five turns. All eight trials matched the corresponding packed GPU control on first-line requests and answers. At C=32 the routed run increased correct repairs/min by 10.1% versus packed plain Metal. Charging prefix build and cloning gives 127.9 versus 120.3 repairs/min. The always-on worker gained 6.9% on the warm measure.

At C=32 the routed run saved 1.05 s against the always-on worker, with 0.96 s of the difference coming from admission. This does not establish an advantage from switching itself. The previous turn's duration includes host work and speculative rounds can generate two tokens, so time per round is an imperfect load signal. Each policy ran once. C=8 ran routed, Core AI, plain. C=32 ran plain, Core AI, routed. Both native Metal controls ran last, C=32 then C=8. Native Metal retained draft rows across turns while Core AI refreshed its 128-row draft window at each turn. These tests do not establish independent memory bandwidth. The fixture exercises arithmetic repairs in resident context, with no claim about broader coding quality.

At C=32 the always-on Core AI arm finished 9.0% more correct repairs per minute than native Metal drafting. Admission accounted for 3.01 s of the 3.28 s difference, despite the worker accepting fewer proposals (851 versus 900 of 992). At C=8 plain Metal was fastest. Prefer testing worker placement on loaded systems with substantial prompt traffic.

## Integrated scheduling under forced checkpoint pressure

[Run protocol](README.md#integrated-scheduling-experiment) and [measurements](flow.json). Two groups advance independently through three two-turn file repair tasks per session. There is a simulated 150 ms tool delay per request. We evict two suspended sessions per group per wave, read one checkpoint ahead and restore its peer on demand. Admission packs shrink from eight to four if a decoding peer's last completed turn averaged over 42.5 ms per step. C=8 uses four per group throughout. In routed runs each group starts with ordinary GPU decoding and uses the Core AI draft worker after a turn averaging at least 50 ms per group step.

The primary rate counts correct repairs per minute, including durability writes, waiting and restoration. The prefix-inclusive column adds the initial prefix build and cloning time. The two latency columns give the longest within-turn pause between decode steps and the longest delay between a tool becoming ready and its group's first decode step finishing. A step can commit two tokens. A worker turn means one group used Core AI for one turn. All target computation remains on Metal.

| Sessions | Policy | ANE turns | Repairs/min | With prefix | Generated tok/s | Admission s | Decode s | Max gap s | Max return s |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | GPU only | 0/12 | 183.0 | 113.1 | 51.3 | 4.23 | 2.55 | 0.50 | 0.91 |
| 8 | Metal draft | 0/12 | 153.1 | 98.2 | 46.1 | 5.51 | 2.69 | 0.63 | 1.31 |
| 8 | Core AI draft | 12/12 | 135.4 | 85.4 | 40.3 | 5.69 | 3.71 | 0.72 | 1.17 |
| 8 | Routed | 0/12 | 174.3 | 109.9 | 48.9 | 4.20 | 2.76 | 0.55 | 0.93 |
| 16 | GPU only | 0/12 | 100.8 | 75.8 | 31.9 | 17.12 | 10.35 | 1.71 | 3.17 |
| 16 | Metal draft | 0/12 | 116.9 | 84.8 | 38.6 | 17.12 | 6.32 | 1.84 | 3.20 |
| 16 | Core AI draft | 12/12 | 124.8 | 89.1 | 40.4 | 15.54 | 6.36 | 1.54 | 3.17 |
| 16 | Routed | 10/12 | 122.3 | 85.1 | 39.3 | 15.68 | 6.68 | 1.31 | 3.10 |
| 32 | GPU only | 0/12 | 147.4 | 122.8 | 50.0 | 27.84 | 10.34 | 1.08 | 4.50 |
| 32 | Metal draft | 0/12 | 133.3 | 108.6 | 47.4 | 33.37 | 8.75 | 1.54 | 5.38 |
| 32 | Core AI draft | 12/12 | 143.1 | 115.0 | 49.3 | 30.33 | 8.78 | 1.36 | 5.65 |
| 32 | Routed | 10/12 | 140.2 | 112.6 | 48.2 | 30.76 | 9.07 | 1.20 | 5.64 |

### Fixed packs of eight at C=32

| Sessions | Policy | ANE turns | Repairs/min | With prefix | Generated tok/s | Admission s | Decode s | Max gap s | Max return s |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | GPU only | 0/12 | 126.7 | 103.2 | 42.9 | 32.07 | 12.32 | 2.05 | 4.26 |
| 32 | Routed | 10/12 | 134.7 | 109.1 | 46.3 | 31.46 | 10.10 | 1.74 | 5.73 |
| 32 | Routed, deferred replies | 10/12 | 139.0 | 113.0 | 47.8 | 30.55 | 9.64 | 1.65 | 5.46 |

### Interpreting the integrated runs

With variable pack sizes, plain GPU decode led at C=8 and C=32. The Core AI worker led at C=16, at 124.8 correct repairs/min versus 100.8 for plain GPU. The router left it idle at C=8 and enabled it for ten of twelve group turns at both higher loads. C=16 was also where the GPU control spent 10.35 s decoding, virtually identical to the earlier C=32 GPU control's 10.34 s despite generating fewer tokens. Treat this as an observation requiring replication.

At C=32 routing saved 1.27 s of decode time compared with ordinary GPU decoding, but spent 2.91 s more in admission. With the worker always enabled, its draft interval overlapped the other group's target verification window for only 28% of worker time, compared with 92% in the earlier lockstep run. These are host timing windows. Groups can now be in different phases, and waiting for replies every tick also limits overlap. The independent scheduler, forced storage traffic and different termination rules make the earlier workload a separate experiment.

The 12 variable-pack runs used AC power. Orders were routed, plain, Metal draft, Core AI at C=8, then plain, routed, Core AI, Metal draft at C=32, then Metal draft, Core AI, routed, plain at C=16. The fixed-pack controls followed in routed, plain and deferred-reply order. They were run after extracting prompt and decode helpers shared with the earlier repair benchmark. Each configuration ran once. Even the same initial repository prefix took 4.60 to 9.75 seconds to build across the variable-pack trials. Hardware conditions varied enough to rule out a universal routing threshold from these data.

The stress case forces storage traffic even when memory is plentiful. It demonstrates overlapping I/O and checkpoint recovery under a configured limit. It does not measure peak memory saved or predict a normal user's eviction rate. The fixtures still test a narrow set of arithmetic repairs. They cannot establish quality on open-ended coding tasks or latency for a production server.

Across the 15 runs, all 960 repeated ticket attempts passed and matched the first-line tool requests and repairs of the corresponding variable-pack GPU reference. All 180 restores passed the full token-history check. The temporary files carried 55.72 GB of payload in total. They were closed after use. The thread hid an estimated 10.15 s of read time across the runs. This counts time overlapping other work or the simulated tool delay and cannot be interpreted as net throughput gained.

With packs fixed at eight, routing increased correct repairs/min by 6.4% against the matched GPU control. Deferring 36 of 66 worker collections increased measured overlap from 38.9% to 66.6% and reduced decode time from 10.10 to 9.64 s. Admission time also changed by 0.91 s. The fastest C=32 result remained the variable-pack GPU control. Keep both pacing and worker placement selectable and evaluate them against the actual arrival pattern.

## Independent request admission at 8K

This run removes the wait for every request in a group to finish its turn. The two banks still determine predictor addresses. Each session has its own deadline, stop condition, checkpoint and admission decision. See [the reproduction steps](README.md#per-request-admission) and [relative timing records](live.json).

The table reports correct repairs per warm minute. Admission includes preparing suffixes, packed GPU prefill and any predictor seeding. Decode includes verification and worker drain. Both columns are cumulative seconds. Return measures seconds from simulated tool readiness through the first generated step. Gap is the largest within-turn step interval. Reads count restored sessions. Early counts transitions that began while another session in the same bank was still on the preceding turn. Group runs record only group maxima. The two group controls were rerun in this sweep.

| C | Mode | Repairs/min | Admission | Decode | Return p95 | Return max | Gap max | Reads | Early |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | plainLive | 144.6 | 6.32 | 3.05 | 1.11 | 1.12 | 0.60 | 7 | 11 |
| 8 | aneLiveRoute | 137.1 | 6.44 | 3.30 | 1.15 | 1.23 | 0.69 | 7 | 13 |
| 16 | plainLive | 132.0 | 15.20 | 6.22 | 2.07 | 2.07 | 1.38 | 4 | 39 |
| 16 | aneLiveRoute | 132.3 | 15.44 | 5.84 | 2.27 | 2.27 | 1.38 | 4 | 45 |
| 32 | plainGroup | 168.8 | 24.27 | 8.76 | — | 4.58 | 1.06 | 12 | — |
| 32 | plainLive | 160.0 | 27.45 | 8.12 | 3.28 | 3.34 | 1.18 | 4 | 103 |
| 32 | aneLiveRoute | 149.2 | 29.28 | 8.86 | 4.75 | 4.77 | 1.25 | 4 | 97 |
| 32 | aneGroup | 149.6 | 28.46 | 8.64 | — | 5.38 | 1.39 | 12 | — |
| 32 | aneLive | 146.0 | 30.39 | 8.59 | 4.78 | 4.88 | 0.96 | 4 | 88 |
| 32 | metalLive | 142.3 | 32.25 | 7.79 | 5.10 | 5.13 | 1.27 | 4 | 87 |

At C=32, 103 of 160 possible GPU-only turn transitions overlapped a peer's preceding turn. The longest tool return fell 27% from 4.58 to 3.34 s while throughput fell 5.2%. Admission cost rose 3.17 s despite eight fewer restores. GPU-only decode took 0.64 s less. In the routed comparison the maximum return fell from 5.38 to 4.77 s with nearly flat throughput. Individual stops change the amount of post-newline work and the timing of subsequent arrivals. These comparisons capture the whole scheduling change.

The C=32 live router selected Core AI for 164 of 192 turns. Twenty ticks combined ordinary and worker-assisted streams. The GPU accepted 575 of 611 proposals (94.1%). Active requests filled 48.4% of the fixed worker slots, rising to 53.6% with always-on drafting. The routed run spent 29.28 of 38.62 s in admission and 8.86 s decoding. The longest queue including restore was 4.02 s. The always-on worker had a smaller maximum step gap than plain live GPU decode, but a longer tool return and lower throughput. At C=8 the route never triggered. That timing difference cannot be attributed to ANE compute.

For the next comparison, hold arrivals fixed and test whether packing more ready suffixes together cuts admission cost without delaying active streams. The CPU already schedules reads and the GPU already compacts active rows. A variable-width predictor would address idle worker slots, but even a perfect predictor would leave GPU prefill work.

At C=16 the router selected 75 of 96 turns. Decode took 0.38 s less and admission took 0.24 s more. The two rates were within 0.3%, too close to rank from single runs. At C=32 native Metal drafting had the shortest decode time and the longest admission time.

All 720 repeated repair attempts passed. Each pair of stripped first lines matched its same-concurrency GPU reference. All 62 restores passed token-history checks. The CPU staged 34 reads ahead of use. Temporary payload writes totaled 18.72 GB. This experiment used eight arithmetic templates and an 8,192-token shared source prefix. It measures neither open-ended coding quality nor independent memory bandwidth. Each configuration ran once in the order in [live.sh](live.sh). Core AI placement was requested and individual operations were not hardware profiled.

## PLE suffix projections during GPU decode

[Reproduce the runs](README.md#ple-suffix-prefill-while-metal-decodes) or inspect the [timing events and score comparisons](ple.json). The worker replaces both Metal PLE products on every incoming suffix. The GPU handles ordinary decode and all remaining target computation. These runs use an eight-session admission cap (four at C=8) and no speculative decoding. The GPU controls also reserve ready suffixes in advance. The serial run uses corrected INT4 without reserving ahead. The second GPU and pair runs reverse the initial comparison order at C=32.

Throughput is correct repairs per warm minute. Admission and decode are totals in seconds. Return p95 measures tool-ready through first step in seconds. Reserved counts worker suffixes submitted before a decode step. Overlap is the share of worker wall time inside host decode intervals. Line changes count tickets with different stripped first lines for either the file request or the answer. Top-1 changes count turns with a different first-token argmax. L2 is the median relative error over full next-token score vectors at admission. All comparisons use the first same-width GPU run.

| C | Mode | Repairs/min | Admission | Decode | Return p95 | Reserved | Overlap | Line changes | Top-1 changes | L2 |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | gpu | 180.7 | 4.71 | 2.40 | 0.89 | — | — | 0 | 0 | 0.00% |
| 8 | int4 | 168.3 | 5.43 | 2.48 | 1.10 | 25/48 | 49% | 3 | 3 | 17.01% |
| 8 | pair | 158.2 | 5.81 | 2.62 | 0.99 | 26/48 | 42% | 0 | 0 | 14.10% |
| 16 | gpu | 135.0 | 14.79 | 6.18 | 2.37 | — | — | 0 | 0 | 0.00% |
| 16 | int4 | 135.9 | 14.72 | 6.11 | 2.40 | 47/96 | 43% | 6 | 3 | 15.78% |
| 16 | pair | 134.1 | 15.04 | 6.13 | 2.46 | 54/96 | 49% | 0 | 0 | 12.96% |
| 32 | gpu | 151.9 | 28.90 | 8.60 | 2.54 | — | — | 0 | 0 | 0.00% |
| 32 | int4 | 155.4 | 28.38 | 8.25 | 2.55 | 165/192 | 72% | 6 | 3 | 15.91% |
| 32 | pair | 179.8 | 24.40 | 7.17 | 2.13 | 165/192 | 81% | 0 | 0 | 13.22% |
| 32 | serial | 151.9 | 28.91 | 8.54 | 2.61 | 0/192 | 0% | 0 | 0 | 13.22% |
| 32 | gpu2 | 157.2 | 27.88 | 8.34 | 2.44 | — | — | 0 | 0 | 0.00% |
| 32 | pair2 | 157.6 | 28.15 | 7.97 | 2.61 | 165/192 | 78% | 0 | 0 | 13.22% |

All 792 repeated arithmetic repairs passed. The benchmark replaced the GPU projections on 135,168 suffix rows and checked each n-gram ID. The corrected worker preserved every first-token choice and both stripped first lines on all 360 of its tickets, including the serial arm. Raw bytes sometimes differed at line endings. Single INT4 changed 15 first-line pairs and nine first-token choices. The same templates recur, so these counts do not estimate quality on arbitrary code.

The single and corrected INT4 graphs had 15.45% and 1.14% relative projection errors on 256 sampled n-gram inputs against the original weight reference. Correction left substantial downstream drift. At C=32 the corrected graph still showed 13.22% median and 45.22% maximum relative score error. Later turns can also reflect prior differences in generated text. Passing the fixtures cannot establish equivalence for sampling, long trajectories or less constrained generation.

The first C=32 pair run led its GPU control by 18.4%. Reversing the order produced a 0.3% lead. Even the initial prefix, which uses the same Metal code before either route activates, took 5.77 versus 7.26 seconds in the first comparison and 7.80 versus 7.74 seconds in the repeat. The large gain did not reproduce.

Of the 192 turns at C=32, 165 were ready early enough to start worker preparation before a decode step. Corrected INT4 spent 60–70 ms waiting on replies across the entire run, compared with 298 ms in serial mode. The repeat spent 745 ms preparing inputs, including n-gram gathers, and 22 ms copying worker results to GPU buffers. The GPU control gathers inside its normal graph, so its preparation counter includes only prompt work. The worker ran for just 319 ms total in the repeat. Hiding that interval alone offers limited scope for speeding up a 36.5-second run.

In [separate macmon samples](ple-power.json), the ANE averaged about 0.001 W in the two background windows, 3.83 W while repeatedly running the single graph and 5.41 W with the corrected graph. These are system-wide readings under sustained worker load. They support actual ANE activity. They cannot establish per-operation placement, concurrent device occupancy, dedicated memory bandwidth or energy per repair.

### Matched admission cycles

The [same-process control](ple-match.json) alternated order across ten measured pairs after one warmup pair. Both paths started from the same restored 8K snapshot, advanced eight incumbent sessions by one token and admitted eight 128-token suffixes. All 80 arrival argmax choices matched. GPU-only was faster in eight pairs. The median wall times were 1,078.6 ms on GPU alone and 1,100.4 ms with the corrected worker. The median paired penalty was 21.8 ms. Total measured time rose 2.3%.

Keep the worker opt-in. The experiment demonstrates offloading actual suffix products and overlapping worker time with decode. It provides no reproducible throughput advantage for this placement. The next candidate should account for more of the admission interval and preserve target arithmetic. Profile the remaining packed Metal prefill before moving another projection.

## Packed prefill operation profile and independent branch offload

The [operation breakdown, paired controls and repair results](BRANCHES.md) cover 8K and 32K prefixes, all 30 Gated DeltaNet gate projections and all 40 shared experts. The shared expert improved 8K admission time by 5.1% at width eight relative to Metal with the same command boundaries. Its end-to-end rate changed by less than 1.3% at each tested concurrency. Both offload paths changed some greedy continuations and remain opt-in.

## GPU, SME2 and ANE

The [three-engine capacity test](TRIAD.md) covers seven combinations on all 30 DeltaNet gate matrices, single-row GPU streaming under load and concurrent SME2 residual correction. The strongest GPU baseline queued the full set. No repeatable three-engine throughput gain emerged. SME2 correction reduced median projection error from 28.29% to 0.0349%, with an additional 480 MiB of residual weights.

## Rust continuous-batching experiment

The [live scheduler results](rust/LIVE.md) compare Metal with a bounded Rust prefill queue running n-gram reads and paired INT4 PLE projections through Core AI. Both paths completed all 168 repairs. The hybrid changed warm token throughput by +0.6%, +8.5% and −4.9% at C=8, 16 and 32 respectively. At C=32 the worker overlapped 83% of its interval with decode, but only 0.19 s of the 38.18 s run was spent inside Core AI. Keep this placement experimental.

## Qwen4 block zero

[The static block split](rust/block-results/README.md) moves the first block's input mixer and projections, output projection, feed-forward mixer and shared expert to two Core AI graphs. Metal keeps the recurrent state, scan and dynamic expert routing. This separate benchmark leaves PLE on Metal. The two-stage INT4 path and GPU-only control both passed all 168 live repairs. The C=16 live runs had large differences in prefix time before any offload. Use the alternating snapshot trials to evaluate whether a placement helps.

## Double-buffered block zero

[The double-buffering trials](rust/pipe-results/README.md) reuse disjoint rows for two session groups. Core AI tail A overlaps Metal scan B, and tail B overlaps Metal experts A. Against a serial split at identical widths, the scan-through-experts interval improved in all eight matched repetitions, with a 13.5% median time reduction. The complete matched cycle improved by only 0.3% and remained 0.7% slower than GPU-only. The split is benchmark-only.

## Cross-request overlap across recurrent layers

[The extended pipeline](rust/depth-results/README.md) holds two groups apart through layer 2, then rejoins them before full attention. In the matched C=16 experiment, Metal covered 76% of the second Core AI tail and the earlier n-gram read covered much of the first. Median total blocking at the two tail fences fell from 52 ms to 4 ms. The complete cycle improved 0.7% versus serial splitting and was 4.1% slower than GPU-only. In one C=32 run GPU-only reached 35.18 tokens/s versus 33.18 for the extended pipeline. All four arms solved 96 of 96 synthetic repairs. The three hybrid schedules produced byte-identical admission scores and generated text.

[Two groups of eight](rust/wide-results/README.md) rejoin after block 1 at C=32. Overlap cut the split interval by 35% in matched cycles. In continuous batching, only 83 of 192 turns used the split and the affected interval accounted for 2.47% of serial runtime. The concurrent split reached 40.89 tokens/s versus 40.83 GPU-only. The unsplit hybrid led at 43.22 tokens/s in this single live trial. All schedules passed 96/96 synthetic repairs.

[Reversing the order](rust/paired-results/README.md) reversed the original wide hybrid result. [Merged decode and earlier n-gram reads](rust/merged-results/README.md) won all four measured performance comparisons with the merged GPU control twice at C=16. The two-bank GPU control still had lower p95 tool latency in both C=16 runs. C=8 and C=32 showed mixed results.

[Resident full-width admission](rust/resident-results/README.md#full-width-admission) beat the original two-bank GPU schedule on throughput, correct repairs per minute, p95 tool-return time and mean token gap in both passes at C=8, 16 and 32. The hybrid averaged 35.80, 41.59 and 49.34 tokens/s. An equally wide GPU-only control reached 35.69, 41.52 and 49.47. The hybrid led the wide GPU control on tool p95 in all six pairs and won every target metric together in only one. All synthetic repairs passed. These are benchmark-only schedules.

## Separate TML variable-loop experiment

At C=32, fixed two passes and learned per-request routing each solved 11 of 32 adapted output-prediction tasks. Mean batch times were 6.58 and 8.59 seconds respectively. See [method and results](varloop/results/README.md).

## Shared mixed-depth MLX decoder

On the M5 Max, combining two- and three-loop requests in one GPU batch processed 203.6 versus 170.7 positions/s with fixed token histories. Top choices differed on 1.65% of positions. A separate ordered Core AI policy solved 52/96 versus 49/96 for random allocation and 54/96 for fixed three. The ranking advantage remains uncertain. See [measurements and limitations](varloop/results/trajectory.md).

## Expanded variable-loop study

On 256 held-out output-prediction tasks at C=32, the ordered PyX controller scored 148 after training on 192 prompts and 146 after training on 4,096. Decoder supervision scored 142. Fixed two led throughput and fixed three led accuracy. See [recorded results and replay checks](varloop/results/pool1/README.md).

## Three specialists versus stock

At C=32 the six-bit upstream MLX batch generator solved 184/256 tasks in both trials. The four-bit specialist controller solved 168, versus 163 for shuffle and 172 for the earlier scaled controller. Throughput was 153 correct/min for the specialists versus 157.7 and 195.6 for stock. [Brief](varloop/BRIEF.md) · [Results and numerical qualifications](varloop/results/specialist/README.md)

## Six-bit retest

On 256 fresh output-prediction tasks at C=32 the six-bit specialists solved 187 at 162.1 correct/min versus 195 at 147.7 for stock. The four-bit-trained controller on six-bit MLX solved 184, while a seeded random half-batch policy solved 173. See the [full controls and paired results](varloop/results/precision/README.md).

## Adaptive TML loop budgets

Across three C32 trials on 768 new tasks, six-bit adaptive scheduling improved correct answers per minute over paired stock by 1.5–4.0% without a competing process and 4.5–6.0% under synthetic GPU contention. Accuracy ranged from matching stock to three fewer correct answers per 256. Only the first policy changed decisions with load. See the [paired controls and limitations](varloop/results/adaptive/README.md).

## Continuous TML serving and latent prediction

Admission-only routing improved useful throughput by 3.44% at C=8 and 3.89% at C=16 on disjoint sets of 512 tasks each, with five fewer correct answers overall. Token-level retirement produced identical grades and took longer. The [hardware controls, separate JEPA-style ablation and continuous trial](varloop/results/stream/README.md) distinguish predictor speed from end-to-end performance.

## Live JEPA-style routing and substitution

On 192 PyX prompts the exploratory 37.5% skip setting matched all stock grades and improved useful throughput by 11.99% at C=8 and 10.10% at C=16. The supervised gate was competitive. Direct state correction changed no grades at the quarter and half budgets. See the [matched controls, distribution diagnostics and limitations](varloop/results/latent/README.md).

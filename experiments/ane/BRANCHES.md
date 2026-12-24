# Packed Qwen4 prefill on M5 Max

[Reproduction commands](README.md#packed-prefill-profiling-and-branch-offload) · [Operation times](pack_profile.json) · [Metal overlap](branch_timeline.json) · [Worker probes](branch_probe.json) · [DeltaNet results](gdn-results.json) · [Shared expert results](shared-results.json)

## Where packed prefill spends time

The model is Qwen4-35B-A3B Q4_K-Routed-BF16 on a 128 GB M5 Max. Each restored session receives 128 new source tokens. The timer covers packed prefill from input staging through final logits and session updates. Prefix creation, snapshot loads and output decoding are outside it. This is a single admission pack, distinct from the repair loop below.

Each context has separate instrumented and ordinary processes, each starting with an eight-session warmup followed by widths 1, 4, 8, 8, 4, 1. The parser checks the ordered kernel names for every encoder, including split products, against the DS4 graph. It rejects missing or unexpected passes and checks the greedy top choices against the ordinary run. All arms use the existing per-128-row split-K reduction policy. A final vocabulary encoder may include the device keepalive dispatch.

Mean times in milliseconds across two measured passes. The n-gram read is part of the ordinary wall time and can overlap Metal. Encoder sums come from the separate trace. Timing instrumentation changes encoder boundaries and can perturb scheduling. Multiple intervals can overlap, so the sum can exceed wall time. The 32K width-four trace in particular ran much slower than the ordinary control. Use these samples to locate work, and the uninstrumented comparisons below to evaluate execution choices.

| Prefix | Width | Wall | N-gram read | Traced wall | Encoder sum | Gate projection |
|---:|---:|---:|---:|---:|---:|---:|
| 8K | 1 | 127.9 | 8.8 | 129.8 | 131.3 | 5.9 |
| 8K | 4 | 363.4 | 20.6 | 381.2 | 371.2 | 17.9 |
| 8K | 8 | 679.8 | 31.7 | 714.6 | 699.8 | 37.3 |
| 32K | 1 | 143.7 | 8.9 | 141.3 | 141.1 | 6.1 |
| 32K | 4 | 407.2 | 30.7 | 553.5 | 568.0 | 27.3 |
| 32K | 8 | 775.2 | 48.0 | 762.6 | 724.1 | 37.0 |

At 8K and width eight, routed expert matrix products accounted for 110.0 ms, attention matrix products 90.5 ms, the shared expert 74.3 ms, DeltaNet QKV 70.1 ms and the low-rank down projections in the residual mixing blocks 59.2 ms. The DeltaNet output gate projection took 37.3 ms. Earlier PLE key and value projections together accounted for just 3.0 ms. Per-operation nanoseconds for all six shapes are in the operation file. These costs apply to this build, including its reduction policy.

## Two independent branches

* **Gated DeltaNet** projects the mixed 2,048-channel input to 4,096 gate values across 30 layers. Core AI takes this product while Metal runs the query, key, value and recurrence path. The GPU consumes the returned gate in the output kernel. This covers 251.7 million weights across the trunk.
* **Shared expert** computes both 512-channel projections, SwiGLU and the 2,048-channel down projection in all 40 layers. Metal handles routing and the selected experts. The original Metal reduction applies the shared gate and combines both results. This covers 125.8 million weights. No routed experts are predicted or dropped.

Both workers load their own compiled assets. Each matrix uses two signed INT4 projections with separate per-output scales. The second approximates the first one's weight residual. Activations inside Core AI use FP16. The worker receives FP32 inputs and returns FP32 results through a 24 MiB shared mapping with explicit transfers at the Metal boundary. DeltaNet runs 128 rows per call. The shared branch uses 512 rows with zero padding for partial tiles. A local socket carries control and timestamps. Decode stays on Metal. These are benchmark-only switches.

Before each branch, the benchmark drains preceding commands so the input is ready. It sends the input, submits the independent Metal work, collects the result and resumes the dependent graph. The host wait counter can include time spent running GPU work. It cannot be added to GPU time. The service interval includes conversions and Core AI calls. No timing result establishes separate physical memory channels.

### Verifying work removal

In dedicated width-eight 8K traces, the ordinary pack contained 6,730 timed Metal encoders. Removing DeltaNet gates eliminated exactly 30 encoders. Removing the shared experts eliminated 1,360, including the per-session split reductions. The remaining encoder names matched the expected operation sequence in both cases.

For each layer the trace parser intersects the union of its independent GPU encoder intervals with the Swift worker interval on the same uptime clock. All 30 DeltaNet calls and all 40 shared expert calls intersected GPU work. The intersections totaled 167.7 of 205.8 ms of worker time for DeltaNet and 149.5 of 168.6 ms for shared experts. These measurements establish GPU work during a worker request. The worker interval includes host work, so the intersection is an upper bound on overlap with actual ANE execution.

## Matched admission packs

Every block uses the same restored source prefix, the same 128 incoming tokens per session and the same loaded worker throughout. Each width runs one warmup block followed by all six permutations of three modes. Each block visits all three modes before advancing. Three different suffix sets recur twice in the measured blocks. Times are arithmetic means over six passes per cell. The worker unloads between contexts. The clock covers one packed prefill and excludes setup, snapshot loading and the continuation check.

1. Ordinary uses the original Metal execution path.
2. Boundary uses the same Metal products with the command drains and submissions introduced by this branch.
3. Worker replaces those products with the corrected Core AI branch.

The comparison with Boundary helps separate changed Metal scheduling from branch execution. Change is the percentage time difference from Boundary. Wins count the paired blocks where Worker finished sooner than Boundary. The last two columns count worker matches to Ordinary. First is the greedy argmax directly after prefill. Eight counts position matches over eight generated tokens per session including that first choice. Later tokens depend on earlier choices. All Boundary trials reproduced the ordinary logits exactly. Each branch has its own controls because system conditions changed over the sweep.

| Branch | Prefix | Width | Ordinary ms | Boundary ms | Worker ms | Change | Wins | First | Eight |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gdn | 8192 | 4 | 434.1 | 430.6 | 423.9 | -1.6% | 5 / 6 | 24 / 24 | 192 / 192 |
| gdn | 8192 | 8 | 820.4 | 789.1 | 772.1 | -2.2% | 5 / 6 | 46 / 48 | 368 / 384 |
| gdn | 32768 | 4 | 512.7 | 487.7 | 514.4 | +5.5% | 1 / 6 | 24 / 24 | 184 / 192 |
| gdn | 32768 | 8 | 949.0 | 915.8 | 930.9 | +1.7% | 2 / 6 | 48 / 48 | 376 / 384 |
| shared | 8192 | 4 | 604.0 | 586.2 | 564.5 | -3.7% | 5 / 6 | 24 / 24 | 178 / 192 |
| shared | 8192 | 8 | 1058.7 | 1071.5 | 1016.9 | -5.1% | 6 / 6 | 48 / 48 | 370 / 384 |
| shared | 32768 | 4 | 500.6 | 495.9 | 501.2 | +1.1% | 4 / 6 | 24 / 24 | 192 / 192 |
| shared | 32768 | 8 | 996.8 | 947.7 | 935.1 | -1.3% | 4 / 6 | 48 / 48 | 384 / 384 |

At 8K the shared expert beat the matched Metal control in 11 of 12 blocks. At 32K the mean effect was small and changed sign with width. The shared path preserved all 144 measured first choices, but 28 of the 1,152 continuation positions differed. DeltaNet preserved 142 first choices and 1,120 continuation positions. The largest measured relative full-logit L2 errors were 0.408 for shared and 0.488 for DeltaNet. Matching greedy output is a weak equivalence test in the presence of that much score drift.

## Closed-loop repair runs

Each arm uses three two-turn tickets per session, 128 incoming rows per turn and the same 8K prefix. After each file request a simulated tool returns in 150 ms. The scheduler accepts up to eight ready suffixes at once (four at C=8), with active and suspended sessions using the prior live benchmark's RAM limit, checkpoint writes and asynchronous restore. All decode is ordinary Metal. These are separate processes. GPU baselines should be read alongside the corresponding worker. Admission timing includes gathering, layer synchronization and worker result collection. Match runs above use source continuations and measure only admission. This table includes all decoding, stalls and storage within the warm timer.

The throughput columns give correct repairs per minute. Admission gives total seconds across the run. Return is the 95th percentile in seconds from simulated tool readiness to the first generated step. Changed counts tickets where either stripped first line differed from the same-branch GPU control.

| Branch | C | GPU rate | Worker rate | GPU admission | Worker admission | GPU return | Worker return | Changed / passed |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| gdn | 8 | 145.9 | 154.6 | 6.28 | 5.83 | 1.03 | 1.00 | 3 / 24 |
| gdn | 16 | 139.1 | 143.4 | 14.28 | 13.67 | 1.92 | 2.25 | 3 / 48 |
| gdn | 32 | 180.1 | 170.8 | 24.28 | 25.49 | 2.16 | 2.25 | 3 / 96 |
| shared | 8 | 123.7 | 122.7 | 7.49 | 7.54 | 1.25 | 1.26 | 0 / 24 |
| shared | 16 | 142.1 | 141.0 | 13.88 | 13.95 | 1.57 | 2.36 | 0 / 48 |
| shared | 32 | 156.6 | 158.5 | 28.09 | 27.57 | 2.46 | 2.54 | 3 / 96 |

All 672 repeated repair attempts passed, including 336 on the two offload paths. DeltaNet changed nine first-line pairs and the shared expert changed three. These are bounded arithmetic fixtures. A valid alternate expression can pass without matching the reference. This result does not establish equivalent generation on arbitrary code.

Shared expert graph occupancy, computed as actual rows divided by rows rounded up to 512 per pack, was 60.0%, 63.2% and 76.2% at C=8, 16 and 32. The shared worker spent 4.75 s servicing requests across the C=32 run, of which 2.10 s was in Core AI calls. The remainder includes input conversion, output materialization and worker overhead. The GPU and worker run concurrently within a layer. Reducing service time helps end-to-end latency only to the extent that work is on the critical path.

Each closed-loop configuration ran once. Completion times affect subsequent arrival times and pack widths. Timings varied enough across processes that the two ordinary GPU controls at C=32 differed more than either offload changed its own rate. The lower-priority export of shared expert assets also overlapped part of the first sweep. Treat small rate differences as observations pending replication.

## Isolated validation and decision

The isolated probe sent 1,024 deterministic FP16-rounded normal input rows to each of the 70 compiled layers. It checked the first two and last two rows in each fixed tile against NumPy FP32 products with the original BF16 weights, including the activation and down projection for shared experts. Median and maximum relative L2 errors were 2.11% and 2.77% for DeltaNet, and 3.41% and 6.32% for shared experts. These synthetic rows test weight order, worker addressing and the transformation. The continuation comparisons above capture downstream effects on model inputs.

With each worker loaded, macmon sampled system ANE power every 100 ms during idle, sustained requests and idle again. The first 0.5 s of each 2.5 s window was discarded. The active means were 3.86 W for DeltaNet and 3.28 W for shared experts. Background windows averaged about 0.001 W. This supports ANE activity during the probes. These readings cannot quantify energy per request or prove exclusive placement.

Keep both paths experimental. The strongest repeatable result within this sweep was the 8K shared-expert admission test. Full repair throughput was close to the GPU controls for that branch, and at 16 sessions the 95th percentile tool return rose from 1.57 to 2.36 seconds. For strict target fidelity, the Metal-only boundary control is the more useful follow-up. It reproduced all logits and sometimes reduced admission time. For further shared-expert work, test dynamic tile selection and eliminate the per-layer staging copies before expanding coverage.

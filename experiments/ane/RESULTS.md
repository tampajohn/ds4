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

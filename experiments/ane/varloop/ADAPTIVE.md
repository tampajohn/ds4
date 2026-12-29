# Adaptive loop budgets on the M5 Max

This experiment removes the fixed third-pass quota from the [six-bit trial](PRECISION.md). We sample 16 prompt positions at three points through the first two passes. Core AI runs the frozen specialist network with a Neural Engine preference. The scheduler uses the convergence output alone. It predicts agreement in correctness and length together with hidden-state similarity. Wrong answers can be stable too. Treat scores as model outputs, without a probability calibration guarantee.

## Policy

Measure an idle baseline once per session using the median of seven probes after warmup. The baseline uses nine operations per probe. The live probe takes the median latency of 27 synchronized FP16 MLX matrix multiplications of width 2048. Probe again after the batch reaches the decision point. Slowdown can reflect contention, clock changes or scheduling noise.

- Up to 1.20 times baseline, stop at two loops for scores at or above 0.985.
- At 1.55 times baseline or higher, use 0.960.
- Interpolate linearly in between. Other requests receive all three loops. Preserve each decision through decode.

We chose score bounds on 256 earlier validation prompts. The slowdown range follows a local idle and busy probe check. No load flag or answer label enters the policy. The sample, controller, suspension and resumption all count toward latency. Idle calibration, model startup, tokenization and grading are excluded.

## Matched comparison

We exclude training, validation, the earlier pool test and both specialist holdouts by problem and normalized code hash. The next 192 PyX and 64 MBPP tasks form eight source-specific batches of 32. Each batch runs with and without a competing MLX process repeatedly multiplying 3072-wide FP16 matrices with a 1 ms sleep after each multiply. An earlier continuous-load pilot exceeded the worker time limit and was excluded. Load order alternates and policy order is seeded within each block. This synthetic stress test cannot predict multi-client service rates or isolate hardware bandwidth. The competing process does no useful inference. Only this model's answers count.

All modes use the same frozen checkpoint, six-bit attention and vocabulary projections, original quantized experts, greedy generation, native EOS and 64-token limit. We grade the first closed answer against the expected Python literal. The controls are upstream stock, the mixed decoder forced to three loops, and the previous half-batch specialist ranker. Batch composition can change numerical results. Compare gains and losses per prompt as well as aggregate accuracy. The load conditions reuse prompts.

## Queued follow-up

In the first loaded batch the controller skipped a useful pass with a score of 0.973. For a separate test on the next 256 PyX problems, raise the score bounds to 0.995 and 0.985. Submit up to eight prompt prefixes or continuations with MLX async_eval before synchronizing. Keep the same prompt-specific caches and charge all drains to prefill. Compare with the same queued decoder forced to three passes and with unmodified upstream stock. The two trials use different prompts, so their absolute rates do not isolate queueing. Stock is measured again on the second set.

## Improvement guard

On another 256 PyX problems, keep the queued policy and require an improvement score below 0.05 before skipping. This exploratory rule comes from inspecting errors during the queued trial. Alternate stock and guarded order evenly within each load condition. The direct comparison here is with fresh measurements of stock. The queued and guarded runs use different tasks.

## Run

Use the [six-bit setup](PRECISION.md) and the same trained asset. Use a clean adaptive directory for a new run. The benchmark resumes from completed records.

```sh
"$P" "$A/budget_validate.py"
"$P" "$A/budget_pressure.py"
"$P" -u "$A/budget_bench.py"
"$P" -u "$A/budget_bench.py" --queued
"$P" -u "$A/budget_bench.py" --guard
python3 "$A/budget_report.py" "$V/adaptive/live.jsonl" "$V/adaptive/queued.jsonl" "$V/adaptive/guard.jsonl"
```

For [local inference](README.md#local-inference), pipe 2–32 JSON lines into `"$P" "$A/demo.py" adaptive`. Use `adaptive-queued` for the stricter queued version or `adaptive-guard` for the improvement guard. Supply an optional second argument in milliseconds for a previously measured idle baseline when starting under load. Stats on stderr include the sample, baseline, cutoff and loop counts.

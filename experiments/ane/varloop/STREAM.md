# Six-bit continuous serving at C=8 and C=16

This follow-up uses the same frozen TML checkpoint as the [adaptive trials](ADAPTIVE.md). C is the maximum number of concurrent requests. C=32 remains a historical comparison. All work runs on one M5 Max. The GPU still executes the transformer. Core AI is asked to use the Neural Engine for the small exit classifier.

## Predictors

Train three binary heads using 4,096 paired trajectories, with 256 prompts for early stopping and cutoff selection. The new head learns whether two passes alone produce the right answer. The other heads predict a fix at depth three and stability between depths. Multiply the first score by the stability score and one minus the fix score. This heuristic is uncalibrated. At 0.9 it skipped 42/256 validation prompts with zero observed losses. At 0.825 it skipped 67 with zero losses, and at 0.8 it lost one.

The JEPA-style experiment is independent of live routing. A training-only comparison predicts the frozen third-loop sketch at 16 prompt positions from three earlier sketches. An MLP predicts a residual on the second-loop sketch. A readout estimates two-loop correctness from the resulting vector. Both arms see the same inputs, parameterization, minibatches and initialization for each seed. Only the explicit mean squared latent error term changes (weight zero or one). Normalize with third-loop channel statistics on the first 3,584 training prompts. Select epochs by binary loss on the next 512. Evaluate on the earlier 256 validation prompts at 48 skips ranked by predicted correctness. The teacher stays frozen. This predicts one future representation of the transformer, with no environment transitions or action-conditioned rollout. The main serving trial uses the three-head classifier throughout.

## Matched controls

The unit microbenchmark uses the same FP16 parameters and pads every request to 32 rows. It includes the subprocess transport. Core AI takes a compute-unit preference, which does not prove physical residency. The CPU preference failed specialization during development, so CPU uses half-precision PyTorch with two threads over the same protocol. Report latencies for three shuffled passes over 256 validation rows after four warmup batches. Pressure uses the [bounded synthetic GPU worker](ADAPTIVE.md).

The static pilot reuses 32 previous PyX prompts at both concurrency limits and both load settings. It compares unmodified upstream generation, three execution preferences at a fixed 0.9 cutoff, and ANE-preferred routing that switches to 0.825 above a 1.75× probe ratio (including equality). The mixed scheduler submits at most eight rows per call. Order is randomized. Small timing differences are especially noisy here.

## Continuous trial

We exhausted most of the original pool. Raise the combined code and call limit from 750 to 1,600 characters and exclude previous problems, normalized code hashes and exact prompts. Take 1,024 new PyX problems, alternating 64-request queues between C=8 and C=16. Each concurrency sees 512 different tasks, so compare policies within a concurrency level. Encoded prompts span 78–760 tokens. Each queue runs all three modes in seeded order without the synthetic worker.

* Stock uses the unmodified three-pass transformer forward and prefill inside the same synchronous refill loop. A warmup checks greedy token equality against the upstream batch generator at C=8. End-to-end timings compare schedulers with identical refill semantics.
* Fixed uses the 0.9 admission gate and preserves the chosen depth through decode.
* Token also rolls each deep request's 16-position history forward with a sketch of each new decode state. A score of at least 0.825 retires pass three for subsequent tokens. This is an exploratory application of a prompt-trained predictor to a changed input distribution.

Once retired, a request cannot return to three passes. Pass-three KV and convolution slots are discarded for that row. Shared slots retain the actual history, including tail states produced with the earlier third pass. This allows mixed-depth histories without inventing missing cache entries. New requests fill vacancies before the next step. Prefill blocks the other streams during admission. The harness measures aggregate throughput with a backlog, without a network server or latency guarantees.

Wall time includes admission, classification, cache merging, decode, filtering and the final GPU synchronization. It excludes loading, warmup, prompt encoding and grading. All modes use greedy decoding with native EOS and a 64-token limit. Grade the first closed Python literal as in the previous experiment. An output can differ while retaining the same grade.

## Reproduce

Follow [six-bit setup](PRECISION.md) through collection. Export V, CONVERT and PYTHONPATH as in the [setup](README.md). Use a clean safety directory for each trial. The stream benchmark resumes from completed mode and queue pairs.

```sh
xcrun swiftc -O "$A/../project.swift" -o "$V/project"
"$CONVERT" "$A/safety_train.py"
"$CONVERT" "$A/latent_ablation.py"
"$P" "$A/safety_controls.py"
"$P" "$A/safety_pilot.py"
"$P" -u "$A/stream_bench.py"
python3 "$A/stream_report.py" "$V/safety"
```

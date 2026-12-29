# Predicting improvement, regression and convergence

[Project brief](BRIEF.md) · [Benchmark records](results/specialist/README.md)

## Method

Use the same 4,096 training and 256 validation examples as the [expanded pool experiment](POOL.md). The teacher is frozen. Each independent binary network sees 16 positions of prefill states at visits 6, 17 and 29. An encoder turns each position's 576 features into eight, then a dense network combines all 128 features in order. A weighted binary loss emphasizes minority examples. We subtract the log positive-class weight from the output bias before deployment. Each head keeps the epoch with lowest unweighted validation loss.

* Improvement is a failed two-loop answer followed by a correct three-loop answer.
* Regression is a correct two-loop answer followed by an incorrect three-loop answer.
* Convergence is a proxy for stability. Correctness and output length must match and the two mean visit-29 decode sketches must have cosine similarity at least 0.99. This can include repeated mistakes. A tie without matching length or sufficient similarity is a negative for all three classifiers.

The predictors run together in a Core AI FP16 graph that computes the score `(P(improvement) - P(regression)) * (1 - P(convergence))`. This heuristic discounts both positive and negative scores toward zero when stability is likely. Its outputs are independent estimates and need not sum to one. The Swift worker requests Neural Engine placement. The host ranks scores and selects the top 16 requests for another loop. MLX runs the transformer and joins both groups in one GPU batch. Scores are set at admission, before the model has generated an answer.

## Controls

The holdout continues the pinned dataset's hash order and excludes previous problem keys and normalized programs. For MBPP it also removes the input variant suffix to prevent variants of an earlier problem from entering the holdout. The 128 new PyX and 128 new MBPP questions are adapted Python call-output predictions. They provide a controlled short-answer workload. Longer generations, agent sessions and continuous arrivals need separate testing.

Stock means the [upstream runtime's batch generator](https://github.com/Quorafind/inkling2-mlx/blob/495e4a92576fd9740e77d6b3eefb5e60092e086d/inkling2_mini/generate.py) with the variable-loop checkpoint, three passes, six-bit dense attention and vocabulary head, native quantized experts, and BF16 batch KV. Its batch path has no speculative decoding. The shared harness disables draft loading for all arms. The stock4 control calls the same upstream generator after changing those dense weights to four bits. Fixed two and fixed three use the custom shared decoder at four bits. Shuffle, scaled, temporal and specialist use the same four-bit decoder with 16 requests per depth. Scaled and temporal are the previous 4,096-prompt controllers.

All policies see the same tokenized prompts, greedy sampling, 64-token cap and upstream end-of-sequence token 200006. Unlike the prior study, reaching the answer-close marker alone does not terminate generation. All arms use the same closed-thinking answer prefix and literal grader. The stock comparison concerns the inference engine under this protocol, not the default chat interface. Wall time includes prefill through synchronized completion, including any routing. Loading, warmup, tokenization and grading are excluded.

Four-bit policies run in seeded random order within each of eight source-homogeneous batches. Six-bit controls run separately before and after. The first six-bit pass overlapped some training and the Core AI probe. Use the second six-bit pass as the primary stock comparison. Background load and temperature remain uncontrolled. The original timings are retained. Paired p-values are exploratory two-sided sign tests on disagreements without multiplicity correction. Batching can correlate outcomes.

Offline rules reuse the answers from two fixed depths and hold the number of third passes constant. They isolate ranking on recorded outcomes. Ties are broken by input order. They cannot predict time or account for numerical changes with different group composition. The exact distribution of random allocations is described in [the pool protocol](POOL.md#ranking-check).

## Reproduction

Use the pinned runtime and environment variables in the [setup guide](README.md) and keep the training batches and earlier controllers from [pool1](POOL.md). Use a new specialist directory for a new experiment. A run resumes existing complete records.

```sh
"$CONVERT" "$A/specialist_train.py"
"$P" "$A/specialist_bench.py" 6
"$P" "$A/specialist_bench.py" 4
"$P" "$A/specialist_bench.py" 6 --repeat
python3 "$A/specialist_report.py" "$V/specialist"
```

The local demo accepts `demo.py specialist` with 2–32 JSON lines in the existing format. The recorded comparison can be audited without MLX via `python3 experiments/ane/varloop/specialist_report.py experiments/ane/varloop/results/specialist`.

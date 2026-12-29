# Predicting a third-loop representation during inference

The [offline ablation](STREAM.md) predicted a future state of the frozen six-bit TML variable-loop transformer. Here the predictor runs during generation on an M5 Max through Core AI with a Neural Engine preference. The predicted state is a compressed view of the transformer itself. The experiment covers a single transition from pass two to three. It has no action-conditioned environment dynamics or multistep planning.

## What the GPU and controller exchange

1. Run the prompt up to the input of layer 17 on the second loop (zero-based indices). Keep the residual history, messages from the first pass and populated caches. The last loop layer and the tail are still pending.
2. At three visits sample 16 evenly spaced prompt positions, including the last. Average each 2,304-channel vector over 12 groups of 192 channels. This yields 9,216 input floats per request.
3. Core AI predicts the corresponding third-pass sketch and scores the probability of two-pass correctness from the predicted sketch. Average three seeds' probabilities and three latent residuals. The FP16 graph receives padded batches of 32. Its output contains 192 score slots including padding and 3,072 residual coordinates per request. IPC uses FP32.
4. Rank the batch by score with stable ties. For this matched-budget experiment, assign two passes to the top quarter (floor), three to everyone else. The gate-only mode ignores the returned correction. The substitution mode adds each predicted change to all 12 channel groups at its sampled position on shallow rows only. Repeating the same change across groups is the minimum Euclidean norm update that shifts their mean by that amount. It preserves within-group differences up to rounding. Unsampled positions remain unchanged.
5. Resume layer 17 exactly once using the original messages. Compute the optional third pass and tail on the GPU. Decode with 36 cache slots on shallow rows and 48 on deep rows, using the [mixed batch decoder](README.md). The substituted state changes the existing second-pass path. No third-pass KV slots are fabricated. This substitution is approximate even given a perfect target sketch.

## Controls

* Stock uses upstream six-bit MLX greedy generation with three passes.
* Safety re-exports the previous supervised classifier with the same output width, using the last input sketch as unused padding. Re-export was needed after loading the old asset failed on the ANE path.
* Decision uses the same three-seed architecture, initialization, data and score objective as the latent ensemble. The latent loss coefficient is zero.
* Latent uses a coefficient of one. Its readout consumes the predicted state. Ranking uses predicted correctness rather than the magnitude of the residual.
* Lift uses the identical latent scores and applies the predicted correction. Full scale had the lowest validation MSE among the five tested scales.

The ensemble and decision control fit on 3,584 paired examples, select epochs on the next 512 and evaluate export fidelity on another 256. The older safety classifier trained on 4,096 with separate early stopping. The decision control isolates the auxiliary objective more closely.

The paired trial uses the next 192 unused PyX problems from the same 1,600-character pool, excluding previous problem keys, normalized syntax hashes and prompts. Prompt lengths are 81–650 tokens. Both C=8 and C=16 see the same tasks with fixed batches. Mode order is randomized inside each batch and concurrency order alternates across blocks. This differs from the previous continuous-refill trial. Greedy generation stops at native EOS or 64 tokens. Wall time includes GPU prefill, prediction, transport, scheduling, decode and final synchronization. Loading, warmup, encoding and grading are excluded. The scorer compares closed literal answers. Identical grades do not imply identical generated text.

## Cache and output diagnostics

First compare uncorrected resumed logits with upstream generation at both depths on two warmup prompts through three decode steps. Separately use 64 earlier validation prompts to compare KL divergence in nats from three-pass next-token probabilities to each candidate. Compare plain two-pass output, half and full predicted changes, a cyclically mismatched prediction from another prompt, and the true sketch residual from saved trajectories. The last is a diagnostic unavailable at deployment. It still omits the other channels, offsets, attention histories and depth-three messages. Eight corrected prompts also run a direct two-pass traversal with the same injection and no pause. Compare full-vocabulary logits at prefill and three subsequent teacher-forced positions.

## Reproduce

Start from the [continuous setup](STREAM.md) including six-bit trajectories and safety weights. Use an empty latent directory for a new run. The task cache and completed mode/batch pairs are reused on restart. Run one large model process at a time.

```sh
"$CONVERT" "$A/latent_export.py"
"$CONVERT" "$A/latent_control.py"
"$P" -u "$A/latent_bench.py"
"$P" -u "$A/latent_probe.py"
"$P" -u "$A/latent_bench.py" --stress
"$P" -u "$A/latent_bench.py" --midpoint
python3 "$A/latent_report.py" "$V/latent"
```

With the same JSON lines as the [local demo](README.md#local-inference), run `"$P" "$A/demo.py" latent` for the gate or `"$P" "$A/demo.py" latent-lift` for substitution. Use 8 or 16 rows to reproduce the batch sizes. Fewer than four rows result in no skips.

## Follow-up

After the primary results, run `"$P" -u "$A/latent_bench.py" --stress` before offline reporting. This reuses the same prompts, so the comparison is exploratory. Re-time stock and skip half of each batch with safety, latent and lift. Add a quarter-skip control with a seeded permutation independent of the answer and score. The random arm pays for the same latent predictor and ignores its output. Compare its grades against the original quarter-budget results. Use the same-run stock for throughput comparisons. Do not pool the two concurrency levels as independent accuracy samples.

A final exploratory midpoint run uses `"$P" -u "$A/latent_bench.py" --midpoint`. It assigns two passes to 3/8 of requests and runs all six permutations of stock, safety and latent equally often at each concurrency. It reuses the same 192 prompts and measures stock again. Run all three benchmark commands before the full report. The demo modes `latent-midpoint` and `latent-half` select these higher skip rates without applying residual changes.

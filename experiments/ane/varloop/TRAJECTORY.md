# Forecasting an extra loop on Apple silicon

This experiment asks whether a small Core AI model can help a GPU spend its loop budget more productively. It builds on the earlier [two-depth experiment](results/pair.md). See [results](results/trajectory.md) for the measured tradeoffs.

## What was combined

* [BreadChonk's public reference](https://github.com/Chleba/jepa_rsi_llm/blob/bf1d338cf28cba1a0b9d6055b199092af03f8210/jepa_rsi/intact_reasoning_jepa.py) predicts future representations from detached states and uses progress toward a target to reason about actions. We use residual prediction with a frozen teacher and an outcome classifier. The public repository describes private components of the production training recipe. This implementation trains a small external network from scratch, without their adapters, data, eight specialist heads or proprietary training schedules.
* [Neutrino-2](https://huggingface.co/FermionResearch/Neutrino-2) motivates reducing the GPU weight traffic. We benchmark MLX affine four-bit versus six-bit attention projections and vocabulary head with group size 64. The quantized experts and BF16 batch KV caches stay unchanged. This does not reproduce Fermion's codec, speculative head, compressed KV or published performance. The loader reports 17.86 GB versus 18.15 GB, a small difference.
* [TML-d24-varloop-research](https://huggingface.co/thinkingmachines/TML-d24-varloop-research) supplies the frozen transformer. We train on depths two and three. The third pass adds twelve shared-weight layers per token. MLX executes the transformer, while a persistent Swift worker with a Neural Engine preference forecasts the effect of that extra pass. Host code computes allocation.

## Protocol and implementation

Use the pinned runtime and setup in the [main README](README.md). The cost comparison includes the original students, so build their assets first. Use an unused working directory when changing data, weights or policy. Each stage writes separate artifacts. The live drivers resume complete JSON lines by trial ID.

```sh
"$P" "$A/trajectory.py"
"$CONVERT" "$A/trajectory_train.py"
"$P" "$A/trajectory_bench.py" 4 0
"$P" "$A/trajectory_bench.py" 6 0
"$P" "$A/mixed_trial.py"
python3 "$A/trajectory_report.py" "$V"
```

To audit saved records without the model, run `python3 experiments/ane/varloop/trajectory_report.py experiments/ane/varloop/results` from the repository root.

The data are newly allocated CRUXEval output-prediction examples from the pinned published test set. All eligible LiveCodeBench problem IDs had already been used. The deterministic order in tasks.py reserves indices 0–227 for earlier work, 228–419 for training, 420–483 for validation, 484–579 for the first trial and 580–675 for the second trial. No prompt text enters the student. These short direct answers with a 32-token limit are internal diagnostic tasks. They do not measure full coding-agent performance. The scorer parses literals without running programs. A malformed generated set containing a dictionary triggered a TypeError during collection. The scorer now counts such an output as incorrect and the affected batch was rerun.

### Forecast and supervision

For each prompt, both depths must agree exactly on intermediate features. We sample 16 evenly spaced prompt positions at visits 6, 17 and 29. The last two are immediately before the final layer of each loop. Average twelve groups of 192 hidden coordinates to produce a 192-dimensional sketch per position and visit. The student sees 9,216 values per request. Each position shares a 64-unit encoder. It predicts nine whitened coordinates of the change from visit 29 to 41, projected using training data only. A classifier sees both the encoded state and that prediction. It estimates whether correctness will decline, stay unchanged or improve. Classification logits are averaged over positions. This measures depth trajectories at multiple token positions. It does not learn causal attention between positions.

Training uses cross-entropy plus projected forecast MSE. Validation selects the epoch with lowest cross-entropy plus 0.25 times forecast error. The control uses the same architecture, seed and data with only cross-entropy for training and selection. The frozen reference labels come from paired greedy generations. The Core AI program uses FP16 and a fixed batch of 32 rows. Unused rows are padded. The validation forecast metrics use the original PyTorch checkpoint and the live controllers use Core AI.

### Scheduling

The first trial applies a cost of 0.065 expected solves per third pass and a charge of 0.25 for a split. Each split must have at least a quarter of the batch per side. The scheduler pauses before the six tail layers. It keeps the caches, pre-loop state and most recent loop residuals. The continuation executes the tail directly or adds a loop before the tail. A shortened cache view remaps the third loop to the next available pass in the upstream runtime. The first two loops are never recomputed. One depth is used for the entire generation of a given request.

The second trial gives exactly half the rows a third pass. It ranks them by predicted improvement probability minus regression probability. A seeded random allocation and a classifier without the forecasting loss use the same budget. All three use a shared decoder. Sorting puts deep rows first. At each token the decoder runs the first two loops on the whole active batch, evaluates the third loop on just the deep prefix, then rejoins both residual histories before the common tail. Slots 0–35 cover all active rows. Slots 36–47 contain deep rows only. Finished requests leave both sets of caches in stable order. A serial control dispatches the same ranked groups separately through the upstream batch generator.

The mixed scheduler submits one ANE request per eight prefills while MLX works on the next group. The observed wait includes the final synchronization and host allocation. An optional observer updates a rolling 16-position window during generation, launching Core AI calls in a separate thread. Only admission scores steer depth. Later calls record predictions for diagnosis, since changing depth midstream requires rebuilding missing cache entries. Pipelined lookahead can include rows about to terminate. The mixed driver drains the observer at the end of the batch and skips an unused lookahead at the length cap. The upstream serial driver retains its default lookahead. The serial comparison measures the entire implementation.

Wall times exclude loading, tokenizer work, grading and warmup. Within each precision and task group, mode order is seeded and randomized. Precision blocks are sequential. The timings cover closed batches on one Mac with uncontrolled thermal and background load. Comparisons across different task sets require care.

## Ordered prediction and confirmation

```sh
"$CONVERT" "$A/sequence_train.py"
"$P" "$A/sequence_trial.py"
```

A final set of 96 unused prompts (indices 676–771) tests a classifier that combines features across all 16 positions. At each position, seven learned features accompany the nine forecast coordinates. Their concatenation in sequence order feeds the classifier. Weighting each correctness class by inverse square root of its frequency emphasizes changes. The exported bias subtracts log class weights as a prior correction. The same original training and validation split is used throughout. This changes both the architecture and loss weighting, so their separate contributions cannot be identified.

Each new batch includes a diagnostic rerun after all competing methods have finished. This rerun ranks rows by the actual difference in fixed-depth correctness and uses input order to break ties. It still generates fresh outputs through the mixed GPU decoder. It is an infeasible hindsight comparison because it uses labels. Its time excludes the two fixed generations that informed it. Changes in batch composition can change answers.

The local demo accepts modes `coach`, `observe` and `sequence` with 2–32 JSON lines in the same format as the earlier experiments. The deepest group gets half the requests rounded down. Keep individual prompts within 65–1,024 tokens. The control programs use the same external pinned runtime, worker and cache types as the original decoder. No benchmark programs are executed.

## Matched decode work

After the mixed run, execute `"$P" "$A/equal_work.py"`. It reuses the coach assignments on the same three batches. For each, it forms a 12-step reference history from the serial greedy decoder, deliberately ignoring end markers. Both paths consume exactly those same 12 inputs on all 32 rows. Timing excludes prefill and cache merging. After one warmup per implementation, the order is mixed, serial, serial, mixed. The comparison isolates the forward passes and argmax with fixed work, independently of answer length. The recorded top-choice disagreements include repeated measurements of the same positions.

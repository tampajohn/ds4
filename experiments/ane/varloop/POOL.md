# Scaling the variable-loop controller on the M5 Max

This follow-up tests two questions. Does expanding from 192 to 4,096 training prompts help select the requests that benefit from an extra transformer loop? Does predicting the frozen GPU model's own generation behavior help beyond forecasting the prompt states alone?

## Data and split

[Emulated-Inc's Python Execution Prediction Training Pool](https://huggingface.co/datasets/Emulated-Inc/python-execution-prediction-training-pool/tree/59d21a590e9bc49dec19e6d106cf61290737bfb9) supplies the execution-derived answers. Its authors report checking each answer across two runs. We consume those references and never execute dataset programs or generated code. The aggregate dataset is credited under CC BY 4.0. We use the PyX subset (MIT) and MBPP subset (CC BY 4.0) and keep the source examples and model-derived arrays local.

The selection uses a deterministic hash order. Candidates need a parseable reference of at most 60 characters and at most 750 characters of code plus call. PyX input variants are grouped by source problem ID. We keep one example per normalized syntax tree after removing function docstrings and normalizing function names. We also exclude matching syntax trees from the earlier CRUXEval and LiveCodeBench pools. These checks do not remove all semantic duplicates or rule out model pretraining exposure.

Of 6,399 eligible PyX and 453 eligible MBPP rows, indices 0–4,095 are PyX training, 4,096–4,351 PyX validation, 4,352–4,479 PyX holdout, and 4,480–4,607 MBPP holdout. The latter measures transfer to a separate source. These are adapted output prediction tasks. They are not official MBPP code generation scores, long-context agent benchmarks or a replication of BreadChonk.

## Teacher and controllers

As in the [mixed-depth decoder](TRAJECTORY.md), the frozen TML model uses four-bit dense attention and vocabulary projections. Each example receives paired greedy depth-two and depth-three generations with a maximum of 64 tokens each, ending early at the answer close or end-of-sequence. The scorer requires a closed answer matching the expected Python literal and top-level type. Both paths share the same first two prefill loops. The third pass supplies a visit-41 target. During generation we capture intermediate states at visits 6, 17 and 29. Each decode position is compressed to three 192-dimensional sketches and stored locally as FP16. A one-token lookahead can produce a state for a finished request. The valid mask keeps only the first output length minus one decode inputs.

All new policies start with the same ordered network architecture, seed and validation set. The base loss combines a projection of prompt state movement and class-weighted prediction of improvement, regression or a tie. Each model trains for 100 epochs and uses the best validation objective. The following controls separate data scale from changes in supervision.

* **sequence** is the earlier 192-prompt CRUXEval model.
* **small** trains on the first 192 PyX prompts.
* **scaled** uses the full 4,096 PyX prompts.
* **temporal** adds a training-only head to scaled. From the ordered prompt representation it predicts each depth's projected mean late-loop decode state, log length, mean cosine movement and correctness. The projected states use nine principal components fit on training data only. Two auxiliary losses receive weights of 0.25 each. The head is removed for deployment. No generated tokens, labels, future states or gold answers enter the routing decision.

Core AI runs the FP16 predictor through the persistent Swift worker with Neural Engine preference. MLX runs the shared decoder. Each adaptive policy puts 16 of 32 requests through a third loop, sorting by predicted gain, except for the seeded random baseline. The fixed controls use all two or all three passes. Each policy generates its own answers on the same eight batches. Each batch uses a seeded randomized policy order. The clock includes prefill, inference, host scheduling and decode, and excludes loading, tokenization, grading and warmup. Source batches alternate. This is one machine and one run per batch, with no thermal controls.

Replay chooses among the recorded fixed-depth outputs without generating again. Live scores can differ due to batching numerics. The paired comparisons are exploratory two-sided exact sign tests on discordant tasks, without multiple-testing correction. Shared batches can correlate outcomes. The study measures the full controller system and cannot isolate ANE hardware speedup.

## Reproduce

Follow the [existing environment setup](README.md) including the original sequence asset and the dataset files for overlap checks. Run the following on Apple silicon using those same variables. Use a new V for incompatible model or corpus changes.

```sh
"$V/env/bin/hf" download Emulated-Inc/python-execution-prediction-training-pool pool.jsonl --repo-type dataset --revision 59d21a590e9bc49dec19e6d106cf61290737bfb9
"$P" "$A/pool_data.py"
"$P" "$A/pool_collect.py"
"$CONVERT" "$A/pool_train.py"
"$P" "$A/pool_bench.py"
python3 "$A/pool_report.py" "$V/pool1"
```

Completed collection files are atomically renamed and can be resumed. Batch bounds are zero-based, end exclusive. On identical machines running the same versions, independent ranges such as `--start 0 --end 68` and `--start 68 --end 136` can run separately. Combine the numbered files in the same local pool1 folder before training. No interconnect or distributed model runtime is required. Training checks row identities. Keep model and trace files outside Git.

Use `demo.py scaled` or `demo.py temporal` with 2–32 JSON lines in the [existing format](README.md#local-inference). Run `python3 experiments/ane/varloop/pool_report.py experiments/ane/varloop/results/pool1` to audit the saved records without MLX.

### Ranking check

The report also evaluates every possible random 16-of-32 allocation on the fixed outputs, using exact counts rather than repeated model runs. Within a batch it counts ways to select each combination of gains, regressions and unchanged outcomes. It convolves the eight distributions, assuming independent draws per batch. The upper tail is the fraction of random allocations with at least the policy's replay score. This diagnostic holds the fixed outputs constant. It cannot capture the numerical effects of a changed GPU batch or establish a speed advantage.

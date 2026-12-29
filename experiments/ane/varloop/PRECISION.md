# Does matching the controller to six-bit MLX help?

[Results](results/precision/README.md) · [Earlier four-bit specialist experiment](SPECIALISTS.md)

Run the same frozen TML variable-loop checkpoint with stock six-bit MLX projections throughout prefill and decode. The bit count refers to the dense attention projections and vocabulary head. The checkpoint's quantized experts and BF16 batch caches are unchanged. The external ranking network still uses Core AI FP16 with a Neural Engine preference. This isolates GPU weight precision and the data used to train the predictor.

## Matched training

Use the [original pool](POOL.md) with exactly the same 4,096 PyX training tasks and 256 validation tasks. Generate both two-loop and three-loop answers again with six-bit weights. Use the original prompt templates, answer-close stopping rule, 64-token maximum, training seeds and loss functions. The [three predictors](SPECIALISTS.md) estimate improvement, regression and convergence. Their combined ranking score is the difference between predicted improvement and regression, multiplied by one minus predicted convergence. Fine-tuning changes only the controller. All collection files include the precision tag and a hash of task IDs. Older files without the tag are considered four-bit.

## Fresh controls

After excluding previous pool and specialist tasks by source problem ID and normalized program, select the next 128 PyX and 128 MBPP tasks in the same deterministic order. The two domains alternate in eight closed batches of 32 requests. All live policies receive identical prompts, greedy decoding, a 64-token cap and the upstream EOS rule. As in the previous study, the literal grader checks the first closed answer. These are adapted call-output predictions, not official benchmark scores.

| Mode | GPU | Allocation |
|:---|:---|:---|
| stock4 | Four-bit | Upstream three-loop batch generator |
| specialist | Four-bit | Original four-bit-trained specialists |
| stock6 | Six-bit | Upstream three-loop batch generator at default dense precision |
| 2 and 3 | Six-bit | Shared decoder at the indicated fixed depth |
| shuffle | Six-bit | Random half of each batch gets three loops |
| transfer | Six-bit | Original four-bit-trained specialists on six-bit states |
| convergence | Six-bit | Third loop for the half least likely to be stable according to the retrained convergence head |
| specialist6 | Six-bit | All three retrained specialists |

Every adaptive policy assigns exactly 16 of 32 requests to a third loop. The GPU runs common layers on the full batch and only the extra loop on the selected rows. Each ranking policy submits up to eight prompts at a time to a persistent Core AI worker while MLX continues processing the next group. The host sorts the scores. Allocation stays fixed for each request.

Compare specialist6 against transfer to isolate retraining, against shuffle to test ranking, and against stock6 to evaluate the complete system. Comparing transfer against specialist keeps the ranking weights fixed while changing GPU precision. The convergence-only test checks an exploratory observation from the previous holdout on a new set.

Time covers prefill, scoring where applicable, scheduling and synchronized completion. It excludes model loading, tokenization, warmup and grading. Four-bit runs precede six-bit runs, and policy order is randomized within batches in each block. Thermal and background load are uncontrolled. Treat small timing differences and cross-block comparisons cautiously. Paired sign tests on discordant answers are exploratory, without adjustment for multiple comparisons or batch coupling. The [random allocation calculation](POOL.md#ranking-check) uses only the six-bit fixed-depth outcomes. Changing GPU batch composition can change live outputs.

## Run

Use the [setup instructions](README.md) and the original pool task manifest plus the earlier four-bit specialist asset. The new data go to pool6 and specialist6 under V. Run only one model process at a time. Use a new work directory when changing the task selection, model or kernel versions.

```sh
"$P" "$A/pool_collect.py" --bits 6
"$P" "$A/precision_labels.py"
"$CONVERT" "$A/specialist_train.py" --bits 6
"$P" "$A/specialist_bench.py" 4 --matched
"$P" "$A/specialist_bench.py" 6 --matched
python3 "$A/precision_report.py" "$V/specialist6"
```

Use `demo.py specialist6` with the same JSON-lines format as the [local demo](README.md#local-inference). For an offline audit, run `python3 experiments/ane/varloop/precision_report.py experiments/ane/varloop/results/precision`.

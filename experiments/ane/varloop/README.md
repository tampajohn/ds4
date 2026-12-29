# Predicting loop depth on an M5 Max

[Project brief](BRIEF.md) · [Live latent routing](results/latent/README.md) · [C=8 and C=16 continuous serving](results/stream/README.md) · [Adaptive budgets](results/adaptive/README.md) · [Matched six-bit trial](results/precision/README.md) · [Specialist controller and stock comparison](results/specialist/README.md) · [Reproduction guide](SPECIALISTS.md)

This experiment uses the frozen [variable-loop research checkpoint](https://huggingface.co/thinkingmachines/TML-d24-varloop-research), through [inkling2-mlx](https://github.com/Quorafind/inkling2-mlx/tree/495e4a92576fd9740e77d6b3eefb5e60092e086d). It is a separate MLX harness in the lab repo. The Neutrino compression format, BreadChonk weights and DS4 server are outside this path.

[M5 Max results and limitations](results/README.md)

## Reproduction on Apple silicon

Run from the repo root with Xcode, macOS 27, uv and macmon. Set CONVERT to a Python interpreter with torch 2.13, numpy and coreai-torch 0.4.4. The MLX environment is intentionally separate. Use a new work directory for each sweep. Allow space for the 19.5 GB model, optional MTP weights fetched with the snapshot, Python environment and local traces. Run one model process at a time.

```sh
export V="$PWD/../varloop"
A="$PWD/experiments/ane/varloop"
mkdir -p "$V"
git clone https://github.com/Quorafind/inkling2-mlx "$V/runtime"
git -C "$V/runtime" checkout 495e4a92576fd9740e77d6b3eefb5e60092e086d
uv venv --python 3.12 "$V/env"
uv pip install --python "$V/env/bin/python" -r "$V/runtime/requirements.txt"
export PYTHONPATH="$V/runtime"
P="$V/env/bin/python"
"$V/env/bin/hf" download thinkingmachines/TML-d24-varloop-research --revision bb6c158ff24e109820aeff6af9d5164f0f434398
"$V/env/bin/hf" download cruxeval-org/cruxeval test.jsonl --repo-type dataset --revision b96af0450242eb4da433032b90998f25588a5d0f
"$V/env/bin/hf" download livecodebench/execution-v2 data/test-00000-of-00001.parquet --repo-type dataset --revision ff6ea0e2a638001006ddcc41259eff23a4283fb2
xcrun swiftc -O "$A/../project.swift" -o "$V/project"
"$P" "$A/baseline.py"
"$P" "$A/sweep.py"
"$CONVERT" "$A/train.py"
"$CONVERT" "$A/evaluate.py"
"$P" "$A/serve.py"
python3 "$A/report.py" "$V"
```

The runner expects MLX 0.32.4 and MLX-VLM 0.8.0. It uses six-bit dense attention and output weights, native quantized experts, BF16 batched caches, greedy decoding and no drafter. Upstream generation prefills prompts individually and merges the caches for decode. C is the starting batch size. Completed rows drop out. This measures closed batches rather than an open arrival stream.

## Data and scoring

The inputs come from [CRUXEval output prediction](https://huggingface.co/datasets/cruxeval-org/cruxeval) and [LiveCodeBench execution v2](https://huggingface.co/datasets/livecodebench/execution-v2). The exercise is direct prediction of a Python call's result. No generated code or benchmark programs are executed. We use an adapted protocol. Results are not official benchmark scores.

The filter requires a parseable Python literal at most 60 characters long and code plus call at most 1,400 characters. For CRUXEval we group identical functions. For LiveCodeBench we retain one example per question. The first qualifying example per group is kept. SHA-256 ordering with a fixed prefix selects 80 per source, interleaved. The first 96 are training, the next 32 validation diagnostics and the last 32 held out. These examples all come from published test data. Training on part of that data rules out claiming generalization to a fresh benchmark. The 8- and 16-request sets are subsets of the same 32, not independent samples.

The speed baseline uses a standard chat prompt with effort set to none, truncated to 32 tokens. Its throughput includes any thinking tokens. For the direct-answer sweep the prompt includes a fixed closed thinking message containing the word Ready and an open answer marker. The first answer must close within 32 tokens and match the reference using literal parsing, top-level type and Python equality. Stored summaries omit completions, code, weights and hidden states.

## Predictor

Each task runs at all five depths. The harness retains last-token and mean hidden states at visits 6 and 17, the entrance to the final six layers, and the final normalized output. It checks that the two early representations match exactly across depths. The oracle chooses the lowest successful depth for each task with hindsight and uses three passes for unsolved cases. The visit estimate counts 12 fixed layers plus 12 per loop. It does not estimate elapsed time.

The external student is inspired by the [BreadChonk coach](https://huggingface.co/chleba/breadchonk-nano-95b). It is an independent implementation. A training-only PCA projection compresses the early states to 32 features and the later states to eight target coordinates per depth. Four soft-routed heads jointly predict success logits and future latent coordinates. The auxiliary loss uses the frozen model as teacher. The decision rule maximizes predicted success probability minus 0.025 per additional pass. PCA is folded into the first linear layer. The FP16 Core AI graph takes a padded 32 by 9,216 matrix. Host code combines the four heads and selects a depth. Core AI requests Neural Engine placement. The repeated-call power probe uses device-wide samples and includes a separate idle and cooldown period.

The live path runs the first 17 visits once on MLX. It keeps the KV, short-convolution and residual state and uses the upstream message-gate loop with these prefix states substituted. It checks full-vocabulary logits at admission and after one additional token against uninterrupted execution for one prompt at each depth. The decision is fixed for each request. Individual routing executes one group at a time per selected depth. Cohort routing averages the logits before choosing one depth for the whole batch. Both include prefix collection, Core AI round trip, regrouping and GPU completion in elapsed time. This adapter targets single-chunk text prompts longer than 64 tokens and at most 1,024 tokens.

## Local inference

With the compiled student and model available, pass up to 32 JSON lines containing `code` and `call` to `demo.py`. The program uses a fixed answer prefix and a 32-token limit. It returns the chosen pass count and raw model answer for each row. A missing close marker yields a null answer. Use `cohort` instead of `individual` to force a single depth for the batch.

```sh
printf '%s\n' '{"code":"def add_even(xs):\n    return sum(x for x in xs if x % 2 == 0)","call":"add_even([1, 2, 3, 4])"}' | "$P" "$A/demo.py" individual
```

This runner targets short output-prediction prompts. It does not modify a model server or expose a network service. A depth change inside a live conversation would require a new cache strategy.

The aggregate results can be audited without model access with `python3 experiments/ane/varloop/report.py experiments/ane/varloop/results`. Local NumPy files contain model-derived features and labels. Keep those, the weights, and the exported Core AI asset outside the repository.

## Predicting the value of one more loop

The [second trial](results/pair.md) compares the original five-depth policy with a predictor restricted to two or three passes. Run these commands after the original sweep and export, using the same environment variables and working directory. Keep the original student asset to reproduce the control. The new student uses a separate asset.

```sh
"$P" "$A/pair_data.py"
"$CONVERT" "$A/pair_train.py"
"$CONVERT" "$A/pair_probe.py"
"$P" "$A/pair_live.py"
python3 "$A/pair_report.py" "$V"
```

For local inference, use the same JSON lines as above with `demo.py packed` or `demo.py free`. To replay the recorded choices and timing tables with the standard library, run `python3 "$A/pair_report.py" "$A/results"`.

### What the student learns

The sequence here is a trajectory through depth during prompt processing. The predictor sees the pooled prefix at visits 6 and 17. It predicts a 32-dimensional depth-two state and uses that state to predict a residual update for depth three. A three-way classifier reads both the state and the update. It estimates the probabilities of losing a correct answer, unchanged correctness and gaining a correct answer. The supervision comes from separate greedy generations at each depth. We also supervise the first 16 state coordinates at both depths and their difference with projected teacher states from loop exit and normalized output. Both projection matrices are fit on training rows only. Validation cross-entropy selects the epoch. This is a single admission decision. The predictor never sees a generated token or changes a live cache depth.

The controller estimates gain as probability of improvement minus probability of regression. Both policies charge 0.05 expected correct answers for each additional loop. The free policy makes independent decisions. The packed policy additionally charges 0.5 expected correct answers for opening a second group and requires at least eight requests on each side of a split. These are exploratory constants chosen before live evaluation. Sorting by gain and scanning all allowed split points maximizes the objective. A tie favors fewer loops. Dispatch remains serial across groups. Both modes send one padded batch to the Core AI worker, which returns three logits per row padded to the original 192-element output width.

## Trajectory forecasting and mixed-depth decoding

See the [implementation and reproduction guide](TRAJECTORY.md) and [benchmarks](results/trajectory.md) for 4-bit and 6-bit comparisons, Core AI routing, and sharing one GPU batch between requests with different loop counts.

## Larger training corpus

The [4,096-prompt study](POOL.md) compares the same ordered architecture at two training sizes and tests additional supervision from generated hidden states. See [live PyX and MBPP results](results/pool1/README.md).

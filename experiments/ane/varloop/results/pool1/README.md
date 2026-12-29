# Larger training set for loop scheduling

[M5 Max experiment and reproduction](../../POOL.md) · [Fit and labels](fit.json) · [Live runs](live.jsonl)

## Training

The frozen four-bit TML model generated two depth choices for each of 4,096 PyX training prompts. We collected 8,192 training trajectories and 72,760 generated tokens. The cap was 64 tokens with early stopping. These are short Python answers, not 64-token reasoning traces. The model received a separate 256-prompt validation split for checkpoint selection. One 63-token training prompt (PyX 0018422) was below the split-prefill minimum. We prepended “Use Python semantics for the following task.” to this prompt. No holdout prompts needed changes.

| Split | Fixed two correct | Fixed three correct | Fixed by third loop | Spoiled by third loop | Unchanged |
|:---|---:|---:|---:|---:|---:|
| Train | 2,410 | 2,921 | 633 | 122 | 3,341 |
| Validation | 153 | 174 | 31 | 10 | 215 |

The original 192-example CRUXEval training split had only 24 changes. The new split has 755. The underlying task distribution and answer limit also changed. Of the training generations, 45 at two loops and 80 at three reached the cap. Successful collection batches took about 25.9 minutes combined, including validation and excluding loading and a restart. Peak memory reported by MLX was 29.55 GB. One M5 Max (128 GB, AC power) ran the entire experiment. No second Mac was used.

## Live holdout

C=32 on 128 new PyX prompts and 128 new MBPP prompts. Each adaptive mode uses 16 third passes per batch. Sequence is the old CRUXEval controller. Small and scaled compare 192 versus 4,096 PyX prompts using the same training objective. Temporal adds supervision from generated trajectories during training only. Throughput includes Core AI routing and GPU generation. Replay selects among the fixed-depth answers after the fact. The mixed and fixed GPU paths can differ numerically.

| Policy | PyX /128 | MBPP /128 | Total /256 | Replay /256 | Mean batch s | Correct/min |
|:---|---:|---:|---:|---:|---:|---:|
| 2 | 80 | 58 | 138 | 138 | 5.94 | 174.3 |
| 3 | 91 | 63 | 154 | 154 | 8.11 | 142.4 |
| shuffle | 83 | 62 | 145 | 146 | 7.09 | 153.5 |
| sequence | 87 | 58 | 145 | 146 | 7.15 | 152.2 |
| small | 90 | 58 | 148 | 148 | 7.20 | 154.2 |
| scaled | 86 | 60 | 146 | 147 | 7.11 | 154.0 |
| temporal | 84 | 58 | 142 | 143 | 7.34 | 145.1 |

| Pair | Gained | Lost | Paired p |
|:---|---:|---:|---:|
| scaled vs small | 6 | 8 | 0.7905 |
| scaled vs sequence | 10 | 9 | 1.0000 |
| temporal vs scaled | 2 | 6 | 0.2891 |
| temporal vs shuffle | 7 | 10 | 0.6291 |
| scaled vs shuffle | 10 | 9 | 1.0000 |
| temporal vs 3 | 3 | 15 | 0.0075 |

Random ranking would solve 146 on average when replaying the fixed outputs.
Best possible replay at the same quota is 166/256.
* Random allocation matches or beats sequence on 56.35% of possible replay allocations.
* Random allocation matches or beats small on 31.57% of possible replay allocations.
* Random allocation matches or beats scaled on 43.65% of possible replay allocations.
* Random allocation matches or beats temporal on 86.91% of possible replay allocations.

* small selected epoch 8, validation cross-entropy 0.5531, maximum export difference 0.00323 and 0 validation class changes.
* scaled selected epoch 2, validation cross-entropy 0.5199, maximum export difference 0.00395 and 0 validation class changes.
* temporal selected epoch 3, validation cross-entropy 0.4980, maximum export difference 0.00378 and 0 validation class changes.

## Interpretation

Increasing the PyX training set by a factor of 21.3 reduced validation cross-entropy, yet the larger model lost two live solves against the 192-example PyX control. Adding decoder supervision reduced validation cross-entropy further and lost four live solves against scaled. Neither improved throughput over the small controller. The random replay tail probabilities show no clear ranking advantage at this quota.

In the paired fixed outputs a third loop fixed 28 answers, spoiled 12 and left 216 unchanged. Scaled allocated extra work to 18 of the 28 fixes and nine of the 12 regressions. Its mean predicted gain was 0.163 for fixes, 0.173 for regressions and 0.153 for unchanged tasks. The controller gave high priority to requests where another loop could hurt. Those 12 cases are too few for a general conclusion about the cause. A direct test of a regression-specific predictor on a fresh split would be more informative than further scaling this same loss.

Fixed two gave the highest correct answers per minute. Fixed three had the highest accuracy. Retain both controls. The replay ceiling requires hindsight and does not imply a live score. A single laptop was sufficient. The collector writes independent batches so a second machine can split the workload without exchanging GPU state.

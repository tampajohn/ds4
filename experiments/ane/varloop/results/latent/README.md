# Live latent prediction and residual substitution

[Method and reproduction](../../LATENT.md) · [Export](fit.json) · [Cache replay](check.json) · [Quarter skips](live.jsonl) · [Follow-up](stress.jsonl) · [Distribution checks](probe.jsonl)

## Matched quarter budget

All policies matched all 192 stock grading outcomes at both concurrency levels, with 162 correct. Each learned policy skipped the third loop for 48 prompts. The same prompts appear at both levels. Timing measures end-to-end inference on one M5 Max with fixed batches. Faster counts batches with shorter wall time than stock.

| C | Route | Time (s) | Correct/min | vs stock | Faster |
|---:|---|---:|---:|---:|---:|
| 8 | Stock | 58.94 | 164.92 | — | — |
| 8 | Safety | 55.27 | 175.85 | +6.63% | 21/24 |
| 8 | Decision only | 55.87 | 173.97 | +5.49% | 20/24 |
| 8 | Latent | 55.20 | 176.08 | +6.77% | 22/24 |
| 8 | Lift | 55.56 | 174.94 | +6.08% | 23/24 |
| 16 | Stock | 54.45 | 178.50 | — | — |
| 16 | Safety | 51.64 | 188.21 | +5.44% | 11/12 |
| 16 | Decision only | 52.19 | 186.26 | +4.35% | 9/12 |
| 16 | Latent | 51.69 | 188.05 | +5.35% | 11/12 |
| 16 | Lift | 52.23 | 186.09 | +4.25% | 9/12 |

The live JEPA-style ensemble ran within 0.14% of the previous supervised gate in useful throughput. It chose 36 of the same 48 skips at each concurrency. It agreed on 43 skips with its decision-only twin. Applying the predicted sketch to the GPU residual cost 0.65% at C=8 and 1.04% at C=16 compared with using only the latent gate. Small timing differences on a single machine can reflect background load and clocks. This trial cannot establish an advantage for latent supervision over a simpler gate.

## What the substitution changes

The Core AI ensemble reduced normalized sketch MSE from 0.22753 for copying to 0.17870 on 256 validation prompts. The largest absolute change in score after export was below 0.001. Predicting a better sketch does not imply that injecting it will produce better answers.

On 64 earlier validation prompts, compare the first-token distribution of each candidate with the full three-loop distribution. Smaller KL divergence is better. The final column counts prompts with a lower divergence than plain two-pass inference.

| Input to the last repeated layer | Mean KL (nats) | Median KL | Closer /64 |
|---|---:|---:|---:|
| Two passes | 0.8760 | 0.0225 | — |
| Half predicted change | 0.9061 | 0.0166 | 35 |
| Full predicted change | 0.9429 | 0.0357 | 34 |
| Another prompt's predicted change | 0.9463 | 0.0417 | 35 |
| Recorded third-pass sketch change | 0.9175 | 0.0357 | 40 |

Even the recorded change worsened mean KL. The compressed update leaves most positions, residual channels and earlier messages untouched. The tests cannot distinguish which omissions matter most. The 16 prompts with the highest predicted correctness had no fixes from another pass. The 16 with the smallest predicted change magnitude had five. Magnitude alone looks unreliable on this subset.

The four unmodified replay checks and eight corrected checks had zero maximum absolute logit difference through three additional tokens against their respective uninterrupted traversals. This verifies the tested cache paths. It does not establish equivalence to three-pass inference.

## Higher skip rate and random control

After the primary experiment, repeat the same prompts with new stock timings. Random skips 25% after paying the predictor cost. All learned modes below skip 50%. Wins and losses compare grades to the same-run stock.

| C | Route | Correct /192 | Wins / losses | Correct/min | vs stock |
|---:|---|---:|---:|---:|---:|
| 8 | Stock | 162 | — | 173.61 | — |
| 8 | Random quarter | 157 | 1 / 6 | 180.15 | +3.76% |
| 8 | Safety half | 161 | 0 / 1 | 203.24 | +17.06% |
| 8 | Latent half | 160 | 0 / 2 | 201.29 | +15.94% |
| 8 | Lift half | 160 | 0 / 2 | 199.92 | +15.15% |
| 16 | Stock | 162 | — | 187.33 | — |
| 16 | Random quarter | 156 | 0 / 6 | 197.43 | +5.39% |
| 16 | Safety half | 161 | 0 / 1 | 211.23 | +12.76% |
| 16 | Latent half | 161 | 0 / 1 | 209.85 | +12.02% |
| 16 | Lift half | 161 | 0 / 1 | 211.61 | +12.96% |

The random draw lost more answers than the learned gates at twice its skip rate. This single permutation per batch is a sanity check. All learned half-budget modes were faster than paired stock in all 36 batches. Applying the state correction changed no grades relative to the corresponding latent gate.

## [Midpoint run](midpoint.jsonl)

We chose the 37.5% skip rate after viewing the quarter and half results. This is an exploratory operating point, tested on the same prompts. Each model skipped 72 of 192 third passes per concurrency. All rows matched stock's grading outcomes, including all 30 errors. The order of the three modes was balanced.

| C | Route | Correct /192 | Seconds | Correct/min | vs stock | Faster |
|---:|---|---:|---:|---:|---:|---:|
| 8 | Stock | 162 | 52.16 | 186.37 | — | — |
| 8 | Safety | 162 | 45.95 | 211.54 | +13.51% | 24/24 |
| 8 | Latent | 162 | 46.57 | 208.71 | +11.99% | 23/24 |
| 16 | Stock | 162 | 48.36 | 200.99 | — | — |
| 16 | Safety | 162 | 44.19 | 219.97 | +9.44% | 12/12 |
| 16 | Latent | 162 | 43.93 | 221.29 | +10.10% | 12/12 |

The latent gate exceeded 10% at both sizes in this run. Leaving out any one matched batch produced a gain of 9.93–12.55% at C=8 and 9.53–10.56% at C=16. These sensitivity ranges are not confidence intervals. Throughput varied between runs. Compare each setting with its own stock timing. The safety gate was faster at C=8 and slightly slower at C=16. There is no clear incremental win attributable to JEPA training or to writing the sketch back.

The next test should freeze this quota and evaluate on new, longer coding workloads. The present sample is limited to short Python output prediction, fixed batches and one machine. It cannot establish general accuracy parity or a sustained 10% throughput advantage on 1,024 independent tasks.

Replay with `python3 experiments/ane/varloop/latent_report.py experiments/ane/varloop/results/latent` from the repository root.

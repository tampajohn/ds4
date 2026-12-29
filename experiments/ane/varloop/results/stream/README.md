# Continuous loop scheduling on M5 Max

[Protocol and reproduction](../../STREAM.md) · [Classifier fit](fit.json) · [Latent prediction](latent.json) · [Unit comparison](units.jsonl) · [Static pilot](pilot.jsonl)

## Does predicting the next latent state help?

Three paired seeds, evaluated on the same 256 validation prompts. The latent target is a sketch of the third pass. Copying the second-pass sketch directly gives a normalized mean squared error of 0.2275.

| Training objective | Latent MSE | Two-pass correctness log loss | Losses at 48 skips per seed |
|---|---:|---:|---:|
| Decision only | 1.0320 | 0.4630 | 1, 1, 0 |
| Decision plus latent prediction | 0.1901 | 0.4509 | 0, 1, 0 |

The auxiliary objective lowered latent error by 16.4% relative to copying. The unconstrained decision-only representation can change scale freely, making the copy baseline more informative. No seed gained an answer from skipping. The one-answer difference across repeated seeds is insufficient evidence of a reliable quality improvement. The live controller uses the separate supervised safety heads.

## Hardware controls

Median round trip in milliseconds, including input padding and IPC. All 12 configurations made identical decisions at the 0.9 gate on the microbenchmark. CPU uses PyTorch FP16 after Core AI failed CPU specialization.

| C | Competing worker | Core AI ANE preference | Core AI GPU preference | CPU |
|---:|---|---:|---:|---:|
| 8 | Off | 0.618 | 1.215 | 1.264 |
| 8 | On | 0.666 | 0.995 | 1.302 |
| 16 | Off | 0.612 | 1.007 | 1.262 |
| 16 | On | 0.668 | 1.236 | 1.315 |

## Static pilot

Correct answers per minute on the same 32 previously used tasks. Each configuration solved the same 24. The pressure-based cutoff offered little consistent gain over the fixed ANE policy. The predictor alone is a small part of wall time. There are only four paired batches at C=8 and two at C=16.

| C | Worker | Upstream stock | Fixed ANE | Dynamic ANE | Fixed GPU | Fixed CPU |
|---:|---|---:|---:|---:|---:|---:|
| 8 | Off | 178.11 | 181.17 | 182.71 | 178.08 | 174.43 |
| 8 | On | 83.03 | 93.00 | 93.14 | 90.05 | 96.44 |
| 16 | Off | 142.29 | 150.90 | 149.64 | 153.47 | 141.96 |
| 16 | On | 62.58 | 67.02 | 67.32 | 68.75 | 68.60 |

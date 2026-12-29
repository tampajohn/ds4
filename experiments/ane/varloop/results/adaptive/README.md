# Adaptive six-bit loop budgets on M5 Max

[Protocol and reproduction](../../ADAPTIVE.md) · [Validation sweep](validation.json) · [First trial](live.jsonl)

## First trial

Eight matched batches of 32, 192 PyX and 64 MBPP tasks, 80–362 prompt tokens. Wins and losses count changes in grading relative to stock. Faster counts batches with lower wall time. Rates divide all correct answers by total minutes, including the GPU probe and scheduling.

| Worker | Policy | Correct /256 | Wins / losses | Skips | Seconds | Correct/min | vs stock | Faster /8 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Off | Stock | 203 | — | 0 | 76.48 | 159.25 | — | — |
| Off | Mixed, three loops | 203 | 0 / 0 | 0 | 77.16 | 157.85 | −0.9% | 1 |
| Off | Half quota | 197 | 1 / 7 | 128 | 66.18 | 178.61 | +12.2% | 8 |
| Off | Adaptive | 203 | 0 / 0 | 47 | 73.52 | 165.66 | +4.0% | 5 |
| On | Stock | 203 | — | 0 | 166.23 | 73.27 | — | — |
| On | Mixed, three loops | 203 | 0 / 0 | 0 | 164.38 | 74.10 | +1.1% | 5 |
| On | Half quota | 197 | 1 / 7 | 128 | 144.28 | 81.92 | +11.8% | 8 |
| On | Adaptive | 202 | 0 / 1 | 72 | 156.97 | 77.21 | +5.4% | 6 |

Median probe slowdown rose from 1.095× to 1.604×. All eight loaded batches reached the most permissive cutoff. One unforced batch did too. The additional skips cost one answer, despite zero observed losses at 0.960 in validation. Half quota had the highest aggregate rate and lost six net answers.

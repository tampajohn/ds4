# Reversing the order at C=32

[Run instructions](../../README.md#balanced-live-trials). We reran the [unsplit wide hybrid](../wide-results/README.md) and GPU-only on the same M5 Max. Both ran the same synthetic repairs against the same 8K repository prefix. Each arm launched a separate process. The table lists execution order. Changes are medians of paired percentage changes. A win requires higher throughput and correct repairs per minute, lower p95 tool-return latency and mean token gap, and no drop in repairs passed.

These two pairs are exploratory. A compiler job ran during GPU controls and background workloads were active. The hybrid won the first pass and lost the second. Even the two adjacent GPU runs differed substantially. A two-point median masks this instability.

| C | Pass | Schedule | Tok/s | Correct/min | Tool p95 s | Mean gap ms | Passed | Decode s | Admission s |
|---:|---:|:---|---:|---:|---:|---:|---:|---:|---:|
| 32 | 1 | whole | 53.59 | 223.0 | 1.717 | 409.1 | 96/96 | 6.25 | 19.06 |
| 32 | 1 | gpu | 38.03 | 158.3 | 4.114 | 585.0 | 96/96 | 9.41 | 26.29 |
| 32 | 2 | gpu | 29.03 | 120.8 | 4.122 | 758.1 | 96/96 | 10.02 | 36.98 |
| 32 | 2 | whole | 24.24 | 100.9 | 4.340 | 972.5 | 96/96 | 14.27 | 42.28 |

| C | Comparison | Wins on all metrics | Tok/s | Correct/min | Tool p95 | Mean gap |
|---:|:---|---:|---:|---:|---:|---:|
| 32 | whole vs gpu | 1/2 | +12.2% | +12.2% | -26.5% | -0.9% |

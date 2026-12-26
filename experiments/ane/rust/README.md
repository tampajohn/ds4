# Release Rust scheduler on M5 Max

[Build and run](../README.md#release-rust-scheduler) · [Raw samples](compare.json) · [Earlier baseline](../TRIAD.md)

## Method

The 128 GB M5 Max ran the same 30 Qwen4 gate projections on a fixed synthetic 128 × 2,048 input. Each output is 128 × 4,096. Rust 1.95 uses native CPU code generation, optimization level 3 and fat LTO. Persistent threads run MLX 0.33 via C++, the existing C SME2 kernel with 16 work partitions and a Swift Core AI worker requesting the Neural Engine. The Python driver only prepares data, checks results and controls timing windows for the Rust process. The comparison arm runs the original Python workers, including the optimized Swift and C kernels.

The Rust ANE path passes pointers in-process through a Swift bridge with one outstanding request. It copies FP16 input into the Core AI array and writes FP32 output to a reusable buffer. The conversion control retains the FP32 input and original conversion loops. Split correction overlaps the single INT4 call with the SME2 FP16 residual and sums in FP32. GPU results stay in MLX during timing. Single waits after each operation and queued waits after 30 independent operations. The experiment changes scheduling, process boundaries and data handling together. It cannot isolate a language effect.

Each of three rounds shuffled workload order and randomized which implementation ran first in each adjacent pair. The conversion control only ran in Rust. Rates are median completed projections per second across 1.5-second windows. For concurrent runs each window sums separate worker rates including final completion. Median change compares the two medians. Paired changes compare individual rounds. Compare within this run because system load and clocks were uncontrolled. No power or hardware counters were sampled here.

## Results

| Workload | Python | Rust | Median change | Paired changes |
|:---|---:|---:|---:|---:|
| GPU single | 4,895 | 4,942 | +1.0% | +6.6%, -7.2%, +1.0% |
| GPU queued | 16,430 | 15,680 | -4.6% | -1.9%, -4.6%, +15.1% |
| SME2 | 1,163 | 1,161 | -0.2% | -1.8%, -1.7%, +1.8% |
| ANE | 1,474 | 3,241 | +119.8% | +90.8%, +129.2%, +206.6% |
| GPU single + ANE | 5,722 | 6,337 | +10.8% | +38.5%, +5.9%, +17.7% |
| GPU queued + ANE | 13,445 | 12,921 | -3.9% | +6.7%, +2.0%, -8.2% |
| GPU single + SME2 + ANE | 4,239 | 5,392 | +27.2% | +24.6%, +30.2%, +1.4% |
| GPU queued + SME2 + ANE | 13,569 | 14,343 | +5.7% | +5.7%, +1.9%, +38.7% |
| Split correction | 743 | 1,019 | +37.2% | +2.0%, +37.2%, +61.4% |
| GPU queued + split correction | 15,432 | 16,360 | +6.0% | +8.6%, +34.4%, -43.8% |
| ANE conversion control | — | 2,157 | — | — |

* ANE took 308.5 µs per projection with 251.1 µs inside Core AI.
* ANE conversion control took 463.5 µs per projection with 235.6 µs inside Core AI.
* Split correction took 981.0 µs per projection with 299.9 µs inside Core AI.

Core AI timing starts immediately before inference and ends at output view access. It includes framework work. The wall and inner times are separate medians. In split correction the SME2 call overlaps that interval. Rust records host call durations for MLX and SME2, including synchronization. These measurements cannot distinguish hardware execution from driver waits.

## Interpretation

The in-process ANE rate improved in all three pairs. Retaining the original conversions gave 2,157 projections/s, midway between the original and optimized paths. With the same Rust scheduler, switching to FP16 input and simplifying the output loop together raised median throughput by 50%. This comparison does not separate those two changes.

The queued GPU alone ranged from 10,539 to 17,736 projections/s in Rust. Adding ANE changed the GPU component to 16,933, 10,203 and 9,572 in rounds one through three. Combined rates beat the corresponding Rust GPU-only window in two rounds and lost in one. Those modes ran at different times. There is no reliable evidence here for an aggregate win under sustained GPU load.

All 30 per-layer relative L2 errors matched the Python values for each shared backend. The Rust GPU queues agreed elementwise and both ANE input paths agreed elementwise. Median error was 28.29% for raw INT4 and 0.0349% for split correction against the original BF16 weights with FP32 computation. Mixed rates include low-accuracy work unless the correction is specified. Correction counts once per completed sum. Even after the speedup, it trailed SME2 alone. This benchmark does not measure tokens/s or model quality. It leaves DS4 serving unchanged.

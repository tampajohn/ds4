# Qwen4 projections on GPU, SME2 and ANE

[Reproduce](README.md#gpu-sme2-and-ane-concurrency) · [Single-call samples](triad.json) · [Queued samples](queued.json) · [SME2 kernel](sme.c)

## What was timed

This is a capacity test of independent matrix products on the 128 GB M5 Max, outside the DS4 request scheduler. It uses all 30 real Qwen4-35B Gated DeltaNet gate matrices. Each has 4,096 outputs and 2,048 inputs. Every worker cycles through those matrices with the same fixed 128-row synthetic activation block. One projection has 2.147 billion multiply-add FLOPs counting two per multiply-add. Repeated inputs let each worker run independently. The rates measure completed products per second, with no assumption that 30 sequential transformer layers are independent. They cannot predict tokens per second.

* GPU uses MLX Metal with FP16 weights, inputs and outputs. Single synchronizes after each product. Queued schedules all 30 products before synchronizing.
* SME2 uses paired FP16 loads, widening matrix outer products and FP32 accumulation in four ZA tiles. The kernel checks feature availability and streaming vector length. This build uses the Apple M4 compiler target on M5 Max to enable SME2 without assuming non-streaming SVE. The binary contains SMSTART, paired LD1H and FMOPA instructions. The first sweep selected 16 dispatch tasks from eight settings by median time over three 30-product passes. Tasks are work partitions, not a count of physical matrix units.
* ANE requests the Neural Engine through Swift Core AI. The default uses a single per-output INT4 matrix. Pair adds a second INT4 matrix fitted to the weight residual. Split correction sends one INT4 product to Core AI, executes the remaining FP16 weight residual on SME2, waits for both and adds the two outputs in FP32. A corrected product counts once. The GPU in the combined correction test does independent work.
* Weights and inputs are prepared before timing. This favors an SME2 path that can reuse packed panels. Swift includes the local process handoff, FP16 input conversion and FP32 output materialization. GPU results stay in MLX. The split path includes the final sum. None of the modes measures the full cost of returning a fresh activation to DS4.

Three randomly ordered rounds per sweep used 2.5-second windows with a common scheduled start and separate processes. Rates use completed products and actual elapsed time, including the last product. A combined rate is the median of three within-window sums. The last column gives the lowest and highest queued sums. Power is the median of per-window mean system chip power from macmon at 100 ms intervals, excluding the first 450 ms. These are whole-chip readings with background activity and no idle subtraction. The sweeps were sequential, with no control over frequency, temperature or other workloads.

## Throughput and contention

The first seven rows count work on independent streams at each engine's own precision. Do not treat their sums as interchangeable high-accuracy capacity. The following rows test correction. In the bandwidth table the GPU instead applies a single input row, evaluating four separate products together or one concatenated 30-matrix product. The other engines retain their 128-row workload. GB/s counts FP16 weight bytes consumed logically, excluding activation traffic. This measures the impact of competing work on GPU streaming performance. It is not a physical DRAM counter and cannot separate bandwidth pressure from dispatch or power contention.

| Active engines | Single rate | Single W | Queued rate | Queued W | Queued range |
|:---|---:|---:|---:|---:|---:|
| GPU | 4,666 | 69.4 | 8,145 | 50.3 | 7,881–8,956 |
| SME2 | 1,057 | 57.4 | 750 | 35.3 | 613–756 |
| ANE | 1,491 | 43.3 | 1,134 | 33.3 | 1,074–1,317 |
| GPU + SME2 | 3,093 | 61.6 | 8,096 | 52.8 | 7,004–8,578 |
| GPU + ANE | 5,337 | 55.1 | 8,120 | 51.5 | 7,150–8,431 |
| SME2 + ANE | 1,835 | 58.5 | 1,336 | 41.1 | 1,016–1,943 |
| All three | 3,967 | 65.5 | 7,278 | 49.1 | 7,261–8,528 |
| ANE pair | 1,207 | 41.4 | 1,051 | 44.2 | 949–1,232 |
| Split correction | 773 | 53.5 | 722 | 54.3 | 600–967 |
| GPU + split correction | 3,640 | 73.2 | 7,535 | 50.5 | 5,457–9,562 |

| Other active work | GPU GB/s, four at once | GPU GB/s, 30 at once |
|:---|---:|---:|
| None | 196.5 | 394.9 |
| SME2 | 151.8 | 299.1 |
| ANE | 218.5 | 386.3 |
| SME2 + ANE | 142.8 | 333.2 |

## Accuracy

For each layer the benchmark compares all 524,288 outputs with FP32 NumPy multiplication of the original BF16 weights and the same FP16-rounded standard normal inputs. The table reports median relative L2 error across 30 matrices. These are isolated products, so they cannot establish generation quality or the effects of errors propagating through the full model.

| Method | Median error |
|:---|---:|
| SME2 FP16 inputs and FP32 accumulation | 0.000075% |
| GPU FP16 | 0.0207% |
| ANE one INT4 matrix | 28.29% |
| ANE two INT4 matrices | 2.116% |
| ANE INT4 plus SME2 residual | 0.0349% |

For the split, the exporter computes the difference between the original matrix and the dequantized first INT4 matrix, then rounds the difference to FP16. The SME2 kernel multiplies that dense matrix while Core AI evaluates the first projection. Adding outputs before the downstream nonlinearity reduced median error about 61-fold versus the two-INT4 version. The residual requires another 480 MiB of FP16 weights for these layers alone. It is as large as storing all the original BF16 gate weights. The experiment offers no compression advantage for this split.

## Reading the result

Queuing all 30 independent products increased the GPU-only median by 75% across sweeps. In the single-call test, adding the ANE increased aggregate rate by 14%. The queued GPU plus ANE result was within 0.4% of GPU alone, and the three-engine median was 10.6% lower. Using the two-INT4 ANE variant in the three-engine queued trial gave 8,341 products/s (6,818–8,894) versus 8,145 GPU-only. That small difference falls inside the observed variation. Neither result establishes a sustained advantage. Comparing solo and concurrent GPU rates also shows why a sum alone is insufficient. The GPU delivered a median of 6,712 products/s in the queued single-INT4 three-engine trial, down from 8,145.

For the 30-matrix streaming test, adding SME2 reduced logical GPU throughput by 24.3% and adding the ANE reduced it by 2.2%. This makes the ANE the better candidate to test next to bandwidth-sensitive GPU decode. It does not establish an independent ANE memory path. For the correction workload, SME2 alone was already more accurate than the split and had similar or higher throughput in these samples. A split may be valuable when targeting an existing low-precision path, but the additional weights and synchronization need justification.

The 99 windows included six background measurements. Median background chip power was 43.7 W and 41.6 W in the two sweeps. Median background GPU activity was 67% and 40%, respectively. Some active windows consumed less power than background windows, so these figures cannot isolate energy per inference. In the queued sweep the GPU active ratio was 100% for GPU-only and 99.7% for all three. ANE power rose from 0.0007 W in background measurements to 1.29 W for the single INT4 worker alone and 0.20 W for all three. Workers started within 5.1 ms of the common target. These data support concurrent work and ANE activity, with no guarantee of exclusive hardware placement.

Raw modes use G for single GPU, Q for queued GPU, S for SME2, A for single INT4, P for paired INT4, R for split correction, B for four GPU vector products and W for a concatenated vector product. Concatenated letters indicate concurrent workers. The latencies in each perf record use seconds. The benchmark leaves the server and default DS4 execution unchanged.

# Variable depth on M5 Max, 128 GB

On macOS 27.2.1, fixed two-pass inference produced the most correct answers per minute at C=32 in this pilot. The learned policy reduced average depth but lost time decoding smaller groups. Keep the adaptive policy experimental.

## What the model could solve

We used an [adapted short-answer protocol](../README.md) on 80 CRUXEval-O and 80 LiveCodeBench execution v2 examples. These are internal splits drawn from published test data. They cannot be reported as official benchmark scores. Each row was generated five times in batches of 16, once per depth, for 800 trajectories. The oracle sees the reference answers. It only bounds selection among these recorded outputs.

| Split | 1 loop | 2 | 3 | 4 | 5 | Student | Oracle |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train (96) |34|37|46|43|42|56|58|
| Validation (32) |13|12|19|19|17|19|22|
| Held out (32) |8|11|12|10|14|11|19|

Only four held-out tasks succeeded at every depth. Thirteen failed at every depth. The student used 2.41 loops on average and the hindsight policy used 2.44, assigning three passes to failures. The student nearly matched hindsight on training data and missed eight solvable examples on held-out data. Its gains did not generalize. Across the five depths, 13, 12, 3, 19 and 15 of 160 responses reached the 32-token cap. This affects the comparison.

## Live timing

The first table measures aggregate throughput with the standard three-pass chat template and a 32-token budget. These runs generated thinking tokens and did not finish the answers. The second table measures direct-answer performance with a closed thinking message, including routing and GPU work after tokenization. Each size uses the first C held-out tasks, repeated in reverse policy order. Two runs on the same tasks give a timing check with little evidence for small differences. The sweep and live scores can differ. For example, fixed three solved 12 in two batches of 16 during capture and 11 in a single batch of 32 live.

| Sessions | Decode tok/s | End-to-end tok/s | Mean prefill s |
|---:|---:|---:|---:|
| 8 | 129.1 | 74.0 | 1.47 |
| 16 | 164.0 | 85.2 | 2.88 |
| 32 | 191.3 | 88.5 | 6.21 |

| Sessions | Policy | Correct per pass | Mean depth | Mean wall s | Correct/min |
|---:|:---|:---|---:|---:|---:|
| 8 | 2 | 2/8, 2/8 | 2.00 | 2.03 | 59.2 |
| 8 | 3 | 2/8, 2/8 | 3.00 | 2.00 | 60.0 |
| 8 | individual | 0/8, 0/8 | 2.00 | 2.73 | 0.0 |
| 8 | cohort | 2/8, 2/8 | 3.00 | 2.14 | 56.1 |
| 16 | 2 | 5/16, 5/16 | 2.00 | 3.26 | 92.1 |
| 16 | 3 | 6/16, 6/16 | 3.00 | 3.96 | 91.0 |
| 16 | individual | 4/16, 4/16 | 2.38 | 4.93 | 48.7 |
| 16 | cohort | 6/16, 6/16 | 3.00 | 3.87 | 93.0 |
| 32 | 2 | 11/32, 11/32 | 2.00 | 6.58 | 100.3 |
| 32 | 3 | 11/32, 11/32 | 3.00 | 8.11 | 81.3 |
| 32 | individual | 11/32, 11/32 | 2.41 | 8.59 | 76.8 |
| 32 | cohort | 11/32, 11/32 | 3.00 | 8.57 | 77.0 |

At C=32 the individual policy used all five depths. Summed decode time averaged 3.72 s versus 2.19 s for fixed three. Routing including host and IPC took 14–16 ms. The cohort policy always chose three. Fixed two and fixed three solved seven tasks in common and 15 in union on each C=32 run. A useful next test is a two-depth policy with a minimum batch size, trained on more examples and evaluated on new tasks. The 15 is a retrospective count. Changing batch membership can change generation.

## Verification

The exported FP16 Core AI predictor agreed with PyTorch on all 160 choices. Maximum absolute logit difference was 0.00357. A separate 5,743-call probe measured 0.512 ms median and 0.588 ms p95. Device-wide ANE power averaged 0.00071 W idle, 0.890 W active and 0.00071 W after. This supports ANE activity during the probe. It cannot establish exclusive placement or total energy savings. The GPU still runs the frozen transformer.

At each of five depths, one prompt gave zero maximum logit difference for both resumed prefill and one continuation token versus uninterrupted MLX. The local demo selected four passes and returned 6 for the even-number sum. These are narrow correctness checks.

Run the [offline audit](../report.py) with this directory as its argument to regenerate the timing tables and check recorded decisions and counts. The raw summaries are [throughput](throughput.jsonl), [live routing](live.jsonl), [depth sweep and predictor](oracle.json) and [resume checks](resume.json).

[Follow-up with two-depth scheduling on 32 fresh tasks](pair.md)

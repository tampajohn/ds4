# Can the Neural Engine help a Mac serve more coding requests?

**Research brief · Apple M5 Max · 128 GB unified memory**

An extra reasoning pass can fix a coding answer or spoil one that was already correct. We are testing whether the Neural Engine can predict the difference early enough to save GPU time.

## How it works

The Mac runs a frozen [Thinking Machines variable-loop transformer](https://huggingface.co/thinkingmachines/TML-d24-varloop-research) in MLX. Every request goes through two passes of the same 12 layers. Three small predictors running through Core AI estimate whether one more pass will help, hurt or leave the answer stable. The original scheduler gave half of each 32-request batch a third pass. The new scheduler skips that pass when the predictors signal convergence, with a cutoff that varies with measured GPU slowdown. All requests share the GPU work before and after that optional pass.

The design takes inspiration from [BreadChonk's latent prediction research](https://github.com/Chleba/jepa_rsi_llm) and [Neutrino-2's emphasis on memory efficiency](https://huggingface.co/FermionResearch/Neutrino-2). We use our own inference-time controller and MLX quantization. The transformer weights stay frozen during training.

## What we have learned

**Sharing GPU work pays off.** With identical token histories, our decoder processed 203.6 positions per second versus 170.7 for dispatching the two depth groups separately. That 19% gain compares two ways of running mixed depths. Top-token choices differed at 1.65% of positions.

**Choosing which requests need the extra work is harder.** We generated 8,192 training trajectories from 4,096 Python prompts. A third loop fixed 633 answers and spoiled 122. Our earlier controller often gave extra computation to both groups. That motivated a separate predictor for regressions.

## How it compares with stock

The first four-bit controller trial fell short of stock six-bit accuracy. We then regenerated 8,192 trajectories with six-bit projections and retrained all three predictors. On 256 fresh Python output-prediction tasks at 32 concurrent requests, the six-bit specialists delivered **162.1 correct answers per minute** versus **147.7 for stock**. They finished every batch faster, but solved 187 tasks versus stock’s 195.

At the same compute budget, random allocation solved 173. Moving the old controller to the six-bit GPU model solved 184. Whether retraining adds a reliable advantage over that simpler change remains open.

## Adaptive loop budgets

We tested three variants on 768 additional prompts in disjoint sets of 256, replaying each set with and without a competing GPU process. The first policy preserved every stock grading outcome without the worker and delivered 4.0% more correct answers per minute. With the worker it lost one answer and gained 5.4% in useful throughput.

The stricter queued variant lost three answers per condition. Adding a second predictor as a safeguard on a fresh set yielded 202 correct versus 203 for stock, with 2.4% higher useful throughput without the worker and 6.0% higher under synthetic contention. This final variant made the same decisions at both loads. We have evidence for saving GPU work by skipping loops. The incremental value of sensing contention remains open.

## Continuous serving at lower concurrency

On 1,024 new prompts we measured eight queues of 64 at C=8 and eight at C=16. The new classifier skipped a third loop at admission for 265 prompts. It delivered 3.44% and 3.89% more correct answers per minute respectively, solving 852 versus 857 for stock. Rechecking after every token added 1,058 predictor calls for only 15 additional exits. The grades stayed the same and the run took longer.

Core AI with an ANE preference gave the lowest median predictor latency. End-to-end hardware rankings varied in the small pilot. A separate JEPA-style training experiment improved prediction of the next latent state over copying it by 16.4% in mean squared error. The live controller still uses supervised exit heads.

## Live latent prediction

The live JEPA-style gate predicts a compressed third-pass state before the final layer of pass two. It uses that prediction to rank requests. On 192 new PyX tasks the gate skipped a quarter of third passes with the same grades as stock. A follow-up at half the batch lost one or two correct answers. At the exploratory midpoint of 37.5%, the gate preserved every stock grade and delivered 11.99% more correct answers per minute at C=8 and 10.10% more at C=16. All three runs reused the same tasks.

Applying the predicted state directly to the residual gave no additional correct answers at either tested budget. Even the recorded sketch change worsened mean next-token divergence on the diagnostic set. The simpler supervised gate remained competitive throughout.

## Decision

Use the 37.5% latent gate as a research candidate and retain the supervised gate as a control. Validate both on a new workload before changing the default. Keep stock for accuracy-sensitive use.

[Live latent results](results/latent/README.md) · [Protocol](LATENT.md) · [Continuous results](results/stream/README.md) · [C=32 adaptive results](results/adaptive/README.md)

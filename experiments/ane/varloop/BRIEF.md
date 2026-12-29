# Can the Neural Engine help a Mac serve more coding requests?

**Research brief · Apple M5 Max · 128 GB unified memory**

An extra reasoning pass can fix a coding answer or spoil one that was already correct. We are testing whether the Neural Engine can predict the difference early enough to save GPU time.

## How it works

The Mac runs a frozen [Thinking Machines variable-loop transformer](https://huggingface.co/thinkingmachines/TML-d24-varloop-research) in MLX. Every request goes through two passes of the same 12 layers. Three small predictors running through Core AI estimate whether one more pass will help, hurt or leave the answer stable. The scheduler gives half of each 32-request batch a third pass. All requests share the GPU work before and after that optional pass.

The design takes inspiration from [BreadChonk's latent prediction research](https://github.com/Chleba/jepa_rsi_llm) and [Neutrino-2's emphasis on memory efficiency](https://huggingface.co/FermionResearch/Neutrino-2). We use our own inference-time controller and MLX quantization. The transformer weights stay frozen during training.

## What we have learned

**Sharing GPU work pays off.** With identical token histories, our decoder processed 203.6 positions per second versus 170.7 for dispatching the two depth groups separately. That 19% gain compares two ways of running mixed depths. Top-token choices differed at 1.65% of positions.

**Choosing which requests need the extra work is harder.** We generated 8,192 training trajectories from 4,096 Python prompts. A third loop fixed 633 answers and spoiled 122. Our earlier controller often gave extra computation to both groups. That motivated a separate predictor for regressions.

## How it compares with stock

The first four-bit controller trial fell short of stock six-bit accuracy. We then regenerated 8,192 trajectories with six-bit projections and retrained all three predictors. On 256 fresh Python output-prediction tasks at 32 concurrent requests, the six-bit specialists delivered **162.1 correct answers per minute** versus **147.7 for stock**. They finished every batch faster, but solved 187 tasks versus stock’s 195.

At the same compute budget, random allocation solved 173. Moving the old controller to the six-bit GPU model solved 184. Whether retraining adds a reliable advantage over that simpler change remains open.

## Decision

Use stock six-bit inference when accuracy comes first. The adaptive decoder is promising for concurrent workloads where throughput matters. It nearly matched fixed two-loop throughput and solved 24 more tasks. These results cover short answers on one M5 Max. The next test should measure sustained performance on longer coding-agent sessions.

[Six-bit methods](PRECISION.md) · [Latest results](results/precision/README.md) · [Earlier trial](results/specialist/README.md)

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

On 256 fresh Python output-prediction tasks at 32 concurrent requests, the unmodified six-bit MLX batch generator answered **184 correctly** in each of two runs. Our four-bit specialist controller answered **168 correctly**, ahead of random allocation at 163 and behind the earlier controller at 172. The specialist system delivered 153 correct answers per minute. Stock delivered 158 and 196 across its two runs. Timing varied substantially, so the accuracy result is the firmer conclusion.

## Decision

Keep stock six-bit inference as the default for this workload. Preserve the shared decoder for experiments that require mixed depths. The most useful next comparison would run that decoder at the same six-bit precision as stock. Even using the answer key to choose between recorded four-bit outputs would have reached only 183 correct at this loop budget.

This test covers short answers on one M5 Max. It does not establish a benefit on long coding-agent sessions. [Methods](SPECIALISTS.md) · [Results](results/specialist/README.md)

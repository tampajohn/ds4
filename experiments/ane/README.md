# Qwen4 draft-head experiment on Apple silicon

This experimental target leaves the normal DS4 binaries unchanged. A benchmark compiled with DS4_ANE_BENCH can send the final MTP hidden states to a separate Swift Core AI worker. The worker scores a 32,768-token prefix with signed per-channel INT4 weights. All trunk work and the MTP transformer stay on Metal. Only candidate IDs return. DS4 checks candidates using the full target vocabulary. The final target head and the draft head have different correctness requirements.

Two cohorts alternate. Once Metal finishes the MTP block for one cohort, the worker can score its proposals while Metal handles the other cohort. Each session has independent cache state. The runner drains the queue before reuse and at timing boundaries. The Swift process converts FP32 inputs to FP16, requests Neural Engine placement, and compares block winners on the host. This is a local socket pair without a network server. Placement preference cannot rule out compiler fallbacks.

## Build from the repository root

Use macOS with the Core AI SDK, Xcode, Python, gguf, NumPy, PyTorch, coreai-torch and MLX. Core AI conversion and MLX validation can use separate virtual environments. Keep the model and generated assets outside version control.

```sh
./download_model.sh qwen4-35b-q4k
make -j4 -f experiments/ane/Makefile all ane-bench
a=../ane-ds4
python3 experiments/ane/extract.py ds4flash.gguf "$a/head.bf16"
for b in 4 8 16; do
  python3 experiments/ane/export.py "$a/head.bf16" "$a/draft-$b.aimodel" --batch "$b" --rows 32768
  python3 experiments/ane/validate.py "$a" "draft-$b" 32768 "$b"
done
python3 experiments/ane/run.py --mode plain
python3 experiments/ane/run.py --mode auto --rows 248320
python3 experiments/ane/run.py --mode metal --rows 248320
python3 experiments/ane/run.py --mode metal --rows 32768
python3 experiments/ane/run.py --mode ane --rows 32768
```

Use --width 4, 8 or 16 for C=8, 16 or 32 across two cohorts. Use --groups 1 to remove the overlap opportunity. The default prompt source is the engine's C code. The runner takes different 128-token slices for each session. It measures fixed cycles, including the last draft drain, after two warmup cycles. Auto uses the upstream adaptive policy, metal and ane force one draft per cycle. Profile adds a Metal synchronization boundary for timing the predictor body and head separately. Never compare its wall time directly with uninterrupted execution. The optional --output file contains token IDs and should stay local.

## Related work

- [Upstream issue 172](https://github.com/antirez/ds4/issues/172) proposed an ANE experiment.
- [MiMo pilot](https://github.com/antirez/ds4/pull/1208) reported expert feasibility, with [individual measurements](https://github.com/mvid/ds4/blob/c3844ee4f9bb562504bc96aa4bb5a64eb5e47448/speed-bench/mimo-cache/experiments-20261011/ane/pilot.json).
- [ANEMLL's DeepSeek fork](https://github.com/Anemll/ds4-ssd/blob/main-alpha/docs/ANE_KERNELS.md) implements routed MLP prefill. Its [M5 Max profile](https://github.com/Anemll/ds4-ssd/blob/main-alpha/ds4_profile.json#L17) describes synchronization costs. These are different models and workloads.
- Outside DS4, [Linux ANE Qwen4 work](https://joshuawarren.com/blog/m5-m6-linux-ane-hybrid-draft/) covers [MTP projections](https://github.com/joshuaswarren/omarchy-ane/pull/636) and [returning hidden states](https://github.com/joshuaswarren/omarchy-ane/pull/639).

## Additional probes

See [measurements and limitations](RESULTS.md). Run from the root after the build and exports above. Use a fresh output directory for conversion. The fixed GGUF offsets only apply to the specified bundle. Use the Python environment with gguf for assets.py, coreai-torch for tower.py and MLX for probes.py.

```sh
a=../ane-ds4
p=experiments/ane
img=tests/vision-fixtures/glm53/earth.jpg
python3 "$p/assets.py" ds4flash.gguf "$a"
"$a/vision-input" "$img" "$a/patches.bin"
tests/test_qwen4_vision ds4flash.gguf "$img" "$a/reference.bin" 64 65
for mode in base i8 explicit; do
  dir="$a"
  flags=""
  if test "$mode" != base; then
    dir="$a/$mode"
    mkdir -p "$dir"
    for x in patches.bin reference.bin tower vision.gguf vision.json ple.bf16; do
      ln -s "../$x" "$dir/$x"
    done
    flags="--int8"
    if test "$mode" = explicit; then flags="--int8 --explicit"; fi
  fi
  python3 "$p/tower.py" "$dir" $flags
  python3 "$p/probes.py" "$dir" >"$dir/checked.log"
done
# Run in isolation with macmon installed.
python3 "$p/power.py" "$a" >"$a/power2.jsonl"
sh "$p/measure.sh"
python3 "$p/report.py" "$a" >"$a/summary.json"
```

Use a POSIX shell for this block. The scripts run a local benchmark only. They do not change serving defaults or require client changes.

## Draft transformer offload

Build the workers and export the draft heads above, then run the following from the repository root with the exact Q4_K-Routed-BF16 bundle. The projection exporter uses fixed BF16 tensor offsets for this file. Use the coreai-torch environment for project.py. The comparison requires macmon.

```sh
python3 experiments/ane/project.py ds4flash.gguf ../ane-ds4
python3 experiments/ane/run.py --mode ane --project corrected --width 4 --cycles 24
sh experiments/ane/compare.sh
```

The optional --project flag changes the last MTP block only. The default is none. The qkv worker computes query/gate, key, value and both indexer projections together. The out worker maps attention outputs back to hidden states. The eh worker maps the concatenated token and hidden state inputs for five streams per row. Use all for all seven matrices at per-channel INT4. Use ehdiag or corrected for the single input projection or all seven with diagonal correction. The latter preserves the diagonal of the hidden-state half of nextn.eh_proj in FP16, zeros it before estimating INT4 scales and adds the diagonal contribution in the Core AI graph.

Each active worker replaces its corresponding Metal operations. Unlike the asynchronous vocabulary worker, the three transformer boundaries block on dependent results. Each ends the current Metal command buffer and exchanges padded, packed FP32 tensors over a local socket. The Swift worker converts to FP16. Attention, cache updates, stream mixing, expert routing, experts and full target verification stay on Metal. The projection_s timer includes socket I/O, conversion, execution and tensor transfers after draining Metal. It excludes the cost of draining Metal and cannot isolate device time. See [results](RESULTS.md).

## Independent draft worker

The pipeline experiment moves the entire post-prefill MTP step to a Swift Core AI worker. Use the same head assets as above, gguf 0.19.0 and coreai-torch 0.4.4 in the conversion environment. Run from the repository root with the Q4_K-Routed-BF16 bundle. Allow about 0.5 GiB for additional model packages plus compiler caches. Use a fresh output directory for exports.

```sh
make -j4 -f experiments/ane/Makefile ane-bench all test-qwen4-mtp-policy
python3 experiments/ane/predict.py ds4flash.gguf ../ane-ds4 experts core
python3 experiments/ane/run.py --mode ane --pipeline --width 8 --cycles 24
# Full comparison, including the isolated macmon probe and second quantization pass
sh experiments/ane/pipeline.sh
sh experiments/ane/residual.sh
```

The benchmark fixes the text prefix at 128 tokens. The verifier initializes the prompt state on Metal and finishes the prompt boundary with the first known parent. At the first submission the worker receives the native MTP K/V prefix. Subsequent submissions carry only committed trunk streams, embedding lookups, rotary coefficients and positions. Two persistent 8 MiB slots are mapped from one temporary file. The producer notifies the worker with a one-byte slot ID over a socket. It reads candidate IDs and timing before any slot reuse. The worker keeps one KV array per cohort and appends both rows on acceptance or just the first on rejection. No draft cache is returned to Metal. Stay in this mode for the entire run. The engine cannot resume native MTP midway using its stale draft cache.

The graphs use 16 padded sessions and two possible committed rows per session. Only the last committed row needs attention output and expert evaluation. The 192-token cache covers at most 30 timed cycles plus two warmup cycles. It is below the 2,048-token indexer threshold. No sparse selection or multimodal positions are implemented. The router selects eight experts and normalizes over those eight. Sixteen fixed banks of sixteen experts execute all gate and up projections, with unselected activations masked before the combined down projection. This trades extra arithmetic for static shapes. The shared expert runs separately. The worker reduces block winners from the same 32,768-token draft shortlist. DS4 always verifies against its full vocabulary.

The optional residual export adds a second INT4 matrix approximating the quantization residual for dense projections. Routed expert banks and the vocabulary head retain single INT4 weights. Router, injection, normalization and diagonal correction use FP16. All Core AI models request the Neural Engine. Host work still includes tensor packing, KV updates and the final comparison of block winners. Memory mapping avoids tensor payloads on the socket. Format conversion and local tensor copies remain.

Use DS4_BENCH_SERIAL=1 to wait immediately on each cohort. The normal two-cohort runner waits before reuse and drains at timing boundaries. The worker and verifier report CLOCK_MONOTONIC intervals. The report measures host-side overlap of inference calls with the other cohort's Metal verification interval through command completion. It cannot measure simultaneous device instruction execution. The scripts keep per-session token IDs local and emit a summary in ../ane-ds4/pipeline-results.json.

## Moving verification and n-gram reads

These variants use the corrected independent worker above. Prepare the residual directory and run the commands below from the repository root. The final script includes a full host preload. It adds **38.15 GiB** of memory on top of model, cache and operating system usage. Omit that script if the machine lacks headroom.

```sh
sh experiments/ane/shift.sh 8 standard cpu gpu map mapcpu mapgpu
sh experiments/ane/placement.sh
sh experiments/ane/storage.sh
```

The first argument to shift.sh is the width of one cohort. There are two cohorts. Each subsequent argument names a run. The standard arm retains the existing file reads and full-logit path. All arms with an ANE worker use residual correction. The metalgpu control keeps the predictor on Metal. All use the same 32,768-row shortlist and full 248,320-row verifier. The report in ../ane-ds4/placement-results.json omits generated IDs. Raw results stay outside the repo.

| Experiment | Behavior |
|---|---|
| cpu | Parallel CPU argmax directly on completed Metal output rows using dispatch_apply_f |
| gpu | Encode one Metal argmax per target row before command buffer completion and read only IDs |
| map | Demand-map the BF16 table from its original GGUF file instead of explicit parallel reads |
| ram | Use DS4's existing ngrams_in_ram option to preload all rows before prefill |
| skip | CPU checks the union of live routes across the cohort and skips exactly zero-contribution expert banks |
| gpu2, gpu3, gpu4 | Repeats of gpu in different parts of the sweep |

The reduced paths are greedy benchmark modes with zero presence penalty. They retain the chosen next token instead of filling session logits. Do not reuse those sessions for sampling, penalties or logprobs. The metal and CPU reductions run after the same full target projection. The commit_s field starts after Metal completion. It includes CPU reduction, readback and state updates, but excludes the Metal reduction kernels and the next iteration's initial token selection. The ngram_s field measures the batched lookup including BF16 conversion, which can overlap GPU work. It does not measure physical NVMe latency. The OS can serve file reads from RAM. The open_s field includes engine startup and optional preload where recorded. Stage counters cover 48 timed worker calls. The banks timer includes the route union check. They are host timings, and individual stages can overlap work on other devices.

## Confidence, context restoration and draft prefill

Run after preparing the residual worker assets above. The restore benchmark uses temporary files on the local startup disk. Allow about 0.5 GiB for snapshots and a 270 MiB read buffer in addition to engine and session memory. Run one model process at a time.

```sh
a=experiments/ane
d=../ane-ds4
make -j4 -f "$a/Makefile" ane-bench all test-qwen4-mtp-policy
sh "$a/gate.sh"
sh "$a/seed.sh"
"$d/restore" ds4flash.gguf ds4.c >"$d/restore.jsonl"
DS4_READY=1 "$d/restore" ds4flash.gguf ds4.c >"$d/ready.jsonl"
python3 "$a/options_report.py" "$d" >"$d/options.json"
```

### Selective verification

DS4_DRAFT_MARGIN selects a minimum difference between the two highest *block* scores in the 32,768-token shortlist. Each block contains 128 tokens. The worker already returns a winner per block internally. The gap overestimates the token-level margin when both top tokens are in the same block. It is a ranking heuristic without calibrated probabilities. The worker encodes this FP16 score in the unused upper bits of each proposal. The runner routes low scores through DS4's single-row path. The target still scores every committed token. Accepted drafts advance the worker by two rows. Every other outcome advances it by one. Scores are grouped at 0.5, 1, 2 and 4. The five pairs in bins contain count and accepted count. Suppressed rows cannot be counted as incorrect drafts because the target never evaluated them as proposals.

### Predicting a return

A separate I/O thread stages one most-recently-used checkpoint while C−1 Metal sessions continue decoding. The benchmark supplies the predicted checkpoint explicitly to model controlled hits and misses. It does not predict a production user's actions. Both snapshots come from the same DS4 instance, model and source stream. A 4,096-token stale version is the miss case, and the user always requests the 8,192-token version. The scheduler compares checkpoint identity before use. It discards a miss and loads the requested version. It appends 128 tokens and checks 32 greedy tokens against an uninterrupted session. Demand, hit and miss run in forward and reverse order with different live incumbent histories.

The files request F_NOCACHE with fsync on save. Device caches are uncontrolled. In restore mode only the read occurs before arrival. In ready mode DS4 also loads the predicted state between incumbent batches three and four. No thread mutates live GPU state concurrently. A ready miss recreates the returning session. Arrival follows six incumbent steps. Check decode_s and max_gap_s as well as first_s since early work can delay incumbents.

### Qwen4 predictor prefill

For this non-streaming model, DS4's auto MTP policy initializes the historical predictor prefix with zeros. It computes the final boundary when the first parent becomes known. DS4_QWEN4_MTP_PREFILL=on computes the historical prefix on Metal. Both controls hand the resulting cache to the independent worker. Earlier references to a native MTP cache in this directory include the default cold history.

DS4_ANE_SEED=1 bypasses that native draft-cache preparation. As soon as Metal finishes a session's 128-token target prefill, the runner passes that session's trunk streams and shifted embeddings to the worker. The worker computes prompt K/V in four groups of 32, stores them in its own cache and acknowledges slot reuse. This can overlap the next session's target prefill. The final row uses the first greedy target token. Only K/V is required for these historical rows. The normal MTP step computes attention and experts for new proposals. This benchmark covers one text chunk and fixed cohort membership. Metal still computes all 40 target layers. It does not establish full Qwen4 target prefill on the ANE.

admission_s covers the group's session creation, prompt processing and seed drain. seed_overlap measures worker time intersecting the following session's creation and sync interval. Timings measure host call windows. Worker preparation ends before the two decode warmups. Decode throughput excludes admission and warmup.

## Multi-turn repair workload

Build the corrected residual worker and its seed assets as above. Use Python 3.10 or later. Run one process at a time. Leave storage and scheduling overrides unset.

```sh
a=experiments/ane
d=../ane-ds4
make -j4 -f "$a/Makefile" all ane-bench test-qwen4-mtp-policy
python3 "$a/test_repairs.py"
python3 "$a/repairs.py" build "$d"
sh "$a/job.sh" 4 8192 ane3 metal3 plain3
sh "$a/job.sh" 8 8192 plain3 metal3 ane3
sh "$a/job.sh" 16 8192 metal3 ane3 plain3
sh "$a/job.sh" 4 16384 metal3 ane3
python3 "$a/workload_report.py" "$d" > "$d/workload.json"
```

The first argument is half the concurrency. The next argument gives the shared prefix length. The suffix 3 identifies the three-wave run files. The runner creates an in-memory snapshot of the initial tokens of ds4.c, then clones it into each session. All sessions keep their target state across three tickets. Each ticket contributes two 128-token chunks, left-padded with newlines. The first prompts a file request. A matching filename and closing syntax at the start of the response unlock the fixture contents, two test examples and a return-expression prompt. The second answer is the first line of generated Python. A bounded AST interpreter evaluates it on integers 0 through 100. Generated text never runs as Python code or shell commands. The scorer counts a ticket once if the file opened and all 101 results match.

Plain uses ordinary Metal decoding. Metal uses native speculative decoding and native draft preparation for the new chunks. ANE uses the corrected Core AI worker with a fresh 128-row draft history at every turn and absolute rotary positions. The original long prefix has no populated draft history. Metal can retain draft rows across turns. Both speculative modes verify with the full Metal target and GPU argmax. The comparison includes these history differences.

A turn ends at the first round where all sessions emitted a newline, or after 10 rounds for file requests and 24 for expressions. One round generates one or two tokens per stream. Extra tokens after the first newline count toward aggregate throughput and remain in session history. Output scoring ignores those extra lines. The workload uses synchronized groups with serial suffix admission. It measures short tool interactions with long resident state. Its eight parameterized arithmetic templates do not require retrieval from the prefix.

## Packed suffixes, continuous admission and session residency

Use the same Qwen4 model, Core AI residual assets and repair fixtures as above. Run from the repository root with the machine on AC power. The sweep runs one inference process at a time. The resident test uses temporary files on the startup disk, about 540 MiB at a time. Keep at least 1 GiB free for these files.

```sh
a=experiments/ane
d=../ane-ds4
make -j4 -f "$a/Makefile" all ane-bench test-qwen4-mtp-policy
python3 "$a/repairs.py" build "$d"
sh "$a/sweep.sh"
DS4_PACE_RAM=1 "$d/schedule" ds4flash.gguf ds4.c 8192 > "$d/pacing.jsonl"
python3 "$a/schedule_report.py" "$d" > "$d/schedule.json"
```

The changes are experimental. The normal server does not use this scheduler. Three tests isolate different decisions.

* **Packed prefill.** The schedule executable starts with an 8,192-token checkpoint of ds4.c. Session i appends i additional tokens to vary cache positions. Each receives its own 128-token suffix. The reference calls session sync sequentially. The packed path stages one n-gram gather and shares dense projections and MoE operations. Each session runs its own PLE convolution, Gated DeltaNet convolution and scan, and attention against private caches. Only the last row per session reaches the final vocabulary projection. The test compares all target logits, then 32 greedy tokens per session under identical batched decode. The one-session case is a control.
* **Continuous admission.** DS4_DISPATCH=1 keeps C−4 incumbents decoding for 16 ticks. Pairs of tool returns arrive before ticks 2 and 4, numbered from zero. After admission each returning session participates in the next eight decode batches, then leaves. Incoming suffixes run between decode batches on Metal. A CPU thread can read a checkpoint during an earlier GPU batch. The gap timer includes any intervening prefill. First-token time ends at batch admission when the target logits are available, before sampling or network delivery. The four suspended sessions have separate 16-token histories after the common prefix. Budgeting uses serialized payload size as a proxy for resident cost and applies only to suspended sessions. The staging buffer adds one payload. Session setup, durability writes and staging allocation are outside the main timer. The report also gives throughput charging the measured spill time.
* **Worker placement.** DS4_PACK=8 packs the incoming chunks on each of the six repair turns. Plain uses ordinary GPU decode. Native Metal prepares the historical draft rows from each packed offset and keeps its own draft history across turns. Core AI prepares draft history from the correct packed row offset and runs a separate draft worker. DS4_ROUTE_MS=100 starts with ordinary GPU decode and enables the worker on the next turn if the last turn averaged at least 100 ms per two-cohort round. This uses wall time as a contention proxy. It keeps the predictor-capable engine resident. The worker mask has one bit per turn, least significant first. Switching occurs at drained boundaries, never halfway through a proposal. This test uses fixed cohorts separately from the continuous admission test.

The five continuous modes use identical return order. Mode 0 keeps all four suspended sessions in memory and syncs each suffix in turn. Mode 1 keeps all four and packs each pair. Modes 2–4 evict the two least recently used sessions, persist the payloads with fsync and use F_NOCACHE reads. After a gap over 85 ms they limit admission to one return for the next tick. Mode 2 reads on demand. Modes 3 and 4 start one read at ticks 0 and 3, choosing the oldest or newest outstanding spilled session respectively. This fixture generates two hits or one miss followed by a hit. A miss triggers a demand read of the correct file. The restored token suffix is checked before use. The fixture tests the cost of a prediction and supplies no estimate of real-world prediction accuracy.

The additional C=32 RAM control repeats mode 0, mode 1 and mode 5 in forward and reverse order. Mode 5 uses the same 85 ms rule as modes 2–4 while keeping all state in memory. Run `python3 experiments/ane/test_schedule.py` to check the committed measurements. The report generator verifies new runs and fails on token mismatches or failed repairs.

To isolate numerical drift, run these optional controls separately. They use the same script inputs as the packed test. DS4_PACK_RAW enables the original shape-dependent reduction order. DS4_SPLIT_MOE additionally separates expert execution per session. Disabling dense split-K on both paths changes the reference arithmetic.

```sh
DS4_PACK_RAW=1 "$d/schedule" ds4flash.gguf ds4.c 8192
DS4_PACK_RAW=1 DS4_SPLIT_MOE=1 "$d/schedule" ds4flash.gguf ds4.c 8192
DS4_PACK_RAW=1 DS4_QWEN4_NO_DENSE_MM_KSPLIT=1 "$d/schedule" ds4flash.gguf ds4.c 8192
```

## Integrated scheduling experiment

`DS4_FLOW=1` combines the packed Metal target, optional native or Core AI predictor, CPU scheduling and asynchronous file reads in the repair runner. It is opt-in and leaves server scheduling unchanged. Use the preceding worker setup on Apple silicon, with the model at ds4flash.gguf. The full sweep intentionally forces 180 temporary checkpoint writes across 15 runs. Allow several GiB of free disk space and expect tens of GB of cumulative writes. Only run one benchmark process at a time.

```sh
a=experiments/ane
d=../ane-ds4
make -j4 -f "$a/Makefile" all ane-bench test-qwen4-mtp-policy
python3 "$a/repairs.py" build "$d"
sh "$a/flow.sh"
sh "$a/bulk.sh"
python3 "$a/flow_report.py" "$d" > "$d/flow.json"
python3 "$a/test_flow.py"
```

The report generator validates the local runs and strips the generated text. The test checks the committed observations and rejects corrupted accounting or routing. For a single run at C=16 with the predictor available, execute the following from the repository root.

```sh
DS4_FLOW=1 DS4_PACK=8 DS4_ROUTE_MS=100 DS4_KEEP=6 DS4_AHEAD=1 \
  sh experiments/ane/job.sh 8 8192 aneExample
```

Two independent groups of C/2 sessions each process three two-turn tickets per session. Each group stops at its own newline barrier or turn cap. The CPU admits at most one pack per tick, alternates ready groups and runs each fully admitted group once. With a peer decoding, a previous completed peer turn above 42.5 ms per group step reduces the pack size from eight to four. All packs contain 128 new tokens per session. The full target runs on Metal. The worker uses the same corrected Core AI assets and shortlist as the packed repair experiment.

The routed policy starts each group on ordinary decode. It uses the last completed turn's mean group step time, including the final worker collection for each step. Doubling that value estimates a two-group round. At a projected 100 ms or longer the next turn uses the worker. This is a host-time heuristic. Each group decides separately. By default the scheduler drains both replies after every tick. This sacrifices some potential overlap. The rolling variant defers collection until the next step when both groups are still decoding. It drains in submission order before a turn boundary or a new admission, so no pending slot can be reused for prompt seeding. The native Metal control retains its predictor history, while the Core AI worker refreshes its history from each new suffix.

A simulated tool takes 150 ms after a group's file request completes. DS4_KEEP sets a per-group limit on suspended live sessions. The default keeps all of them. The sweep keeps C/2 minus two. Sessions are tied in recency at suspension, so victims rotate with ticket number. The runner writes real payloads to temporary files with F_NOCACHE and fsync, releases the sessions and compares every restored checkpoint token with its saved identity. DS4_AHEAD starts one read per suspension on a background thread, overlapping the second spill or other work. The other file is read on demand. The staged payload consumes RAM. The benchmark bounds live session count, without enforcing a physical memory limit. Each file is closed after restoration. Reduced-logit snapshots here are temporary continuation state for a fresh suffix only. They are never used to sample directly after restore.

The warm timer starts after prefix cloning and ends after both groups complete. It includes spill, wait, load, admission, verification, worker drain and idle time. The reported prefix-inclusive rate also charges prefix creation and cloning. Worker and storage counters can overlap wall time. Gap is the maximum elapsed time between consecutive decode steps of a group during a turn. Return latency runs from the scheduled tool completion to the end of the first decode step on the new turn. It includes queueing and can span multiple packs. Half-integer rounds denote the total number of group steps divided by two. Each group step emits at least one token per member. Generated tokens after the first newline still count toward throughput.


The bulk control sets DS4_FLOW_BULK=1 at C=32. The scheduler still alternates groups but always admits eight suffixes at a time. It compares the router with ordinary GPU decoding under the same forced evictions, then repeats the routed case with DS4_FLOW_ROLL=1. The 100 ms route and 85 ms pacing thresholds are experimental settings. The ordinary, Metal draft, Core AI and routed arms all pay for the same number of evictions. Payload bytes vary because predictor-enabled sessions carry extra state. No network or MCP service is involved.

## Per-request admission

Set `DS4_LIVE=1` for the benchmark. Use the corrected residual pipeline assets and the same packed repair setup as above. Run from the repository root. The matrix generates multiple GiB of temporary checkpoint writes. The last command replays the checked-in fixture without launching inference.

```sh
make -j4 -f experiments/ane/Makefile all ane-bench test-qwen4-mtp-policy
python3 experiments/ane/repairs.py build ../ane-ds4
sh experiments/ane/live.sh
python3 experiments/ane/live_report.py ../ane-ds4 > ../ane-ds4/live.json
python3 -m unittest discover -s experiments/ane -p 'test_*.py'
```

Each of C sessions starts ready and works through three independent two-turn tickets. Lookup ends on the first newline or ten steps. A simulated tool returns 150 ms later. The repair ends on the first newline or 24 steps. The next ticket is immediately eligible. Every turn appends a padded 128-token suffix. The workload is closed loop, so faster answers can change future arrival times.

Each tick admits the oldest ready turns, breaking ties by session ID. The cap is min(C/2, 8), reduced to four when requests are active and the previous decode phase exceeded 85 ms. Even a single ready turn can enter. All active requests, including those just admitted, take one step that tick. One step generates one or two tokens. The GPU still executes the entire target, including suffix prefill and draft verification. The routed arm chooses the Core AI predictor for a new turn if the previous tick spent at least 100 ms decoding across both banks. That choice lasts until the turn ends. The group control uses its earlier per-group estimate.

Two physical banks retain stable predictor cache addresses. Metal compacts the active rows for each bank and mode. The worker sees fixed shapes with unused inputs cleared. Replies go only to the active slots and drain before new admissions. The CPU selects work and can stage one checkpoint read per bank. Each bank keeps up to C/2 minus two suspended lookups in RAM and spills the oldest excess sessions. The restore path checks the full token history. Staged payloads use extra RAM. The cap controls suspended sessions only.

In `live.json`, trace entries hold tick start in relative seconds and previous decode time in milliseconds. The six consecutive turn records per session contain due, admission start after restore, first step completion, last step completion, largest within-turn step gap (all in seconds), first and last tick (one-based), step count, tokens emitted and worker flag. Packs and decode batch histograms begin at size one. Remapped counts speculative rows whose compact GPU index differs from their bank slot. Early counts transitions that start while a peer in the same bank is still executing the preceding turn number. Group controls retain the earlier two-lane schema. No completion text is exported.

`max_queue_restore` measures the longest tool-ready to admission-start interval, including any restore. `worker_fill` is active worker session steps divided by submitted worker calls times bank width. It measures logical occupancy. It cannot measure accelerator utilization or memory bandwidth.

## PLE suffix prefill while Metal decodes

This opt-in experiment moves the layer-1 per-layer embedding (PLE) key and value projections into a Swift Core AI worker. They project 2,048 n-gram features to 8,192 key and 2,048 value channels. The GPU still runs PLE gating and temporal convolution, all attention and expert blocks, the target vocabulary head and ordinary decode. No speculative draft worker runs here. PLE keys and values are internal features, separate from the attention cache.

### Reproduce

Start with the Qwen4 Q4_K-Routed-BF16 bundle linked as ds4flash.gguf. Use a Python installation with NumPy and gguf for extraction, validation and reporting. COREAI_PYTHON should point to a Python with NumPy, PyTorch and coreai-torch. The extraction step creates a new local weight file. Reuse that file on subsequent runs. The matrix also generates about 1.5 GiB of local score files and multiple GiB of temporary checkpoint writes. Keep benchmark outputs and weights outside the checkout.

```sh
a=experiments/ane
d=../ane-ds4
make -j4 -f "$a/Makefile" all ane-bench test-qwen4-mtp-policy
python3 "$a/ple.py" extract ds4flash.gguf "$d/suffix.bf16"
"$COREAI_PYTHON" "$a/ple.py" export "$d/suffix.bf16" "$d"
python3 "$a/ple_worker.py" "$d" ds4flash.gguf
python3 "$a/repairs.py" build "$d"
sh "$a/ple.sh"
sh "$a/ple_match.sh"
python3 "$a/ple_report.py" "$d" > "$d/ple.json"
python3 -m unittest discover -s "$a" -p 'test_*.py'
# Optional isolated power check with macmon installed, run after timing finishes
python3 "$a/ple_power.py" "$d" ds4flash.gguf
```

### Scheduling and checks

* Each turn contributes 128 tokens. The CPU takes a copy of the previous token history at prefix restore and at each turn boundary. It hashes the incoming suffix and gathers the n-gram rows. This works even while a session is parked on disk. The benchmark checks all row IDs against the ordinary DS4 embedding pass, which alone advances the session history.
* The GPU control and concurrent runs reserve the oldest ready suffixes just before advancing active decoders. A reservation contains up to min(C/2, 8) sessions. It cannot absorb later arrivals. If no work was ready, the next tick can admit on demand. The serial control always prepares on demand. All arms pay for tokenization. The health of the rest of the machine and closed-loop arrival timing can change both the number and sizes of packs.
* The worker uses a 48 MiB shared mapping and a socket for notifications. One Core AI call handles one session. The pair variant adds two independently scaled signed INT4 projections, the second fitted to the first one's weight error. Activations use FP16 inside Core AI. Inputs and returned planes are FP32. After collecting a pack, DS4 copies its outputs to Metal buffers and bypasses both GPU products. Partial coverage or stale IDs abort the run. The initial 8K prefill and ordinary decode retain the original path.
* Events record session count, worker start and end, summed Core AI call time, concurrent decode start and end (both zero for on-demand work), and response collection time. Wall clocks use relative monotonic seconds. Overlap is the intersection of worker and host decode intervals. This includes marshaling and does not measure simultaneous hardware occupancy. Preparation includes hashing and gathers in worker runs. Wait and copy are charged to admission.
* All runs capture the full output logits for each suffix in memory, then write them after the timer. Compare each session and turn with the first GPU run of the same width. Subsequent histories can differ if an earlier output changes. The report distinguishes exact generated bytes, stripped first lines, greedy first-token choices and relative L2 error of logits. Only timing and aggregate correctness data go into the checked-in fixture.

The paired control alternates GPU and corrected INT4 order in a single process. Before each observation it restores 16 copies of the same 8K snapshot outside the timer. It prepares eight 128-token arrivals, advances eight other sessions by one GPU step, and runs the incoming pack through the entire target. Timing includes preparation through the availability of arrival logits. The worker remains loaded in both arms. Each pair sees identical tickets and incumbent tokens. Pair zero warms both paths. The following ten pairs alternate which arm runs first. This isolates one admission cycle with eight queued sessions. It does not represent a full serving workload.

## Packed prefill profiling and branch offload

The [operation and branch study](BRANCHES.md) uses the existing Metal encoder timeline, an uninstrumented control, and two optional Core AI workers. This is the same M5 Max benchmark build. Use the Qwen4 Q4_K-Routed-BF16 model under ds4flash.gguf, macOS with the Core AI SDK and separate Python environments as in the PLE experiment. The scripts below expect Python with gguf and NumPy, a COREAI_PYTHON environment with coreai-torch and PyTorch, and macmon for the isolated power check. Keep weights, assets, raw timelines, logits and prompts outside git. The sweep performs real checkpoint writes.

```sh
a=experiments/ane
d=../ane-ds4
make -j4 -f "$a/Makefile" all ane-bench test-qwen4-mtp-policy
python3 "$a/repairs.py" build "$d"
sh "$a/pack_profile.sh"
python3 "$a/pack_profile.py" "$d" > "$d/pack_profile.json"
for k in gdn shared; do
    python3 "$a/${k}_export.py" extract ds4flash.gguf "$d/$k"
    "$COREAI_PYTHON" "$a/${k}_export.py" export "$d/$k" "$d/$k"
    python3 "$a/gdn_run.py" timeline 8192 "$k"
    sh "$a/gdn.sh" "$k"
    python3 "$a/branch_report.py" "$d" "$k" > "$d/$k-results.json"
done
python3 "$a/branch_timeline.py" "$d" > "$d/branch_timeline.json"
python3 "$a/branch_probe.py" "$d" > "$d/branch_probe.json"
python3 -m unittest discover -s "$a" -p 'test_*.py'
```

The last command checks the committed fixtures without model weights. For a subset, use `python3 experiments/ane/gdn_run.py match 32768 shared` for the controlled packs or `python3 experiments/ane/gdn_run.py gate 16 shared` for 32 sessions. The live width argument is half the session count. The mode name `gate` selects offload for the named branch and `gpu` selects its control.

## GPU, SME2 and ANE concurrency

See [measurements and interpretation](TRIAD.md). The benchmark requires an Apple silicon machine exposing SME2 with 512-bit streaming vectors, Xcode with Core AI, macmon, a Python with MLX and NumPy, and the DS4 Qwen4 bundle. The first extraction uses gguf and the two exports use the coreai-torch Python environment. Reuse the GDN exports from the branch study if available. The extra single-INT4 assets and FP16 residuals require roughly 610 MiB. Commands assume the checkout root.

```sh
a=experiments/ane
d=../ane-ds4
make -f "$a/Makefile" "$d/sme.dylib" "$d/gdn-worker"
otool -tvV "$d/sme.dylib" | grep -E 'smstart|ld1h|fmopa'
python3 "$a/gdn_export.py" extract ds4flash.gguf "$d/gdn"
"$COREAI_PYTHON" "$a/gdn_export.py" export "$d/gdn" "$d/gdn"
"$COREAI_PYTHON" "$a/gdn_export.py" single "$d/gdn" "$d/single"
"$MLX_PYTHON" "$a/triad.py"
"$MLX_PYTHON" "$a/triad.py" queued
python3 "$a/triad_report.py" "$d"
python3 -m unittest discover -s "$a" -p 'test_*.py'
```

Each sweep replaces its own local timing file. The second reuses the dispatch count selected by the first. The last command validates the checked-in fixtures. The SME2 kernel and its Python caller assume exactly 128 rows, 2,048 input features and 4,096 output features with prepacked inputs. Do not call the kernel with other shapes.

### Release Rust scheduler

[Paired results and implementation notes](rust/README.md). Use the same assets and MLX Python as above. The native build also requires rustc with Rust 2024 support, Xcode and an MLX distribution with C++ headers, libmlx and mlx.metallib. Allow 2 GiB of temporary space alongside the local bundle. Run from the checkout root.

```sh
MLX_PYTHON="$MLX_PYTHON" sh experiments/ane/rust/build.sh
"$MLX_PYTHON" experiments/ane/rust/compare.py
python3 experiments/ane/rust/report.py ../ane-ds4/compare.json
```

The driver creates and removes local fixtures, warms both implementations, checks numerical errors, and replaces the local compare.json. It runs three shuffled rounds with paired 1.5-second windows. The release binary uses its current directory for scratch files and expects the driver's prepared fixtures and pipe protocol.

### Continuous batching with Rust and Core AI

[Results and scope](rust/LIVE.md). The opt-in `live-rs` binary links DS4, a native Rust scheduler and an in-process Swift worker. It does not require MLX. Use the same Apple silicon Core AI toolchain and local Qwen4 bundle as the PLE study, Rust 2024 and Python with NumPy. Prepare the 8K repair fixtures and the paired INT4 PLE asset using the earlier [PLE instructions](#ple-suffix-prefill-while-metal-decodes). Reuse existing fixtures if available. The experiment writes approximately 640 MiB of local logits and performs several GiB of temporary session I/O. Run from the checkout root.

```sh
a=experiments/ane
d=../ane-ds4
make -j2 -f "$a/Makefile" "$d/live-rs"
rustc --edition 2024 --test "$a/rust/live.rs" -o "$d/live-test"
"$d/live-test"
python3 "$a/rust/live.py"
python3 "$a/rust/live_table.py" "$d/rust-live"
python3 -m unittest discover -s "$a" -p 'test_*.py'
```

The driver replaces runs under `../ane-ds4/rust-live`. Its optional `report` argument replays the six live traces and evaluates saved logits without running the model. The `match` option repeats only the snapshot comparison before replay. Local answers, model assets and full score vectors stay outside the repository. The table generator accepts either the local run directory or `experiments/ane/rust` for the checked-in data.

### Splitting Qwen4 block zero

[Results and implementation](rust/block-results/README.md). This opt-in benchmark needs the Rust live toolchain, the same Qwen4 GGUF and repair fixtures, a Python environment with NumPy and gguf, the earlier coreai-torch environment for export and macmon for the isolated probes. It does not require the PLE export. Set GGUF_PYTHON and COREAI_PYTHON to the corresponding interpreters. Allow about 1.5 GiB for local assets and logs plus space for temporary session checkpoints. The runner replaces local results under `../ane-ds4/block-live`.

```sh
a=experiments/ane
d=../ane-ds4
make -j2 -f "$a/Makefile" "$d/block-rs"
"$GGUF_PYTHON" "$a/block_export.py" extract ds4flash.gguf "$d/block0"
for kind in pair half; do
    "$COREAI_PYTHON" "$a/block_export.py" "$kind" "$d/block0" "$d/block0-$kind"
done
"$GGUF_PYTHON" "$a/rust/block.py"
for kind in pair half; do
    "$GGUF_PYTHON" "$a/rust/block_probe.py" "$kind" > "$d/block-live/probe-$kind.json"
done
python3 "$a/rust/block_table.py" "$d/block-live"
python3 -m unittest discover -s "$a" -p 'test_*.py'
```

Use `block.py report` to replay the local live trials. The table generator also accepts `experiments/ane/rust/block-results` without any model files. The DS4 server does not load these graphs.

### Double-buffered block zero

[Measurements and limitations](rust/pipe-results/README.md). Use the model, repair fixtures, Rust and Core AI toolchain from [the block-zero benchmark](#splitting-qwen4-block-zero). The only compiled model assets needed are the paired INT4 front and tail. The dedicated benchmark links a Metal wrapper to capture command-buffer execution timestamps. It does not change the server build. Run from the checkout root with Python and NumPy. Allow about 730 MiB for logits plus temporary session checkpoint space.

```sh
a=experiments/ane
d=../ane-ds4
make -j2 -f "$a/Makefile" "$d/pipe-rs"
python3 "$a/rust/pipe_run.py"
python3 "$a/rust/pipe_table.py" "$d/pipe-live"
python3 -m unittest discover -s "$a" -p 'test_*.py'
```

Use `pipe_run.py match` for the snapshot experiment, `pipe_run.py live` for the four C=32 runs, or `pipe_run.py report` to rescore local live traces. The driver writes under `../ane-ds4/pipe-live`. The table generator also accepts `experiments/ane/rust/pipe-results` to replay the published measurements without a model.

### Cross-request overlap through multiple layers

[Results and schedule](rust/depth-results/README.md). Use the same Qwen4 bundle, repair fixtures, paired INT4 assets, Xcode and Rust build as [double buffering](#double-buffered-block-zero). No additional model conversion is needed. Allow roughly 730 MiB for local score vectors and additional space for temporary session snapshots.

```sh
a=experiments/ane
d=../ane-ds4
make -j2 -f "$a/Makefile" "$d/pipe-rs"
python3 "$a/rust/pipe_run.py" 2
python3 "$a/rust/pipe_run.py" 2 compare
python3 "$a/rust/depth_table.py" "$d/pipe-depth-2"
python3 -m unittest discover -s "$a" -p 'test_*.py'
```

The first argument selects how many additional recurrent layers to process separately. Omit it for the original block-zero test. Values 1 and 2 write to separate local directories. The optional second argument accepts `match` for the primary snapshot trial, `live` for C=32, `report` to rescore saved live files, or `compare` to rotate the rejoin point in one process. The depth report also accepts `experiments/ane/rust/depth-results` without model weights. The benchmark is separate from DS4 serving.

### Two groups of eight at C=32

[Measurements and checks](rust/wide-results/README.md). This variant reuses the paired INT4 assets and fixtures from the preceding experiment. Run from the DS4 root.

```sh
a=experiments/ane
d=../ane-ds4
make -j2 -f "$a/Makefile" "$d/pipe-rs"
python3 "$a/rust/wide_probe.py"
python3 "$a/rust/pipe_run.py" wide
python3 "$a/rust/pipe_table.py" "$d/pipe-wide"
```

Use `wide match` for the controlled test or `wide live` for the four continuous runs. Use `wide report` to rescore existing local traces. For an offline audit, pass `experiments/ane/rust/wide-results` to the table script. The wide option doubles staging to 256 MiB and sets a 2,048-row prefill workspace across all four arms. The default experiment continues to use 1,024 rows.

### Balanced live trials

[Original order reversal](rust/paired-results/README.md). Use the same prerequisites as the wide trial. Each pass starts fresh processes. The second pass reverses the seeded first order. Both arms use the same prefill capacity. These experiments leave model outputs and score files under `../ane-ds4`.

```sh
a=experiments/ane
d=../ane-ds4
mkdir -p "$d/merged"
make -j2 -f "$a/Makefile" ANE_DIR="$d/merged" "$d/merged/pipe-rs"
python3 "$a/rust/paired.py" merged 8 16 32
python3 "$a/rust/pair_table.py" "$d" merged 8 16 32
```

The `gpu` control decodes two banks separately. The `gpu_merge` control uses one native decode batch across both banks. The `early` schedule uses the merged decoder and both INT4 Core AI graphs. It submits the block-zero tail before gathering layer 1 n-grams on the host and waits before reusing its planes. The session caches, deadlines, admission cap and repair checks stay the same. The measurement includes synchronization and host work. A row count verifies early gathering coverage, without claiming every host read overlapped device execution.

Use negative concurrency arguments to rescore saved runs. For the original two-arm experiment, build the default `../ane-ds4/pipe-rs` and use `paired 32` in both Python commands. The table script also reads archived summaries without hardware.

### Resident trials and per-token front cache

[Measurements](rust/resident-results/README.md). Use the same Mac, environment and INT4 assets as the balanced trials. These sequences keep all sessions resident. Model startup and prefix restoration are outside each trial timer. The token cache starts empty for every trial. A new process runs each concurrency level.

```sh
a=experiments/ane
d=../ane-ds4
mkdir -p "$d/resident"
make -j2 -f "$a/Makefile" ANE_DIR="$d/resident" "$d/resident/pipe-rs"
cc -std=c99 -Wall -Wextra -Werror "$a/test_token_front.c" -o "$d/cache-test"
"$d/cache-test"
python3 "$a/rust/token_probe.py"
python3 "$a/rust/resident.py" bugah 8
python3 "$a/rust/resident.py" bafhc 8
python3 "$a/rust/resident.py" bhgghb 8 16 32
python3 "$a/rust/resident.py" bsmmsb 8 16 32
python3 "$a/rust/resident.py" bxwwxb 8 16 32
python3 "$a/rust/resident_table.py" "$d" bxwwxb 8 16 32
```

A negative concurrency argument to the runner rescores existing traces. The table script accepts archived summaries in `experiments/ane/rust/resident-results`. Sequences must include the baseline letter `b`. Each letter starts another trial from a fresh copy of the same prefix and cases. Each arm decodes all active sessions together and batches narrow Metal projections unless indicated below.

| Letter | Schedule |
|---|---|
| b | Original GPU decode in two banks, separate narrow projections |
| u | Merged GPU decode, separate narrow projections |
| g | Merged GPU decode, batched narrow projections |
| a | Core AI front only |
| h | Core AI front and tail with early n-gram reads |
| f | Cached front only |
| c | Cached front and uncached tail with early n-gram reads |
| s | Cached front only, smaller batches for fresh tickets |
| m | Same smaller batches on GPU alone |
| x | Admit up to C ready requests, cached front on Core AI, remainder on GPU |
| w | Same full-width admission and decoder on GPU alone |

A sequence containing `w` or `x` allocates C × 128 rows of prefill space in all arms. At C=32 this requires 4,096 rows and a 512 MiB staging map for Core AI. The original control still admits at most C/2. Full width does not delay a ready request to fill a batch.

The scheduler processes ready requests in deadline order. The smaller-batch option caps admission at C/4 if the oldest request is a new ticket. A tool return at the head of the queue retains the full C/2 cap. This changes queueing for new work, so inspect first-ticket latency alongside tool-return latency.

The front cache is specific to text inputs at layer zero. No position or history enters these projections. A single worker gathers missing token embeddings, pads the vector count to a multiple of 128, projects those rows on Core AI and restores request order. A full table resets on the next miss. The table reserves about 225 MiB for 4,096 entries plus an ID index. It holds no attention KV, recurrent history, expert results or decoded tokens. Neither model changes nor user boundaries are supported inside one trial. This code is isolated from DS4 serving.

## Variable-depth MLX experiment

The [TML variable-loop harness](varloop/README.md) runs an external Core AI predictor to choose GPU loop counts. See [measurements](varloop/results/README.md).

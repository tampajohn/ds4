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

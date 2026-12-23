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

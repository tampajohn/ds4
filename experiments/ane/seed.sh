#!/bin/sh
set -eu
d=../ane-ds4
export DS4_BENCH_REDUCE=gpu
unset DS4_DRAFT_MARGIN DS4_BENCH_SERIAL DS4_SKIP_BANKS
for w in 4 8 16; do
 for strategy in ane metal cold; do
    unset DS4_ANE_SEED DS4_QWEN4_MTP_PREFILL
    case "$strategy" in
      ane) export DS4_ANE_SEED=1;;
      metal) export DS4_QWEN4_MTP_PREFILL=on;;
      cold) export DS4_QWEN4_MTP_PREFILL=off;;
    esac
    f=$d/seed-$w-$strategy
    python3 experiments/ane/run.py --mode ane --pipeline --dir "$d/residual" --width "$w" --cycles 24 --output "$f.json" 2>"$f.log"
 done
done

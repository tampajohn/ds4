#!/bin/sh
set -eu
d=../ane-ds4
unset DS4_ANE_SEED DS4_BENCH_SERIAL DS4_SKIP_BANKS
export DS4_BENCH_REDUCE=gpu DS4_QWEN4_MTP_PREFILL=off
for pass in 1 2; do
    order="0 0.5 1"
    suffix=""
    if test "$pass" = 2; then
        order="1 0.5 0"
        suffix="-rev"
    fi
    for w in 8 4 16; do
        for margin in $order; do
            f=$d/gate-$w-$margin$suffix
            DS4_DRAFT_MARGIN=$margin python3 experiments/ane/run.py --mode ane --pipeline \
                --dir "$d/residual" --width "$w" --cycles 24 --output "$f.json" 2>"$f.log"
        done
    done
done

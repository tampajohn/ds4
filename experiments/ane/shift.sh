#!/bin/sh
set -eu
d=../ane-ds4
w=$1
shift
for key in "$@"; do
    unset DS4_BENCH_RAM DS4_BENCH_MAP DS4_BENCH_REDUCE DS4_BENCH_SERIAL DS4_SKIP_BANKS
    mode=ane
    case "$key" in *ram*) export DS4_BENCH_RAM=1;; esac
    case "$key" in *metal*) mode=metal;; esac
    case "$key" in *map*) export DS4_BENCH_MAP=1;; esac
    case "$key" in *gpu*) export DS4_BENCH_REDUCE=gpu;; *cpu*) export DS4_BENCH_REDUCE=cpu;; esac
    case "$key" in *skip*) export DS4_SKIP_BANKS=1;; esac
    f=$d/shift-$w-$key
    set -- --mode "$mode" --width "$w" --cycles 24 --output "$f.json"
    if test "$mode" = ane; then set -- "$@" --pipeline --dir "$d/residual"; fi
    python3 experiments/ane/run.py "$@" 2>"$f.log" || { tail -12 "$f.log"; exit 1; }
done

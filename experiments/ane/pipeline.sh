#!/bin/sh
set -eu
d=../ane-ds4
unset DS4_BENCH_SERIAL
for w in 4 8 16; do
  for arm in metal pipeline serial head; do
    mode=ane
    opt=""
    case "$arm" in
      metal) mode=metal ;;
      pipeline) opt=--pipeline ;;
      serial) opt=--pipeline; export DS4_BENCH_SERIAL=1 ;;
    esac
    f="$d/async-$w-$arm"
    python3 experiments/ane/run.py --mode "$mode" $opt --width "$w" --cycles 24 --output "$f.json" 2>"$f.log"
    unset DS4_BENCH_SERIAL
  done
done
python3 experiments/ane/power.py "$d" --pipeline >"$d/async-power.jsonl"

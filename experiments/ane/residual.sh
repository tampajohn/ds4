#!/bin/sh
set -eu
d=../ane-ds4
alt=$d/residual
mkdir -p "$alt"
for f in bench pipeline draft-16.aimodel; do
  ln -shf "../$f" "$alt/"
done
for f in "$d"/bank*.aimodel; do
  ln -shf "../${f##*/}" "$alt/"
done
python3 experiments/ane/predict.py ds4flash.gguf "$alt" core residual
unset DS4_BENCH_SERIAL
for w in 4 8 16; do
  for arm in residual control repeat; do
    f="$d/async-$w-$arm"
    if test "$arm" = control; then
      set -- --mode metal
    else
      set -- --mode ane --pipeline --dir "$alt"
    fi
    python3 experiments/ane/run.py "$@" --width "$w" --cycles 24 --output "$f.json" 2>"$f.log"
  done
done
python3 experiments/ane/power.py "$alt" --pipeline >"$d/async-power-residual.jsonl"
python3 experiments/ane/pipeline_report.py "$d" >"$d/pipeline-results.json"

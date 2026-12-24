#!/bin/sh
set -eu
d=../ane-ds4
for w in 4 8 16; do
  for m in metal:none ane:none ane:corrected; do
    f="$d/body-$w-${m%:*}-${m#*:}"
    python3 experiments/ane/run.py --mode "${m%:*}" --project "${m#*:}" --width "$w" --cycles 24 --output "$f.json" 2>"$f.log"
  done
done
for p in none qkv eh out all ehdiag corrected; do
  python3 experiments/ane/run.py --mode ane --project "$p" --width 4 --cycles 24 --output "$d/p-$p.json" 2>"$d/p-$p.log"
done
python3 experiments/ane/power.py "$d" --project >"$d/body-power.jsonl"
python3 experiments/ane/body_report.py "$d" >"$d/body-results.json"

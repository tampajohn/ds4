#!/bin/sh
set -eu
d=../ane-ds4
p=experiments/ane
w=$1
export DS4_JOB_CONTEXT=$2 DS4_JOB_FILE="$d/jobs.txt"
shift 2
for arm in "$@"; do
    unset DS4_ANE_SEED DS4_DRAFT_MARGIN DS4_BENCH_REDUCE
    mode=ane
    case "$arm" in
        plain*) mode=plain ;;
        metal*) mode=metal ;;
        gate*) export DS4_DRAFT_MARGIN=0.5 DS4_ANE_SEED=1 ;;
        ane*) export DS4_ANE_SEED=1 ;;
        *) exit 2 ;;
    esac
    f=$d/jobs-$DS4_JOB_CONTEXT-$w-$arm
    set -- --mode "$mode" --width "$w" --prompt "$d/repository.txt" --output "$f.json"
    if test "$mode" != plain; then export DS4_BENCH_REDUCE=gpu; fi
    if test "$mode" = ane; then set -- "$@" --pipeline --dir "$d/residual"; fi
    python3 "$p/run.py" "$@" 2>"$f.log" || { tail -8 "$f.log"; exit 1; }
    python3 "$p/repairs.py" "$f.json"
done

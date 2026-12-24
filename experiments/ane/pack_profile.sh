#!/bin/sh
set -eu
d=../ane-ds4
export DS4_PACK_PROFILE=1
unset DS4_PACK_RAW DS4_SPLIT_MOE DS4_QWEN4_NO_DENSE_MM_KSPLIT
for ctx in 8192 32768; do
    f="$d/ops-$ctx"
    for mode in trace plain; do
        unset DS4_METAL_ENCODER_TIMELINE
        if test "$mode" = trace; then
            export DS4_METAL_ENCODER_TIMELINE="$f.log"
            : >"$f.log"
        fi
        "$d/schedule" ds4flash.gguf "$d/repository.txt" "$ctx" >"$f-$mode.jsonl" 2>"$f-$mode.stderr"
    done
done

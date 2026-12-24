#!/bin/sh
set -eu
d=../ane-ds4
a=experiments/ane
unset DS4_PACE_RAM DS4_PACK DS4_ROUTE_MS DS4_DISPATCH DS4_PACK_RAW DS4_SPLIT_MOE DS4_QWEN4_NO_DENSE_MM_KSPLIT
trial(){
    "$d/schedule" ds4flash.gguf ds4.c 8192 >"$d/$1.jsonl" 2>"$d/$1.log"
}
trial stable
DS4_DISPATCH=1 trial resident
DS4_PACK=8 DS4_ROUTE_MS=100 sh "$a/job.sh" 4 8192 aneRoute
DS4_PACK=8 sh "$a/job.sh" 4 8192 aneEight plainEight
DS4_PACK=8 sh "$a/job.sh" 16 8192 plainEight aneEight
DS4_PACK=8 DS4_ROUTE_MS=100 sh "$a/job.sh" 16 8192 aneRoute
DS4_PACK=8 sh "$a/job.sh" 16 8192 metalEight
DS4_PACK=8 sh "$a/job.sh" 4 8192 metalEight

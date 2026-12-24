#!/bin/sh
set -eu
a=experiments/ane
export DS4_FLOW=1 DS4_PACK=8 DS4_AHEAD=1
unset DS4_FLOW_ROLL DS4_FLOW_BULK DS4_PACK_RAW DS4_SPLIT_MOE DS4_QWEN4_NO_DENSE_MM_KSPLIT DS4_ROUTE_MS
run_flow() {
    export DS4_KEEP=$(($1-2))
    case "$2" in
        aneDynamic*) DS4_ROUTE_MS=100 sh "$a/job.sh" "$1" 8192 "$2" ;;
        *) sh "$a/job.sh" "$1" 8192 "$2" ;;
    esac
}
run_flow 4 aneDynamic
run_flow 4 plainFlow
run_flow 4 metalFlow
run_flow 4 aneFlow
run_flow 16 plainFlow
run_flow 16 aneDynamic
run_flow 16 aneFlow
run_flow 16 metalFlow
run_flow 8 metalFlow
run_flow 8 aneFlow
run_flow 8 aneDynamic
run_flow 8 plainFlow

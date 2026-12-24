#!/bin/sh
set -eu
export DS4_PACK=8 DS4_AHEAD=1
unset DS4_PACK_RAW DS4_SPLIT_MOE DS4_QWEN4_NO_DENSE_MM_KSPLIT DS4_ROUTE_MS DS4_FLOW_ROLL DS4_FLOW_BULK DS4_FLOW DS4_LIVE
trial(){
    export DS4_KEEP=$(($1-2))
    case "$2" in
        aneLiveRoute*) DS4_LIVE=1 DS4_ROUTE_MS=100 sh experiments/ane/job.sh "$1" 8192 "$2" ;;
        plainGroup*) DS4_FLOW=1 sh experiments/ane/job.sh "$1" 8192 "$2" ;;
        aneGroup*) DS4_FLOW=1 DS4_ROUTE_MS=100 sh experiments/ane/job.sh "$1" 8192 "$2" ;;
        *) DS4_LIVE=1 sh experiments/ane/job.sh "$1" 8192 "$2" ;;
    esac
}
trial 4 plainLive
trial 4 aneLiveRoute
trial 16 plainGroup
trial 16 plainLive
trial 16 aneLiveRoute
trial 16 aneGroup
trial 16 aneLive
trial 16 metalLive
trial 8 aneLiveRoute
trial 8 plainLive

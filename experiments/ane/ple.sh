#!/bin/sh
set -eu
export DS4_LIVE=1 DS4_PACK=8 DS4_FLOW_BULK=1 DS4_AHEAD=1 DS4_PLE_EXPERIMENT=1
unset DS4_PLE_MATCH DS4_ROUTE_MS DS4_FLOW DS4_FLOW_ROLL DS4_PACK_RAW DS4_SPLIT_MOE DS4_QWEN4_NO_DENSE_MM_KSPLIT
trial() {
    export DS4_KEEP=$(($1-2)) DS4_PLE_LOGITS="../ane-ds4/ple-$1-$2.f32"
    unset DS4_PLE_KIND DS4_PLE_SERIAL
    case "$2" in
        gpu*) ;;
        serial) export DS4_PLE_KIND=pair DS4_PLE_SERIAL=1 ;;
        int4) export DS4_PLE_KIND=int4 ;;
        pair*) export DS4_PLE_KIND=pair ;;
        *) exit 2 ;;
    esac
    echo "width $1 mode $2"
    sh experiments/ane/job.sh "$1" 8192 "plainPLE$2"
}
trial 4 gpu
trial 4 int4
trial 4 pair
trial 16 pair
trial 16 gpu
trial 16 serial
trial 16 int4
trial 8 int4
trial 8 gpu
trial 8 pair
trial 16 gpu2
trial 16 pair2

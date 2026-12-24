#!/bin/sh
set -eu
d=../ane-ds4
export DS4_JOB_CONTEXT=8192 DS4_JOB_FILE="$d/jobs.txt" DS4_PACK=8 DS4_LIVE=1
export DS4_FLOW_BULK=1 DS4_PLE_MATCH=1 DS4_PLE_KIND=pair
unset DS4_ROUTE_MS DS4_PLE_LOGITS DS4_ANE_SEED DS4_PACK_RAW DS4_SPLIT_MOE DS4_QWEN4_NO_DENSE_MM_KSPLIT
python3 experiments/ane/run.py --mode plain --width 8 --prompt "$d/repository.txt" --output "$d/ple-match.json"

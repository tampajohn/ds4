#!/bin/sh
set -eu
export DS4_FLOW=1 DS4_PACK=8 DS4_AHEAD=1 DS4_KEEP=14 DS4_FLOW_BULK=1
unset DS4_FLOW_ROLL DS4_PACK_RAW DS4_SPLIT_MOE DS4_QWEN4_NO_DENSE_MM_KSPLIT DS4_ROUTE_MS
DS4_ROUTE_MS=100 sh experiments/ane/job.sh 16 8192 aneBulk
sh experiments/ane/job.sh 16 8192 plainBulk
DS4_ROUTE_MS=100 DS4_FLOW_ROLL=1 sh experiments/ane/job.sh 16 8192 aneRolling

#!/bin/sh
# Additional host allocation of 38.15 GiB, optional on machines with sufficient RAM.
set -eu
export DS4_BANK_STATS=1
sh experiments/ane/shift.sh 16 gpu3 ramgpu gpu4
python3 experiments/ane/shift_report.py ../ane-ds4 >../ane-ds4/placement-results.json

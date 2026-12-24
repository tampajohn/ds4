#!/bin/sh
set -eu
branch=${1:-gdn}
trial() {
    echo "$1 $2"
    python3 experiments/ane/gdn_run.py "$1" "$2" "$branch"
}
trial match 8192
trial gate 4
trial gpu 4
trial gpu 16
trial gate 16
trial gate 8
trial gpu 8
trial match 32768

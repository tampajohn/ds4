#!/bin/sh
set -eu
export DS4_BANK_STATS=1
sh experiments/ane/shift.sh 4 gpu gpuskip metalgpu
sh experiments/ane/shift.sh 8 metalgpu gpuskip gpu2
sh experiments/ane/shift.sh 16 standard cpu gpu gpuskip metalgpu

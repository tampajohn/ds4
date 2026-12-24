#!/bin/sh
set -eu
d=../ane-ds4
for w in 4 8 16;do
 for pair in plain:248320 metal:32768 ane:32768 auto:248320 metal:248320; do
 mo=${pair%:*}; n=${pair#*:}
 f=$d/${mo}-${w}-$n
 python3 experiments/ane/run.py --width $w --mode "$mo" --rows "$n" --cycles 24 --output "$f.json" 2>"$f.log"
 done
done
set -e
d=../ane-ds4
for r in 1 2; do
 modes="ane metal"
 if [ $r -eq 2 ]; then modes="metal ane"; fi
 for w in 4 8 16;do
 for mo in $modes;do
 f=$d/${mo}-${w}-32768-r$r
 python3 experiments/ane/run.py --groups 2 --width "$w" --mode "$mo" --rows 32768 --cycles 24 --output "$f.json" 2>"$f.log"
 done
 done
done
set -e
d=../ane-ds4
for w in 8 16;do
 for mo in plain auto profile ane;do
 n=248320
 if test "$mo" = ane;then n=32768;fi
 f=$d/${mo}-unsplit-${w}
 python3 experiments/ane/run.py --groups 1 --width $w --mode "$mo" --rows "$n" --cycles 24 --output "$f.json" 2>"$f.log"
 done
done
set -eu
d=../ane-ds4
head -c 4000 ds4.c >$d/prompt
for mode in plain mtp;do
 opt=""
 if test "$mode" = mtp;then opt="--mtp --mtp-timing";fi
 ./ds4 -m ds4flash.gguf --ctx 4096 --nothink $opt --temp 0 --presence-penalty 0 -n 96 --raw-prompt --prompt-file $d/prompt >$d/$mode.txt 2>$d/$mode.log
 tail -4 $d/$mode.log
done
for mode in default disabled; do
 if test "$mode" = disabled;then export DS4_QWEN4_NO_PLE_PREFETCH=1 DS4_QWEN4_NO_PLE_OVERLAP=1;fi
 DS4_QWEN4_PLE_PREFETCH_TRACE=1 $d/cache ds4flash.gguf ds4.c 8192 2>$d/cache-$mode.log |tee $d/cache-$mode.json
done
cmp "$d/plain.txt" "$d/mtp.txt"
unset DS4_QWEN4_NO_PLE_PREFETCH DS4_QWEN4_NO_PLE_OVERLAP
for c in 8 16 32; do
 "$d/mixed" ds4flash.gguf ds4.c "$c" >"$d/mixed-$c.jsonl"
done

#!/usr/bin/env bash
# run58_hold.sh <HOLD> <tag> [extra flags e.g. --fbw] - the 58-test protocol (dance clip x7 + 21 familiar + 30 dances) for the MW student in
# ProtoMotions' evaluator at a 250 Hz tick, one decision every HOLD ticks (5 = 50 Hz baseline in the same harness, 7 = 35.7 Hz).
# PAR jobs at a time (default 3), one core each starting at BASE (default 6). Logs + summary in results/58/<tag>/.
HERE=$(cd "$(dirname "$0")" && pwd); H=$1; TAG=$2; X=${@:3}; L=$HERE/results/58/$TAG; mkdir -p $L
LIB=${LIB:-$G1_LIB}
{ for s in "0 0" "0.1 0" "0.1 1" "0.1 2" "0.2 0" "0.2 1" "0.2 2"; do set -- $s; echo "dance $1 $2 $L/dance_n$1_s$2.log"; done
  echo "$LIB/lib_proto_eval_familiar.pt 0 0 $L/familiar21.log"; echo "$LIB/lib_proto_eval_dance.pt 0 0 $L/dance30.log"; } > $L/jobs.txt
export HERE H X BASE
# one core per concurrent slot: xargs gives each running job a slot number (--process-slot-var)
xargs -P ${PAR:-3} --process-slot-var=SLOT -L 1 bash -c '[ -f "$4.done" ] || { HOLD=$H CORES=$((${BASE:-6} + SLOT)) "$HERE/run_hold.sh" $1 $2 $3 $4 $X && grep -q success_rate $4 && touch $4.done; }' _ < <(sort -k1,1r $L/jobs.txt)
cnt() { grep -E "success_rate" $1 | tail -1 | awk '{print $2}'; }
d=0; for f in $L/dance_n*.log; do [ "$(cnt $f)" = "1.000000" ] && d=$((d+1)); done
f=$(python3 -c "print(round($(cnt $L/familiar21.log)*21))"); g=$(python3 -c "print(round($(cnt $L/dance30.log)*30))")
echo "$TAG (HOLD $H $X): dance clip $d/7, familiar $f/21, generated dances $g/30, TOTAL $((d+f+g))/58" | tee $L/summary.txt

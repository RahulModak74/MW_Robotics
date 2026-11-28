#!/usr/bin/env bash
# run58.sh <ABSOLUTE policy.pt> <tag> - the 58-test protocol (as MW_Robotics run_fbw_D.sh) on ProtoMotions' evaluator:
#   dance clip x7 (noise 0 seed 0; noise 0.1/0.2 x seeds 0-2) + 21 familiar (lib) + 30 generated dances (lib), noise 0.
# Prints per-part counts and the total X/58; logs in results/pm/58/<tag>/.
HERE=$(cd "$(dirname "$0")" && pwd); P=$1; TAG=$2; L=$HERE/../results/pm/58/$TAG; mkdir -p $L
LIB=${G1_LIB:-$HOME/g1_kimodo_data/m500}
cnt() { grep -E "success_rate" $1 | tail -1 | awk '{print $2}'; }
d=0
for spec in "0 0" "0.1 0" "0.1 1" "0.1 2" "0.2 0" "0.2 1" "0.2 2"; do set -- $spec
  "$HERE/run_calc.sh" "$P" dance $1 $2 $L/dance_n$1_s$2.log; r=$(cnt $L/dance_n$1_s$2.log); echo "dance n$1 s$2: $r"
  [ "$r" = "1.000000" ] && d=$((d+1)); done
"$HERE/run_calc.sh" "$P" $LIB/lib_proto_eval_familiar.pt 0 0 $L/familiar21.log; f=$(python3 -c "print(round($(cnt $L/familiar21.log)*21))")
"$HERE/run_calc.sh" "$P" $LIB/lib_proto_eval_dance.pt 0 0 $L/dance30.log; g=$(python3 -c "print(round($(cnt $L/dance30.log)*30))")
echo "$TAG: dance clip $d/7, familiar $f/21, generated dances $g/30, TOTAL $((d+f+g))/58" | tee $L/summary.txt

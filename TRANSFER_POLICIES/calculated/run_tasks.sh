#!/usr/bin/env bash
# run_tasks.sh <ABSOLUTE policy.pt> <tag> - every library motion + named clip individually through ProtoMotions' evaluator;
# optional 3rd arg: only motions of that category (dance|gesture|everyday|exercise|locomotion);
# writes results/pm/tasks/<tag>/per_motion.tsv (id, category, prompt, success) for per-task scoring (task_report.py).
HERE=$(cd "$(dirname "$0")" && pwd); P=$1; TAG=$2; L=$HERE/../results/pm/tasks/$TAG; mkdir -p $L; OUT=$L/per_motion.tsv; : > $OUT
python3 - "$HERE/../results/motion_catalog.json" > $L/jobs.txt <<'PY'
import json, sys
import os
G = os.environ.get("G1_LIB", os.path.expanduser("~/g1_kimodo_data/m500"))
for lib, i, f, mid, cat, txt in json.load(open(sys.argv[1])): f = f.replace("$G1_LIB", G); print(f"{mid}\t{cat}\t{f}\t{txt}")
for n, txt in (("wave","wave"),("high5","high five"),("dance","dance clip"),("walk","walk"),("jumpjack","jumping jacks")):
    print(f"clip_{n}\t{'locomotion' if n=='walk' else ('dance' if n=='dance' else ('exercise' if n=='jumpjack' else 'gesture'))}\t{n}\t{txt}")
PY
while IFS=$'\t' read -r mid cat f txt; do
  "$HERE/run_calc.sh" "$P" "$f" 0 0 $L/$mid.log
  r=$(grep -E "success_rate" $L/$mid.log | tail -1 | awk '{print $2}')
  printf "%s\t%s\t%s\t%s\n" "$mid" "$cat" "$txt" "$r" >> $OUT; echo "$mid $cat $r"
done < <( [ -n "$3" ] && awk -F'\t' -v c="$3" '$2==c' $L/jobs.txt || cat $L/jobs.txt )

#!/usr/bin/env bash
# fbw_phase3.sh - FLY_BY_WIRE_2.md sections 2-4, adapted to the real fbw.py (see FBW_REVIEW_AND_PLAN.md section 6).
#   env   : envelope ablation on the 7 dance runs, pilot r7c_mwv3ctl_s100. A (= phase 2, fall-only) already exists in eval_prob/fbw7.
#   pick  : best config = most dance successes; tie -> fewer interventions; A wins remaining ties (simplest).
#   pilots: best config on the m500 pilots (MW v2 r5, MLP r0, Gaussian r3): 7 dance runs + 21 familiar + 30 Kimodo dances each.
#           Their student-alone rows already exist in eval_prob/m500 (same protocol). No student is retrained.
#   r7clib: best config on r7c's 21 + 30 held-out motions too -> the 58-test total vs phase 2's 47/58.
#   agg   : summaries. One heavy job at a time, resumable (.done files).      ./fbw_phase3.sh [env|pick|pilots|agg|all]
source "$(dirname "$0")/common.sh"
O=$R/eval_prob/fbw_p3; mkdir -p $O; ST=$R/protomotions_g1_distillation/students; E=$R/g1_kimodo_data/m500
BASE="FBW_H=20 FBW_N=64 FBW_S=4 FBW_SIG_LEG=0.25 FBW_SIG_WAIST=0.2 FBW_SIG_ARM=0.35 FBW_ITERS=1 FBW_Z_MIN=0.6"
# envelope: CP within 5 cm of the support (segment between grounded feet), torso tilt within 50 deg (up >= cos 50 = 0.643).
# "on" = weight 50 and quiet 1.0 (intervene when the pilot's plan breaks a law by ~3 cm / ~8 deg sustained, or falls).
# height and spin terms off in B-F so that only the named laws act (in A they were present but could not reach quiet = 200).
ENV="FBW_CP_TOL=0.05 FBW_UP_MIN=0.643 FBW_W_Z=0 FBW_W_SPIN=0 FBW_QUIET=1.0"
declare -A CFG=(
  [A]="FBW_CP_TOL=0.8 FBW_UP_MIN=0.93 FBW_QUIET=200"                         # phase 2, fall-only in practice (reference)
  [B]="$ENV FBW_W_CP=0  FBW_W_UP=50 FBW_FALL=1"                              # fall + upright
  [C]="$ENV FBW_W_CP=50 FBW_W_UP=0  FBW_FALL=1"                              # fall + capture point
  [D]="$ENV FBW_W_CP=50 FBW_W_UP=50 FBW_FALL=1"                              # fall + full envelope (the MW claim)
  [E]="$ENV FBW_W_CP=50 FBW_W_UP=50 FBW_FALL=0"                              # envelope alone, no fall term
  [F]="FBW_CP_TOL=0.03 FBW_UP_MIN=0.766 FBW_W_Z=0 FBW_W_SPIN=0 FBW_QUIET=1.0 FBW_W_CP=50 FBW_W_UP=50 FBW_FALL=1"   # tighter (only if D > A)
  [G]="FBW_CP_TOL=0.8 FBW_UP_MIN=0.93 FBW_QUIET=200 FBW_ITERS=3 FBW_N=128"   # A + stronger correction search (section 1: F-group falls were all foreseen)
)
dance_jobs() {  # $1 config, $2 pilot tag, $3 student .pt
  echo "fbw$1_$2__dance__n0__s0 $3 dance 0 0"
  for nz in 0.1 0.2; do for es in 0 1 2; do echo "fbw$1_$2__dance__n${nz}__s${es} $3 dance $nz $es"; done; done
}
run_cfg() {     # $1 config, $2 jobs file
  echo "[$(date +%T)] config $1: ${CFG[$1]}"
  env $BASE ${CFG[$1]} OUT=$O $R/protomotions_g1_distillation/scripts/run_eval_prob.sh $2 1
}
score() {       # dance successes / 7 and mean interventions for config $1 on r7c
  python3 - "$1" "$O" "$R/eval_prob/fbw7" <<'PY'
import sys, glob, re, numpy as np
c, O, A = sys.argv[1:]
logs = sorted(glob.glob(f"{A}/fbw_r7c__dance__*.log")) if c == "A" else sorted(glob.glob(f"{O}/fbw{c}_r7c__dance__*.log"))
ok = sum(1 for l in logs if re.search(r"eval/success_rate: 1\.0", open(l, errors="ignore").read()))
it = [np.load(l[:-4] + "_fbw.npz")["inter"].mean() for l in logs if glob.glob(l[:-4] + "_fbw.npz")]
print(c, ok, len(logs), round(float(np.mean(it)) if it else float("nan"), 4))
PY
}
env_stage() {   # priority order: headline (D) and search (G) before the single laws (B, C) and E
  for c in B D G C E; do J=$O/jobs_$c.txt; dance_jobs $c r7c $ST/r7c_mwv3ctl_s100.pt > $J; run_cfg $c $J; score $c; done
  read -r _ d _ _ <<< "$(score D)"; read -r _ a _ _ <<< "$(score A)"
  if [ "$d" -gt "$a" ]; then J=$O/jobs_F.txt; dance_jobs F r7c $ST/r7c_mwv3ctl_s100.pt > $J; run_cfg F $J; score F; fi
}
pick() {
  for c in A B C D E F G; do score $c; done | awk '$3 == 7' | sort -k2,2nr -k4,4n | tee $O/ranking.txt | head -1 | awk '{print $1}' > $O/best.txt
  # A wins ties on successes (simplest config)
  best=$(cat $O/best.txt); top=$(awk 'NR==1{print $2}' $O/ranking.txt); aok=$(awk '$1=="A"{print $2}' $O/ranking.txt)
  [ "$aok" = "$top" ] && echo A > $O/best.txt
  echo "[$(date +%T)] ranking (config successes/7 runs mean-interventions):"; cat $O/ranking.txt; echo "best: $(cat $O/best.txt)"
}
r7clib() {      # the best config on r7c's own 21 familiar + 30 Kimodo dances -> the full 58-test count for r7c (A's exist in fbw7)
  c=$(cat $O/best.txt); [ "$c" = A ] && { echo "best is A: r7c libraries already in eval_prob/fbw7"; return; }
  J=$O/jobs_r7clib.txt; : > $J
  for k in familiar dance; do echo "fbw${c}_r7c__heldout_k${k}__n0__s0 $ST/r7c_mwv3ctl_s100.pt $E/lib_proto_eval_$k.pt 0 0" >> $J; done
  run_cfg $c $J
  python3 - "$O" "$c" <<'PY'
import sys, glob, re
O, c = sys.argv[1:]
ok = n = 0
for l in sorted(glob.glob(f"{O}/fbw{c}_r7c__*.log")):
    t = open(l, errors="ignore").read(); m = re.search(r"eval/success_rate: ([\d.]+)", t)
    if not m: continue
    k = 21 if "kfamiliar" in l else 30 if "kdance" in l else 1
    ok += round(float(m.group(1)) * k); n += k
print(f"r7c + FBW config {c}: {ok}/{n} (phase 2, config A: 47/58)")
PY
}
pilots() {
  c=$(cat $O/best.txt)
  for p in "r5mwll r5_mwll_m500" "r0mlp r0_mlp_m500" "r3gll r3_gll_m500"; do
    set -- $p; J=$O/jobs_pilot_$1.txt; dance_jobs $c $1 $ST/$2.pt > $J
    for k in familiar dance; do echo "fbw${c}_$1__heldout_k${k}__n0__s0 $ST/$2.pt $E/lib_proto_eval_$k.pt 0 0" >> $J; done
    run_cfg $c $J
  done
}
agg() {
  cd $R/g1_mw_validator
  python3 aggregate_retry.py --eval $R/eval_prob/s100_r7c_only,$R/eval_prob/fbw7,$O --data $R/data_pm --train_motions walk,wave,high5,jumpjack,m500 \
     --out results/retry/SUMMARY_fbw_phase3.md > /dev/null && echo "summary -> g1_mw_validator/results/retry/SUMMARY_fbw_phase3.md"
  c=$(cat $O/best.txt 2>/dev/null)
  [ -n "$c" ] && [ "$c" != A ] && python3 fbw_tracking.py --alone $R/eval_prob/s100 --alone_arm r7c_mwv3ctl-s100 --fbw $O --fbw_arm fbw${c}_r7c \
       --out results/retry/SUMMARY_fbw_tracking_r7c_$c.md > /dev/null && echo "tracking -> results/retry/SUMMARY_fbw_tracking_r7c_$c.md"
  for p in "r5mwll r5_mwll-m500" "r0mlp r0_mlp-m500" "r3gll r3_gll-m500"; do set -- $p
    [ -n "$c" ] && ls $O/fbw${c}_$1__*.log >/dev/null 2>&1 || continue
    python3 fbw_tracking.py --alone $R/eval_prob/m500 --alone_arm $2 --fbw $O --fbw_arm fbw${c}_$1 \
       --out results/retry/SUMMARY_fbw_tracking_$1.md > /dev/null && echo "tracking -> results/retry/SUMMARY_fbw_tracking_$1.md"
  done
}
case ${1:-all} in
  env) env_stage ;; pick) pick ;; r7clib) r7clib ;; pilots) pilots ;; agg) agg ;;
  all) env_stage; pick; r7clib; pilots; agg; echo "[$(date +%T)] FBW PHASE 3 DONE" ;;
esac

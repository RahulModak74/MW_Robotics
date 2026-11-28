#!/usr/bin/env bash
# fbw2_run.sh - MW-gated fly-by-wire (ours/fbw_2.py) on r7c, the same 58 tests as config D (fbw_phase3.sh / fbw_D_full.sh).
# Search settings = config D exactly; the only new variable is the MW gate (FBW2_SIG/THR/LATCH).
# One job at a time, nice 10, FBW_THREADS=4 (shared laptop; agreed with the teacherless G1 agent). Resumable (.done files).
#   ./fbw2_run.sh [dance|heldout|all|score]       output: $RUNS/fbw2${FBW2_TAG}/
source "$(dirname "$0")/common.sh"
O=$RUNS/fbw2${FBW2_TAG}; mkdir -p $O; ST=$STUDENTS/r7c_mwv3ctl_s100.pt; E=$G1_LIB
export FBW_H=20 FBW_N=64 FBW_S=4 FBW_SIG_LEG=0.25 FBW_SIG_WAIST=0.2 FBW_SIG_ARM=0.35 FBW_ITERS=1 FBW_Z_MIN=0.6 \
       FBW_CP_TOL=0.05 FBW_UP_MIN=0.643 FBW_W_Z=0 FBW_W_SPIN=0 FBW_QUIET=1.0 FBW_W_CP=50 FBW_W_UP=50 FBW_FALL=1 FBW_THREADS=${FBW_THREADS:-4}
run_one() {     # tag motion noise seed
  tag=$1; m=$2; nz=$3; sd=$4
  [ -f "$O/$tag.done" ] && return
  case "$m" in /*|*.pt) mf=$m ;; *) mf=data/g1-kimodo-generated/proto/output_${m}.motion ;; esac
  echo "[$(date +%T)] $tag"
  (cd "$PM" && FBW_LA_NOISE=$nz FBW_SEED=$sd nice -n 10 "$PY" "$OURS/pm_eval_fbw2.py" --student $ST --fbw2 --fbw2-out $O/${tag}_fbw2.npz \
     --act-noise $nz --seed $sd --simulator mujoco --headless --num-envs 1 --full-eval --checkpoint $CK --motion-file "$mf" > "$O/$tag.log" 2>&1) \
     && touch "$O/$tag.done"
  grep -h "success_rate\|\[fbw2\] steps" "$O/$tag.log"
}
dance()   { run_one fbw2_r7c__dance__n0__s0 dance 0 0
            for nz in 0.1 0.2; do for es in 0 1 2; do run_one fbw2_r7c__dance__n${nz}__s${es} dance $nz $es; done; done; }
heldout() { for k in familiar dance; do run_one fbw2_r7c__heldout_k${k}__n0__s0 $E/lib_proto_eval_$k.pt 0 0; done; }
score() {
  "$PY" - "$O" <<'PY'
import sys, glob, re, numpy as np
O = sys.argv[1]; ok = n = 0; G = []; T = []; P = []
for l in sorted(glob.glob(f"{O}/*.log")):
    t = open(l, errors="ignore").read(); m = re.search(r"eval/success_rate: ([\d.]+)", t)
    if not m: continue
    k = 21 if "kfamiliar" in l else 30 if "kdance" in l else 1
    s = round(float(m.group(1)) * k); ok += s; n += k
    z = np.load(l[:-4] + "_fbw2.npz"); G.append(z["gate"]); T.append(z["t_fbw"]); P.append(z["t_pilot"])
    print(f"{l.split('/')[-1][:-4]:45s} {s}/{k}  gate open {z['gate'].mean():.3f}  interventions {z['inter'].mean():.3f}  "
          f"t_fbw median {np.median(z['t_fbw'])*1e3:.2f} ms mean {z['t_fbw'].mean()*1e3:.0f} ms")
if n:
    G, T, P = map(np.concatenate, (G, T, P)); tot = T + P
    print(f"\nr7c + FBW_2 (MW-gated D): {ok}/{n}   (alone 40/58, D 58/58)")
    print(f"steps {len(G)}; gate open {G.mean():.3f}; per-step decision time (student + gate + FBW): median {np.median(tot)*1e3:.2f} ms, "
          f"mean {tot.mean()*1e3:.0f} ms, p90 {np.percentile(tot,90)*1e3:.0f} ms, p99 {np.percentile(tot,99)*1e3:.0f} ms; "
          f"steps within 20 ms: {(tot <= 0.02).mean():.3f}; gated steps mean {T[G].mean()*1e3:.0f} ms")
PY
}
[ "${FBW2_NO_MAIN}" = 1 ] && return 0
case ${1:-all} in
  dance) dance; score ;; heldout) heldout; score ;; score) score ;;
  all) dance; heldout; score; echo "[$(date +%T)] FBW2 DONE" ;;
esac

#!/usr/bin/env bash
# video_jobs.sh - record the half-size robot runs for the video: 4 familiar motions (the ones MW_Robotics' FBW video uses), each
# student alone and student + FBW_2, at the small robot's 50 Hz loop (HOLD 7). Waits for the FBW_2 58-test (one heavy job set at a time).
HERE=$(cd "$(dirname "$0")" && pwd); source $HERE/../../env.sh; RH=$HERE/../../hold_harness/run_hold.sh
O=${VIDEO_DIR:-$HERE/../results/video}; mkdir -p $O; P=$G1_LIB/proto_eval_familiar
F2="HOOK=pm_eval_fbw2 FBW2_SIG=epi FBW2_THR=0.0136 FBW2_RELEASE=1 FBW2_LATCH=7 FBW2_CALM=7 FBW_THREADS=1 FBW_H=14 FBW_N=64 FBW_S=4 FBW_SIG_LEG=0.25 FBW_SIG_WAIST=0.2 FBW_SIG_ARM=0.35 FBW_ITERS=1 FBW_Z_MIN=0.6 FBW_CP_TOL=0.05 FBW_UP_MIN=0.643 FBW_W_Z=0 FBW_W_SPIN=0 FBW_QUIET=1.0 FBW_W_CP=50 FBW_W_UP=50 FBW_FALL=1"
[ "$1" = nowait ] || until [ -f $RUNS/58/h7_35hz_fbw2/summary.txt ]; do sleep 60; done
{ for m in locomotion_010_00 exercise_020_00 locomotion_050_00 exercise_060_00; do
    echo "alone $m"; echo "fbw2 $m"; done; } | \
xargs -P ${PAR:-3} --process-slot-var=SLOT -L 1 bash -c '
  arm=$1; m=$2; [ -f '$O'/${m}_$arm.done ] && exit 0
  if [ $arm = fbw2 ]; then env '"$F2"' HOLD=7 CORES=$(('${BASE:-6}'+SLOT)) '$RH' '$P'/$m.motion 0 0 '$O'/${m}_$arm.log --fbw2 --qpos-out '$O'/${m}_${arm}_qpos.npz
  else HOLD=7 CORES=$(('${BASE:-6}'+SLOT)) '$RH' '$P'/$m.motion 0 0 '$O'/${m}_$arm.log --qpos-out '$O'/${m}_${arm}_qpos.npz; fi
  grep -q "\[qpos\]" '$O'/${m}_$arm.log && touch '$O'/${m}_$arm.done; echo "$m $arm: $(grep success_rate '$O'/${m}_$arm.log | tail -1) $(grep "\[qpos\]\|\[fbw2\] decisions" '$O'/${m}_$arm.log)"' _
echo VIDEO RUNS DONE

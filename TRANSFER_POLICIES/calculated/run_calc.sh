#!/usr/bin/env bash
# run_calc.sh <policy.pt> <motion: name | path.pt> [noise] [seed] [logfile]   - ProtoMotions' evaluator on a calculated policy (CPU, 1 env)
HERE=$(cd "$(dirname "$0")" && pwd); PM=${PM_ROOT:-$HOME/ProtoMotions}; PY=${PM_PY:-python3}
export PYTHONPATH="$PM:$HERE" TORCHDYNAMO_DISABLE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
CK=data/pretrained_models/motion_tracker/g1-bones-deploy/inference_last.ckpt
case "$2" in /*|*.pt) mf=$2 ;; *) mf=data/g1-kimodo-generated/proto/output_$2.motion ;; esac
cd "$PM" && taskset -c ${CORES:-6,7,8} "$PY" "$HERE/pm_eval_calc.py" --policy "$1" ${DBG:+--dbg $DBG} ${QPOS:+--qpos-out $QPOS} --act-noise ${3:-0} --seed ${4:-0} --simulator mujoco --headless --num-envs 1 --full-eval --checkpoint $CK --motion-file "$mf" > "${5:-/dev/stdout}" 2>&1

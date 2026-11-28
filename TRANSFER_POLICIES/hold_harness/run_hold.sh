#!/usr/bin/env bash
# run_hold.sh <motion: name | lib .pt> <noise> <seed> <log> [extra pm_eval_student flags, e.g. --fbw]
#   env HOLD (ticks per decision, 5 = 50 Hz), TICK_HZ (250), CORES (6,7,8). The MW student r7c_mwv3ctl_s100 in ProtoMotions' evaluator.
HERE=$(cd "$(dirname "$0")" && pwd); source $HERE/../env.sh
TK=${TICK_HZ:-250}; F=$((TK/50)); ST=$STUDENTS/r7c_mwv3ctl_s100.pt
export PYTHONPATH="$PYTHONPATH:$HERE"
case "$1" in /*|*.pt) mf=$1 ;; *) mf=data/g1-kimodo-generated/proto/output_$1.motion ;; esac
case " ${@:5} " in *" --fbw"*) export FBW_LA_NOISE=$2 FBW_SEED=$3 ;; esac
cd "$PM" && taskset -c ${CORES:-6,7,8} "$PY" "$HERE/pm_eval_hold.py" --student $ST ${@:5} --act-noise $2 --seed $3 --simulator mujoco --headless \
  --num-envs 1 --full-eval --checkpoint $CK --motion-file "$mf" \
  --overrides robot.simulation_params.isaacgym.fps=$((TK*2)) robot.simulation_params.isaaclab.fps=$((TK*4)) robot.simulation_params.newton.fps=$((TK*4)) simulator.sim.fps=1000 robot.control_hz=$TK agent.evaluator.max_eval_steps=$((600*F)) env.max_episode_length=$((1000*F)) "env.control_components.mimic.future_steps=[$F,$((2*F)),$((4*F)),$((8*F))]" > "$4" 2>&1

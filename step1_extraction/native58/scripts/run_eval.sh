#!/usr/bin/env bash
# usage: run_eval.sh <action-noise>   - evaluates teacher + 3 students on 5 motions (ProtoMotions' own evaluator, MuJoCo CPU)
cd /c/Users/ADMIN/Downloads/protomotions_probe/ProtoMotions
export PYTHONPATH="C:/Users/ADMIN/Downloads/protomotions_probe/ProtoMotions;C:/Users/ADMIN/Downloads/protomotions_probe/ours" TORCHDYNAMO_DISABLE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
NZ=${1:-0}
CK=data/pretrained_models/motion_tracker/g1-bones-deploy/inference_last.ckpt
jobs=()
for pol in teacher mlp bundle bundle_laws; do for m in walk wave high5 jumpjack dance; do jobs+=("$pol $m"); done; done
run_one() {
  pol=$1; m=$2; out=../eval_pm/${pol}_${m}_n${NZ}.log
  extra=""; [ "$pol" != "teacher" ] && extra="--student ../students/${pol}.pt"
  ../venv_pm/Scripts/python.exe ../ours/pm_eval_student.py $extra --act-noise $NZ --simulator mujoco --headless --num-envs 1 --full-eval \
      --checkpoint data/pretrained_models/motion_tracker/g1-bones-deploy/inference_last.ckpt \
      --motion-file data/g1-kimodo-generated/proto/output_${m}.motion > $out 2>&1
}
export -f run_one; export NZ
printf '%s\n' "${jobs[@]}" | xargs -P 6 -L 1 bash -c 'run_one $0 $1'
echo DONE_$NZ > ../eval_pm/done_$NZ.txt

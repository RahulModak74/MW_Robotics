#!/usr/bin/env bash
# setup_workspace.sh <workspace dir>
# The scripts and bench code expect this layout under one root $R:
#   $R/cpp/                                  native kernel + fbw_fast.py        (from native58/cpp)
#   $R/protomotions_g1_distillation/ours     our python                          (from native58/ours)
#   $R/protomotions_g1_distillation/scripts  runners                             (from native58/scripts)
#   $R/protomotions_g1_distillation/students r7c_mwv3ctl_s100.pt                 (YOU supply)
#   $R/g1_kimodo_data/m500/lib_proto_eval_{familiar,dance}.pt                    (YOU supply)
#   $R/third_party/ProtoMotions              ProtoMotions checkout               (YOU supply)
#   $R/venv_pm                               python venv with ProtoMotions deps, mujoco, pybind11, torch
set -e
W=${1:?usage: setup_workspace.sh <workspace dir>}; H=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$W/protomotions_g1_distillation/students" "$W/g1_kimodo_data/m500" "$W/third_party" "$W/eval_prob"
ln -sfn "$H/cpp" "$W/cpp"
ln -sfn "$H/ours" "$W/protomotions_g1_distillation/ours"
ln -sfn "$H/scripts" "$W/protomotions_g1_distillation/scripts"
echo "workspace skeleton at $W. Still to provide:"
for f in protomotions_g1_distillation/students/r7c_mwv3ctl_s100.pt g1_kimodo_data/m500/lib_proto_eval_familiar.pt \
         g1_kimodo_data/m500/lib_proto_eval_dance.pt third_party/ProtoMotions venv_pm; do
  [ -e "$W/$f" ] && echo "  ok       $f" || echo "  MISSING  $f"; done

# sourced by run_collect.sh / run_eval.sh: portable paths for Linux and Windows Git Bash (override R or PY if needed)
R=${R:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
if [ -z "$PY" ]; then
  if [ -x "$R/venv_pm/Scripts/python.exe" ]; then PY=$R/venv_pm/Scripts/python.exe; else PY=$R/venv_pm/bin/python; fi
fi
case "$OSTYPE" in msys*|cygwin*|win*) SEP=";"; RP=$(cygpath -m "$R") ;; *) SEP=":"; RP=$R ;; esac
PM=$R/third_party/ProtoMotions
OURS=$R/protomotions_g1_distillation/ours
export PYTHONPATH="$RP/third_party/ProtoMotions${SEP}$RP/protomotions_g1_distillation/ours" TORCHDYNAMO_DISABLE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
CK=data/pretrained_models/motion_tracker/g1-bones-deploy/inference_last.ckpt

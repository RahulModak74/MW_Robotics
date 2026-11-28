# env.sh - one place for every path TRANSFER_POLICIES needs. Source it, or set the variables before running any script.
#   PM_ROOT     your NVIDIA ProtoMotions clone (with the public g1-bones-deploy tracker)      default ~/ProtoMotions
#   PM_PY       the Python that has ProtoMotions installed                                   default python3
#   G1_LIB      Kimodo-G1 motion libraries (lib_proto_eval_*.pt, motions.txt)                default ~/g1_kimodo_data/m500
#   DATA_PM     teacher recordings from distill/pm_collect.py                                default ~/data_pm
#   STUDENTS    trained student checkpoints (*.pt, built locally)                            default TRANSFER_POLICIES/students
#   RUNS        where evaluator logs and summaries are written                              default TRANSFER_POLICIES/runs
TP=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PM=${PM_ROOT:-$HOME/ProtoMotions}; export PM_ROOT=$PM
PY=${PM_PY:-python3}
G1_LIB=${G1_LIB:-$HOME/g1_kimodo_data/m500}
DATA_PM=${DATA_PM:-$HOME/data_pm}
STUDENTS=${STUDENTS:-$TP/students}
RUNS=${RUNS:-$TP/runs}
R=$TP; OURS=$TP/fbw
case "$OSTYPE" in msys*|cygwin*|win*) SEP=";" ;; *) SEP=":" ;; esac
export PYTHONPATH="$PM${SEP}$OURS${SEP}$TP/distill" TORCHDYNAMO_DISABLE=1 G1_LIB DATA_PM STUDENTS RUNS
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
CK=data/pretrained_models/motion_tracker/g1-bones-deploy/inference_last.ckpt

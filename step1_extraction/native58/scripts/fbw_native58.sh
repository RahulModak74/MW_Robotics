#!/usr/bin/env bash
# config D, r7c, 58 tests (7 dance + 21 familiar + 30 dance held-out), native C++ filter
R=${R:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}   # the reproduction workspace (see setup_workspace.sh)
export FBW_NATIVE=1 FBW_NATIVE_RNG=0 FBW_THREADS=4
source $R/protomotions_g1_distillation/scripts/fbw_phase3.sh none
O=$R/eval_prob/fbw_native58; mkdir -p $O
J=$O/jobs.txt; dance_jobs Dn r7c $ST/r7c_mwv3ctl_s100.pt > $J
for k in familiar dance; do echo "fbwDn_r7c__heldout_k${k}__n0__s0 $ST/r7c_mwv3ctl_s100.pt $E/lib_proto_eval_$k.pt 0 0" >> $J; done
CFG[Dn]="${CFG[D]}"
run_cfg Dn $J
echo "[$(date +%T)] NATIVE 58 DONE"

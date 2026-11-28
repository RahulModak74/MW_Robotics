#!/usr/bin/env bash
# fbw_D_full.sh - complete testing of config D (full envelope: fall + upright + capture point) on pilot r7c:
#   1. the remaining dance run(s) of the 7-run protocol (resumable; finished runs are skipped)
#   2. r7c + D on the 21 unseen familiar + 30 unseen Kimodo dances (the held-out no-regression gate, vs A's 47/58)
# Uses the functions and settings of fbw_phase3.sh unchanged. One heavy job at a time.
source "$(dirname "$0")/fbw_phase3.sh" none
J=$O/jobs_D.txt; dance_jobs D r7c $ST/r7c_mwv3ctl_s100.pt > $J; run_cfg D $J; score D
J=$O/jobs_r7clib_D.txt; : > $J
for k in familiar dance; do echo "fbwD_r7c__heldout_k${k}__n0__s0 $ST/r7c_mwv3ctl_s100.pt $E/lib_proto_eval_$k.pt 0 0" >> $J; done
run_cfg D $J
echo "[$(date +%T)] FBW D FULL DONE"

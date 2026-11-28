#!/usr/bin/env bash
# fbw2_followthru.sh - FBW_2 with follow-through release (FBW2_RELEASE=1: once MW warns, the flight computer keeps control until the
# robot is stable again), on the same 58 tests. Output: eval_prob/fbw2_followthru/. Runs P jobs at once (default 2 x 4 threads),
# pinned to CPUS (default 0-7; CPUs 8-11 are left to the other agent). Resumable.
cd "$(dirname "$0")"
export FBW2_TAG=_followthru FBW2_RELEASE=1 FBW_THREADS=${FBW_THREADS:-4} FBW2_NO_MAIN=1
P=${P:-2}; CPUS=${CPUS:-0-7}
E=$G1_LIB
{
  echo "fbw2_r7c__heldout_kdance__n0__s0 $E/lib_proto_eval_dance.pt 0 0"
  echo "fbw2_r7c__heldout_kfamiliar__n0__s0 $E/lib_proto_eval_familiar.pt 0 0"
  for nz in 0.2 0.1; do for es in 0 1 2; do echo "fbw2_r7c__dance__n${nz}__s${es} dance $nz $es"; done; done
  echo "fbw2_r7c__dance__n0__s0 dance 0 0"
} | taskset -c $CPUS xargs -P $P -L 1 bash -c 'source ./fbw2_run.sh; run_one "$@"' _
bash -c 'source ./fbw2_run.sh; score'

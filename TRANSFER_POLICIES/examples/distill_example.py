#!/usr/bin/env python3
"""distill_example.py - worked example of what distillation produced: student vs teacher on recorded teacher data.

    python3 distill_example.py ../student_g1.npz <pm_collect npz: X (N,349), A (N,29), sigma (N,)> [more npz ...]
For one recorded state it prints the observation blocks, the student's and teacher's raw actions and joint targets for 6 joints;
then, per file, the target-angle error (rad) of the student against the teacher on all clean (sigma = 0) steps.
"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
from npz_policy import NpzPolicy, JOINTS

pol = NpzPolicy(sys.argv[1])
for i, f in enumerate(sys.argv[2:]):
    D = np.load(f); X, A, sg = D["X"], D["A"], D["sigma"]
    clean = np.where(sg == 0)[0]
    if i == 0:
        k = clean[len(clean) // 3]; x = X[k]
        a, z = pol.raw_action(x); a = a[0]
        print(f"one recorded state from {os.path.basename(f)} (step {k}):")
        print(f"  joint angles (rad) L hip pitch {x[0]:+.3f}, L knee {x[3]:+.3f}, R knee {x[9]:+.3f}, L elbow {x[18]:+.3f}")
        print(f"  joint vel (rad/s) L knee {x[32]:+.3f};  gyro {np.round(x[58:61], 3)};  gravity in torso {np.round(x[61:64], 3)}")
        print(f"  reference +20 ms: L knee {x[64 + 35 + 3]:+.3f} rad;  +160 ms: L knee {x[256 + 35 + 3]:+.3f} rad")
        print(f"  16-d body state z = {np.round(z[0], 2)}")
        print(f"  {'joint':20s} {'teacher a':>10s} {'student a':>10s} {'target T':>9s} {'target S':>9s}  (rad)")
        for j in (0, 3, 4, 14, 15, 18):
            tt, ts = pol.offset[j] + pol.scale[j] * A[k, j], pol.offset[j] + pol.scale[j] * a[j]
            print(f"  {JOINTS[j]:20s} {A[k, j]:+10.3f} {a[j]:+10.3f} {tt:+9.3f} {ts:+9.3f}")
    S = np.concatenate([pol.raw_action(X[clean[j:j + 4096]])[0] for j in range(0, len(clean), 4096)])
    err = np.abs((S - A[clean]) * pol.scale)                     # target-angle error in rad
    worst = np.argsort(err.mean(0))[::-1][:3]
    print(f"{os.path.basename(f):16s} {len(clean):6d} clean steps | target error mean {np.degrees(err.mean()):.2f} deg, "
          f"p95 {np.degrees(np.percentile(err, 95)):.2f} deg | worst joints: " +
          ", ".join(f"{JOINTS[j]} {np.degrees(err[:, j].mean()):.1f} deg" for j in worst))

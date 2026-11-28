#!/usr/bin/env python3
"""shadow_report.py <shadow.npy> - the NVIDIA teacher drives, the calculated policy runs in shadow on the same states.
Per joint: torque the teacher actually applied vs torque the calculated policy would command, split into
gravity-only (static) and full. Large systematic gaps show which physics term is missing or wrong.

Row layout (pm_eval_calc.py, CALC_SHADOW=1): [z, q 29, ref_q1 29, teacher action 29, calc tau 29, applied tau 29, wl, g_torso 3, qd 29]"""
import sys
import numpy as np
from g1_kin import DOF_NAMES

d = np.load(sys.argv[1])
z, q, rq, tau, app, wl, g, qd = d[:, 0], d[:, 1:30], d[:, 30:59], d[:, 88:117], d[:, 117:146], d[:, 146], d[:, 147:150], d[:, 150:179]
A = app[1:]; T = tau[:-1]                     # applied torque at step k+1 comes from the action chosen at step k
print(f"{len(d)} teacher steps, root z {z.min():.2f}-{z.max():.2f}")
print(f"{'joint':28s} {'app mean':>8s} {'calc mean':>9s} {'app rms':>7s} {'calc rms':>8s} {'corr':>5s} {'rmse':>6s} {'bias':>6s}")
for j in range(29):
    a, t = A[:, j], T[:, j]
    print(f"{DOF_NAMES[j][:-6]:28s} {a.mean():8.2f} {t.mean():9.2f} {a.std():7.2f} {t.std():8.2f} {np.corrcoef(a, t)[0, 1]:5.2f} "
          f"{np.sqrt(((a - t) ** 2).mean()):6.2f} {(t - a).mean():6.2f}")

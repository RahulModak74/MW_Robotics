#!/usr/bin/env python3
"""check_next_obs.py - does priors.next_obs roll the 349-d observation the way the simulator does?

For consecutive teacher steps (x_t, a_t, x_{t+1}) in pm_collect files: x_hat = next_obs(x_t, p_{t+1} (true), a_t) and compare with
the recorded x_{t+1}, block by block. Proprioception is copied from the truth, so its error is 0 by construction; what is tested is
the shifted reference blocks (+1, +2, +4, +8 steps; each = 6 rel. torso rot, 29 ref dof vel, 29 ref dof pos) and the
previous-action block. If the reference blocks are far off, the "reference" law in a look-ahead (--horizon > 1) is wrong.

    python3 check_next_obs.py [data_dir] [files glob, default m500_s0.npz] [max transitions, default 20000]
"""
import os, sys, glob
import numpy as np, torch

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from priors import next_obs, pd_map

d = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/EXPERIMENTA_ROBOTICA/data_pm")
pat = sys.argv[2] if len(sys.argv) > 2 else "m500_s0.npz"
nmax = int(sys.argv[3]) if len(sys.argv) > 3 else 20000
xs, as_, x1s = [], [], []
for f in sorted(glob.glob(os.path.join(d, pat))):
    z = np.load(f); X, A, ep = z["X"], z["A"], z["ep"]
    same = ep[:-1] == ep[1:]
    xs.append(X[:-1][same]); as_.append(A[:-1][same]); x1s.append(X[1:][same])
X0, A0, X1 = (np.concatenate(v) for v in (xs, as_, x1s))
idx = np.random.RandomState(0).choice(len(X0), min(nmax, len(X0)), replace=False)
x0, a0, x1 = (torch.tensor(v[idx], dtype=torch.float32) for v in (X0, A0, X1))
off, sc = pd_map()
xh = next_obs(x0, x1[:, :64], a0, off, sc)

def rep(name, sl):
    err = (xh[:, sl] - x1[:, sl]).abs(); spread = x1[:, sl].std(0).mean()
    stay = (x0[:, sl] - x1[:, sl]).abs()                     # error of "no shift at all", for scale
    print(f"{name:22s} mean|err| {err.mean():.4f}  p95 {err.quantile(0.95):.4f}  max {err.max():.4f}   "
          f"(no-shift baseline {stay.mean():.4f}; data sd {spread:.4f})")

print(f"{len(idx)} transitions from {pat} in {d}")
rep("prev action (320:349)", slice(320, 349))
for k, lag in enumerate((1, 2, 4, 8)):
    b = 64 + 64 * k
    rep(f"ref +{lag} torso rot", slice(b, b + 6))
    rep(f"ref +{lag} dof vel", slice(b + 6, b + 35))
    rep(f"ref +{lag} dof pos", slice(b + 35, b + 64))

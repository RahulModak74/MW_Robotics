#!/usr/bin/env python3
"""split_replay.py <prefix> <out_prefix> - split a teacher shadow recording of a whole motion library (one evaluator run,
motions played one after another) into per-motion replay files for replay.py.

Input : <prefix>_x.npy (observations), <prefix>_qpos.npz (sim qpos per step)  [CALC_SHADOW=1 DBG=<prefix>.npy QPOS=<prefix>_qpos.npz]
Output: <out_prefix>NN_x.npy, <out_prefix>NN_qpos.npz for each motion NN (a reset = joints or root teleport between steps)."""
import sys
import numpy as np

pre, out = sys.argv[1], sys.argv[2]
X = np.load(pre + "_x.npy"); Z = np.load(pre + "_qpos.npz"); QP = Z["qpos"]
assert len(X) == len(QP), (len(X), len(QP))
cuts = [0]
for k in range(1, len(QP)):
    jump = np.abs(QP[k, 7:36] - QP[k - 1, 7:36]).max() > 0.5 or np.linalg.norm(QP[k, :2] - QP[k - 1, :2]) > 0.3 or QP[k, 2] - QP[k - 1, 2] > 0.04
    if jump: cuts.append(k)
cuts.append(len(QP))
n = 0
for a, b in zip(cuts[:-1], cuts[1:]):
    if b - a < 10: continue
    np.save(f"{out}{n:02d}_x.npy", X[a:b]); np.savez_compressed(f"{out}{n:02d}_qpos.npz", qpos=QP[a:b], corr=np.zeros((b - a, 3)), dt=0.02)
    print(f"motion {n:02d}: steps {a}-{b} ({b - a})"); n += 1
print(n, "motions")

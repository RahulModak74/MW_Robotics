#!/usr/bin/env python3
"""wbc_offline.py <npz with X (obs) [, A (teacher actions)] | shadow _x.npy + .npy> [cfg json] - per-joint agreement of the
calculated WBC torque with the torque NVIDIA's teacher applies on the same states (no closed loop)."""
import sys, json, time
import numpy as np
from g1_kin import DOF_NAMES
import wbc

def teacher_tau(X, A, w):
    q, qd = X[:, 0:29], X[:, 29:58]; tgt = w.offset + w.scale * A
    return np.clip(w.kp_env * (tgt - q) - w.kd_env * qd, -w.effort, w.effort)

def main():
    src = sys.argv[1]; cfg = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
    w = wbc.WBC(cfg)
    if src.endswith(".npz"):
        z = np.load(src); X, A = z["X"].astype(np.float64), z["A"].astype(np.float64); T = teacher_tau(X, A, w)
    else:
        X = np.load(src).astype(np.float64); L = np.load(src.replace("_x.npy", ".npy")); T = teacher_tau(X, L[:, 59:88], w)
    idx = np.arange(0, len(X), int(cfg.get("stride", 3)))
    t0 = time.time(); C = np.array([w.torque(X[i]) for i in idx]); dt = (time.time() - t0) / len(idx)
    T = T[idx]
    print(f"{len(idx)} states, {dt * 1e3:.2f} ms/step")
    legs = list(range(12)); res = []
    for j in range(29):
        cj = np.corrcoef(C[:, j], T[:, j])[0, 1]; bias = (C[:, j] - T[:, j]).mean(); rmse = np.sqrt(((C[:, j] - T[:, j]) ** 2).mean())
        res.append((cj, bias, rmse)); print(f"{DOF_NAMES[j][:-6]:24s} corr {cj:5.2f} bias {bias:6.2f} rmse {rmse:6.2f}  teach rms {T[:, j].std():5.1f} calc rms {C[:, j].std():5.1f}")
    r = np.array(res)
    print(f"LEGS mean corr {np.nanmean(r[legs, 0]):.3f}  max|bias| {np.abs(r[legs, 1]).max():.2f}   ALL mean corr {np.nanmean(r[:, 0]):.3f}")

if __name__ == "__main__": main()

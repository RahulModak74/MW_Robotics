#!/usr/bin/env python3
"""lqr_probe.py clip k [Qtilt] - feasibility of a CALCULATED gain matrix: linearise the evaluator's own 20 ms control step
(1 kHz PD, target held, contacts as MuJoCo computes them) at the teacher's recorded state k, solve the discrete LQR, report closed-loop
stability and how its gain structure compares with the student's (cross-coupling, tilt -> legs)."""
import os, sys, numpy as np, mujoco, scipy.linalg as sl
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
import replay
clip, k = sys.argv[1], int(sys.argv[2]); qt = float(sys.argv[3]) if len(sys.argv) > 3 else 100.0
m = mujoco.MjModel.from_binary_path(replay.MODEL); d = mujoco.MjData(m)
X = np.load(os.path.join(replay.DATA, f"{clip}_x.npy")); QP = np.load(os.path.join(replay.DATA, f"{clip}_qpos.npz"))["qpos"].astype(float)
NV = 35                                                          # robot dofs (the trailing free object is left out)
q0 = QP[k].copy(); v0 = np.zeros(m.nv); mujoco.mj_differentiatePos(m, v0, 0.02, QP[k - 1], QP[k]); u0 = X[k + 1, 320:349].astype(float)
def step(dq, dv, u):
    q = q0.copy(); mujoco.mj_integratePos(m, q, np.r_[dq, np.zeros(m.nv - NV)], 1.0)
    d.qpos[:] = q; d.qvel[:] = np.r_[v0[:NV] + dv, v0[NV:]]; d.ctrl[:] = u; d.time = 0; d.act[:] = 0
    mujoco.mj_forward(m, d)
    for _ in range(replay.SUB): mujoco.mj_step(m, d)
    e = np.zeros(m.nv); mujoco.mj_differentiatePos(m, e, 1.0, q0, d.qpos); return np.r_[e[:NV], d.qvel[:NV] - v0[:NV]]
base = step(np.zeros(NV), np.zeros(NV), u0)
keep = [i for i in range(2 * NV) if i not in (0, 1, 5)]            # drop world x, y, yaw (neutral: no force depends on them)
n = len(keep); A = np.zeros((n, n)); B = np.zeros((n, 29)); eps = 1e-4
for c, i in enumerate(keep):
    z = np.zeros(2 * NV); z[i] = eps; A[:, c] = ((step(z[:NV], z[NV:], u0) - base) / eps)[keep]
for j in range(29):
    du = np.zeros(29); du[j] = eps; B[:, j] = ((step(np.zeros(NV), np.zeros(NV), u0 + du) - base) / eps)[keep]
print(f"{clip}@{k}: open-loop spectral radius {max(abs(np.linalg.eigvals(A))):.3f} (> 1 = falls without feedback)")
# cost: base tilt (roll, pitch) and height heavy, joints moderate, velocities light; targets cheap-ish
lab = np.array(keep); w = np.ones(n)
for c, i in enumerate(lab):
    if i in (3, 4): w[c] = qt                                     # pelvis roll/pitch
    elif i == 2: w[c] = qt                                        # pelvis height
    elif 6 <= i < NV: w[c] = 10.0                                 # joints
    else: w[c] = 0.1                                              # velocities
Qm = np.diag(w); R = np.eye(29) * 1.0
P = sl.solve_discrete_are(A, B, Qm, R); K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
print(f"closed-loop spectral radius {max(abs(np.linalg.eigvals(A - B @ K))):.3f}")
Kq = K[:, [c for c, i in enumerate(lab) if 6 <= i < NV]]           # d target / d joint angle (29 x 29)
dg = np.linalg.norm(np.diag(Kq)); tt = np.linalg.norm(Kq)
print(f"LQR d target/d q: diagonal {dg:.2f}, total {tt:.2f}, off-diagonal share {1 - dg**2/tt**2:.0%}")
ct = [c for c, i in enumerate(lab) if i in (3, 4)]; print(f"  legs <- pelvis tilt {np.linalg.norm(K[:12][:, ct]):.2f}   legs <- joint q {np.linalg.norm(Kq[:12]):.2f}"
      f"   legs <- waist/arm q {np.linalg.norm(Kq[:12, 12:]):.2f}   gain matrix {K.size} numbers")
np.savez(os.path.join(HERE, f"lqr_{clip}_{k}.npz"), K=K, A=A, B=B, keep=lab, q0=q0, v0=v0, u0=u0)

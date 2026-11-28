#!/usr/bin/env python3
"""wbc_unit.py - ground-truth checks of wbc.WBC in a plain MuJoCo G1 with a floor (torques applied directly, no PD)."""
import sys, numpy as np, mujoco
import wbc
from g1_kin import load_mj, DOF_NAMES

def obs(m, d, ref_q, ref_qd=None):
    """build the 349 observation the evaluator would give, from the true state (refs = given pose, zero velocity)."""
    x = np.zeros(349); x[0:29] = d.qpos[7:36]; x[29:58] = d.qvel[6:35]
    Rt = d.xmat[m.body("torso_link").id].reshape(3, 3); x[61:64] = Rt.T @ np.array([0, 0, -1.0])
    x[58:61] = d.qvel[3:6]   # pelvis angular velocity, as the evaluator gives it
    for k in range(4):
        o = 64 + 64 * k; x[o + 6:o + 35] = 0 if ref_qd is None else ref_qd; x[o + 35:o + 64] = ref_q
    return x

def settle_pose(m, d):
    q0 = wbc.WBC().offset.astype(float)                  # ProtoMotions' default standing pose (flat feet)
    d.qpos[:] = 0; d.qpos[3] = 1; d.qpos[7:36] = q0; mujoco.mj_kinematics(m, d)
    lo = min(d.xpos[m.body(n).id][2] for n in ("left_ankle_roll_link", "right_ankle_roll_link"))
    d.qpos[2] += -lo + 0.035; mujoco.mj_forward(m, d)
    for _ in range(50):                                   # let contacts settle (pelvis held by a stiff weld-like reset)
        mujoco.mj_step(m, d); d.qpos[7:36] = q0; d.qvel[:] = 0
    mujoco.mj_forward(m, d); return q0

m = load_mj(); d = mujoco.MjData(m); w = wbc.WBC(dict(kp_j=36, kd_j=12, ff=0))
q0 = settle_pose(m, d)
# (a) base-velocity estimate vs truth: give joints and base a consistent random velocity with feet fixed is hard; instead
#     compare after a few passive-ish steps: estimate from J_c only holds when feet do not slip, so test during the hold below.
errs = []
for k in range(150):                                  # 3 s at 50 Hz, 10 physics substeps of 2 ms
    x = obs(m, d, q0)
    tau = w.torque(x)
    vb_est = w.d.qvel[:6].copy()
    # truth in the same convention: linear world velocity (MuJoCo free joint) is yaw-invariant only in z; compare angular (local) part
    errs.append(np.abs(vb_est[3:] - d.qvel[3:6]).max())
    if k == 20: d.xfrc_applied[1, :3] = [60, 0, 0]          # 60 N push on the pelvis for 0.1 s at t = 0.4 s
    if k == 25: d.xfrc_applied[1, :3] = 0
    for _ in range(10):
        d.qfrc_applied[:] = 0; d.qfrc_applied[6:35] = tau; mujoco.mj_step(m, d)
    if k % 25 == 0 or k == 149:
        print(f"t={k*0.02:4.2f}s pelvis z {d.qpos[2]:.3f}  max|q-q0| {np.abs(d.qpos[7:36]-q0).max():.3f}  stance {w.last['stance']}  |ang vel est err| {errs[-1]:.3f}  max|tau| {np.abs(tau).max():.1f}")

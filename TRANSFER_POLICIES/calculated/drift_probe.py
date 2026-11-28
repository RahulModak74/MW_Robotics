#!/usr/bin/env python3
"""drift_probe.py '<cfg>' clip:k0 ... - from the teacher's state at k0, run the policy and report every 10 steps how it DRIFTS from the
teacher: pelvis horizontal offset (along/across the teacher's heading), pelvis height, torso pitch/roll, COM ahead of soles, both feet's
contact vs teacher. Used to find the slow divergence that ends 2-3 s windows (segment_ladder.py)."""
import os, sys, json
import numpy as np, mujoco
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import replay, wbc
SC = np.array([0.039, 0.0, -0.035])
def tilt(R): return np.degrees(np.arctan2(-R[2, 0], R[2, 2])), np.degrees(np.arctan2(R[2, 1], R[2, 2]))
cfg = json.loads(sys.argv[1])
for spec in sys.argv[2:]:
    clip, k0 = spec.split(":"); k0 = int(k0)
    m = mujoco.MjModel.from_binary_path(replay.MODEL); d = mujoco.MjData(m); dt = mujoco.MjData(m)
    X = np.load(os.path.join(replay.DATA, f"{clip}_x.npy")); QP = np.load(os.path.join(replay.DATA, f"{clip}_qpos.npz"))["qpos"].astype(float)
    d.qpos[:] = QP[k0]; v = np.zeros(m.nv); mujoco.mj_differentiatePos(m, v, 0.02, QP[k0 - 1], QP[k0]); d.qvel[:] = v; mujoco.mj_forward(m, d)
    w = wbc.make(cfg); prev = X[k0, 320:349].astype(np.float64).copy(); w.prev_q = X[k0, 0:29].astype(np.float64).copy(); w.k = 50
    tor = m.body("torso_link").id; feet = [m.body(n).id for n in ("left_ankle_roll_link", "right_ankle_roll_link")]
    print(f"== {clip} from teacher state @{k0}")
    for k in range(k0, min(k0 + 120, len(X))):
        x = replay.obs(m, d, X[k], prev); a, _ = w.act(x); prev = w.offset + w.scale * a; d.ctrl[:] = prev
        dt.qpos[:] = QP[k]; mujoco.mj_kinematics(m, dt); mujoco.mj_comPos(m, dt)
        if (k - k0) % 10 == 0 or d.qpos[2] < 0.5:
            Rt = dt.xmat[1].reshape(3, 3); hx = Rt[:2, 0] / np.linalg.norm(Rt[:2, 0]); hy = np.array([-hx[1], hx[0]])
            dp = d.qpos[:2] - QP[k, :2]
            sc = lambda dd: np.mean([dd.xpos[b] + dd.xmat[b].reshape(3, 3) @ SC for b in feet], 0)
            cf = lambda dd: (dd.subtree_com[1][:2] - sc(dd)[:2]) @ hx
            mujoco.mj_comPos(m, d)
            to, tt = tilt(d.xmat[tor].reshape(3, 3)), tilt(dt.xmat[tor].reshape(3, 3))
            ct = lambda dd: "".join("1" if (dd.xpos[b] + dd.xmat[b].reshape(3, 3) @ SC)[2] < 0.03 else "0" for b in feet)
            print(f"  +{k - k0:3d} pelvis d-along {dp @ hx:+.2f} d-across {dp @ hy:+.2f} dz {d.qpos[2] - QP[k, 2]:+.2f} | torso pitch {to[0]:+5.1f} (teach {tt[0]:+5.1f}) roll {to[1]:+5.1f} ({tt[1]:+5.1f}) | com-ahead {cf(d):+.3f} ({cf(dt):+.3f}) | feet {ct(d)} ({ct(dt)})")
        if d.qpos[2] < 0.5: break
        for _ in range(replay.SUB): mujoco.mj_step(m, d)

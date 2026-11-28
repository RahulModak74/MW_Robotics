#!/usr/bin/env python3
"""segment_ladder.py '<cfg json>' [clips|dnc|fam] - which SEGMENTS of a motion the calculated policy can do on its own.

Each clip is cut into SEG-step windows (default 50 = 1 s). Every window starts from the NVIDIA teacher's recorded state at its first
step (qpos + finite-difference qvel), so an earlier failure cannot hide later ones; the policy then runs the window alone in the
evaluator replica. A window FAILS if the policy falls (pelvis < 0.4 m) or its body-position error grows by > 0.35 m over the teacher's own
error at the window start (the evaluator's 0.5 m rule measured from where the teacher already was).
Each window is labelled from the TEACHER's feet in it: DS (both down throughout), STEP (a liftoff/touchdown), SS (one foot up
throughout), plus TURN if the teacher pelvis yaws > 0.6 rad in the window.

    PAR=3 taskset -c 6,7,8 python3 segment_ladder.py '{"mode":"hybrid",...}' dnc
"""
import os, sys, json
import numpy as np, mujoco
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import replay, wbc

SEG = int(os.environ.get("SEG", "50")); GROW = float(os.environ.get("GROW", "0.35"))
SC = np.array([0.039, 0.0, -0.035])


def yaw(qp): w, x, y, z = qp[3:7]; return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def window(args):
    clip, cfg, k0 = args
    m = mujoco.MjModel.from_binary_path(replay.MODEL); d = mujoco.MjData(m); dt = mujoco.MjData(m)
    X = np.load(os.path.join(replay.DATA, f"{clip}_x.npy")); QP = np.load(os.path.join(replay.DATA, f"{clip}_qpos.npz"))["qpos"].astype(float)
    k1 = min(k0 + SEG, len(X))
    G, mdt = replay.ref_bodies(clip); d0 = mujoco.MjData(m); d0.qpos[:] = QP[0]; mujoco.mj_kinematics(m, d0); off = d0.xpos[1, :2] - G[0, 0, :2]
    def err(dd, k):
        f = k * 0.02 / mdt; i0 = min(int(f), len(G) - 2); a = min(f - i0, 1.0); R = (1 - a) * G[i0] + a * G[i0 + 1]; R = R.copy(); R[:, :2] += off
        return float(np.linalg.norm(dd.xpos[1:34] - R, axis=1).mean())
    feet = [m.body(n).id for n in ("left_ankle_roll_link", "right_ankle_roll_link")]
    ct = []
    for k in range(k0, k1):
        dt.qpos[:] = QP[k]; mujoco.mj_kinematics(m, dt)
        ct.append([(dt.xpos[b] + dt.xmat[b].reshape(3, 3) @ SC)[2] < 0.03 for b in feet])
    ct = np.array(ct)
    lab = "DS" if ct.all() else ("SS" if (ct.sum(1) == 1).all() else "STEP")
    dy = abs(np.angle(np.exp(1j * (yaw(QP[k1 - 1]) - yaw(QP[k0])))))
    if dy > 0.6: lab += "+TURN"
    d.qpos[:] = QP[k0]; v = np.zeros(m.nv)
    if k0 > 0: mujoco.mj_differentiatePos(m, v, 0.02, QP[k0 - 1], QP[k0])
    else: v[6:35] = X[0, 29:58]
    d.qvel[:] = v; mujoco.mj_forward(m, d)
    dt.qpos[:] = QP[k0]; mujoco.mj_kinematics(m, dt); e0 = err(dt, k0)
    w = wbc.make(cfg); prev = X[k0, 320:349].astype(np.float64).copy()
    if k0 > 0: w.prev_q = X[k0, 0:29].astype(np.float64).copy(); w.k = 50
    for k in range(k0, k1):
        x = replay.obs(m, d, X[k], prev); a, _ = w.act(x); prev = w.offset + w.scale * a; d.ctrl[:] = prev
        if err(d, k) - e0 > GROW or d.qpos[2] < 0.4: return clip, k0, lab, k - k0
        for _ in range(replay.SUB): mujoco.mj_step(m, d)
    return clip, k0, lab, None


if __name__ == "__main__":
    cfg = json.loads(sys.argv[1]); clips = sys.argv[2:] or ["dnc"]
    if clips == ["dnc"]: clips = [f"dnc{i:02d}" for i in range(30)]
    if clips == ["fam"]: clips = [f"fam{i:02d}" for i in range(21)]
    jobs = [(c, cfg, k0) for c in clips for k0 in range(0, len(np.load(os.path.join(replay.DATA, f"{c}_x.npy"))) - 10, SEG)]
    with Pool(int(os.environ.get("PAR", "3"))) as p: res = p.map(window, jobs)
    by = {}
    for c, k0, lab, f in res:
        by.setdefault(c, []).append((k0, lab, f))
    tot = {}
    for c in clips:
        row = by[c]; print(f"{c}: " + " ".join(f"{k0}:{lab}{'.ok' if f is None else f'.X{f}'}" for k0, lab, f in row))
        for k0, lab, f in row:
            base = lab.replace("+TURN", ""); t = tot.setdefault(lab, [0, 0]); t[0] += f is None; t[1] += 1
    print("windows survived by teacher-foot label:", {k: f"{v[0]}/{v[1]}" for k, v in sorted(tot.items())})
    print(f"TOTAL {sum(v[0] for v in tot.values())}/{sum(v[1] for v in tot.values())} windows")

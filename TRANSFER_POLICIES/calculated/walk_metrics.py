#!/usr/bin/env python3
"""walk_metrics.py - locomotion metrics for a calculated policy, measured separately from the evaluator's pass/fail.

Runs the policy in the evaluator replica (replay.py) on a clip and compares, frame by frame, against the NVIDIA teacher's
recorded run of the same clip. A clip can fail the 0.5 m rule while its walking metrics improve; these numbers show that.

Metrics (per clip, over the frames before failure):
  frames            frames survived / total
  contact_match     % frames whose per-foot ground contact (any sole corner < 1 cm) equals the teacher's
  liftoffs/td       liftoff and touchdown events: policy vs teacher
  step_len          mean horizontal swing distance per step (liftoff -> touchdown), policy vs teacher [m]
  com_lag           mean |pelvis xy - teacher pelvis xy| [m]  (body falling behind / sideways)
  height_err        mean pelvis height error vs teacher [m]  (stance-leg sinking shows here)
  cp_margin         mean signed capture-point distance inside the support polygon [m], policy vs teacher. NOTE: walking keeps it
                    negative by design (fall forward, caught by the next step: teacher walk -0.16, 7 % inside); dance/standing ~ >= 0
  single_support    % frames on one foot: policy vs teacher

    python walk_metrics.py '<cfg json>' walk dance
"""
import os, sys, json
import numpy as np, mujoco
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import replay, wbc

FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
CORN = [np.array([cx, cy, 0]) for cx in (wbc.SOLE_X[0] - wbc.SOLE_C[0], wbc.SOLE_X[1] - wbc.SOLE_C[0]) for cy in wbc.SOLE_Y]
G = 9.81


def feet_state(m, d):
    out = []
    for n in FEET:
        b = m.body(n).id; R = d.xmat[b].reshape(3, 3); c = d.xpos[b] + R @ wbc.SOLE_C
        pts = np.array([c + R @ p for p in CORN])
        out.append((pts[:, 2].min() < 0.01, c[:2].copy(), pts[:, :2]))
    return out


def cp_margin(m, d, fs):
    """signed distance of the capture point to the support polygon (convex hull of loaded sole corners); + inside."""
    mujoco.mj_comPos(m, d); com = d.subtree_com[1]; v = np.zeros(6)
    mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_XBODY, 1, v, 0)          # pelvis linear velocity ~ COM velocity
    pts = np.vstack([f[2] for f in fs if f[0]]) if any(f[0] for f in fs) else None
    if pts is None: return np.nan
    xi = com[:2] + v[3:5] / np.sqrt(G / max(com[2], 0.3))
    from scipy.spatial import ConvexHull
    try:
        h = ConvexHull(pts); eq = h.equations                                        # a x + b y + c <= 0 inside
        return float(-(eq[:, :2] @ xi + eq[:, 2]).max())
    except Exception:
        return float(-np.linalg.norm(pts.mean(0) - xi))


def events(contact, pos):
    lo, td, steps = 0, 0, []
    for i in (0, 1):
        start = None
        for k in range(1, len(contact)):
            if contact[k - 1][i] and not contact[k][i]: lo += 1; start = pos[k - 1][i]
            if not contact[k - 1][i] and contact[k][i]:
                td += 1
                if start is not None: steps.append(np.linalg.norm(pos[k][i] - start)); start = None
    return lo, td, (np.mean(steps) if steps else 0.0)


def run(clip, cfg):
    m = mujoco.MjModel.from_binary_path(replay.MODEL); d = mujoco.MjData(m); dt = mujoco.MjData(m)
    X = np.load(os.path.join(replay.DATA, f"{clip}_x.npy")); QP = np.load(os.path.join(replay.DATA, f"{clip}_qpos.npz"))["qpos"].astype(np.float64)
    d.qpos[:] = QP[0]; d.qvel[:] = 0; d.qvel[6:35] = X[0, 29:58]; mujoco.mj_forward(m, d)
    w = wbc.WBC(cfg); prev = np.zeros(29)
    C, Ct, P, Pt, lag, herr, cpm, cpt = [], [], [], [], [], [], [], []
    for k in range(len(X)):
        x = replay.obs(m, d, X[k], prev); a, _ = w.act(x); tgt = w.offset + w.scale * a; prev = tgt; d.ctrl[:] = tgt
        dt.qpos[:] = QP[k]; mujoco.mj_kinematics(m, dt)
        fs, ft = feet_state(m, d), feet_state(m, dt)
        C.append([f[0] for f in fs]); Ct.append([f[0] for f in ft]); P.append([f[1] for f in fs]); Pt.append([f[1] for f in ft])
        if 0 < k < len(QP) - 1:
            mujoco.mj_differentiatePos(m, dt.qvel, 0.04, QP[k - 1], QP[k + 1]); mujoco.mj_forward(m, dt); cpt.append(cp_margin(m, dt, ft))
        lag.append(np.linalg.norm(d.qpos[:2] - QP[k, :2])); herr.append(d.qpos[2] - QP[k, 2]); cpm.append(cp_margin(m, d, fs))
        e = np.linalg.norm(replay.bodies(m, d) - replay.bodies(m, dt), axis=1).mean()
        if e > 0.5 or d.qpos[2] < 0.4: break
        for _ in range(replay.SUB): mujoco.mj_step(m, d)
    C, Ct = np.array(C), np.array(Ct)
    lo, td, sl = events(C, P); lot, tdt, slt = events(Ct, Pt)
    return dict(frames=f"{len(C)}/{len(X)}", contact_match=round(100 * (C == Ct).all(1).mean(), 1),
                liftoffs=f"{lo} vs {lot}", touchdowns=f"{td} vs {tdt}", step_len=f"{sl:.3f} vs {slt:.3f}",
                com_lag=round(float(np.mean(lag)), 3), height_err=round(float(np.mean(herr)), 3),
                cp_margin=f"{np.nanmean(cpm):.3f} vs {np.nanmean(cpt):.3f}",
                single_support=f"{100 * (C.sum(1) == 1).mean():.0f}% vs {100 * (Ct.sum(1) == 1).mean():.0f}%")


if __name__ == "__main__":
    cfg = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
    for clip in (sys.argv[2:] or ["walk", "dance"]):
        r = run(clip, cfg); print(f"{clip:6s} " + "  ".join(f"{k} {v}" for k, v in r.items()))

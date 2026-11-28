#!/usr/bin/env python3
"""analyze_failures.py '<cfg json>' [clips...] - classify each failing replica clip by the calculated FUNCTION that lost control.

For every clip: run the policy in the evaluator replica, find the failure frame, and look back at the onset (first frame where the
mean body error passes 0.15 m). Classification from physics signals, not guesswork:
  phase   : what the TEACHER's feet were doing in the 0.5 s before onset (DS = both down throughout, STEP = a liftoff/touchdown)
  mode    : LAG  = pelvis drifts horizontally (> 60 % of error) without height loss   -> reference velocity / stepping
            FALL = pelvis height drops > 8 cm                                         -> balance / support
            LIMB = pelvis error small, hands/feet dominate                            -> joint tracking / swing
  our_lift: our feet lifted a foot the teacher kept down (contact plan) or kept down a foot the teacher lifted
Function attribution:
  DS + FALL           -> balance (DCM law) / stability band / support force fit
  DS + LAG            -> reference body motion while standing (sit-back, shuffle): preview / band
  STEP + LAG          -> reference velocity + footstep timing/placement (planner)
  STEP + FALL         -> stepping balance: lift gate / swing / touchdown
  any + plan mismatch -> contact plan
  LIMB                -> joint tracking / swing-foot tracking
"""
import os, sys, json
import numpy as np, mujoco
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import replay, wbc

CR = [np.array([cx, cy, 0]) for cx in (wbc.SOLE_X[0] - wbc.SOLE_C[0], wbc.SOLE_X[1] - wbc.SOLE_C[0]) for cy in wbc.SOLE_Y]
FEET = ("left_ankle_roll_link", "right_ankle_roll_link")


def contacts(m, d):
    return [min((d.xpos[m.body(n).id] + d.xmat[m.body(n).id].reshape(3, 3) @ (wbc.SOLE_C + p))[2] for p in CR) < 0.01 for n in FEET]


def analyse(clip, cfg):
    m = mujoco.MjModel.from_binary_path(replay.MODEL); d = mujoco.MjData(m); dt = mujoco.MjData(m)
    X = np.load(os.path.join(replay.DATA, f"{clip}_x.npy")); QP = np.load(os.path.join(replay.DATA, f"{clip}_qpos.npz"))["qpos"].astype(float)
    d.qpos[:] = QP[0]; d.qvel[:] = 0; d.qvel[6:35] = X[0, 29:58]; mujoco.mj_forward(m, d)
    w = wbc.WBC(cfg); prev = np.zeros(29); E, PXY, PZ, CT, CO, LIMB = [], [], [], [], [], []
    fell = None
    for k in range(len(X)):
        x = replay.obs(m, d, X[k], prev); a, _ = w.act(x); prev = w.offset + w.scale * a; d.ctrl[:] = prev
        dt.qpos[:] = QP[k]; mujoco.mj_kinematics(m, dt)
        b, bt = replay.bodies(m, d), replay.bodies(m, dt); per = np.linalg.norm(b - bt, axis=1)
        E.append(per.mean()); PXY.append(np.linalg.norm(d.qpos[:2] - QP[k, :2])); PZ.append(QP[k, 2] - d.qpos[2])
        LIMB.append(per[4:6].mean()); CT.append(contacts(m, dt)); CO.append(contacts(m, d))
        if per.mean() > 0.5 or d.qpos[2] < 0.4: fell = k; break
        for _ in range(replay.SUB): mujoco.mj_step(m, d)
    if fell is None: return dict(clip=clip, result="PASS")
    E = np.array(E); onset = int(np.argmax(E > 0.15)) if (E > 0.15).any() else fell
    w0 = max(0, onset - 25); CTw = np.array(CT[w0:onset + 1]); COw = np.array(CO[w0:fell + 1]); CTf = np.array(CT[w0:fell + 1])
    phase = "DS" if CTw.all() else "STEP"
    pxy, pz = PXY[fell], PZ[fell]
    if pz > 0.08: mode = "FALL"
    elif pxy > 0.6 * E[fell] / 0.5 * 0.5 and pxy > 0.25: mode = "LAG"
    elif LIMB[fell] > 1.5 * E[fell]: mode = "LIMB"
    else: mode = "FALL" if pz > 0.04 else "LAG"
    mism = float((COw != CTf).any(1).mean())
    fn = {("DS", "FALL"): "balance/support (standing)", ("DS", "LAG"): "reference body motion while standing (preview/band)",
          ("STEP", "LAG"): "reference velocity + footstep timing/placement", ("STEP", "FALL"): "stepping balance (gate/swing/touchdown)"}.get((phase, mode), "joint/swing tracking")
    if mism > 0.4 and phase == "STEP": fn += " + contact plan"
    return dict(clip=clip, result=f"fail@{fell}", onset=onset, phase=phase, mode=mode, pelvis_xy=round(pxy, 2), pelvis_drop=round(pz, 2),
                contact_mismatch=round(mism, 2), function=fn)


if __name__ == "__main__":
    cfg = json.loads(sys.argv[1]); clips = sys.argv[2:] or [f"fam{i:02d}" for i in range(21)] + ["wave", "high5", "dance", "walk"]
    cat = {}
    p = os.path.join(HERE, "..", "results", "motion_catalog.json")
    if os.path.exists(p):
        for lib, i, f, mid, c, txt in json.load(open(p)):
            if lib == "familiar": cat[f"fam{i:02d}"] = (c, txt)
            if lib == "dance": cat[f"dnc{i:02d}"] = (c, txt)
    for c in clips:
        r = analyse(c, cfg); cc, txt = cat.get(c, ("clip", c))
        if r["result"] == "PASS": print(f"{c:6s} {cc:10s} PASS                {txt}")
        else: print(f"{c:6s} {cc:10s} {r['result']:9s} onset {r['onset']:3d} {r['phase']:4s} {r['mode']:4s} pelvis xy {r['pelvis_xy']:.2f} drop {r['pelvis_drop']:+.2f} "
                    f"contact-mismatch {r['contact_mismatch']:.2f} -> {r['function']:48s} | {txt}", flush=True)

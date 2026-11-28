#!/usr/bin/env python3
"""replay.py - fast local replica of ProtoMotions' MuJoCo evaluator loop for iterating on calculated policies (~1 s per clip).

Uses the evaluator's own compiled model (g1_eval_model.mjb, dumped from the live evaluator: 1 kHz, built-in PD actuators,
same gains/limits/contacts) and, per clip, the recorded spawn state + time-indexed reference joint targets from a teacher run
(results/pm/replay/<clip>_x.npy, <clip>_qpos.npz; record with CALC_SHADOW=1 DBG=.. QPOS=.. ./run_calc.sh).
Score: mean body-position error vs the teacher's actual trajectory (which tracks the reference), failure if > 0.5 m on any frame
(the evaluator's rule uses the reference itself, so this is a proxy; the evaluator stays the judge).

    python replay.py '<cfg json>' wave high5 dance walk
"""
import os, sys, json, time
import numpy as np, mujoco
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import wbc

MODEL = os.environ.get("G1_MJB", os.path.join(HERE, "..", "g1_eval_model.mjb"))
DATA = os.path.join(HERE, "..", "results", "pm", "replay")
SUB = 20                                                      # 1 kHz physics / 50 Hz control


def obs(m, d, xref, prev):
    x = xref.copy()                                           # reference blocks (time-indexed) from the recording
    x[0:29] = d.qpos[7:36]; x[29:58] = d.qvel[6:35]; x[58:61] = d.qvel[3:6]
    Rt = d.xmat[m.body("torso_link").id].reshape(3, 3); x[61:64] = Rt.T @ np.array([0, 0, -1.0])
    x[320:349] = prev
    return x


def bodies(m, d):
    ids = [m.body(n).id for n in ("pelvis", "torso_link", "left_ankle_roll_link", "right_ankle_roll_link", "left_wrist_yaw_link",
                                    "right_wrist_yaw_link", "left_knee_link", "right_knee_link")]
    return d.xpos[ids].copy()


_REF = {}
def ref_bodies(clip):
    """exact evaluator rule for library clips: reference global body positions (33 bodies) per control step, placed at the spawn."""
    pre = clip[:3]
    if pre not in ("fam", "dnc") or os.environ.get("REFSCORE", "1") != "1": return None
    if pre not in _REF:
        import torch
        name = {"fam": "familiar", "dnc": "dance"}[pre]
        _REF[pre] = torch.load(os.path.join(os.environ.get("G1_LIB", os.path.expanduser("~/g1_kimodo_data/m500")), f"lib_proto_eval_{name}.pt"), weights_only=False)
    z = _REF[pre]; mi = int(clip[3:]); s0 = int(z["length_starts"][mi]); nf = int(z["motion_num_frames"][mi]); mdt = float(z["motion_dt"][mi])
    return np.asarray(z["gts"][s0:s0 + nf], dtype=np.float64), mdt


def run(clip, cfg, verbose=False):
    m = mujoco.MjModel.from_binary_path(MODEL); d = mujoco.MjData(m)
    X = np.load(os.path.join(DATA, f"{clip}_x.npy")); QP = np.load(os.path.join(DATA, f"{clip}_qpos.npz"))["qpos"].astype(np.float64)
    dt = mujoco.MjData(m)
    d.qpos[:] = QP[0]; d.qvel[:] = 0; d.qvel[6:35] = X[0, 29:58]
    if os.environ.get("SPAWN_V", "0") == "1":                         # spawn with the teacher's initial pelvis velocity (clips start mid-motion)
        v = np.zeros(m.nv); mujoco.mj_differentiatePos(m, v, 0.02, QP[0], QP[1]); d.qvel[:6] = v[:6]; d.qvel[3:6] = X[0, 58:61]
    mujoco.mj_forward(m, d)
    if "pt" in cfg:                                           # any saved calculated policy (.pt), queried exactly as the evaluator does
        import torch, calc_policy
        pol = calc_policy.load(cfg["pt"]); y = calc_policy._ymeta()
        class _A:
            offset, scale, last = y["pd_action_offset"].numpy(), y["action_scale"].numpy(), {}
            def act(self, x):
                a = pol(torch.tensor(x[None], dtype=torch.float32))[0].numpy(); return a, pol.last_tau[0].numpy()
        w = _A()
    else:
        w = wbc.make(cfg)
    prev = np.zeros(29); errs = []; fell = None
    RB = ref_bodies(clip)
    if RB is not None:
        G, mdt = RB; d0 = mujoco.MjData(m); d0.qpos[:] = QP[0]; mujoco.mj_kinematics(m, d0); off = d0.xpos[1, :2] - G[0, 0, :2]
    MV = []
    for k in range(len(X)):
        x = obs(m, d, X[k], prev)
        a, tau = w.act(x); MV.append(w.last.get("move", "-"))
        tgt = w.offset + w.scale * a; prev = tgt
        d.ctrl[:] = tgt
        if RB is not None:
            f = k * 0.02 / mdt; i0 = min(int(f), len(G) - 2); a = min(f - i0, 1.0)
            R = (1 - a) * G[i0] + a * G[i0 + 1]; R = R.copy(); R[:, :2] += off
            e = np.linalg.norm(d.xpos[1:34] - R, axis=1).mean()                   # evaluator: mean over all 33 bodies vs reference
        else:
            dt.qpos[:] = QP[k]; mujoco.mj_kinematics(m, dt)
            e = np.linalg.norm(bodies(m, d) - bodies(m, dt), axis=1).mean()
        errs.append(e)
        if verbose and k % 10 == 0: print(f"  {k:3d} z {d.qpos[2]:.3f} err {e:.3f} stance {w.last.get('stance')} max|tau| {np.abs(tau).max():.0f}")
        if e > 0.5 or d.qpos[2] < 0.4: fell = k; break
        for _ in range(SUB): mujoco.mj_step(m, d)
    if os.environ.get("MOVES_OUT"):
        np.save(os.path.join(os.environ["MOVES_OUT"], f"{clip}_moves.npy"), np.array(MV))
    return fell, len(X), float(np.mean(errs)), float(np.max(errs))


if __name__ == "__main__":
    cfg = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
    clips = sys.argv[2:] or ["wave", "high5", "dance", "walk"]
    if clips == ["fam"]: clips = [f"fam{i:02d}" for i in range(21)]
    if clips == ["dnc"]: clips = [f"dnc{i:02d}" for i in range(30)]
    ok = 0; t0 = time.time()
    from multiprocessing import Pool
    with Pool(int(os.environ.get("PAR", "3"))) as pool:
        res = pool.starmap(run, [(c, cfg) for c in clips])
    for c, (fell, n, me, mx) in zip(clips, res):
        ok += fell is None
        print(f"{c:8s} {'PASS' if fell is None else f'fail@{fell}':9s} steps {n} mean err {me:.3f} max {mx:.3f}")
    print(f"{ok}/{len(clips)} pass  ({time.time() - t0:.1f} s)")

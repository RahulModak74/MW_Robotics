#!/usr/bin/env python3
"""convert_student.py - run the MW student (trained on the Unitree G1) on the indigenous robot WITHOUT retraining.

Dynamic similarity (lengths x s, masses x ms, same gravity and friction, time x sqrt(s)): a G1 policy is exact on the scaled robot if
  - observation: joint velocities and pelvis angular velocity x sqrt(s) (back into G1 units); angles, gravity reading, the
    reference blocks (time-indexed, played sqrt(s) faster) and the previous action are unchanged;
  - action: PD joint targets pass through unchanged (angles);
  - robot: kp x ms s, kd x ms s sqrt(s), torque limits x ms s, armature x ms s^2, joint friction x ms s, contact time constants
    x sqrt(s), contact widths/margins x s, physics step x sqrt(s) (50 Hz control -> 70.7 Hz).
Scoring: the evaluator's rule (mean 33-body position error vs the reference > 0.5 m fails) with lengths x s (0.25 m at s 0.5).

Deviations from exact similarity (the real-life tests), as env vars:
  CTRL_HZ=50       keep the G1's 50 Hz control loop on the small robot (physics step 1 ms x sqrt(s) still; SUB changes)
  TAU_CAP=<file>   per-joint torque limits (Nm, json list of 29) instead of the scaled G1 limits
  KP=<x>           multiply PD gains

    python3 convert_student.py <s> <M> [fam|dnc|clips...]      (s = 1 runs the plain G1 replica as the baseline)
"""
import os, sys, json, time
import numpy as np, mujoco, torch
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__))
TP = os.path.abspath(os.path.join(HERE, "..", ".."))                          # TRANSFER_POLICIES (paths: see ../../env.sh)
sys.path.insert(0, os.path.join(TP, "calculated")); sys.path.insert(0, os.path.join(TP, "fbw"))
import replay
STUDENT = os.environ.get("STUDENT", os.path.join(os.environ.get("STUDENTS", os.path.join(TP, "students")), "r7c_mwv3ctl_s100.pt"))
G1_MASS = None


def scaled_model(s, M):
    """the evaluator's compiled G1 model, every physical constant scaled for dynamic similarity."""
    m = mujoco.MjModel.from_binary_path(replay.MODEL)
    if s == 1.0 and M is None: return m, 1.0
    M0 = float(m.body_mass[:].sum()); ms = (M / M0) if M else s ** 3; rt = np.sqrt(s)
    m.body_pos[:] *= s; m.body_ipos[:] *= s; m.body_mass[:] *= ms; m.body_inertia[:] *= ms * s * s
    m.jnt_pos[:] *= s; m.jnt_margin[:] *= s
    m.geom_pos[:] *= s; m.geom_size[:] *= s; m.geom_margin[:] *= s; m.geom_gap[:] *= s; m.geom_rbound[:] *= s; m.geom_aabb[:] *= s
    m.site_pos[:] *= s; m.site_size[:] *= s
    for ref in (m.geom_solref, m.jnt_solref, m.dof_solref, m.pair_solref if m.npair else None):
        if ref is not None and len(ref): pos = ref[:, 0] > 0; ref[pos, 0] *= rt          # time constants (positive = timeconst form)
    for imp in (m.geom_solimp, m.jnt_solimp, m.dof_solimp, m.pair_solimp if m.npair else None):
        if imp is not None and len(imp): imp[:, 2] *= s                                   # transition width (a length)
    if m.npair: m.pair_margin[:] *= s; m.pair_gap[:] *= s
    m.dof_armature[:] *= ms * s * s; m.dof_damping[:] *= ms * s * rt; m.dof_frictionloss[:] *= ms * s
    m.actuator_gainprm[:, 0] *= ms * s; m.actuator_biasprm[:, 1] *= ms * s; m.actuator_biasprm[:, 2] *= ms * s * rt
    m.actuator_forcerange[:] *= ms * s; m.jnt_actfrcrange[:] *= ms * s
    m.opt.timestep *= rt
    # subtree masses (used by COM quantities)
    sub = m.body_mass.copy()
    for b in range(m.nbody - 1, 0, -1): sub[m.body_parentid[b]] += sub[b]
    m.body_subtreemass[:] = sub
    mujoco.mj_setConst(m, mujoco.MjData(m))
    return m, ms


class Student:
    def __init__(self):
        import student_prob, calc_policy
        self.net = student_prob.load(STUDENT); self.net.eval()
        y = calc_policy._ymeta(); self.offset, self.scale = y["pd_action_offset"].numpy(), y["action_scale"].numpy()

    @torch.no_grad()
    def act(self, x):
        return self.net(torch.tensor(x[None], dtype=torch.float32))[0].numpy().astype(np.float64)


def run(clip, s, M):
    m, ms = scaled_model(s, M); d = mujoco.MjData(m); rt = np.sqrt(s)
    X = np.load(os.path.join(replay.DATA, f"{clip}_x.npy")); QP = np.load(os.path.join(replay.DATA, f"{clip}_qpos.npz"))["qpos"].astype(np.float64)
    q0 = QP[0].copy(); q0[0:3] *= s
    if m.nq > 36: q0[36:39] *= s                                                          # the free object (scaled scene)
    d.qpos[:] = q0; d.qvel[:] = 0; d.qvel[6:35] = X[0, 29:58] / rt
    if os.environ.get("SPAWN_V", "1") == "1":                                              # spawn moving, as the recorded teacher run does
        v = np.zeros(m.nv); mg0 = mujoco.MjModel.from_binary_path(replay.MODEL); mujoco.mj_differentiatePos(mg0, v, 0.02, QP[0], QP[1])
        d.qvel[0:3] = v[0:3] * s / rt; d.qvel[3:6] = X[0, 58:61] / rt
    mujoco.mj_forward(m, d)
    hz = float(os.environ.get("CTRL_HZ", "0"))
    ctrl_dt = 0.02 * rt if hz <= 0 else 1.0 / hz                                           # exact similarity: 50 Hz x 1/sqrt(s)
    sub = max(1, int(round(ctrl_dt / m.opt.timestep)))
    if os.environ.get("TAU_CAP"):
        cap = np.array(json.load(open(os.environ["TAU_CAP"]))); m.actuator_forcerange[:29] = np.c_[-cap, cap]; m.actuator_forcelimited[:29] = 1
    if os.environ.get("KP"):
        k = float(os.environ["KP"]); m.actuator_gainprm[:29, 0] *= k; m.actuator_biasprm[:29, 1:3] *= k
    # reference torso rotation in the WORLD per step and block (recording: relative to the TEACHER's torso; rebuilt relative to ours)
    from wbc import tan_norm
    mg = mujoco.MjModel.from_binary_path(replay.MODEL); dg = mujoco.MjData(mg); tb = mg.body("torso_link").id
    RW = np.zeros((len(X), 4, 3, 3))
    for k in range(len(X)):
        dg.qpos[:] = QP[min(k, len(QP) - 1)]; mujoco.mj_kinematics(mg, dg); Rt0 = dg.xmat[tb].reshape(3, 3)
        for b in range(4): RW[k, b] = Rt0 @ tan_norm(X[k, 64 + 64 * b:70 + 64 * b].astype(np.float64))
    torso = m.body("torso_link").id
    pol = Student(); prev = X[0, 320:349].astype(np.float64).copy()
    G, mdt = replay.ref_bodies(clip); G = G * s
    d0 = mujoco.MjData(m); d0.qpos[:] = q0; mujoco.mj_kinematics(m, d0); off = d0.xpos[1, :2] - G[0, 0, :2]
    T = len(X) * 0.02 * rt; t = 0.0; errs = []
    while t < T - 1e-9:
        kr = min(int(round(t / (0.02 * rt))), len(X) - 1)                                   # reference block index at this time
        x = replay.obs(m, d, X[kr], prev); x[29:58] *= rt; x[58:61] *= rt                  # velocities back into G1 units
        Rt = d.xmat[torso].reshape(3, 3)
        for b in range(4):
            Rr = Rt.T @ RW[kr, b]; x[64 + 64 * b:70 + 64 * b] = np.r_[Rr[:, 0], Rr[:, 2]]   # reference relative to OUR torso
        a = pol.act(x); tgt = pol.offset + pol.scale * a; prev = tgt; d.ctrl[:] = tgt
        f = (t / rt) / mdt; i0 = min(int(f), len(G) - 2); al = min(f - i0, 1.0)            # reference at the equivalent G1 time
        R = (1 - al) * G[i0] + al * G[i0 + 1]; R = R.copy(); R[:, :2] += off
        e = np.linalg.norm(d.xpos[1:34] - R, axis=1).mean(); errs.append(e)
        if e > 0.5 * s or d.qpos[2] < 0.4 * s: return clip, int(t / (0.02 * rt)), len(X), float(np.mean(errs))
        for _ in range(sub): mujoco.mj_step(m, d)
        t += sub * m.opt.timestep
    return clip, None, len(X), float(np.mean(errs))


if __name__ == "__main__":
    s = float(sys.argv[1]); M = float(sys.argv[2]) if sys.argv[2] != "-" else None; clips = sys.argv[3:] or ["fam", "dnc"]
    names = []
    for c in clips:
        names += [f"fam{i:02d}" for i in range(21)] if c == "fam" else [f"dnc{i:02d}" for i in range(30)] if c == "dnc" else [c]
    t0 = time.time()
    with Pool(int(os.environ.get("PAR", "3"))) as p:
        res = p.starmap(run, [(c, s, M) for c in names])
    ok = {"fam": [0, 0], "dnc": [0, 0]}
    for c, fell, n, me in res:
        g = c[:3]; ok[g][1] += 1; ok[g][0] += fell is None
        if os.environ.get("VERBOSE"): print(f"{c} {'PASS' if fell is None else f'fail@{fell}'} of {n}  mean err {me:.3f}")
    tag = f"s={s} M={M} ctrl={os.environ.get('CTRL_HZ', 'similar')} cap={os.path.basename(os.environ.get('TAU_CAP', '-'))} kp={os.environ.get('KP', '1')}"
    tot = sum(v[0] for v in ok.values()); n = sum(v[1] for v in ok.values())
    print(f"{tag}: familiar {ok['fam'][0]}/{ok['fam'][1]}, dances {ok['dnc'][0]}/{ok['dnc'][1]}, total {tot}/{n}  ({time.time() - t0:.0f} s)")

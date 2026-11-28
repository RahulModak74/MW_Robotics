#!/usr/bin/env python3
"""gainlib.py - calculated gain library policy (design: design/DESIGN_GAIN_LIBRARY.md).

Build (calculated, no fitting):  python3 gainlib.py build <out.npz> clip:k [clip:k ...]
    For each operating point (a teacher-recorded state, used only as WHERE to linearise), finite-difference the EVALUATOR's own
    20 ms control step (1 kHz PD, target held, MuJoCo contacts) -> (A, B), weights from physical error limits (Bryson), discrete
    Riccati -> K (29 x 67). State = [pelvis z, roll, pitch, 29 joints | 35 velocities]; world x, y, yaw left out (neutral).

Run: cfg {"lib": "<abs npz>", ...wbc cfg...}. Per step:
    u_ff = reference joints + support/gravity torque / kp   (calc_band physics with PD and balance force OFF)
    PD target = u_ff + K (x_ref - x)                         (K replaces the diagonal joint PD and the balance force)
"""
import os, sys, json
import numpy as np, mujoco, scipy.linalg as sl
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import wbc
from wbc import WBC, tan_norm, Q, QD, W, GR, REF_Q1, REF_QD1

NV = 35
KEEP = np.array([i for i in range(2 * NV) if i not in (0, 1, 5)])      # drop world x, y and pelvis yaw
# Bryson: weight = 1 / (largest acceptable error)^2
LIM = dict(z=0.02, tilt=np.radians(3.0), leg=0.1, waist=0.1, arm=0.3, vel=1.0, u=0.3)


def weights(s_tilt=1.0, s_u=1.0):
    w = np.zeros(2 * NV)
    w[2] = 1 / LIM["z"] ** 2; w[3:5] = s_tilt / LIM["tilt"] ** 2
    w[6:18] = 1 / LIM["leg"] ** 2; w[18:21] = 1 / LIM["waist"] ** 2; w[21:35] = 1 / LIM["arm"] ** 2
    w[NV:] = 1 / LIM["vel"] ** 2
    return np.diag(w[KEEP]), np.eye(29) * s_u / LIM["u"] ** 2


def linearise(clip, k, eps=1e-4):
    import replay
    m = mujoco.MjModel.from_binary_path(replay.MODEL); d = mujoco.MjData(m)
    X = np.load(os.path.join(replay.DATA, f"{clip}_x.npy")); QP = np.load(os.path.join(replay.DATA, f"{clip}_qpos.npz"))["qpos"].astype(float)
    q0 = QP[k].copy(); v0 = np.zeros(m.nv); mujoco.mj_differentiatePos(m, v0, 0.02, QP[k - 1], QP[k]); u0 = X[k + 1, 320:349].astype(float)

    def step(z, u):
        q = q0.copy(); mujoco.mj_integratePos(m, q, np.r_[z[:NV], np.zeros(m.nv - NV)], 1.0)
        d.qpos[:] = q; d.qvel[:] = np.r_[v0[:NV] + z[NV:], v0[NV:]]; d.ctrl[:] = u; d.time = 0
        mujoco.mj_forward(m, d)
        for _ in range(replay.SUB): mujoco.mj_step(m, d)
        e = np.zeros(m.nv); mujoco.mj_differentiatePos(m, e, 1.0, q0, d.qpos); return np.r_[e[:NV], d.qvel[:NV] - v0[:NV]]
    base = step(np.zeros(2 * NV), u0); n = len(KEEP)
    A = np.zeros((n, n)); B = np.zeros((n, 29))
    for c, i in enumerate(KEEP):
        z = np.zeros(2 * NV); z[i] = eps; A[:, c] = ((step(z, u0) - base) / eps)[KEEP]
    for j in range(29):
        du = np.zeros(29); du[j] = eps; B[:, j] = ((step(np.zeros(2 * NV), u0 + du) - base) / eps)[KEEP]
    w, x, y, zq = q0[3:7]; yaw0 = np.arctan2(2 * (w * zq + x * y), 1 - 2 * (y * y + zq * zq))
    return A, B, dict(q0=q0[:7 + 29], v0=v0[:NV], u0=u0, yaw0=yaw0)


def solve(A, B, s_tilt=1.0, s_u=1.0):
    Qm, R = weights(s_tilt, s_u)
    P = sl.solve_discrete_are(A, B, Qm, R); K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
    return K, max(abs(np.linalg.eigvals(A))), max(abs(np.linalg.eigvals(A - B @ K)))


def _yaw(qb):
    w, x, y, z = qb; return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def _rotvec(R):
    ang = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
    if ang < 1e-8: return np.zeros(3)
    return ang / (2 * np.sin(ang)) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])


class LibWBC(WBC):
    """calc_band support physics as feed-forward + calculated LQR state feedback from the gain library."""

    def __init__(self, cfg):
        c = dict(cfg); c.update(kp_scale=0.0, kd_scale=0.0, bal=0.0)          # support/gravity only: K does the feedback
        super().__init__(c)
        z = np.load(cfg["lib"], allow_pickle=True)
        self.K = z["K"]; self.keys = z["key"]; self.yaw0 = z["yaw0"]           # K [M, 29, 67], key [M, 29] (operating joint angles)
        self.du_lim = float(cfg.get("du_lim", 0.5)); self.k_scale = float(cfg.get("k_scale", 1.0))
        self.last_mode = -1; self.last_dx = None

    def act(self, x):
        q, qd = x[Q].astype(np.float64), x[QD].astype(np.float64)
        if self.prev_q is None or np.abs(q - self.prev_q).max() > 0.3:
            self.k = 0; self.hold[:] = False; self.released[:] = False; self.sb_off[:] = 0
        self.prev_q = q.copy(); self.k += 1
        tau = self.torque(x)                                                    # leaves d at the current pose, qvel = estimate
        m, d = self.m, self.d
        st = self.last["stance"]
        rq1, rqd1 = x[REF_Q1].astype(np.float64), x[REF_QD1].astype(np.float64)
        # current state (pelvis tilt frame from the gravity reading, yaw arbitrary)
        Rp = d.xmat[1].reshape(3, 3).copy(); Rt = d.xmat[self.torso].reshape(3, 3).copy()
        soles = [self._sole(i)[0] for i in (0, 1)]
        h_cur = d.xpos[1][2] - np.mean([soles[i][2] for i in (0, 1) if st[i]] or [min(s[2] for s in soles)])
        vb = d.qvel[:6].copy(); yw = _yaw(d.qpos[3:7])
        # reference state: torso tilt from obs (reference torso relative to current torso), waist from reference joints
        R_tor_ref = Rt @ tan_norm(x[64:70].astype(np.float64))
        self._pose(rq1, x[GR].astype(np.float64))
        R_pt_ref = d.xmat[1].reshape(3, 3).T @ d.xmat[self.torso].reshape(3, 3)
        Rp_ref = R_tor_ref @ R_pt_ref.T
        sr = [self._sole(i)[0] for i in (0, 1)]
        h_ref = d.xpos[1][2] - np.mean([sr[i][2] for i in (0, 1) if st[i]] or [min(s[2] for s in sr)])
        Js = np.vstack([self._jac(i) for i in (0, 1) if st[i]] or [self._jac(0)])
        vref = np.linalg.lstsq(Js[:, :6], -Js[:, 6:] @ rqd1, rcond=None)[0]   # base velocity the reference implies with stance feet fixed
        e_rot = _rotvec(Rp.T @ Rp_ref)                                          # pelvis-local (free-joint angular tangent)
        if self.cfg.get("tilt_ref", "flat") == "flat":
            # FEASIBLE tilt target: the pelvis tilt the reference joints give with the stance sole(s) FLAT on the ground (the reference's
            # own torso lean is not followed - the teacher does not follow it either); height from the same flat pose
            gs, hs = [], []
            for i in (0, 1):
                if not st[i]: continue
                self._pose_flat(rq1, i); Rf = d.xmat[1].reshape(3, 3)
                gs.append(Rf.T @ np.array([0, 0, -1.0])); hs.append(d.xpos[1][2] - self._sole(i)[0][2])
            if gs:
                g_ref = np.mean(gs, 0); g_ref /= np.linalg.norm(g_ref); g_cur = Rp.T @ np.array([0, 0, -1.0])
                qe = wbc._quat_from_two(g_ref, g_cur); Re = np.zeros(9); mujoco.mju_quat2Mat(Re, qe)
                e_rot = _rotvec(Re.reshape(3, 3)); h_ref = float(np.mean(hs))
        # mode: nearest operating posture (step 0: one mode)
        j = int(np.argmin(np.linalg.norm(self.keys - q[None], axis=1))) if len(self.keys) > 1 else 0
        self.last_mode = j
        dv = vref - vb; c_, s_ = np.cos(self.yaw0[j] - yw), np.sin(self.yaw0[j] - yw)
        dv[:2] = np.array([[c_, -s_], [s_, c_]]) @ dv[:2]                       # world linear velocity into the operating point's yaw
        dx_full = np.r_[0.0, 0.0, h_ref - h_cur, e_rot, rq1 - q, dv, rqd1 - qd]
        dx = dx_full[KEEP]; self.last_dx = dx
        du = np.clip(self.k_scale * (self.K[j] @ dx), -self.du_lim, self.du_lim)
        target = rq1 + tau / self.kp_env + du                                   # u_ff: reference + support torque the env PD must add
        return (target - self.offset) / self.scale, tau


if __name__ == "__main__":
    if sys.argv[1] == "build":
        out = sys.argv[2]; s_tilt = float(os.environ.get("S_TILT", "1")); s_u = float(os.environ.get("S_U", "1"))
        Ks, keys, yaws = [], [], []
        for spec in sys.argv[3:]:
            clip, k = spec.split(":"); A, B, op = linearise(clip, int(k))
            K, ro, rc = solve(A, B, s_tilt, s_u)
            print(f"{spec}: open loop {ro:.3f} closed loop {rc:.3f}  |K| {np.linalg.norm(K):.1f}")
            Ks.append(K); keys.append(op["q0"][7:]); yaws.append(op["yaw0"])
        np.savez(out, K=np.array(Ks, np.float32), key=np.array(keys), yaw0=np.array(yaws))
        print("saved", out, f"{os.path.getsize(out) / 1024:.0f} kB")

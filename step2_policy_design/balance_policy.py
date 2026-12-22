"""balance_policy.py - MW* Bayesian balance policy for the Unitree G1. Teacher-free, no network, CPU only (NumPy + MuJoCo).

Same recipe as cpu_policy_trainer_standalone.py (a conjugate belief p' = W^T phi(p, T); act; add notes; refit), with the two parts that made
it fall replaced:

  PRIOR    was: every joint an isolated motor, torso tilt "persists", so the policy could not know that moving a joint moves the body.
           now: the robot's full equations of motion with both feet on the floor, linearised around its own standing equilibrium.
  HORIZON  was: 4 control steps (80 ms). now: 500 steps (10 s) by the Riccati recursion, still closed form.

What it reads is what a real G1 can measure: joint angles and speeds, torso spin and gravity direction (IMU). It never reads the pelvis position
or velocity: with both feet planted those follow from the joints and the IMU (matrix E below).

Scope: standing with both feet planted, while following slow whole-body references. It does not step, so a push beyond the feet's reach still
wins; stepping needs contact switching.                                                      *MW = Modak-Walawalkar
"""
import numpy as np
import mujoco
from cpu_policy_trainer_standalone import Belief, DT, F_B, F_G, F_Q, F_QD, F_T, F_W, NF, NJ, NY, REF0

L, R_ = slice(0, 6), slice(6, 12)                                  # hip pitch, roll, yaw, knee, ankle pitch, ankle roll
# found by a random search on 0-1 m/s shoves in four directions (22 Dec 2026); payloads, weak motors, noise and delay were not in the search
COST = dict(w_q=19.2, w_qd=0.00243, w_w=0.334, w_g=3.81, w_cp=15.3, r_T=3.77, w_ankle=0.00302, steps=500)


def stance(crouch=0.669):
    """Standing pose [29]: the deployed policy's own rest pose, ankles set so that the soles are flat."""
    q = np.zeros(NJ); hip = -0.4664 * crouch
    for s in (L, R_):
        q[s] = [hip, 0, 0, crouch, -(hip + crouch), 0]
    q[15:19] = [0.2, 0.2, 0.0, 0.6]; q[22:26] = [0.2, -0.2, 0.0, 0.6]
    return q


def reference(t, period=4.0, squat=0.06, arm=0.3):
    """Slow squat plus an arm wave: feet stay flat. Joint angles and speeds [29], [29]. Fades in over the first 2 s."""
    f = lambda u: min(u / 2.0, 1.0) * np.array([squat * np.sin(2 * np.pi * u / period), arm * np.sin(2 * np.pi * u / period + 1.0)])
    def pose(u):
        a, b = f(max(u, 0.0)); q = stance(0.669 + a); q[15] += b; q[22] -= b; return q
    return pose(t), (pose(t + 1e-4) - pose(t - 1e-4)) / 2e-4


class Linear:
    """Full equations of motion, linearised by central differences around the standing equilibrium found by simulation."""

    def __init__(self, sim, q0, cost=COST):
        self.sim, self.m, self.nv = sim, sim.m, sim.m.nv
        d = sim.d; sim.reset(q=q0); self.d2 = mujoco.MjData(self.m)
        self.T0 = q0 + self._static_torque(d) / sim.kp                 # joint sag under gravity, compensated
        self._around(d)
        for _ in range(3):                                             # settle under the first gain, then linearise at the true equilibrium
            gain = BalancePolicy(self, cost)
            sim.reset(q=q0)
            for k in range(400):
                T = gain.hold(self.proprio(d)); sim.step(T)
            self.T0 = T.copy(); self._around(d)

    def _static_torque(self, d):
        m = self.m; mujoco.mj_forward(m, d); bias = d.qfrc_bias.copy()      # gravity load of every joint, feet carrying the weight equally
        J = np.zeros((2, 6, m.nv))
        for i, f in enumerate(self.sim.feet):
            mujoco.mj_jacBody(m, d, J[i, :3], J[i, 3:], f)
        Jc = J.reshape(12, m.nv); lam = np.linalg.lstsq(Jc[:, :6].T, bias[:6], rcond=None)[0]
        return (bias - Jc.T @ lam)[self.sim.dof]

    def proprio(self, d):
        s = self.sim; keep, s.d = s.d, d
        try: return s._obs()[:64]
        finally: s.d = keep

    def cp(self, d):
        """capture point relative to the middle of the soles (m)"""
        s = self.sim; mujoco.mj_subtreeVel(self.m, d); c, v = d.subtree_com[s.pelvis], d.subtree_linvel[s.pelvis]
        mid = np.mean([d.xpos[f] + d.xmat[f].reshape(3, 3) @ [0.039, 0, 0] for f in s.feet], 0)
        return (c - mid)[:2] + v[:2] * np.sqrt(max(c[2] - mid[2], 0.3) / 9.81)

    def _around(self, d):
        m, nv, d2 = self.m, self.nv, self.d2; q0, v0, w0 = d.qpos.copy(), d.qvel * 0, d.qacc_warmstart.copy()
        def load(dx):
            d2.qpos[:] = q0; d2.qvel[:] = v0 + dx[nv:]; mujoco.mj_integratePos(m, d2.qpos, dx[:nv], 1.0); d2.qacc_warmstart[:] = w0
        def step(dx, dT):
            load(dx); d2.ctrl[self.sim.act_idx] = self.T0 + dT
            for _ in range(self.sim.decim): mujoco.mj_step(m, d2)
            o = np.zeros(2 * nv); mujoco.mj_differentiatePos(m, o[:nv], 1.0, q0, d2.qpos); o[nv:] = d2.qvel - v0; return o
        def look(dx):
            load(dx); mujoco.mj_forward(m, d2); return np.concatenate([self.proprio(d2), self.cp(d2)])
        n, e = 2 * nv, 1e-5; I = np.eye(n) * e; J = np.eye(NJ) * e; z, zT = np.zeros(n), np.zeros(NJ)
        A = np.stack([(step(I[i], zT) - step(-I[i], zT)) / (2 * e) for i in range(n)], 1)
        B = np.stack([(step(z, J[i]) - step(z, -J[i])) / (2 * e) for i in range(NJ)], 1)
        O = np.stack([(look(I[i]) - look(-I[i])) / (2 * e) for i in range(n)], 1); C, Ccp = O[:64], O[64:]
        load(z); mujoco.mj_forward(m, d2); Jf = np.zeros((2, 6, nv))
        for i, f in enumerate(self.sim.feet): mujoco.mj_jacBody(m, d2, Jf[i, :3], Jf[i, 3:], f)
        Jf = Jf.reshape(12, nv); Z = np.zeros((12, nv)); w = 3.0       # planted feet: Jf dq = 0, Jf dv = 0
        E = np.linalg.lstsq(np.vstack([C, w * np.block([[Jf, Z], [Z, Jf]])]), np.vstack([np.eye(64), np.zeros((24, 64))]), rcond=1e-9)[0]
        self.p0 = self.proprio(d2); self.A, self.B, self.Ccp = C @ A @ E, C @ B, Ccp @ E
        self.q_eq, self.full = q0, (A, B, C, E)

    def prior(self, trust=200.0, trust_bias=0.05):
        """(M0, L0, a0, b0) for Belief: mean = these physics, precision = `trust` pseudo-samples per input at its usual size."""
        M0 = np.zeros((NF, NY)); M0[:64] = self.A.T; M0[F_T] = self.B.T; M0[F_B] = self.p0 - self.A @ self.p0 - self.B @ self.T0
        sc = np.zeros(NF); sc[F_Q] = 0.1; sc[F_QD] = 0.5; sc[F_W] = 0.3; sc[F_G] = 0.1; sc[64:67] = 0.3; sc[F_T] = 0.1; sc[F_B] = 1.0
        K = np.full((NF, NY), trust); K[F_B] = trust_bias
        s2 = np.concatenate([np.full(29, 1e-6), np.full(29, 1e-3), np.full(3, 1e-3), np.full(3, 1e-6)]); a0 = np.full(NY, 2.0)
        return M0, K * sc[:, None] ** 2, a0, a0 * s2


class BalancePolicy:
    """T = T* + (q_ref - q0) + K (p_ref - p): one 29 x 64 gain, solved from the belief. act(x, lo, hi) as MPC; pilot(X) for the flight computer."""

    def __init__(self, lin, cost=COST):
        self.lin, self.c = lin, cost; self.p0, self.T0, self.Ccp = lin.p0, lin.T0, lin.Ccp
        self.build(np.vstack([lin.A.T, np.zeros((3, 64)), lin.B.T, (lin.p0 - lin.A @ lin.p0 - lin.B @ lin.T0)[None]]))

    def build(self, W):
        c = self.c; A, B, b = W[:64].T, W[F_T].T, W[F_B]
        q = np.zeros(64); q[F_Q] = c["w_q"]; q[F_QD] = c["w_qd"]; q[F_W] = c["w_w"]; q[F_G] = c["w_g"]
        Q = np.diag(q) + c["w_cp"] * self.Ccp.T @ self.Ccp; Rm = c["r_T"] * np.eye(NJ)
        # ankle torque = kp (T - q) - kd qd: too much of it tips the foot onto its edge, where the planted-feet physics ends. Price it.
        s = self.lin.sim; an = [4, 5, 10, 11]; Hp = np.zeros((4, 64)); Ht = np.zeros((4, NJ))
        for i, j in enumerate(an): Hp[i, j], Hp[i, 29 + j], Ht[i, j] = -s.kp[j], -s.kd[j], s.kp[j]
        Q = Q + c["w_ankle"] * Hp.T @ Hp; Rm = Rm + c["w_ankle"] * Ht.T @ Ht; N = c["w_ankle"] * Hp.T @ Ht; P = Q.copy()
        for _ in range(c["steps"]):                                     # Riccati: each pass looks one more 20 ms step ahead
            F = B.T @ P @ A + N.T; G = np.linalg.solve(Rm + B.T @ P @ B, F); P = Q + A.T @ P @ A - F.T @ G; P = (P + P.T) / 2
        self.K = G; self.radius = float(np.abs(np.linalg.eigvals(A - B @ G)).max())
        # equilibrium of the learned dynamics nearest the stance: an unknown load moves it, the notes find it through b
        r = A @ self.p0 + B @ self.T0 + b - self.p0; M = np.hstack([A - np.eye(64), B])
        S = np.concatenate([1 / np.sqrt(q + 1e-3), np.full(NJ, 1.0)])   # allowed to move: cheap directions first
        z = -S * np.linalg.lstsq(M * S, r, rcond=1e-6)[0]; self.ps, self.Ts = self.p0 + z[:64], self.T0 + z[64:]
        return self

    def hold(self, p):
        return self.Ts + self.K @ (self.ps - p)

    def __call__(self, X):
        X = np.asarray(X, float); dq = X[:, REF0 + 35:REF0 + 64] - self.p0[F_Q]; dv = X[:, REF0 + 6:REF0 + 35]
        e = self.ps[None] - X[:, :64]; e[:, F_Q] += dq; e[:, F_QD] += dv
        return self.Ts + dq + e @ self.K.T

    def act(self, x, lo, hi):
        return np.clip(self(x[None])[0], lo, hi)


def save(path, lin, bel, log, cost=COST):
    import torch
    pol = BalancePolicy(lin, cost).build(bel.W)
    torch.save(dict(kind="mw_balance", W=bel.W, s2=bel.s2, cost=cost, p0=lin.p0, T0=lin.T0, Ccp=lin.Ccp, kp=lin.sim.kp, kd=lin.sim.kd,
                    K=pol.K, ps=pol.ps, Ts=pol.Ts, T_lo=lin.sim.lo, T_hi=lin.sim.hi, n_notes=int(bel.n), log=log), path)
    return pol


def load(path):
    """policy from a checkpoint alone: no simulator, no equations, just the saved gain"""
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=False); pol = BalancePolicy.__new__(BalancePolicy)
    if ck.get("kind") != "mw_balance": raise SystemExit(f"{path} is not a balance checkpoint: make one with train_balance.py")
    pol.p0, pol.K, pol.ps, pol.Ts, pol.c = ck["p0"], ck["K"], ck["ps"], ck["Ts"], ck["cost"]
    return pol, ck

"""cpu_policy_trainer_standalone.py - TEACHER-FREE MW Bayesian policy trainer, CPU only.

Pure NumPy + MuJoCo (no ProtoMotions, no GPU, no RL, no teacher). Reuses the exact
formula from full_cpu_trainer_mw_bayesian.py:

  Dynamics belief  p_{t+1} = W^T phi(p_t, T_t) + noise,
  phi = [q, qd, w_torso, g_torso, g x w, T (PD joint targets), 1]   (NF=97, NY=64)

  Conjugate Normal-Inverse-Gamma per output. Prior MEAN = exact discretised PD +
  gravity physics; prior PRECISION = how much we trust it (pseudo-samples).
  Learning = adding sufficient statistics (Sxx, Sxy, Syy, n); refit = closed form.

  Policy = closed-form H-step MPC on the posterior mean: quadratic laws
  (track reference joint angles/velocities, torso upright, low spin, smooth targets),
  joint limits as a hard projection. One (29H x 29H) solve precomputed per refit.

Rounds: act in MuJoCo with the current belief -> add the transition notes -> refit.
Round 0 acts on the physics prior alone (zero data). Report per-round tracking /
balance / prediction metrics so you can see learning happen on the CPU.

Usage (from this dir):
    python3 cpu_policy_trainer_standalone.py [--rounds 6] [--steps 400] \
        [--xml /path/to/g1_holo_compat.xml] [--prior linear|eom]
Env: MWB_ROUNDS, MWB_STEPS, MWB_H (4), MWB_NOISE (0.03 rad), MWB_SEED (0),
     MWB_PAYLOAD (kg on torso), MWB_DISTURB (N push on torso at step 200).
"""
import os, sys, json, time, argparse
import numpy as np

try:
    import mujoco
except ImportError as e:
    raise SystemExit("mujoco is required: pip install mujoco") from e

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ----------------------------- observation layout (349) -----------------------
# proprio 0:64 = q 0:29, qd 29:58, torso ang vel 58:61, gravity in torso frame 61:64
# future ref blocks (+1,+2,+4,+8 steps) at 64..320: [6 rel torso rot, 29 ref qd, 29 ref q]
# previous targets 320:349
DT = 0.02
NJ = 29
NF, NY = 97, 64
F_Q, F_QD, F_W, F_G, F_C, F_T, F_B = slice(0, 29), slice(29, 58), slice(58, 61), slice(61, 64), slice(64, 67), slice(67, 96), 96
REF0 = 64
PREV = slice(320, 349)
KEYS = ["noisy_reduced_coords_obs", "noisy_mimic_reduced_coords_target_poses", "historical_previous_processed_actions"]


def env_i(k, d, cast=float):
    return cast(os.environ.get(k, d))


# --------------------------------- math ---------------------------------------

def expm2(A):
    """matrix exponential of a small matrix (scaling and squaring + Taylor)."""
    s = max(0, int(np.ceil(np.log2(max(np.abs(A).sum(1).max(), 1e-12)))) + 4)
    X = A / 2.0 ** s; E = np.eye(len(A)); term = np.eye(len(A))
    for k in range(1, 20):
        term = term @ X / k; E = E + term
    for _ in range(s):
        E = E @ E
    return E


def features(x):
    """x [B,349] -> current proprio p [B,64] and phi without target block (filled by caller)."""
    p = x[:, :64]
    phi = np.zeros((len(x), NF)); phi[:, :64] = p
    phi[:, F_C] = np.cross(p[:, F_G], p[:, F_W]); phi[:, F_B] = 1.0
    return p, phi


def refs(x, H):
    """reference joint angles/velocities for look-ahead steps 1..H from obs future blocks."""
    blk = lambda b: (x[REF0 + 64 * b + 35: REF0 + 64 * b + 64],
                     x[REF0 + 64 * b + 6:  REF0 + 64 * b + 35])
    at = {1: blk(0), 2: blk(1), 4: blk(2), 8: blk(3)}
    out = []
    for k in range(1, H + 1):
        if k in at:
            out.append(at[k])
        elif k > 8:
            out.append(at[8])
        else:
            lo = max(s for s in at if s < k); hi = min(s for s in at if s > k); w = (k - lo) / (hi - lo)
            out.append(tuple((1 - w) * at[lo][i] + w * at[hi][i] for i in range(2)))
    return out


class Belief:
    """Per-output Normal-Inverse-Gamma linear-Gaussian dynamics. Learning = additions."""

    def __init__(self, M0, L0, a0, b0):
        self.M0, self.L0, self.a0, self.b0 = M0, L0, a0, b0
        self.Sxx = np.zeros((NF, NF)); self.Sxy = np.zeros((NF, NY)); self.Syy = np.zeros(NY); self.n = 0
        self.refit()

    def add(self, Phi, Y):
        self.Sxx += Phi.T @ Phi; self.Sxy += Phi.T @ Y; self.Syy += (Y ** 2).sum(0); self.n += len(Phi)

    def refit(self):
        self.W = np.zeros((NF, NY)); self.s2 = np.zeros(NY); self.Linv_diag = np.zeros((NF, NY))
        for j in range(NY):
            L0 = np.diag(self.L0[:, j]); Ln = L0 + self.Sxx
            m = np.linalg.solve(Ln, L0 @ self.M0[:, j] + self.Sxy[:, j])
            an = self.a0[j] + self.n / 2
            bn = self.b0[j] + 0.5 * (self.Syy[j] + self.M0[:, j] @ L0 @ self.M0[:, j] - m @ Ln @ m)
            self.W[:, j] = m; self.s2[j] = max(bn, 1e-12) / (an - 1)
            self.Linv_diag[:, j] = np.diag(np.linalg.inv(Ln))
        return self

    def predict(self, Phi):
        return Phi @ self.W


class MPC:
    """Closed-form H-step MPC on the belief's mean dynamics (linear in p and T)."""

    def __init__(self, cfg):
        self.c = cfg; self.H = cfg["H"]

    def build(self, W):
        H, c = self.H, self.c
        A = W[:64].T; B = W[F_T].T                       # p' = A p + B T + (bias + cross)
        P = [np.eye(64)]
        for _ in range(H):
            P.append(A @ P[-1])
        self.P = P; self.A, self.B = A, B
        Su = np.zeros((64 * H, NJ * H))
        for k in range(1, H + 1):
            for i in range(k):
                Su[64 * (k - 1):64 * k, NJ * i:NJ * (i + 1)] = P[k - 1 - i] @ B
        self.Su = Su
        q = np.zeros(64); q[F_Q] = c["w_q"]; q[F_QD] = c["w_qd"]; q[F_W] = c["w_w"]; q[F_G] = c["w_g"]
        self.Qd = np.tile(q, H)
        D = np.eye(NJ * H) - np.eye(NJ * H, k=-NJ)       # target differences (first row: T_0 - T_prev)
        self.D = D
        Hm = Su.T @ (self.Qd[:, None] * Su) + c["r_smooth"] * D.T @ D + c["r_ref"] * np.eye(NJ * H)
        self.Hinv = np.linalg.inv(Hm)
        self.Wc, self.Wb = W[F_C].T, W[F_B]
        return self

    def act(self, x, lo, hi):
        H, c = self.H, self.c
        p = x[:64]; cross = np.cross(p[F_G], p[F_W]); cst = self.Wc @ cross + self.Wb
        sx = np.zeros(64 * H); acc = p.copy(); off = np.zeros(64)
        for k in range(1, H + 1):                          # free response (no targets)
            off = self.A @ off + cst
            sx[64 * (k - 1):64 * k] = self.P[k] @ p + off
        rf = refs(x, H); r = np.zeros(64 * H); qref = np.concatenate([a for a, _ in rf])
        for k, (qa, qv) in enumerate(rf):
            r[64 * k:64 * k + 29] = qa; r[64 * k + 29:64 * k + 58] = qv; r[64 * k + 61:64 * k + 64] = c["g_des"]
        d0 = np.zeros(NJ * H); d0[:NJ] = x[PREV]
        rhs = self.Su.T @ (self.Qd * (r - sx)) + c["r_smooth"] * self.D.T @ d0 + c["r_ref"] * qref
        U = self.Hinv @ rhs
        return np.clip(U[:NJ], lo, hi)


def physics_prior(kp, kd, I, s2_out):
    """prior mean (physics) and prior precision (pseudo-samples x feature scale^2) per output."""
    M0 = np.zeros((NF, NY)); K = np.full((NF, NY), 2.0); K[F_B] = 0.01
    for j in range(NJ):
        Ac = np.array([[0, 1], [-kp[j] / I[j], -kd[j] / I[j]]]); Bc = np.array([0.0, kp[j] / I[j]])
        Ad = expm2(Ac * DT); Bd = np.linalg.solve(Ac, (Ad - np.eye(2)) @ Bc)
        M0[F_Q.start + j, j], M0[F_QD.start + j, j], M0[F_T.start + j, j] = Ad[0, 0], Ad[0, 1], Bd[0]
        M0[F_Q.start + j, 29 + j], M0[F_QD.start + j, 29 + j], M0[F_T.start + j, 29 + j] = Ad[1, 0], Ad[1, 1], Bd[1]
        for col in (j, 29 + j):
            K[[F_Q.start + j, F_QD.start + j, F_T.start + j], col] = 30.0
    for i in range(3):
        M0[F_W.start + i, 58 + i] = 1.0; K[F_W.start + i, 58 + i] = 10.0        # torso spin persists
        M0[F_G.start + i, 61 + i] = 1.0; K[F_G.start + i, 61 + i] = 30.0         # gravity direction persists
        M0[F_C.start + i, 61 + i] = DT; K[F_C.start + i, 61 + i] = 30.0          # g' = g + dt (g x w)
    scale = np.zeros(NF); scale[F_Q] = 0.5; scale[F_QD] = 3.0; scale[F_W] = 1.5; scale[F_G] = 0.7
    scale[F_C] = 1.0; scale[F_T] = 0.5; scale[F_B] = 1.0
    L0 = K * scale[:, None] ** 2
    a0 = np.full(NY, 2.0); b0 = a0 * s2_out
    return M0, L0, a0, b0


CFG = dict(H=4, w_q=1.0, w_qd=0.01, w_w=0.02, w_g=1.0, g_des=np.array([0.0, 0.0, -1.0]), r_smooth=0.05, r_ref=0.01)
ECFG = dict(H=4, eps=0.02, w_q=1.0, w_qd=0.005, w_tilt=4.0, w_spin=0.02, w_cp=2.0, r=0.02, cp_tol=0.05)


# ----------------------------- robot / MuJoCo wiring --------------------------

DOF_NAMES = ["left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
             "left_ankle_pitch_joint", "left_ankle_roll_joint",
             "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint",
             "right_ankle_pitch_joint", "right_ankle_roll_joint",
             "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
             "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
             "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
             "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
             "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint"]
FEET = ("left_ankle_roll_link", "right_ankle_roll_link")


class G1Sim:
    """Thin MuJoCo wrapper for the G1: standing balance + reference tracking."""

    def __init__(self, xml, payload=0.0):
        self.mj = mujoco
        s = mujoco.MjSpec.from_file(xml)
        # strip meshes (may be LFS pointers) like g1_kin.load_mj does
        for g in list(s.geoms):
            if g.type == mujoco.mjtGeom.mjGEOM_MESH:
                s.delete(g)
        for ms in list(s.meshes):
            s.delete(ms)
        f = s.worldbody.add_geom(); f.name = "floor"; f.type = mujoco.mjtGeom.mjGEOM_PLANE; f.size = [10, 10, 0.1]
        self.m = s.compile()
        self.d = mujoco.MjData(self.m)
        self.jid = [self.m.joint(n).id for n in DOF_NAMES]
        self.qad = [int(self.m.jnt_qposadr[j]) for j in self.jid]
        self.dof = [int(self.m.jnt_dofadr[j]) for j in self.jid]
        self.lo = self.m.jnt_range[self.jid, 0].astype(np.float64)
        self.hi = self.m.jnt_range[self.jid, 1].astype(np.float64)
        act_of = {int(self.m.actuator_trnid[i, 0]): i for i in range(self.m.nu)}
        self.act_idx = [act_of[j] for j in self.jid]
        self.torso = self.m.body("torso_link").id
        self.pelvis = self.m.body("pelvis").id
        self.feet = [self.m.body(f).id for f in FEET]
        # joint inertia (incl. armature) for the physics prior
        Mmat = np.zeros((self.m.nv, self.m.nv))
        mujoco.mj_forward(self.m, self.d)
        mujoco.mj_fullM(self.m, self.d, Mmat)
        self.I = np.diag(Mmat)[self.dof]
        # deployment action map: joint target = off + sc * action
        import yaml
        y = yaml.safe_load(open(os.path.expanduser(
            "~/EXPERIMENTA_ROBOTICA/third_party/ProtoMotions/data/pretrained_models/motion_tracker/"
            "g1-bones-deploy/compiled_models/unified_pipeline.yaml")))["control"]
        self.kp = np.array(y["stiffness"], dtype=np.float64)
        self.kd = np.array(y["damping"], dtype=np.float64)
        self.off = np.array(y["pd_action_offset"], dtype=np.float64)
        self.sc = np.array(y["action_scale"], dtype=np.float64)
        # [FIX 1] the XML's actuators are torque motors (Nm); this code sends joint targets (rad). Without this, 0.25 rad became 0.25 Nm and the
        # robot was unpowered. Make each motor a PD position servo with the deployed gains; its torque limit (actuatorfrcrange) stays.
        for j, a in enumerate(self.act_idx):
            self.m.actuator_gainprm[a, 0] = self.kp[j]
            self.m.actuator_biastype[a] = mujoco.mjtBias.mjBIAS_AFFINE
            self.m.actuator_biasprm[a, :3] = [0.0, -self.kp[j], -self.kd[j]]
            self.m.actuator_ctrllimited[a] = 0
        if payload:
            self.m.body_mass[self.torso] += payload
            mujoco.mj_setConst(self.m, self.d)
            print(f"WORLD has +{payload} kg on the torso", flush=True)
        self.decim = max(1, int(round(0.02 / self.m.opt.timestep)))
        print(f"G1Sim: nv={self.m.nv} nu={self.m.nu} dt={self.m.opt.timestep} decim={self.decim} "
              f"I range [{self.I.min():.3f},{self.I.max():.3f}] kg m^2", flush=True)

    def reset(self, q=None, qd=None):
        self.d.qpos[:] = 0; self.d.qvel[:] = 0
        # root: position 0, quat identity (w=1 at index 3)
        self.d.qpos[3] = 1.0
        if q is not None:
            self.d.qpos[self.qad] = q
        if qd is not None:
            self.d.qvel[self.dof] = qd
        mujoco.mj_forward(self.m, self.d)
        self.d.qpos[2] -= min(self.d.xpos[f][2] for f in self.feet) - 0.0349      # [FIX 4] start with the soles on the floor, not in the air
        mujoco.mj_forward(self.m, self.d)
        return self._obs()

    def step(self, T):
        """T: [29] joint targets (radians). Apply as PD targets via ctrl map, step decim times."""
        self.d.ctrl[self.act_idx] = T
        for _ in range(self.decim):
            self.mj.mj_step(self.m, self.d)
        return self._obs()

    def _gravity_in_torso(self):
        R = self.d.xmat[self.torso].reshape(3, 3)
        return -R[2]                  # [FIX 2] unit "down" in the torso frame; it was in m/s^2 while the policy's goal is (0, 0, -1)

    def _spin_in_torso(self):
        v = np.zeros(6); self.mj.mj_objectVelocity(self.m, self.d, self.mj.mjtObj.mjOBJ_XBODY, self.torso, v, 1)
        return v[:3]

    def _obs(self, ref_q=None, ref_qd=None, prev_T=None):
        """Build the 349-d observation from current sim state + references."""
        x = np.zeros(349)
        q = self.d.qpos[self.qad]; qd = self.d.qvel[self.dof]
        x[F_Q] = q; x[F_QD] = qd
        x[F_W] = self._spin_in_torso()          # [FIX 3] the torso's own spin; it was the pelvis's
        x[F_G] = self._gravity_in_torso()
        # gravity rotates with torso feature (g x w) computed in features()
        if ref_q is None:
            ref_q = q.copy(); ref_qd = np.zeros(29)
        if prev_T is None:
            prev_T = np.zeros(29)
        # four future ref blocks (+1,+2,+4,+8): hold reference constant (simple standing/slow motion ref)
        for b in range(4):
            base = REF0 + 64 * b
            x[base + 6: base + 35] = ref_qd        # ref dof vel
            x[base + 35: base + 64] = ref_q        # ref dof pos
        x[PREV] = prev_T
        return x

    def state(self):
        return dict(q=self.d.qpos[self.qad].copy(), qd=self.d.qvel[self.dof].copy(),
                    root_z=float(self.d.qpos[2]), torso_id=self.torso)


# ----------------------------- reference motion --------------------------------

def make_reference(t, period=4.0):
    """Standing reference: quiet stand (hips/knees slightly flexed) with a very slow sway."""
    q = np.zeros(29); qd = np.zeros(29)
    # quiet stand: slight knee/hip flexion so the robot is not fully locked
    q[3] = 0.25; q[9] = 0.25                           # knees
    q[0] = 0.05; q[6] = -0.05                          # hips
    a = 0.03 * np.sin(2 * np.pi * t / period)          # very slow sway
    q[0] += a; q[6] -= a
    aw = 0.1 * np.sin(2 * np.pi * t / period + 1.0)    # gentle arm wave
    q[15] = aw; q[22] = -aw
    return q, qd


# ----------------------------- EOM prior (optional, from full trainer) ---------

class EOMPrior:
    """Iron-clad prior: full equations of motion integrated on a private model copy,
    with a residual conjugate belief on what the equations get wrong."""

    def __init__(self, m_prior, decim, jid, act_idx, feet, torso, root, cfg):
        import mujoco as mj
        self.mj, self.m, self.decim, self.c = mj, m_prior, decim, cfg
        self.d2 = mj.MjData(m_prior)
        self.qad = [int(m_prior.jnt_qposadr[j]) for j in jid]
        self.dof = [int(m_prior.jnt_dofadr[j]) for j in jid]
        self.act, self.feet, self.torso, self.root = act_idx, feet, torso, root
        self.ny = 29 + 29 + 2 + 3 + 2
        w = np.concatenate([np.full(29, cfg["w_q"]), np.full(29, cfg["w_qd"]),
                            np.full(2, cfg["w_tilt"]), np.full(3, cfg["w_spin"]), np.full(2, cfg["w_cp"])])
        self.Q = np.tile(w, cfg["H"])
        M0 = np.zeros((NF, 58)); L0 = np.full((NF, 58), 5.0 * 0.5 ** 2); L0[F_B] = 1.0
        self.res = Belief.__new__(Belief); self.res_dims = 58
        self.res.M0, self.res.L0, self.res.a0, self.res.b0 = M0, L0, np.full(58, 2.0), \
            2.0 * np.concatenate([np.full(29, 1e-6), np.full(29, 1e-4)])
        self.res.Sxx = np.zeros((NF, NF)); self.res.Sxy = np.zeros((NF, 58)); self.res.Syy = np.zeros(58); self.res.n = 0
        self._refit_res()

    def _refit_res(self):
        r = self.res; r.W = np.zeros((NF, 58)); r.s2 = np.zeros(58)
        for j in range(58):
            L0 = np.diag(r.L0[:, j]); Ln = L0 + r.Sxx
            mj = np.linalg.solve(Ln, r.Sxy[:, j]); r.W[:, j] = mj
            r.s2[j] = max(r.b0[j] + 0.5 * (r.Syy[j] - mj @ Ln @ mj), 1e-12) / (r.a0[j] + r.n / 2 - 1)

    def load(self, d):
        d2 = self.d2; d2.time = d.time; d2.qpos[:] = d.qpos; d2.qvel[:] = d.qvel
        d2.act[:] = d.act; d2.qacc_warmstart[:] = d.qacc_warmstart

    def feat(self):
        mj, m, d2 = self.mj, self.m, self.d2
        mj.mj_forward(m, d2); mj.mj_subtreeVel(m, d2)
        R = d2.xmat[self.torso].reshape(3, 3)
        com, vcom = d2.subtree_com[self.root], d2.subtree_linvel[self.root]
        fz = np.array([d2.xpos[f][2] for f in self.feet]); wts = np.exp(-(fz - fz.min()) / 0.02); wts /= wts.sum()
        st = (wts[:, None] * np.array([d2.xpos[f] for f in self.feet])).sum(0)
        h = max(com[2] - st[2], 0.3)
        cp = (com[:2] - st[:2]) + vcom[:2] / np.sqrt(9.81 / h)
        n = np.linalg.norm(cp); cp = cp * max(0.0, n - self.c["cp_tol"]) / max(n, 1e-9)
        return np.concatenate([d2.qpos[self.qad], d2.qvel[self.dof], R[:2, 2], d2.qvel[3:6], cp])

    def rollout(self, d, Tseq):
        self.load(d); ys = []
        for T in Tseq:
            self.d2.ctrl[self.act] = T
            for _ in range(self.decim):
                self.mj.mj_step(self.m, self.d2)
            ys.append(self.feat())
        return np.concatenate(ys)

    def act_on(self, d, x, lo, hi):
        c, H = self.c, self.c["H"]
        rf = refs(x, H); Tn = np.stack([np.clip(qa, lo, hi) for qa, _ in rf])
        ystar = np.concatenate([np.concatenate([qa, qv, np.zeros(2), np.zeros(3), np.zeros(2)]) for qa, qv in rf])
        y0 = self.rollout(d, Tn)
        if self.res.n:
            _, phi = features(x[None]); phi[0, F_T] = Tn[0]; y0[:58] += (phi @ self.res.W)[0]
        G = np.zeros((len(y0), NJ))
        for i in range(NJ):
            Tp = Tn.copy(); Tp[:, i] += c["eps"]; G[:, i] = (self.rollout(d, Tp) - y0) / c["eps"]
        A = G.T @ (self.Q[:, None] * G) + c["r"] * np.eye(NJ)
        dT = np.linalg.solve(A, G.T @ (self.Q * (ystar - y0)))
        T0 = np.clip(Tn[0] + dT, lo, hi)
        self.last_pred = self.rollout(d, T0[None])[:58]
        return T0

    def note(self, x, T0, x_next):
        _, phi = features(x[None]); phi[0, F_T] = T0; r = x_next[:58] - self.last_pred
        self.res.Sxx += phi.T @ phi; self.res.Sxy += phi.T @ r[None]; self.res.Syy += r ** 2; self.res.n += 1
        return r


# ----------------------------- trainer ----------------------------------------

def train(rounds=6, steps=400, xml=None, prior="linear", payload=0.0, disturb=0.0, seed=0,
          out_dir=None, name="mwcpu_standalone"):
    import copy
    rng = np.random.default_rng(seed)
    if xml is None:
        xml = os.path.expanduser("~/ProtoMotions/protomotions/data/assets/mjcf/g1_holo_compat.xml")
    sim = G1Sim(xml, payload=payload)
    m, d = sim.m, sim.d

    s2_out = np.concatenate([np.full(29, 0.01 ** 2), np.full(29, 0.5 ** 2),
                             np.full(3, 0.3 ** 2), np.full(3, 0.02 ** 2)])
    cfg = dict(CFG, H=env_i("MWB_H", 4, int))
    bel = Belief(*physics_prior(sim.kp, sim.kd, sim.I, s2_out))
    mpc = MPC(cfg).build(bel.W)
    noise = env_i("MWB_NOISE", 0.03, float)

    eom = None
    if prior == "eom":
        m_prior = copy.deepcopy(m)
        ecfg = dict(ECFG, H=cfg["H"])
        eom = EOMPrior(m_prior, sim.decim, sim.jid, sim.act_idx, sim.feet, sim.torso, sim.pelvis, ecfg)
        print("EOM prior enabled (iron-clad equations of motion)", flush=True)

    out_dir = out_dir or os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs")
    os.makedirs(out_dir, exist_ok=True)
    log = []; t_all = time.time()
    prev_T = np.zeros(29)
    kin_steps = env_i("MWB_KIN_STEPS", 200, int)

    def obs_now(ref_q, ref_qd):
        return d_obs  # set by caller

    def run(tag, n, mode, ref_q, ref_qd, eom=None):
        nonlocal prev_T
        X, T, EP, RZ, UP, ends = [], [], [], [], [], []
        ep, ep_len, t0 = 0, 0, time.time()
        PR = []
        for k in range(n):
            t = k * DT
            rq, rqd = make_reference(t)
            x = sim._obs(rq, rqd, prev_T)
            if k == 0:
                qd_ = d.qpos[sim.qad]
                print(f"  [{tag}] obs vs MuJoCo joint angles max|diff| {np.abs(x[F_Q] - qd_).max():.4f}", flush=True)
            if mode == "kin":
                Tt = np.clip(x[REF0 + 35: REF0 + 64], sim.lo, sim.hi)   # baseline: target = reference pose
            elif mode == "eom":
                Tt = eom.act_on(d, x, sim.lo, sim.hi); PR.append(eom.last_pred)
            else:
                Tt = mpc.act(x, sim.lo, sim.hi)
            Tx = np.clip(Tt + noise * rng.standard_normal(NJ), sim.lo, sim.hi) if (noise > 0 and mode != "eom") else Tt
            # optional torso push disturbance
            if disturb and k == 200:
                d.qvel[3:6] += np.array([disturb, 0.0, 0.0])
            x_next = sim.step(Tx)
            if eom is not None:
                eom.note(x, Tx, x_next)                              # residual note: actual - equations
            X.append(x); T.append(Tx); EP.append(ep)
            RZ.append(sim.state()["root_z"])
            up = 1.0 - 2.0 * (d.qpos[4] ** 2 + d.qpos[5] ** 2)
            UP.append(up)
            ep_len += 1
            fell = RZ[-1] < 0.45 or UP[-1] < 0.5
            if fell:
                ends.append((ep_len, True)); ep += 1; ep_len = 0
                sim.reset(q=rq, qd=np.zeros(29)); prev_T = np.zeros(29)
            prev_T = Tx
        X = np.array(X); T = np.array(T); EP = np.array(EP)
        same = EP[:-1] == EP[1:]
        if same.any():
            _, Phi = features(X[:-1][same]); Phi[:, F_T] = T[:-1][same]
            Y = X[1:][same][:, :64]
            pred_rmse = np.sqrt(((bel.predict(Phi) - Y) ** 2).mean(0))
        else:
            Phi = np.zeros((0, NF)); Y = np.zeros((0, NY)); pred_rmse = np.zeros(NY)
        track = np.abs(X[:, F_Q] - X[:, REF0 + 35: REF0 + 64]).mean()
        rec = dict(round=tag, steps=int(n), episodes=int(len(ends)), falls=int(sum(f for _, f in ends)),
                   mean_ep_steps=float(np.mean([l for l, _ in ends])) if ends else float(n),
                   steps_to_fall_median=float(np.median([l for l, f in ends if f])) if any(f for _, f in ends) else None,
                   track_err_rad=float(track), upright_mean=float(np.mean(UP)), root_z_mean=float(np.mean(RZ)),
                   pred_rmse_q=float(pred_rmse[F_Q].mean()), pred_rmse_qd=float(pred_rmse[F_QD].mean()),
                   pred_rmse_g=float(pred_rmse[F_G].mean()), transitions=int(len(Phi)),
                   secs=round(time.time() - t0, 1), notes_before=int(bel.n),
                   eom_res_notes=int(eom.res.n) if eom is not None else 0)
        print(f"[{tag}] " + json.dumps(rec), flush=True)
        return Phi, Y, rec

    # kinematic baseline first
    Phi, Y, rec = run("kinematic", kin_steps, "kin", *make_reference(0.0))
    log.append(rec)

    if prior == "eom":
        for r in range(rounds):
            Phi, Y, rec = run(f"eom_round{r}", steps, "eom", *make_reference(r * DT * steps), eom=eom)
            log.append(rec)
        ck = dict(kind="mwcpu_eom", cfg=ecfg)
    else:
        # baseline data are notes too
        bel.add(Phi, Y); bel.refit()
        for r in range(rounds):
            mpc.build(bel.W)
            Phi, Y, rec = run(f"round{r}{'_prior_only' if r == 0 else ''}", steps, "mpc",
                              *make_reference(r * DT * steps))
            rec["notes_before"] = int(bel.n); log.append(rec)
            bel.add(Phi, Y); bel.refit()
        mpc.build(bel.W)
        ck = dict(kind="mwcpu", W=bel.W, s2=bel.s2, cfg=cfg, pd_offset=sim.off, pd_scale=sim.sc,
                  T_lo=sim.lo, T_hi=sim.hi, n_notes=int(bel.n),
                  stats=dict(Sxx=bel.Sxx, Sxy=bel.Sxy, Syy=bel.Syy, n=bel.n),
                  prior=dict(M0=bel.M0, L0=bel.L0, a0=bel.a0, b0=bel.b0))

    path = os.path.join(out_dir, f"{name}.pt")
    import torch
    torch.save(ck, path)
    json.dump(log, open(os.path.join(out_dir, f"{name}_rounds.json"), "w"), indent=1)
    print(f"saved {path} ({ck.get('n_notes', 'n/a')} notes, {(time.time() - t_all) / 60:.1f} min total)", flush=True)
    return ck, log


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--xml", default=None)
    ap.add_argument("--prior", default="linear", choices=["linear", "eom"])
    ap.add_argument("--payload", type=float, default=0.0)
    ap.add_argument("--disturb", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--name", default="mwcpu_standalone")
    a = ap.parse_args()
    train(rounds=a.rounds, steps=a.steps, xml=a.xml, prior=a.prior, payload=a.payload,
          disturb=a.disturb, seed=a.seed, out_dir=a.out_dir, name=a.name)

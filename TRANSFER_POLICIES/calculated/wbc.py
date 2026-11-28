#!/usr/bin/env python3
"""wbc.py - calculated whole-body inverse dynamics policy for the G1 (no weights, no training).

Same query as a trained policy: forward(obs[349]) -> normalized action[29] for ProtoMotions' bm_pd_action.
The robot's MJCF is used only as a rigid-body calculator (mass matrix, Coriolis+gravity, Jacobians), as Pinocchio would be on hardware.

Per control step (50 Hz):
 1. Pelvis orientation from the torso gravity reading + waist joints (yaw is irrelevant for the dynamics).
 2. Stance feet = feet whose sole is within `contact_h` of the lowest sole (along gravity).
 3. Base velocity from the no-slip condition of the stance feet: J_c [v_b; qd] = 0 (least squares).
 4. One weighted least-squares solve over unknowns z = [a (6+29), F (6 per foot)]:
      floating-base Newton-Euler (base rows):  M_b a - J_cb^T F = -h_b            (hard)
      stance feet do not accelerate:            J_c a = 0                          (hard)
      swing foot carries no wrench:             F_swing = 0                        (hard)
      joint task:   a_j = qdd_ref + kp (q_ref - q) + kd (qd_ref - qd)              (soft)
      balance task: horizontal COM accel = omega^2 (com - cop_des) with cop_des pulling the capture point back to its reference
      wrench regularisation: small forces' tangential parts, centre of pressure near the sole centre.
 5. Unilateral / centre-of-pressure limits: a stance foot that would pull is dropped; CoP is clipped to the sole.
 6. tau = M_j a + h_j - J_cj^T F, clipped to effort limits; returned as the PD target that makes the env PD deliver tau.
"""
import os, sys
import numpy as np, torch, mujoco
from scipy.optimize import lsq_linear
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from g1_kin import load_mj, DOF_NAMES
from calc_policy import _ymeta

G = 9.81
FUT = (1, 2, 4, 8)                                       # the 4 future reference blocks are +1, +2, +4, +8 control steps ahead (verified)
Q, QD, W, GR = slice(0, 29), slice(29, 58), slice(58, 61), slice(61, 64)
REF_QD1, REF_Q1, REF_QD2, REF_Q2 = slice(70, 99), slice(99, 128), slice(134, 163), slice(163, 192)
SOLE_C = np.array([0.039, 0.0, -0.035])                 # sole centre in the ankle-roll frame (from the foot collision capsules)
SOLE_X, SOLE_Y = (-0.050, 0.125), (-0.033, 0.033)       # sole extent about the ankle-roll origin (x) and the centre line (y)

DEFAULT = dict(kp_j=100.0, kd_j=20.0, ff=1.0, w_j=1.0, w_com=10.0, k_dcm=2.0, w_hard=1e3, w_f=1e-6, w_cop=1e-2,
               contact_h=0.02, dt=0.02, xi_max=0.10, a_max=200.0, lift_h=0.06, land_steps=10, land_kp=1.0, mu=0.7, mz_max=10.0, fz_max=1.5, mode="wbc", bal=1.0, kp_scale=3.0, kd_scale=1.7, unload=1, min_load=0.1, xi_ref_tilt=0, gate=1, gate_tol=0.0, gate_max=15, bal_hold=1.0, preview=0, step_k=0.0, step_lim=0.4, plan_corner=0, cone=0, mu_plan=0.5, ref_own=0, ref_own_vel=0, xi_band=0.0, hip_k=0.0, hip_lim=0.3, ref_band=0.0, ref_lim=0.4, arm_ff=0.0, swing_v=0.0, vgain=1.0, band_v=9.0, anchor_one=0, swing_track=0, swing_blk=1, swing_gain=1.0, catchup=0, catchup_v=0.3, catchup_frac=0.5, xidot=1.0, veto=0, veto_m=0.05, veto_max=10, planner=0, plan_kp=0.4, edge=0, edge_tol=0.01, gate_ahead=0, hold_ik=0, shift_ik=0, shift_rate=0.02, band_ss=0.0, swing_kp=1.0, sit_back=0, sb_cap=0.0, sb_rate=0.02, sb_lim=0.4, sb_ankle=1, sb_land=0, flat_foot=0.0, ff_lim=0.3, land_ik=0, li_cap=-0.03, kp_trunk=1.0, ori_k=0.0, ori_lim=0.3, ori_sgn=1.0, ori_d=0.0, w_hbal=1.0, pred=0.0, kd_ref=1.0, wb_ff=0.0, wb_legs=1.0, wb_base=1.0, wb_w=1.0, wb_rx=1.0, wb_lag=0, wb_swing=0, ol_n=0, ol_k=0.0, ol_p=0.0, ol_lim=0.3, ol_leak=1.0, ol_int=1)


def _quat_from_two(u, v):
    """unit quaternion (wxyz) rotating unit vector u onto unit vector v."""
    c = np.cross(u, v); d = float(np.dot(u, v))
    if d < -0.999999: return np.array([0.0, 1.0, 0.0, 0.0])
    q = np.array([1.0 + d, *c]); return q / np.linalg.norm(q)


def tan_norm(v):
    """ProtoMotions' 6-number rotation: rotated x axis, rotated z axis -> rotation matrix."""
    x = v[0:3] / np.linalg.norm(v[0:3]); z = v[3:6] - (x @ v[3:6]) * x; z /= np.linalg.norm(z)
    return np.stack([x, np.cross(z, x), z], 1)


class WBC:
    def __init__(self, cfg=None):
        self.cfg = dict(DEFAULT); self.cfg.update(cfg or {})
        self.m = load_mj(); self.d = mujoco.MjData(self.m)
        self.m.opt.gravity[:] = [0, 0, -G]
        self.feet = [self.m.body(n).id for n in ("left_ankle_roll_link", "right_ankle_roll_link")]
        self.torso = self.m.body("torso_link").id
        self.qadr = np.array([self.m.jnt_qposadr[self.m.joint(n).id] for n in DOF_NAMES])
        self.vadr = np.array([self.m.jnt_dofadr[self.m.joint(n).id] for n in DOF_NAMES])
        assert list(self.vadr) == list(range(6, 35))
        y = _ymeta(); self.kp_env, self.kd_env = y["stiffness"].numpy(), y["damping"].numpy()
        self.effort, self.scale, self.offset = y["effort_limits"].numpy(), y["action_scale"].numpy(), y["pd_action_offset"].numpy()
        self.last = {}; self.prev_q = None; self.k = 0; self.mass = float(self.m.body_mass.sum())
        self.safe_rq = None; self.veto_k = 0; self.margin = 0.0
        self.d2 = mujoco.MjData(self.m)
        self.hold_rel = [None, None]; self.sb_off = np.zeros(15); self.last_sb = 0.0
        self.ol_off = np.zeros(15); self.ol_tgt = np.zeros(15); self.ol_acc = []; self.ol_cnt = 0; self.last_ol = 0.0
        self._refc = [None] * 4; self._refo = [None] * 4; self._refh = [None] * 4; self.hold = np.zeros(2, bool); self.released = np.zeros(2, bool); self.q_hold = [np.zeros(6), np.zeros(6)]; self.hold_k = [0, 0]

    # -- state reconstruction --------------------------------------------------------------------------------------------------
    def _pose(self, q, g_torso, g_pelvis=None):
        m, d = self.m, self.d
        d.qpos[:] = 0; d.qpos[3] = 1; d.qpos[self.qadr] = q
        mujoco.mj_kinematics(m, d)
        gp = d.xmat[self.torso].reshape(3, 3) @ g_torso if g_pelvis is None else g_pelvis.copy(); gp /= np.linalg.norm(gp)   # "down" in the pelvis frame
        self.gp = gp
        d.qpos[3:7] = _quat_from_two(gp, np.array([0, 0, -1.0]))                        # pelvis orientation (up to yaw)
        mujoco.mj_kinematics(m, d)
        soles = np.array([d.xpos[b] + d.xmat[b].reshape(3, 3) @ SOLE_C for b in self.feet])
        d.qpos[2] += 1.0 - soles[:, 2].min()                                            # lift off the floor: no spurious contacts
        mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)                              # mj_jac needs cdof/subtree_com from mj_comPos

    def _pose_flat(self, q, i):
        """reference joints q posed with stance foot i LEVEL on the ground (foot frame = world frame): the posture's own statics,
        independent of how our torso happens to be tilted right now."""
        m, d = self.m, self.d
        d.qpos[:] = 0; d.qpos[3] = 1; d.qpos[self.qadr] = q; mujoco.mj_kinematics(m, d)
        qb = np.zeros(4); mujoco.mju_mat2Quat(qb, d.xmat[self.feet[i]].reshape(3, 3).T.flatten())
        d.qpos[3:7] = qb; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)

    def _sit_back(self, rq, st):
        """sit-back (calculated): joint offset (legs + waist, stance feet fixed) that moves the flat-foot COM of the reference posture
        back to at most sb_cap ahead of the stance sole centre(s); 2 Gauss-Newton steps. The teacher does this on dance starts."""
        c, m, d = self.cfg, self.m, self.d
        i0 = int(np.argmax(st)); off = np.zeros(15); q = rq.copy()
        for _ in range(2):
            self._pose_flat(q, i0)
            sc = np.mean([self._sole(i)[0] for i in (0, 1) if st[i]], 0)
            f = d.subtree_com[1][0] - sc[0]
            if f <= c["sb_cap"]: break
            Jcm = np.zeros((3, m.nv)); mujoco.mj_jacSubtreeCom(m, d, Jcm, 1)
            rows = [np.sqrt(c["w_hard"]) * self._jac(i) for i in (0, 1) if st[i]] + [Jcm[:1]]
            b = np.r_[np.zeros(6 * int(st.sum())), c["sb_cap"] - f]
            A = np.vstack(rows)[:, :21].copy()
            if not c["sb_ankle"]: A[:, [6 + 4, 6 + 5, 6 + 10, 6 + 11]] = 0                 # hip strategy: ankles keep the reference (no spare ankle torque)
            dv = A.T @ np.linalg.solve(A @ A.T + 1e-4 * np.eye(len(b)), b)
            off = np.clip(off + dv[6:21], -c["sb_lim"], c["sb_lim"]); q = rq.copy(); q[0:15] += off
        return off

    def _sole(self, i):
        b = self.feet[i]; R = self.d.xmat[b].reshape(3, 3).copy()                          # copy: xmat is overwritten by the next pose
        return self.d.xpos[b] + R @ SOLE_C, R

    def _jac(self, i):
        p, _ = self._sole(i); jp = np.zeros((3, self.m.nv)); jr = np.zeros((3, self.m.nv))
        mujoco.mj_jac(self.m, self.d, jp, jr, p, self.feet[i]); return np.vstack([jp, jr])

    def _com(self, q, g_torso):
        self._pose(q, g_torso); mujoco.mj_comPos(self.m, self.d)
        return self.d.subtree_com[1].copy(), [self._sole(i)[0] for i in (0, 1)]

    def ref_stance(self, x, k):
        """stance flags of the reference frame k (0..3 = +1..+4 steps): sole-centre heights with the REFERENCE's own tilt
        (obs block k carries the reference torso rotation relative to the current torso, tangent-normal; verified against the
        teacher's real contacts: 100 % of frames on wave/high5, 87 % dance, 69 % walk)."""
        o = 64 + 64 * k
        g_ref = tan_norm(x[o:o + 6].astype(np.float64)).T @ x[GR].astype(np.float64)
        self._pose(x[o + 35:o + 64].astype(np.float64), g_ref); mujoco.mj_comPos(self.m, self.d)
        S = [self._sole(i) for i in (0, 1)]
        if self.cfg["plan_corner"]:                                                       # a foot is in stance while any sole corner (toe/heel) is down
            CR = [np.array([cx, cy, 0.0]) for cx in (SOLE_X[0] - SOLE_C[0], SOLE_X[1] - SOLE_C[0]) for cy in SOLE_Y]
            h = np.array([min((s_[0] + s_[1] @ p)[2] for p in CR) for s_ in S])
        else:
            h = np.array([s_[0][2] for s_ in S])
        st = h - h.min() < self.cfg["contact_h"]
        self._refh[k] = h.copy()
        self._refo[k] = (self.d.subtree_com[1].copy(), S)                                  # reference posed with its OWN tilt
        if self.cfg["preview"]:                                                          # COM/soles for the preview: one consistent frame (current tilt)
            self._pose(x[o + 35:o + 64].astype(np.float64), None, g_pelvis=self.gp_now); mujoco.mj_comPos(self.m, self.d)
            S = [self._sole(i) for i in (0, 1)]
        self._refc[k] = (self.d.subtree_com[1].copy(), S)
        return st

    @staticmethod
    def _anchor(S, use):
        """anchor point (mean of the used soles) and a yaw-only frame from their mean forward axis."""
        p = np.mean([S[i][0] for i in (0, 1) if use[i]], 0)
        fx = np.sum([S[i][1][:, 0] for i in (0, 1) if use[i]], 0); fx[2] = 0; fx /= max(np.linalg.norm(fx), 1e-9)
        return p, np.array([[fx[0], -fx[1]], [fx[1], fx[0]]])                         # 2x2: columns = forward, left

    # -- one control step ------------------------------------------------------------------------------------------------------
    def torque(self, x, landing=False):
        c, m, d = self.cfg, self.m, self.d
        q, qd, g_t = x[Q].astype(np.float64), x[QD].astype(np.float64), x[GR].astype(np.float64)
        rq1, rqd1, rqd2 = x[REF_Q1].astype(np.float64), x[REF_QD1].astype(np.float64), x[REF_QD2].astype(np.float64)

        # contact plan from the reference, per frame: now (+1) and the next 3 frames (look-ahead for unloading a foot about to lift)
        self._pose(q, g_t); self.gp_now = self.gp.copy()                                # current pelvis tilt: one frame for all preview poses
        plan = np.array([self.ref_stance(x, k) for k in range(4)])                      # [4, 2]
        if c["swing_v"] > 0:
            # a foot that slides relative to the other foot in the reference (> swing_v m/s over blocks +1 -> +4) is swinging even if low:
            # the higher of the two is the swing foot (calculated in the left foot's yaw frame of each block)
            def relf(k):
                _, Sk = self._refo[k]; p, R = self._anchor(Sk, np.array([True, False])); return R.T @ (Sk[1][0][:2] - p[:2])
            vrel = np.linalg.norm(relf(2) - relf(0)) / ((FUT[2] - FUT[0]) * c["dt"])
            if vrel > c["swing_v"]:
                hi = int(np.argmax(self._refh[0])); plan[0, hi] = False; plan[1, hi] = False
            self.last_vrel = vrel
        st_r = plan[0]
        load = plan.mean(0)                                                              # 1 = stays loaded, ->0 = lifting within 160 ms (blocks +1,+2,+4,+8)
        # reference COM relative to its support, from the reference pose with the reference tilt
        g_ref = tan_norm(x[64:70].astype(np.float64)).T @ g_t
        com_r, soles_r = self._com(rq1, g_t if self.cfg["xi_ref_tilt"] == 0 else g_ref)       # same frame as the measured xi
        sup_r = np.mean([soles_r[i] for i in (0, 1) if st_r[i]], 0)

        # balance-consistent reference (calculated, feed-forward): if the reference posture's own COM lies outside the support polygon
        # shrunk by ref_band, shift leg + waist joints (feet fixed) so its COM comes back inside, then track that corrected posture
        if c["ref_band"] > 0 and st_r.any():
            from scipy.spatial import ConvexHull
            self._pose(rq1, g_t); mujoco.mj_comPos(m, d)
            CR = [np.array([cx, cy, 0.0]) for cx in (SOLE_X[0] - SOLE_C[0], SOLE_X[1] - SOLE_C[0]) for cy in SOLE_Y]
            Sr = [self._sole(i) for i in (0, 1)]
            pts = np.array([(Sr[i][0] + Sr[i][1] @ p)[:2] for i in (0, 1) if st_r[i] for p in CR])
            comr = d.subtree_com[1][:2].copy(); tgt = comr.copy()
            try:
                eq = ConvexHull(pts).equations
                for _ in range(3):
                    viol = eq[:, :2] @ tgt + eq[:, 2] + c["ref_band"]; j = int(np.argmax(viol))
                    if viol[j] <= 0: break
                    tgt = tgt - viol[j] * eq[j, :2]
            except Exception:
                pass
            dc = tgt - comr
            if np.linalg.norm(dc) > 1e-4:
                Jcr = np.zeros((3, m.nv)); mujoco.mj_jacSubtreeCom(m, d, Jcr, 1)
                rows = [np.sqrt(c["w_hard"]) * self._jac(i) for i in (0, 1) if st_r[i]] + [Jcr[:2]]
                rhs = [np.zeros(6) for i in (0, 1) if st_r[i]] + [dc]
                A = np.vstack(rows)[:, np.r_[0:21]]; b = np.concatenate(rhs)
                dv = A.T @ np.linalg.solve(A @ A.T + 1e-4 * np.eye(len(b)), b)
                rq1 = rq1.copy(); rq1[0:15] += np.clip(dv[6:], -c["ref_lim"], c["ref_lim"])
                com_r, soles_r = self._com(rq1, g_t)
                self.last_reffix = float(np.linalg.norm(dc))

        # sit-back: rate-limited toward the calculated offset (zero when off or not needed), so switching functions never jolts
        want = self._sit_back(rq1, st_r) if (c["sit_back"] and st_r.any()) else np.zeros(15)
        # sb_land: during the spawn drop (first sb_land calls, feet not yet loaded) the legs can be re-placed freely: apply the whole
        # offset at once, so the robot LANDS with its feet under the sat-back COM (what the teacher does in its first 3-8 steps)
        rate = 9.0 if self.k <= c["sb_land"] else c["sb_rate"]
        self.sb_off += np.clip(want - self.sb_off, -rate, rate)
        if np.abs(self.sb_off).max() > 1e-6:
            rq1 = rq1.copy(); rq1[0:15] += self.sb_off; com_r, soles_r = self._com(rq1, g_t)
        self.last_sb = float(np.abs(self.sb_off).max())

        self._pose(q, g_t)
        soles = [self._sole(i) for i in (0, 1)]
        z = np.array([s[0][2] for s in soles])
        ground = z - z.min() < c["contact_h"]                                           # feet physically down now (no-slip for the velocity estimate)
        stance = (st_r | self.hold) & (z - z.min() < c["lift_h"])                      # plan from the reference (+ gated feet); veto a clearly lifted foot
        if not stance.any(): stance = ground.copy()
        Jc = [self._jac(i) for i in (0, 1)]
        Js = np.vstack([Jc[i] for i in (0, 1) if (ground[i] or not ground.any())])
        # base velocity: the observation's angular rate IS the pelvis free-joint angular velocity (verified in-sim: obs[58:61] == qvel[3:6]);
        # only the pelvis linear velocity is estimated, from the stance feet not slipping
        wb = x[W].astype(np.float64)
        vlin = np.linalg.lstsq(Js[:, :3], -(Js[:, 3:6] @ wb + Js[:, 6:] @ qd), rcond=None)[0]
        vb = np.concatenate([vlin, wb])
        d.qvel[:6] = vb; d.qvel[6:] = qd
        mujoco.mj_forward(m, d)
        M = np.zeros((m.nv, m.nv)); mujoco.mj_fullM(m, d, M)
        h = d.qfrc_bias.copy()
        Jc = [self._jac(i) for i in (0, 1)]
        com = d.subtree_com[1].copy(); Jcom = np.zeros((3, m.nv)); mujoco.mj_jacSubtreeCom(m, d, Jcom, 1)
        vcom = Jcom @ d.qvel

        # landing placement (calculated): during the spawn drop the base cannot rotate (no contact), so the legs alone place the feet:
        # both soles LEVEL in the world and moved forward until the COM is li_cap ahead of the sole centre (negative = behind).
        # The robot then lands already sat back; the landed leg offset becomes the sit-back offset that is held afterwards.
        if c["land_ik"] and self.k <= c["land_ik"]:
            m2 = self.d2; m2.qpos[:] = d.qpos; mujoco.mj_kinematics(m, m2); mujoco.mj_comPos(m, m2)
            ql = q[0:12].copy()
            for _ in range(3):
                m2.qpos[self.qadr[0:12]] = ql; mujoco.mj_kinematics(m, m2); mujoco.mj_comPos(m, m2)
                S2 = [(m2.xpos[b] + m2.xmat[b].reshape(3, 3) @ SOLE_C, m2.xmat[b].reshape(3, 3).copy()) for b in self.feet]
                sc = 0.5 * (S2[0][0] + S2[1][0]); fx = S2[0][1][:, 0] + S2[1][1][:, 0]; fx[2] = 0; fx /= np.linalg.norm(fx)
                dx = (m2.subtree_com[1] - sc)[:2] @ fx[:2] - c["li_cap"]
                for i in (0, 1):
                    p_t = S2[i][0] + np.r_[fx[:2] * dx, 0.0]
                    Rt = S2[i][1]; dR_ = np.eye(3)
                    # level: rotate the sole so its z axis is world-up (minimal rotation), keep yaw
                    zc = Rt[:, 2]; ax = np.cross(zc, [0, 0, 1.0]); sn = np.linalg.norm(ax)
                    dw = (ax / sn) * np.arcsin(min(sn, 1.0)) if sn > 1e-9 else np.zeros(3)
                    jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv)); mujoco.mj_jac(m, m2, jp, jr, S2[i][0], self.feet[i])
                    Jl = np.vstack([jp, jr])[:, 6 + 6 * i:12 + 6 * i]
                    dq = Jl.T @ np.linalg.solve(Jl @ Jl.T + 1e-4 * np.eye(6), np.r_[p_t - S2[i][0], dw])
                    ql[6 * i:6 * i + 6] += np.clip(dq, -0.3, 0.3)
            rq1 = rq1.copy(); rqd1 = rqd1.copy(); rq1[0:12] = ql; rqd1[0:12] = 0
            self.sb_off[:] = 0; self.sb_off[0:12] = ql - x[REF_Q1][0:12]; self.last_li = float(dx)

        # flat foot (calculated): a stance foot on the ground must lie flat; its ankle pitch/roll target = current angle minus the sole's
        # measured tilt (torso gravity + FK), so a heel or edge that lifted is put back down instead of the robot balancing on the toe
        if c["flat_foot"]:
            rq1 = rq1.copy(); rqd1 = rqd1.copy()
            for i in (0, 1):
                if not (stance[i] and ground[i]): continue
                Rs = soles[i][1]; pit = np.arctan2(-Rs[2, 0], Rs[2, 2]); rol = np.arctan2(Rs[2, 1], Rs[2, 2])
                jp, jr = 6 * i + 4, 6 * i + 5
                rq1[jp] = rq1[jp] + c["flat_foot"] * (np.clip(q[jp] - pit, rq1[jp] - c["ff_lim"], rq1[jp] + c["ff_lim"]) - rq1[jp])
                rq1[jr] = rq1[jr] + c["flat_foot"] * (np.clip(q[jr] - rol, rq1[jr] - c["ff_lim"], rq1[jr] + c["ff_lim"]) - rq1[jr])
                rqd1[jp] = 0.0; rqd1[jr] = 0.0
            self.last_tilt = [float(np.degrees(np.arctan2(-soles[i][1][2, 0], soles[i][1][2, 2]))) for i in (0, 1)]

        # FBW2 gate (calculated): a foot the plan wants to lift stays planted until the capture point is inside the other sole
        sup0 = np.mean([soles[i][0] for i in (0, 1) if stance[i]], 0)
        om = np.sqrt(G / max(com[2] - sup0[2], 0.3)); xi_abs = com[:2] + vcom[:2] / om
        target = None
        if c["catchup"]:
            # catch-up gate (calculated): while the body is far slower than the reference body (spawned at rest into a moving clip),
            # keep a foot that is still on the ground planted so the wide double-support base can accelerate the COM; release when
            # the COM speed along the reference velocity reaches catchup_frac of it, or after gate_max steps
            keep = plan[0] & plan[2] & ground
            if not keep.any(): keep = ground.copy()
            if keep.any():
                i0 = int(np.argmin(np.where(keep, self._refh[0], 9.0))); sel = np.array([i0 == 0, i0 == 1])
                pa_, Ra_ = self._anchor(soles, sel)
                def relc(k):
                    comk, Sk = self._refc[k]; pk, Rk = self._anchor(Sk, sel); return Rk.T @ (comk[:2] - pk[:2])
                vref_w = Ra_ @ ((relc(2) - relc(0)) / ((FUT[2] - FUT[0]) * c["dt"]))
                sp = np.linalg.norm(vref_w); along = vcom[:2] @ vref_w / max(sp, 1e-6)
                self.catch_ratio = along / max(sp, 1e-6)
                for i in (0, 1):
                    lifting = (not st_r[i]) and ground[i] and ground[1 - i]
                    if lifting and sp > c["catchup_v"] and self.catch_ratio < c["catchup_frac"] and self.hold_k[i] < c["gate_max"]:
                        if not self.hold[i]: self.q_hold[i] = q[6 * i:6 * i + 6].copy(); self.hold_k[i] = 0
                        self.hold[i] = True; self.hold_k[i] += 1; stance[i] = True
                    elif not lifting:
                        self.hold[i] = False
                        if st_r[i]: self.hold_k[i] = 0
                    else:
                        self.hold[i] = False
        for i in (0, 1):
            if c["catchup"]: continue
            j = 1 - i
            stays = plan[:, i].all() if c["gate_ahead"] else st_r[i]                        # gate_ahead: gate as soon as ANY block in 160 ms lifts it
            if stays: self.hold[i] = False; self.released[i] = False; continue              # plan keeps it on the ground: nothing to gate
            if not (ground[i] and st_r[j]) or self.released[i] or not c["gate"]: self.hold[i] = False; continue
            Rj = soles[j][1]; pj = Rj.T @ np.r_[xi_abs - soles[j][0][:2], 0.0]
            inside = (SOLE_X[0] - SOLE_C[0] - c["gate_tol"] < pj[0] < SOLE_X[1] - SOLE_C[0] + c["gate_tol"]) and abs(pj[1]) < SOLE_Y[1] + c["gate_tol"]
            if inside or self.hold_k[i] >= c["gate_max"]:
                self.hold[i] = False; self.released[i] = True                                # margin OK (or waited long enough): lift
            else:
                if not self.hold[i]: self.q_hold[i] = q[6 * i:6 * i + 6].copy(); self.hold_k[i] = 0; self.hold_rel[i] = None
                self.hold[i] = True; self.hold_k[i] += 1; stance[i] = True; target = soles[j][0][:2]
        for i in (0, 1):
            if self.hold[i] and c["hold_ik"]:
                # held foot stays where it is ON THE GROUND (pose stored relative to the other sole at hold start) while the pelvis follows
                # the reference weight shift: solve this leg's IK each step instead of freezing its joints (frozen joints pin the pelvis)
                j = 1 - i; selj = np.array([j == 0, j == 1]); _, Yj = self._anchor(soles, selj)
                if self.hold_rel[i] is None:
                    self.hold_rel[i] = (Yj.T @ (soles[i][0][:2] - soles[j][0][:2]), soles[i][0][2] - soles[j][0][2], soles[i][1].copy())
                rxy, dz_, Rh = self.hold_rel[i]
                tgt = np.r_[soles[j][0][:2] + Yj @ rxy, soles[j][0][2] + dz_]
                dR = Rh @ soles[i][1].T; dw = 0.5 * np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]])
                Jl = self._jac(i)[:, 6 + 6 * i:12 + 6 * i]
                dql = Jl.T @ np.linalg.solve(Jl @ Jl.T + 1e-3 * np.eye(6), np.r_[tgt - soles[i][0], dw])
                rq1 = rq1.copy(); rqd1 = rqd1.copy()
                rq1[6 * i:6 * i + 6] = q[6 * i:6 * i + 6] + np.clip(dql, -0.2, 0.2); rqd1[6 * i:6 * i + 6] = 0
                load = load.copy(); load[i] = max(load[i], 0.5)
            elif self.hold[i]:
                rq1 = rq1.copy(); rqd1 = rqd1.copy(); rq1[6 * i:6 * i + 6] = self.q_hold[i]; rqd1[6 * i:6 * i + 6] = 0
                load = load.copy(); load[i] = max(load[i], 0.5)

        # weight shift before liftoff (calculated): while a foot is held by the gate, move the COM toward the stance sole by <= shift_rate
        # per step with BOTH feet fixed (hard rows), via a whole-body DLS on legs + waist; the stiff joint PD then carries the shift
        if c["shift_ik"] and target is not None:
            Jcm = np.zeros((3, m.nv)); mujoco.mj_jacSubtreeCom(m, d, Jcm, 1)
            dc = target - com[:2]; nn = np.linalg.norm(dc)
            if nn > c["shift_rate"]: dc *= c["shift_rate"] / nn
            A = np.vstack([np.sqrt(c["w_hard"]) * Jc[0], np.sqrt(c["w_hard"]) * Jc[1], Jcm[:2]])[:, :21]
            bb = np.r_[np.zeros(12), dc]
            dv = A.T @ np.linalg.solve(A @ A.T + 1e-4 * np.eye(len(bb)), bb)
            rq1 = rq1.copy(); rqd1 = rqd1.copy(); rq1[0:15] = q[0:15] + np.clip(dv[6:21], -0.1, 0.1); rqd1[0:15] = 0

        # balance: capture point back to the reference COM offset over the support (or onto the next stance foot while gated)
        sup = np.mean([soles[i][0] for i in (0, 1) if stance[i]], 0)
        hgt = max(com[2] - sup[2], 0.3); om = np.sqrt(G / hgt)
        xi = (com[:2] - sup[:2]) + vcom[:2] / om; xi_ref = com_r[:2] - sup_r[:2]
        if target is not None: xi_ref = target - sup[:2]
        xi_ref_dot = np.zeros(2); self.vref = 0.0
        if c["ref_own"] and target is None:
            # reference COM relative to its stance soles, reference posed with its OWN tilt (not ours: otherwise the target leans with us)
            use = stance & st_r
            if use.any():
                pa, Ra = self._anchor(soles, use)
                def relo(k):
                    comk, Sk = self._refo[k]; pk, Rk = self._anchor(Sk, use)
                    return Rk.T @ (comk[:2] - pk[:2])
                r0 = relo(0)
                if c["ref_own_vel"]:
                    r2 = relo(2); vo = (r2 - r0) / ((FUT[2] - FUT[0]) * c["dt"]); r0 = r0 + vo / om
                    xi_ref_dot = Ra @ vo * c["xidot"]
                xi_ref = Ra @ r0 + pa[:2] - sup[:2]
        elif c["preview"] and target is None:
            # B1: reference capture point and its rate from the future reference frames, expressed relative to the soles that are
            # stance both in the reference and now (yaw-free foot frame), then placed on the robot's own soles
            use = stance & st_r
            if c["anchor_one"]:
                # anchor on ONE foot that stays planted in blocks +1..+4 (the lower one if both): a stepping foot must not move the anchor
                keep = plan[0] & plan[1] & plan[2] & stance
                if keep.any():
                    i0 = int(np.argmin(np.where(keep, self._refh[0], 9.0))); use = np.array([i0 == 0, i0 == 1])
            if use.any():
                pa, Ra = self._anchor(soles, use)
                def rel(k):
                    comk, Sk = self._refc[k]; pk, Rk = self._anchor(Sk, use)
                    return Rk.T @ (comk[:2] - pk[:2])
                r0, r2 = rel(0), rel(2)
                v0 = (r2 - r0) / ((FUT[2] - FUT[0]) * c["dt"])                                     # reference COM velocity over 60 ms (blocks +1 -> +4)
                v0 = c["vgain"] * v0; self.vref = float(np.linalg.norm(v0))
                xr0 = r0 + v0 / om
                self.dbg = dict(static=xi_ref.copy())
                xi_ref = Ra @ xr0 + pa[:2] - sup[:2]; xi_ref_dot = Ra @ v0 * c["xidot"]           # d/dt (r + v/om) = v at constant velocity
                self.dbg.update(preview=xi_ref.copy(), dot=xi_ref_dot.copy(), r0=r0.copy(), Ra=Ra.copy())
        else:
            xi_ref_dot = np.zeros(2)
        if (not c["preview"] and not c["ref_own_vel"]) or target is not None: xi_ref_dot = np.zeros(2)
        if c["band_ss"] > 0 and stance.sum() == 1 and target is None:
            # single-support stability band: the capture-point target stays inside the stance sole shrunk by band_ss
            j = int(np.argmax(stance)); Rj = soles[j][1]
            tgt = sup[:2] + xi_ref; pl = Rj.T @ np.r_[tgt - soles[j][0][:2], 0.0]
            lo_x, hi_x = SOLE_X[0] - SOLE_C[0] + c["band_ss"], SOLE_X[1] - SOLE_C[0] - c["band_ss"]
            hy = max(SOLE_Y[1] - c["band_ss"], 0.0)
            pl[0] = np.clip(pl[0], lo_x, hi_x); pl[1] = np.clip(pl[1], -hy, hy)
            xi_ref = (soles[j][0][:2] + (Rj @ np.r_[pl[0], pl[1], 0.0])[:2]) - sup[:2]
        if c["xi_band"] > 0 and plan.all() and stance.all() and self.vref < c["band_v"]:
            # stability band (calculated): while both feet stay down for the whole look-ahead, the capture-point target must lie inside
            # the support polygon shrunk by xi_band; outside it the feet could no longer stop the body
            from scipy.spatial import ConvexHull
            CR = [np.array([cx, cy, 0.0]) for cx in (SOLE_X[0] - SOLE_C[0], SOLE_X[1] - SOLE_C[0]) for cy in SOLE_Y]
            pts = np.array([(soles[i][0] + soles[i][1] @ p)[:2] for i in (0, 1) for p in CR])
            eq = ConvexHull(pts).equations                                                   # a.x + b <= 0 inside
            tgt = sup[:2] + xi_ref
            for _ in range(3):                                                               # project into {a.x + b <= -band}
                viol = eq[:, :2] @ tgt + eq[:, 2] + c["xi_band"]; j = int(np.argmax(viol))
                if viol[j] <= 0: break
                tgt = tgt - viol[j] * eq[j, :2]
            xi_ref = tgt - sup[:2]
        e = xi - xi_ref; n = np.linalg.norm(e); xi = xi_ref + (e * min(1.0, c["xi_max"] / n) if n > 0 else e)   # bounded: a bad sample cannot saturate everything
        cop = sup[:2] + xi_ref - xi_ref_dot / om + (xi - xi_ref) * (1 + c["k_dcm"] / om)  # DCM tracking law (xi_dot = om (xi - cop))
        a_com = om ** 2 * (com[:2] - cop)

        # hip strategy (calculated): when the capture point is off target, shift posture so the COM moves by -hip_k * e while the
        # stance feet stay fixed (their 6-D Jacobians as hard rows); offset added to the leg + waist joint targets
        if c["hip_k"] and stance.any() and target is None:
            e_h = xi - xi_ref
            rows = [c["w_hard"] ** 0.5 * Jc[i] for i in (0, 1) if stance[i]] + [Jcom[:2]]
            rhs = [np.zeros(6) for i in (0, 1) if stance[i]] + [-c["hip_k"] * e_h]
            A = np.vstack(rows); b = np.concatenate(rhs)
            cols = np.r_[0:6, 6:21]                                                        # base + legs + waist (arms keep the reference)
            Ar = A[:, cols]; lam = 1e-3
            dv = Ar.T @ np.linalg.solve(Ar @ Ar.T + lam * np.eye(len(b)), b)
            off = np.clip(dv[6:], -c["hip_lim"], c["hip_lim"])
            rq1 = rq1.copy(); rq1[0:15] += off
            self.last_hip = float(np.abs(off).max())

        # SLOW OUTER LOOP (calculated, 2026-11-27): every ol_n control steps (5 = 10 Hz, 10 = 5 Hz) re-target the leg + waist posture,
        # feet fixed (hard rows), so that (1) the COM moves by -ol_k * (capture-point error averaged over the period) and (2) the torso
        # turns toward the reference tilt by ol_p * (tilt error averaged). The offset ramps to its new target over the next period, so
        # the 50 Hz inner loop (PD + support + balance force) never sees a step and the 20 ms target hold cannot resonate with it.
        if c["ol_n"] and stance.any() and target is None:
            e_cp = (com[:2] - sup[:2]) + vcom[:2] / om - xi_ref
            Rr = tan_norm(x[64:70].astype(np.float64)); ang = np.arccos(np.clip((np.trace(Rr) - 1) / 2, -1, 1))
            ev = np.zeros(3) if ang < 1e-6 else ang / (2 * np.sin(ang)) * np.array([Rr[2, 1] - Rr[1, 2], Rr[0, 2] - Rr[2, 0], Rr[1, 0] - Rr[0, 1]])
            ew = d.xmat[self.torso].reshape(3, 3) @ ev; ew[2] = 0.0
            self.ol_acc.append(np.r_[e_cp, ew[:2]]); self.ol_cnt += 1
            if self.ol_cnt >= c["ol_n"]:
                e_m = np.mean(self.ol_acc, 0); self.ol_acc = []; self.ol_cnt = 0
                jr = np.zeros((3, m.nv)); mujoco.mj_jacBody(m, d, None, jr, self.torso)
                rows = [c["w_hard"] ** 0.5 * Jc[i] for i in (0, 1) if stance[i]] + [Jcom[:2], jr[:2]]
                rhs = [np.zeros(6) for i in (0, 1) if stance[i]] + [-c["ol_k"] * e_m[:2], c["ol_p"] * e_m[2:]]
                A = np.vstack(rows)[:, np.r_[0:21]]; b = np.concatenate(rhs)
                dv = A.T @ np.linalg.solve(A @ A.T + 1e-3 * np.eye(len(b)), b)
                base = c["ol_leak"] * self.ol_tgt if c["ol_int"] else 0.0
                self.ol_tgt = np.clip(base + dv[6:], -c["ol_lim"], c["ol_lim"])
            self.ol_off += (self.ol_tgt - self.ol_off) / max(1, c["ol_n"] - self.ol_cnt)
            rq1 = rq1.copy(); rq1[0:15] += self.ol_off
            self.last_ol = float(np.abs(self.ol_off).max())

        # FBW outer veto (calculated, reviewer 2): if the capture point is outside the support polygon by more than veto_m, freeze the
        # joint reference at the last posture where the margin was safe (hold the reference) until it recovers or veto_max steps pass
        if c["veto"]:
            from scipy.spatial import ConvexHull
            CRv = [np.array([cx, cy, 0.0]) for cx in (SOLE_X[0] - SOLE_C[0], SOLE_X[1] - SOLE_C[0]) for cy in SOLE_Y]
            ptsv = np.array([(soles[i][0] + soles[i][1] @ p)[:2] for i in (0, 1) if stance[i] for p in CRv])
            xi_w = com[:2] + vcom[:2] / om
            try:
                eqv = ConvexHull(ptsv).equations; margin = float(-(eqv[:, :2] @ xi_w + eqv[:, 2]).max())
            except Exception:
                margin = 0.0
            self.margin = margin
            if margin < -c["veto_m"] and self.safe_rq is not None and self.veto_k < c["veto_max"]:
                rq1 = self.safe_rq.copy(); rqd1 = np.zeros(29); self.veto_k += 1
            else:
                if margin >= -c["veto_m"]: self.safe_rq = rq1.copy(); self.veto_k = 0

        # B3: swing foot follows the reference swing trajectory RELATIVE TO THE STANCE FOOT (not to the pelvis), so a lagging body
        # still steps to where the reference steps; solved on the swing leg alone (position + orientation)
        if c["swing_track"] and c["preview"] and stance.sum() == 1:
            j = int(np.argmax(stance)); i = 1 - j; kb = int(c["swing_blk"])
            _, Sk = self._refc[kb]
            pj, Rj = Sk[j][0], Sk[j][1]; psw, Rsw = Sk[i][0], Sk[i][1]
            sel = np.array([j == 0, j == 1])
            _, Y0 = self._anchor(Sk, sel); _, Y1 = self._anchor(soles, sel)                    # yaw-only frames of the stance sole (ref, ours)
            rel_xy = Y0.T @ (psw[:2] - pj[:2]); dz = psw[2] - pj[2]                           # horizontal in stance-yaw frame, height in world vertical
            tgt_p = np.r_[soles[j][0][:2] + Y1 @ rel_xy, soles[j][0][2] + dz]
            def yawR(Y): return np.array([[Y[0, 0], Y[0, 1], 0], [Y[1, 0], Y[1, 1], 0], [0, 0, 1.0]])
            tgt_R = yawR(Y1) @ yawR(Y0).T @ Rsw                                                # reference swing orientation, re-yawed onto our stance foot
            cur_p, cur_R = soles[i]
            if c["planner"]:
                # fixed-time DCM foothold planner (reviewer 2, Q3, timing from the reference plan): touchdown time T = first future block
                # with the swing foot back on the ground; foothold = reference touchdown spot (relative to the stance sole) + Kp e^(om T) e_now,
                # i.e. where the current capture-point error will have grown to by touchdown under the same stance-foot CoP
                kt = next((k for k in range(4) if plan[k, i]), 3); T = FUT[kt] * c["dt"]
                _, St = self._refc[kt]; _, Yt = self._anchor(St, sel)
                td_xy = soles[j][0][:2] + Y1 @ (Yt.T @ (St[i][0][:2] - St[j][0][:2]))
                e_now = (com[:2] - sup[:2]) + vcom[:2] / om - xi_ref
                off = c["plan_kp"] * np.exp(om * T) * e_now; nrm = np.linalg.norm(off)
                if nrm > c["step_lim"]: off *= c["step_lim"] / nrm
                foot = td_xy + off
                frac_t = min(1.0, FUT[0] / FUT[kt]) if kt > 0 else 1.0                          # arrive at the foothold at touchdown
                tgt_p = np.r_[cur_p[:2] + frac_t * (foot - cur_p[:2]), tgt_p[2]]
                self.plan_dbg = dict(T=T, off=off.copy())
            dp = c["swing_gain"] * (tgt_p - cur_p)
            dR = tgt_R @ cur_R.T; dw = 0.5 * np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]])
            J = self._jac(i)[:, 6 + 6 * i:12 + 6 * i]
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(6), np.r_[dp, c["swing_gain"] * dw])
            rq1 = rq1.copy(); rq1[6 * i:6 * i + 6] = q[6 * i:6 * i + 6] + np.clip(dq, -c["step_lim"], c["step_lim"])
            self.last_swing = float(np.linalg.norm(tgt_p - cur_p)); self.dbg_sw = (tgt_p - soles[j][0], cur_p - soles[j][0], dz)

        # B2: footstep adjustment - a swinging foot's landing spot moves by k (capture-point error), solved on that leg alone
        if c["step_k"]:
            e_cp = (com[:2] - sup[:2]) + vcom[:2] / om - xi_ref                            # unbounded capture-point error
            for i in (0, 1):
                if stance[i]: continue
                J = self._jac(i)[:, 6 + 6 * i:12 + 6 * i]                                   # 6 x 6: sole position + orientation vs this leg
                want = np.r_[c["step_k"] * e_cp, 0.0, 0.0, 0.0, 0.0]                          # move horizontally, keep height and orientation
                dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(6), want)
                rq1 = rq1.copy(); rq1[6 * i:6 * i + 6] += np.clip(dq, -c["step_lim"], c["step_lim"])

        a_j = c["ff"] * (rqd2 - rqd1) / c["dt"] + c["kp_j"] * (rq1 - q) + c["kd_j"] * (rqd1 - qd)
        a_j = np.clip(a_j, -c["a_max"], c["a_max"])
        if landing: a_com = c["land_kp"] * a_com; a_j = c["land_kp"] * a_j

        nv = m.nv
        # stage 1 - accelerations: stance feet do not move (hard), joint task and COM task (soft)
        rows, rhs, wts = [], [], []
        def add(A, b, w): rows.append(A); rhs.append(np.atleast_1d(b)); wts.append(np.full(len(np.atleast_1d(b)), w))
        for i in (0, 1):
            if stance[i]: add(Jc[i], np.zeros(6), c["w_hard"])
        A6 = np.zeros((29, nv)); A6[:, 6:] = np.eye(29); add(A6, a_j, c["w_j"])
        add(Jcom[:2], a_com, c["w_com"])
        A = np.vstack(rows); b = np.concatenate(rhs); w = np.sqrt(np.concatenate(wts))
        a = np.linalg.lstsq(A * w[:, None], b * w, rcond=None)[0]

        # stage 2 - contact wrenches that produce the base wrench these accelerations need, within physics:
        # each stance foot pushes through its 4 sole corners (>= 0: no pulling, centre of pressure inside the sole by construction),
        # plus bounded tangential friction and yaw moment
        if c["mode"] == "hybrid":
            a = np.zeros(nv)                                                                    # no acceleration model for legs/base: support + balance only
            if c["arm_ff"]:                                                                     # arms (+ waist): reference accelerations, their torques AND their reaction on the base
                qdd = (rqd2 - x[REF_QD1].astype(np.float64)) / c["dt"]
                a[6 + 12:] = c["arm_ff"] * np.clip(qdd[12:], -c["a_max"], c["a_max"])
            if c["wb_ff"]:
                # whole-body FEED-FORWARD (calculated): reference joint accelerations for ALL joints (legs + waist + arms), made consistent
                # with the stance feet not accelerating (hard rows) -> base acceleration follows; their inverse dynamics (M a) enters the
                # base wrench the feet must produce AND the joint torques. Feedback (PD gains, balance force) unchanged.
                qdd = np.clip((rqd2 - x[REF_QD1].astype(np.float64)) / c["dt"], -c["a_max"], c["a_max"])
                if c["wb_lag"]:
                    # blocks +1 -> +2 span the NEXT interval; the acceleration of the CURRENT interval (k -> k+1) is last call's value
                    prev_ = getattr(self, "_qdd_prev", None); self._qdd_prev = qdd.copy()
                    if prev_ is not None and self.k > 1: qdd = prev_
                wl = np.ones(29); wl[0:12] = c["wb_legs"] * c["wb_w"]
                if c["wb_swing"]:                                                                # legs: only a swinging leg gets its reference acceleration
                    for i in (0, 1): wl[6 * i:6 * i + 6] = 0.0 if stance[i] else c["wb_w"]
                rows_, rhs_ = [], []
                for i in (0, 1):
                    if stance[i]: rows_.append(np.sqrt(c["w_hard"]) * Jc[i]); rhs_.append(np.zeros(6))
                A6_ = np.zeros((29, nv)); A6_[:, 6:] = np.diag(wl); rows_.append(A6_); rhs_.append(wl * qdd)
                rows_.append(1e-2 * np.eye(nv)); rhs_.append(np.zeros(nv))
                aw = np.linalg.lstsq(np.vstack(rows_), np.concatenate(rhs_), rcond=None)[0]
                aw[:6] *= c["wb_base"]
                a = c["wb_ff"] * aw                                                             # replaces arm_ff when both are set
            Wdes = h[:6].copy() + (c["wb_rx"] * (M[:6] @ a) if c["wb_ff"] else 0.0)
            if c["ori_k"]:
                # base orientation task (calculated): the feet also push a MOMENT that turns the pelvis toward the reference torso tilt
                # (obs block +1: reference torso relative to current torso); yaw about gravity excluded; PD, critically damped
                Rr = tan_norm(x[64:70].astype(np.float64)); ang = np.arccos(np.clip((np.trace(Rr) - 1) / 2, -1, 1))
                ev = np.zeros(3) if ang < 1e-6 else ang / (2 * np.sin(ang)) * np.array([Rr[2, 1] - Rr[1, 2], Rr[0, 2] - Rr[2, 0], Rr[1, 0] - Rr[0, 1]])
                Rt_ = d.xmat[self.torso].reshape(3, 3); Rp_ = d.xmat[1].reshape(3, 3)
                ew = c["ori_sgn"] * (Rt_ @ ev); ew[2] = 0.0                                                      # world, tilt only
                n_ = np.linalg.norm(ew); ew = ew * min(1.0, c["ori_lim"] / n_) if n_ > 0 else ew
                ww = Rp_ @ wb; ww[2] = 0.0
                arot = Rp_.T @ (c["ori_k"] * ew - c["ori_d"] * 2 * np.sqrt(c["ori_k"]) * ww)                  # pelvis-local (free-joint angular dofs)
                Wdes += M[:6, 3:6] @ arot; self.dbg_ori = (ew.copy(), ww.copy(), arot.copy(), (M[:6, 3:6] @ arot).copy())
                self.last_ori = float(np.degrees(np.linalg.norm(ew)))
            Wdes[:2] += self.mass * a_com * (c["bal_hold"] if target is not None else c["bal"])                                            # balance force (world x, y) realised through the CoP
        else:
            Wdes = M[:6] @ a + h[:6]
        cols, lo, hi, owner = [], [], [], []
        corners = [np.array([x_, y_, 0.0]) for x_ in (SOLE_X[0] - SOLE_C[0], SOLE_X[1] - SOLE_C[0]) for y_ in SOLE_Y]
        fmax = c["mu"] * 1.5 * G * self.mass
        for i in (0, 1):
            if not stance[i]: continue
            R = soles[i][1]; n = R[:, 2]
            capc = c["fz_max"] * G * self.mass / 4 * (max(load[i], c["min_load"]) if c["unload"] else 1.0)
            cset = corners
            if c["edge"]:
                # only corners that are actually touching can push: those within edge_tol of this foot's lowest corner (heel raised ->
                # toe edge; toe raised -> heel edge; flat -> all four); keeps the CoP inside the real contact patch
                hz_ = np.array([(soles[i][0] + R @ p)[2] for p in corners]); keep_ = hz_ - hz_.min() < c["edge_tol"]
                if keep_.sum() >= 2: cset = [p for p, kk in zip(corners, keep_) if kk]
            for p in cset:
                arm = R @ p
                if c["cone"]:
                    # linearised friction cone at each sole corner: 4 edge generators n +- mu t (weights >= 0) -> |f_t| <= mu f_n automatically
                    mu = c["mu_plan"]
                    for t in (R[:, 0], -R[:, 0], R[:, 1], -R[:, 1]):
                        g = n + mu * t; g = g / np.linalg.norm(g)
                        cols.append(np.r_[g, np.cross(arm, g)]); lo.append(0.0); hi.append(capc / 2); owner.append(i)
                else:
                    cols.append(np.r_[n, np.cross(arm, n)]); lo.append(0.0); hi.append(capc); owner.append(i)
            if not c["cone"]:
                for t in (R[:, 0], R[:, 1]):
                    cols.append(np.r_[t, 0, 0, 0]); lo.append(-fmax); hi.append(fmax); owner.append(i)
            cols.append(np.r_[0, 0, 0, n]); lo.append(-c["mz_max"]); hi.append(c["mz_max"]); owner.append(i)
        Gm = np.array(cols).T                                                                # 6 (world wrench at a sole centre) x nu
        Jf = np.hstack([Jc[0].T, Jc[1].T])                                                    # nv x 12
        blocks = []
        for i in (0, 1):
            sel = np.array([o == i for o in owner])
            blocks.append(Gm * sel[None, :])
        A2 = Jf[:6, :6] @ blocks[0] + Jf[:6, 6:] @ blocks[1]                                  # base rows of J^T F, per variable
        nu = A2.shape[1]
        # w_hbal < 1: the horizontal-force rows (the balance push) give way first when the wrench cannot be met within the soles, so the
        # base keeps its vertical support and MOMENT balance (an unbalanced moment rotates the pelvis forward: the robot bows)
        rw = np.ones(6); rw[0:2] = c["w_hbal"]
        A2r = np.vstack([A2 * rw[:, None], np.sqrt(c["w_f"]) * np.eye(nu)]); b2r = np.r_[Wdes * rw, np.zeros(nu)]
        u = lsq_linear(A2r, b2r, bounds=(np.array(lo), np.array(hi)), method="bvls", lsmr_tol="auto").x
        F = np.r_[blocks[0] @ u, blocks[1] @ u]

        # stage 3 - joint torques
        tau = M[6:] @ a + h[6:] - Jf[6:] @ F
        self.tau_sup = tau.copy()
        if c["mode"] == "hybrid":                                                               # robust joint PD toward the reference (as calc_v2)
            kps = np.full(29, c["kp_scale"]); kds = np.full(29, c["kd_scale"])
            if c["kp_trunk"] != 1.0:                                                            # stiffer trunk: hip pitch/roll + waist hold the posture
                tr = [0, 1, 6, 7, 12, 13, 14]; kps[tr] *= c["kp_trunk"]; kds[tr] *= np.sqrt(c["kp_trunk"])
            if c["swing_kp"] < 1.0:
                for i in (0, 1):
                    if not stance[i]: kps[6 * i:6 * i + 6] *= c["swing_kp"]; kds[6 * i:6 * i + 6] *= np.sqrt(c["swing_kp"])   # softer swing leg
            tau = tau + kps * self.kp_env * (rq1 - q) + kds * self.kd_env * (c["kd_ref"] * rqd1 - qd)   # kd_ref 0: pure damping
        tau = np.clip(tau, -self.effort, self.effort)
        self.last = dict(hold=self.hold.copy(), load=load, stance=stance, F=F, xi=xi - xi_ref, a=a, wres=float(np.linalg.norm(A2 @ u - Wdes)))
        return tau

    def act(self, x):
        q, qd = x[Q], x[QD]
        if self.prev_q is None or np.abs(q - self.prev_q).max() > 0.3:                  # new episode (reset teleports the joints)
            self.k = 0; self.hold[:] = False; self.released[:] = False; self.safe_rq = None; self.veto_k = 0; self.sb_off[:] = 0; self.ol_off[:] = 0; self.ol_tgt[:] = 0; self.ol_acc = []; self.ol_cnt = 0
        self.prev_q = q.copy(); self.k += 1
        if self.k <= self.cfg["land_steps"]:
            # landing from the spawn height: feet may not be loaded yet, so the contact model is not valid. Hold the reference softly with
            # gravity compensation of the legs only (static torque about the stance soles from the same model).
            tau = self.torque(x, landing=True)
        else:
            tau = self.torque(x)
        # pred > 0: the PD target is held for one control period (20 ms) by the env's 1 kHz PD; build it from the joint angle PREDICTED
        # pred*dt ahead (q + qd pred dt) so the velocity part of the feedback is not stale for the whole hold
        qp = q + self.cfg["pred"] * self.cfg["dt"] * qd
        target = qp + (tau + self.kd_env * qd) / self.kp_env
        return (target - self.offset) / self.scale, tau


def make(cfg=None):
    """WBC for a config: a cfg with "moves" gets the per-move dispatcher (dance_moves.DanceWBC), else the single-function WBC."""
    if cfg and cfg.get("lib"):
        from gainlib import LibWBC
        return LibWBC(cfg)
    if cfg and cfg.get("moves"):
        from dance_moves import DanceWBC
        return DanceWBC(cfg)
    return WBC(cfg)


class CalcWBC(torch.nn.Module):
    """torch wrapper so the evaluator can load and query it like any policy (.pt holds only the config)."""
    kind = "calc_wbc"

    def __init__(self, cfg=None):
        super().__init__(); self.cfg = dict(DEFAULT); self.cfg.update(cfg or {}); self.w = make(self.cfg)
        self.last_tau = torch.zeros(1, 29); self.last_wl = torch.zeros(1); self.last_hip = torch.zeros(1)

    @torch.no_grad()
    def forward(self, x):
        out, taus = [], []
        for row in x.detach().cpu().numpy().astype(np.float64):
            a, t = self.w.act(row); out.append(a); taus.append(t)
        self.last_tau = torch.tensor(np.array(taus), dtype=torch.float32)
        st = self.w.last.get("stance", np.array([True, True])); self.last_wl = torch.tensor([float(st[0]) / max(1, st.sum())])
        self.last_xi = torch.tensor(np.r_[self.w.last.get("xi", np.zeros(2)), 0.0], dtype=torch.float32)[None]
        return torch.tensor(np.array(out), dtype=torch.float32)

    def save(self, path): torch.save({"kind": self.kind, "cfg": self.cfg}, path)

    @staticmethod
    def load(path):
        z = torch.load(path, weights_only=False); return CalcWBC(z["cfg"])

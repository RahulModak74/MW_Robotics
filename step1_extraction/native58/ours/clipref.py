"""clipref.py - a motion clip as a reference for the G1 on the env's exact model: CoM path, footholds, foot contacts, support boxes,
orientations, joint targets, sampled at any time. Shared by the CPU pilot (invdyn_pilot) and the GPU look-ahead (mw_gpu/mppi_g1.py).
Same conventions as id_track.py: quaternions in the clip are xyzw; the floor is set from the soles of feet flagged in contact."""
import numpy as np, mujoco

EXAM = ("output_dance", "lib_proto_eval")                   # never used for development


class ClipRef:
    def __init__(self, m, dof_names, path, allow_exam=False, floor_shift=True):
        if not allow_exam: assert not any(e in path for e in EXAM), "exam motion: not for development"
        self.m = m; jid = [m.joint(n).id for n in dof_names]; self.qad = np.array([m.jnt_qposadr[j] for j in jid]); self.dof = np.array([m.jnt_dofadr[j] for j in jid])
        self.pelvis, self.torso = m.body("pelvis").id, m.body("torso_link").id; self.feet = [m.body(f).id for f in ("left_ankle_roll_link", "right_ankle_roll_link")]
        if path.endswith(".npz"): X = dict(np.load(path))                    # converted copy (motion_to_npz), no torch needed
        else:
            import torch; X = {k: (v.numpy() if hasattr(v, "numpy") else v) for k, v in torch.load(path, weights_only=False).items()}
        self.fps = float(X["fps"]); F = self.F = X["dof_pos"].shape[0]
        self.dpos, self.dvel = X["dof_pos"].astype(float), X["dof_vel"].astype(float)
        self.rp, self.rr = X["rigid_body_pos"].astype(float), X["rigid_body_rot"].astype(float)
        self.rv, self.rw = X["rigid_body_vel"].astype(float), X["rigid_body_ang_vel"].astype(float); rc = X["rigid_body_contacts"]
        self.FC = np.stack([rc[:, 6] | rc[:, 7], rc[:, 12] | rc[:, 13]], 1) > 0
        sc = self.sc = mujoco.MjData(m)
        SL = [self.sole_low(self.qpos_of(i), self.feet[k]) for i in range(F) for k in range(2) if self.FC[i, k]]
        self.dz = (-float(np.median(SL)) + 0.0005 if SL else 0.) if floor_shift else 0.; self.rp[:, :, 2] += self.dz   # floor_shift=False keeps the motion's native heights (the ProtoMotions env does not re-floor)
        COM, FP, FR, PR, TR, SB = [], [], [], [], [], []
        for i in range(F):
            sc.qpos[:] = self.qpos_of(i); mujoco.mj_kinematics(m, sc); mujoco.mj_comPos(m, sc)
            COM.append(sc.subtree_com[self.pelvis].copy()); FP.append([sc.xpos[f].copy() for f in self.feet]); FR.append([sc.xmat[f].reshape(3, 3).copy() for f in self.feet])
            PR.append(sc.xmat[self.pelvis].reshape(3, 3).copy()); TR.append(sc.xmat[self.torso].reshape(3, 3).copy())
            pts = [e for k, f in enumerate(self.feet) for e, z in self.sole_ends(sc, f) if self.FC[i, k] or z < .015]
            SB.append(np.array([np.min(pts, 0), np.max(pts, 0)]) if pts else SB[-1] if SB else np.array([COM[-1][:2] - .05, COM[-1][:2] + .05]))
        g = lambda a: np.gradient(a, 1 / self.fps, axis=0)
        self.COM, self.FP, self.FR, self.PR, self.TR, self.SBOX = np.array(COM), np.array(FP), FR, PR, TR, np.array(SB)
        self.VCOM = g(self.COM); self.ACOM = g(self.VCOM); self.QACC = g(self.dvel); self.FV = g(self.FP)
        self.duration = (F - 1) / self.fps

    def qpos_of(self, i):
        qp = np.zeros(self.m.nq); qp[:3] = self.rp[i, 0]; qp[3:7] = self.rr[i, 0][[3, 0, 1, 2]]; qp[self.qad] = self.dpos[i]
        if self.m.nq >= 43: qp[36:43] = [0, 0, -2, 1, 0, 0, 0]          # env's parked projectile
        return qp

    def qvel_of(self, i):
        qv = np.zeros(self.m.nv); qv[:3] = self.rv[i, 0]; qv[3:6] = self.PR[i].T @ self.rw[i, 0] if hasattr(self, "PR") else 0; qv[self.dof] = self.dvel[i]; return qv

    def sole_ends(self, d, f):
        m = self.m; out = []
        for g in range(m.ngeom):
            if m.geom_bodyid[g] == f and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE and (m.geom_contype[g] | m.geom_conaffinity[g]):
                R = d.geom_xmat[g].reshape(3, 3); a = R[:, 2] * m.geom_size[g, 1]
                for e in (d.geom_xpos[g] + a, d.geom_xpos[g] - a): out.append((e[:2].copy(), e[2] - m.geom_size[g, 0]))
        return out

    def sole_low(self, qp, f):
        self.sc.qpos[:] = qp; mujoco.mj_kinematics(self.m, self.sc); return min(z for _, z in self.sole_ends(self.sc, f))

    def at(self, t):
        u = np.clip(t * self.fps, 0, self.F - 1.001); i = int(u); a = u - i; L = lambda x: (1 - a) * x[i] + a * x[i + 1]; N = lambda x: x[i] if a < .5 else x[i + 1]
        return dict(com=L(self.COM), vcom=L(self.VCOM), acom=L(self.ACOM), qa=L(self.dpos), qv=L(self.dvel), qacc=L(self.QACC), foot_p=L(self.FP), foot_v=L(self.FV),
                    foot_R=N(self.FR), foot_c=N(self.FC), pel_R=N(self.PR), tor_R=N(self.TR), pel_w=L(self.rw[:, 0]), tor_w=L(self.rw[:, 16]), sbox=N(self.SBOX))

    def start_state(self, t0=0.):
        i = int(t0 * self.fps); return self.qpos_of(i), self.qvel_of(i)


def motion_to_npz(src, dst):
    """one-off conversion of a ProtoMotions .motion (torch pickle) to .npz (needs torch + ProtoMotions on the path)"""
    import torch; X = torch.load(src, weights_only=False)
    np.savez(dst, fps=float(X["fps"]), **{k: X[k].numpy() for k in ("dof_pos", "dof_vel", "rigid_body_pos", "rigid_body_rot", "rigid_body_vel", "rigid_body_ang_vel", "rigid_body_contacts")})

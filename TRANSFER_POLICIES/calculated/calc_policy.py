"""calc_policy.py - a CALCULATED policy for the Unitree G1 in ProtoMotions' action language.  No trained weights.

It is a torch module (so it saves as a .pt and loads like any policy) whose forward() is physics:
    x [B,349] observation  ->  a [B,29] normalised action        (same call as NVIDIA's tracker and the MW students)
Observation layout (ProtoMotions g1-bones-deploy): dof_pos 0:29, dof_vel 29:58, torso angular velocity 58:61, gravity in the torso frame 61:64,
future targets 64:320 (4 steps x [6 rel. torso rot, 29 ref dof_vel, 29 ref dof_pos]), previous joint targets 320:349.
Action: joint target = pd_offset + action_scale * action; the simulator's PD then produces tau = kp (target - q) - kd qd, so ANY torque within the
effort limits is reachable.  The policy therefore computes the torque it wants and returns the target that makes the PD deliver it:
    tau* = tau_gravity(q; load shares)  +  kp_c (q_ref - q) + kd_c (qd_ref - qd)  +  balance(capture point)
    target = q + (tau* + kd qd) / kp
tau_gravity is the exact static torque from the G1 kinematic/mass model (autograd of the COM potential with the stance foot fixed), shared between
the feet by where the COM is between them.  Everything is a number from the robot's model; the size of the .pt is the model, not a network.
"""
import os, numpy as np, torch
from g1_kin import G1Kin, axis_angle

G = 9.81
Q, QD, W, GR = slice(0, 29), slice(29, 58), slice(58, 61), slice(61, 64)
REF_QD1, REF_Q1 = slice(70, 99), slice(99, 128)
EFFORT = None


def _ymeta():
    import yaml
    y = yaml.safe_load(open(os.path.join(os.environ.get("PM_ROOT", os.path.expanduser("~/ProtoMotions")), "data/pretrained_models/motion_tracker/g1-bones-deploy/compiled_models/unified_pipeline.yaml")))["control"]
    return {k: torch.tensor(y[k], dtype=torch.float32) for k in ("stiffness", "damping", "effort_limits", "action_scale", "pd_action_offset")}


def inertia_from_mjcf(names):
    """per-body rotational inertia about the body COM, in the body frame [nb,3,3] (from the MJCF, in G1Kin's body order)."""
    import mujoco
    from g1_kin import load_mj
    m = load_mj(); out = []
    for n in names:
        b = m.body(n).id; I = np.diag(m.body_inertia[b]); R = np.zeros(9); mujoco.mju_quat2Mat(R, m.body_iquat[b]); R = R.reshape(3, 3)
        out.append(R @ I @ R.T)
    return np.array(out)


class CalcPolicy(torch.nn.Module):
    kind = "calc"

    def __init__(self, kin: G1Kin = None, cfg=None, inertia=None):
        super().__init__()
        self.kin = kin or G1Kin.from_mjcf()
        c = dict(kp_scale=1.0, kd_scale=1.0, grav=1.0, fb_ankle=0.0, fb_lat=0.0, fb_hip=0.0, hip_lim=0.2, inert=0.0, gate=0.0); c.update(cfg or {}); self.cfg = c
        m = _ymeta()
        for k, v in m.items(): self.register_buffer(k, v)
        self.torso = self.kin.names.index("torso_link")
        self.register_buffer("inertia", torch.tensor(inertia if inertia is not None else inertia_from_mjcf(self.kin.names), dtype=torch.float32))
        anc = np.zeros((len(self.kin.parent), 29), dtype=np.float32); self._anc = None
        self.sole_x = (-0.042, 0.12)                       # centre-of-pressure band along the foot (from the foot geometry less a margin)
        self.pelvis_up = None

    # ---- kinematics with rotations ----------------------------------------------------------------------------------------------
    def fk(self, q):
        k = self.kin; B = q.shape[0]
        R = [None] * len(k.parent); P = [None] * len(k.parent)
        eye = torch.eye(3, dtype=q.dtype, device=q.device).expand(B, 3, 3)
        for i, p in enumerate(k.parent):
            Rp, Pp = (eye, torch.zeros(B, 3, dtype=q.dtype, device=q.device)) if p < 0 else (R[p], P[p])
            Ri = Rp @ k.rot[i]; Pi = Pp + (Rp @ k.pos[i])
            if k.jaxis[i] is not None:
                Rj = axis_angle(k.jaxis[i], q[:, k.jdof[i]]); c = k.janchor[i]
                Pi = Pi + (Ri @ (c - (Rj @ c)).unsqueeze(-1)).squeeze(-1); Ri = Ri @ Rj
            R[i], P[i] = Ri, Pi
        Pt = torch.stack(P, 1); Rt = torch.stack(R, 1)
        cpos = Pt + (Rt @ k.ipos.unsqueeze(-1)).squeeze(-1)
        com = (cpos * k.mass[None, :, None]).sum(1) / k.total_mass
        return Pt, Rt, com

    def static_torque(self, q, wl, gp, e=None):
        """joint torques that hold the pose against gravity with vertical ground forces under the feet, loads wl / 1-wl, centre of pressure
        = the COM's forward projection clipped to the sole band (so the base is in balance):
        tau = d/dq [ M g  gp . ( sum_i w_i P_i(q) - com(q) ) ],  P_i = ankle_i + R_i c_i  (gp, w, c held constant)."""
        with torch.enable_grad():
            q = q.detach().clone().requires_grad_(True)
            Pt, Rt, com = self.fk(q); fi = list(self.kin.foot_ids); f = Pt[:, fi]; Rf = Rt[:, fi]            # [B,2,3], [B,2,3,3]
            gpd = gp.detach(); hz = lambda u: u - (u * gpd.unsqueeze(1)).sum(-1, keepdim=True) * gpd.unsqueeze(1)
            off = hz((com.detach().unsqueeze(1) - f.detach()))                                                 # horizontal ankle -> COM
            cx = (off * Rf[..., 0].detach()).sum(-1)                                                           # along each foot's own x axis
            if e is not None: cx = cx + self.cfg["fb_ankle"] * (e.unsqueeze(1).detach() * Rf[..., 0].detach()).sum(-1)    # centre of pressure leads the DCM error
            cx = cx.clamp(self.sole_x[0], self.sole_x[1])                                                       # ... but never leaves the sole (ZMP band)
            P = f + Rf[..., 0] * cx.detach().unsqueeze(-1)
            w = torch.stack([wl, 1 - wl], -1).detach()
            base = (w.unsqueeze(-1) * P).sum(1) - com
            phi = self.kin.total_mass * G * (gpd * base).sum(-1)
            tau, = torch.autograd.grad(phi.sum(), q)
        return tau

    def shares(self, q, g_torso):
        Pt, Rt, com = self.fk(q)
        gp = torch.nn.functional.normalize((Rt[:, self.torso] @ g_torso.unsqueeze(-1)).squeeze(-1), dim=-1)      # "down" in the pelvis frame
        f = Pt[:, list(self.kin.foot_ids)]                                                                     # [B,2,3]
        low = (f * gp.unsqueeze(1)).sum(-1)                                                                    # larger = lower
        soft = torch.softmax(low / 0.01, dim=1)
        hz = lambda u: u - (u * gp).sum(-1, keepdim=True) * gp
        d = hz(f[:, 0] - f[:, 1]); s = (hz(com - f[:, 1]) * d).sum(-1) / (d * d).sum(-1).clamp(min=1e-6)
        s = s.clamp(0, 1); a = ((low[:, 0] - low[:, 1]).abs() - 0.01).div(0.02).clamp(0, 1)
        wl = a * soft[:, 0] + (1 - a) * s
        return wl, gp, com, f, hz

    def _build_anc(self):
        k = self.kin; nb = len(k.parent)
        jb = [i for i in range(nb) if k.jaxis[i] is not None]
        order = sorted(range(len(jb)), key=lambda c: k.jdof[jb[c]])                              # columns in DOF order
        jb = [jb[c] for c in order]
        A = torch.zeros(nb, len(jb))
        for c, i in enumerate(jb):
            for jx in range(nb):
                a = jx
                while a > i and a >= 0: a = k.parent[a]
                if a == i: A[jx, c] = 1.0
        self._jb, self._A = jb, A
        self._ax = torch.tensor([k.jaxis[i] for i in jb], dtype=torch.float32); self._anc_pt = k.janchor[jb]

    def mass_matrix(self, q):
        """joint-space inertia M(q) [B,29,29], pelvis held fixed: M = sum_k m_k Jv^T Jv + Jw^T (R I R^T) Jw, analytic Jacobians
        (Jw_k,c = A_kc a_c ; Jv_k,c = A_kc a_c x (p_k - anchor_c), a_c the world joint axis, A the ancestor mask)."""
        if getattr(self, "_jb", None) is None: self._build_anc()
        k = self.kin; Pt, Rt, _ = self.fk(q)
        jb = self._jb
        ax = (Rt[:, jb] @ self._ax.unsqueeze(-1)).squeeze(-1)                                         # [B,29,3] world axes
        anchor = Pt[:, jb] + (Rt[:, jb] @ self._anc_pt.unsqueeze(-1)).squeeze(-1)                     # [B,29,3]
        cpos = Pt + (Rt @ k.ipos.unsqueeze(-1)).squeeze(-1)                                           # [B,nb,3]
        A = self._A[None, :, :, None]                                                                 # [1,nb,29,1]
        Jw = A * ax[:, None]                                                                           # [B,nb,29,3]
        Jv = A * torch.cross(ax[:, None].expand_as(Jw), cpos[:, :, None] - anchor[:, None], dim=-1)    # [B,nb,29,3]
        Iw = Rt @ self.inertia @ Rt.transpose(-1, -2)                                                    # [B,nb,3,3]
        M = torch.einsum("k,bkci,bkdi->bcd", k.mass, Jv, Jv) + torch.einsum("bkci,bkij,bkdj->bcd", Jw, Iw, Jw)
        return M

    def dcm(self, q, qd, gp, wl):
        """capture point of the whole body relative to the loaded ankles, horizontal, in the pelvis frame: xi = r + v / omega."""
        eps = 1e-3
        Pt, Rt, com = self.fk(q); f = Pt[:, list(self.kin.foot_ids)]
        com2 = self.fk(q + eps * qd)[2]; v = (com2 - com) / eps
        st = wl.unsqueeze(-1) * f[:, 0] + (1 - wl.unsqueeze(-1)) * f[:, 1]
        hz = lambda u: u - (u * gp).sum(-1, keepdim=True) * gp
        h = (-(com - st) * gp).sum(-1).clamp(min=0.3); om = torch.sqrt(G / h).unsqueeze(-1)
        return hz(com - st) + hz(v) / om, f

    def hip_strategy(self, q, gp, e, wl):
        """joint offsets that move the COM by -k e (horizontal) with both feet kept at their current orientation: damped least squares on the
        Jacobian of [com_x, com_y, foot_L z-axis, foot_R z-axis] w.r.t. the leg and waist joints (all from the same FK)."""
        c = self.cfg; B = q.shape[0]; out = torch.zeros_like(q)
        cols = list(range(0, 12)) + [13, 14]
        for b in range(B):
            gpb = gp[b].detach(); xh = torch.nn.functional.normalize(torch.tensor([1.0, 0, 0]) - (gpb[0]) * gpb, dim=0); yh = torch.cross(gpb, xh, dim=0)
            def task(qc):
                Pt, Rt, com = self.fk(qc[None]); fi = list(self.kin.foot_ids)
                st = wl[b].detach() * Pt[0, fi[0]] + (1 - wl[b].detach()) * Pt[0, fi[1]]; r = com[0] - st                # COM relative to the loaded ankles
                return torch.cat([(r * xh).sum()[None], (r * yh).sum()[None], Rt[0, fi[0], :, 2], Rt[0, fi[1], :, 2]])
            qb = q[b].detach()
            with torch.enable_grad():
                J = torch.autograd.functional.jacobian(task, qb)[:, cols]
            want = torch.cat([-c["fb_hip"] * torch.stack([(e[b] * xh).sum(), (e[b] * yh).sum()]), torch.zeros(6)])
            wt = torch.tensor([1.0, 1.0] + [0.3] * 6)                                   # the foot-axis rows are softer than the COM rows
            Jw = J * wt[:, None]; lam = 1e-3
            dq = Jw.T @ torch.linalg.solve(Jw @ Jw.T + lam * torch.eye(8), want * wt)
            out[b, cols] = dq.clamp(-c["hip_lim"], c["hip_lim"])
        return out

    @torch.no_grad()
    def forward(self, x):
        c = self.cfg
        q, qd, w, g_t = x[:, Q], x[:, QD], x[:, W], x[:, GR]
        wl, gp, com, f, hz = self.shares(q, g_t)
        e = None; self.last_hip = torch.zeros(q.shape[0])
        if c["fb_ankle"] or c["fb_lat"]:
            up = torch.tensor([0.0, 0.0, -1.0]).expand_as(gp)
            xi, f = self.dcm(q, qd, gp, wl)
            xi_ref, _ = self.dcm(x[:, REF_Q1], x[:, REF_QD1], up, wl)
            e = xi - xi_ref
            d = f[:, 0] - f[:, 1]; dn = d.norm(dim=-1, keepdim=True).clamp(min=0.05)
            wl = (wl + c["fb_lat"] * (e * d / dn).sum(-1) / dn.squeeze(-1)).clamp(0, 1)          # weight moves toward the side the DCM error points to
            self.last_xi = e.detach().clone()
        qref = x[:, REF_Q1]
        if c["fb_hip"] and e is not None:
            hs = self.hip_strategy(q, gp, e, wl); self.last_hip = hs.abs().max(-1).values.detach().clone(); qref = qref + hs
        tau = c["grav"] * self.static_torque(q, wl, gp, e)
        kp, kd = self.stiffness * c["kp_scale"], self.damping * c["kd_scale"]
        if c["inert"]:
            qdd = (x[:, 64 + 64 + 6:64 + 64 + 35] - x[:, REF_QD1]) / 0.02                      # reference joint acceleration: (qd at +2 - qd at +1) / dt
            tau = tau + c["inert"] * torch.einsum("bij,bj->bi", self.mass_matrix(q), qdd)
        tau = tau + kp * (qref - q) + kd * (x[:, REF_QD1] - qd)
        tau = torch.maximum(torch.minimum(tau, self.effort_limits), -self.effort_limits)
        self.last_tau = tau.detach().clone(); self.last_wl = wl.detach().clone()
        target = q + (tau + self.damping * qd) / self.stiffness
        return (target - self.pd_action_offset) / self.action_scale

    # ---- (de)serialisation: the .pt holds the robot model, not weights -------------------------------------------------------------
    def save(self, path):
        k = self.kin
        spec = dict(parent=k.parent, jdof=k.jdof, foot_ids=list(k.foot_ids), names=k.names, jaxis=k.jaxis,
                    pos=k.pos.numpy(), rot=k.rot.numpy(), ipos=k.ipos.numpy(), mass=k.mass.numpy(), janchor=k.janchor.numpy())
        torch.save(dict(kind="calc", spec=spec, cfg=self.cfg), path)


def load(path, device="cpu"):
    d = torch.load(path, map_location="cpu", weights_only=False); s = d["spec"]
    kin = G1Kin(s["parent"], s["pos"], s["rot"], s["ipos"], s["mass"], s["jaxis"], s["janchor"], s["jdof"], s["foot_ids"], s["names"])
    return CalcPolicy(kin, d["cfg"])

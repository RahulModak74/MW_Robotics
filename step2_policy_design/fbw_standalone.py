"""fbw_standalone.py - MW fly-by-wire flight controller, CPU only, MuJoCo 3.17 compatible.

A flight computer between a pilot policy and the Unitree G1:

  pilot command       = joint targets T (target = offset + scale * action); the pilot is frozen
  airframe model      = full equations of motion on a PRIVATE copy of the MuJoCo model
  flight envelope     = capture point near support, torso upright, pelvis height, bounded spin,
                        plus a predicted-fall term
  protection          = look ahead H steps with the pilot IN THE LOOP. The pilot's plan is scored first;
                        if its expected envelope cost <= quiet it passes unchanged. Otherwise N-1 smooth
                        corrections are rolled out under S draws of actuator noise and the best few are
                        blended (cost + deviation from the pilot), so the pilot is overruled only as
                        much as needed.

No ProtoMotions dependency: drives a G1Sim directly. Same math as step1_extraction/flight_computer/fbw.py
(verified: config D = capture point within 5 cm of support, torso within 50 deg, predicted-fall term on,
quiet=1.0 gives 58/58 on the held-out protocol).

Env / constructor kwargs mirror FBW_*: FBW_H, FBW_N, FBW_S, FBW_ITERS, FBW_ELITES, FBW_SIG_LEG/WAIST/ARM,
FBW_CP_TOL, FBW_UP_MIN, FBW_Z_MIN, FBW_SPIN, FBW_W_CP/UP/Z/SPIN/FALL, FBW_W_DEV, FBW_QUIET, FBW_SEED,
FBW_FALL, FBW_TEMP, FBW_LA_NOISE.
"""
import copy, os, sys
import numpy as np
import torch
import mujoco

sys_path = os.path.dirname(os.path.abspath(__file__))
ours = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    "..", "step1_extraction", "student", "ours"))
for p in (sys_path, ours):
    if p not in sys.path:
        sys.path.insert(0, p)

from priors import pd_map, next_obs


def _env(k, d, cast=float):
    return cast(os.environ.get(k, d))


CFG = dict(H=int(_env("FBW_H", 20)), N=int(_env("FBW_N", 64)), S=int(_env("FBW_S", 4)),
           iters=int(_env("FBW_ITERS", 1)), elites=int(_env("FBW_ELITES", 4)),
           sig_leg=float(_env("FBW_SIG_LEG", 0.25)), sig_waist=float(_env("FBW_SIG_WAIST", 0.20)),
           sig_arm=float(_env("FBW_SIG_ARM", 0.35)),
           cp_tol=float(_env("FBW_CP_TOL", 0.05)), up_min=float(_env("FBW_UP_MIN", 0.643)),
           z_min=float(_env("FBW_Z_MIN", 0.60)), spin_max=float(_env("FBW_SPIN", 3.0)),
           w_cp=float(_env("FBW_W_CP", 50.0)), w_up=float(_env("FBW_W_UP", 50.0)),
           w_z=float(_env("FBW_W_Z", 0.0)), w_spin=float(_env("FBW_W_SPIN", 0.0)),
           w_fall=float(_env("FBW_W_FALL", 1e3)), w_dev=float(_env("FBW_W_DEV", 1.0)),
           quiet=float(_env("FBW_QUIET", 1.0)), seed=int(_env("FBW_SEED", 0)),
           fall=int(_env("FBW_FALL", 1)), temp=float(_env("FBW_TEMP", 0.5)),
           la_noise=float(_env("FBW_LA_NOISE", 0.0)), threads=int(_env("FBW_THREADS", 4)))


class FlyByWire:
    def __init__(self, sim, dof_names, feet, cfg=None):
        import mujoco as mj
        self.mj = mj
        self.c = dict(CFG, **(cfg or {}))
        m = sim.m
        self.m = copy.deepcopy(m)                                   # private prior model
        self.decim = sim.decim
        jid = [m.joint(n).id for n in dof_names]
        act_of = {int(m.actuator_trnid[i, 0]): i for i in range(m.nu)}
        self.act = np.array([act_of[j] for j in jid])
        self.lo = m.jnt_range[jid, 0].astype(np.float64)
        self.hi = m.jnt_range[jid, 1].astype(np.float64)
        self.feet = [m.body(f).id for f in feet]
        self.torso = m.body("torso_link").id
        self.root = m.body("pelvis").id
        self.spec = mj.mjtState.mjSTATE_FULLPHYSICS
        self.ns = mj.mj_stateSize(self.m, self.spec)
        self.df = mj.MjData(self.m)                                 # scratch for features
        sig = []
        for n in dof_names:
            sig.append(self.c["sig_leg"] if any(s in n for s in ("hip", "knee", "ankle")) else
                       self.c["sig_waist"] if "waist" in n else self.c["sig_arm"])
        self.sig = np.array(sig)
        self.rng = np.random.default_rng(self.c["seed"])
        self.prev = np.zeros((2, len(jid)))                         # warm-start correction (2 knots)
        self.qad = np.array([int(m.jnt_qposadr[j]) for j in jid])
        self.dof = np.array([int(m.jnt_dofadr[j]) for j in jid])
        self.nq, self.nv = m.nq, m.nv
        self.nu = m.nu
        from priors import pd_map
        self.off, self.sc = (t.numpy().astype(np.float64) for t in pd_map())
        self.stats = dict(steps=0, interventions=0, pred_viol_pilot=[], pred_viol_sent=[], dev=[],
                          pfall=[], pfall_best=[], parts=[])
        self._parts = None

    # ---------------------------------------------------------------- physics helpers
    def _state(self, d):
        s = np.empty(self.ns)
        self.mj.mj_getState(self.m, d, s, self.spec)
        return s

    def _set_state(self, d, s):
        self.mj.mj_setState(self.m, d, s, self.spec)

    def _features(self, qpos, qvel):
        mj, m, d = self.mj, self.m, self.df
        d.qpos[:] = qpos; d.qvel[:] = qvel
        mj.mj_kinematics(m, d); mj.mj_comPos(m, d); mj.mj_comVel(m, d); mj.mj_subtreeVel(m, d)
        com = d.subtree_com[self.root]; v = d.subtree_linvel[self.root]
        P = np.array([d.xpos[f] for f in self.feet]); fz = P[:, 2]
        ground = P[fz < fz.min() + 0.03][:, :2]
        h = max(com[2] - fz.min(), 0.3)
        cp = com[:2] + v[:2] / np.sqrt(9.81 / h)
        if len(ground) == 1:
            dist = float(np.linalg.norm(cp - ground[0]))
        else:
            a, b = ground[0], ground[1]; ab = b - a
            t = float(np.clip((cp - a) @ ab / max(ab @ ab, 1e-9), 0, 1))
            dist = float(np.linalg.norm(cp - (a + t * ab)))
        up = float(d.xmat[self.torso].reshape(3, 3)[2, 2])
        return dist, up, float(qpos[2]), float(np.linalg.norm(qvel[3:6]))

    def _pilot_proprio(self, qpos, qvel):
        """proprioception [64] from qpos/qvel, matching the 349-d obs layout's first 64."""
        p = np.zeros(64)
        p[:29] = qpos[self.qad]
        p[29:58] = qvel[self.dof]
        d = self.df; d.qpos[:] = qpos; d.qvel[:] = qvel
        self.mj.mj_kinematics(self.m, d); self.mj.mj_comPos(self.m, d); self.mj.mj_comVel(self.m, d)
        v = np.zeros(6); self.mj.mj_objectVelocity(self.m, d, self.mj.mjtObj.mjOBJ_XBODY, self.torso, v, 1)
        p[58:61] = v[:3]              # torso spin in its own frame, as in G1Sim._obs
        p[61:64] = -d.xmat[self.torso].reshape(3, 3)[2]
        return p

    # ---------------------------------------------------------------- rollout
    def _rollout(self, st0, ctrl):
        """st0 [B, ns], ctrl [B, decim, nu] -> final states [B, ns]. [FIX 5] every rollout starts from the state it is given; before, st0 was
        ignored and each look-ahead step simulated a fresh robot in its default pose. (mujoco.rollout is still in 3.17, as a submodule.)"""
        from mujoco import rollout
        if not hasattr(self, "pool"):
            nt = max(1, int(self.c["threads"])); self.pool = rollout.Rollout(nthread=nt); self.datas = [self.mj.MjData(self.m) for _ in range(nt)]
        st, _ = self.pool.rollout(self.m, self.datas, np.ascontiguousarray(st0), np.ascontiguousarray(ctrl))
        return st[:, -1]

    # ---------------------------------------------------------------- the filter
    def filter(self, d, x, T_pilot, pilot):
        """d = world MjData (read only); x = 349-d observation; T_pilot = pilot joint targets now;
        pilot(X [B,349]) -> joint targets [B,29]. Returns (T_sent, intervened)."""
        c, H, J = self.c, self.c["H"], len(T_pilot)
        N = c["N"]
        K = self.rng.standard_normal((N, 2, J)) * self.sig
        K[0] = 0.0; K[1] = self.prev
        K[2:N // 2] += self.prev
        E = self.rng.standard_normal((c["S"], H, J)) * c["la_noise"] * self.sc
        s0 = self._state(d)
        total, viol, pfall, dT = self._score(K[:1], E, s0, x, T_pilot, pilot)
        self.stats["steps"] += 1
        self.stats["pred_viol_pilot"].append(float(viol[0]))
        self.stats.setdefault("parts", []).append(self._parts[0].copy())
        if viol[0] <= c["quiet"]:
            self.prev *= 0.5
            self.stats["pred_viol_sent"].append(float(viol[0])); self.stats["dev"].append(0.0)
            self.stats.setdefault("pfall", []).append(float(pfall[0]))
            self.stats.setdefault("pfall_best", []).append(float(pfall[0]))
            return T_pilot, False
        t1, v1, p1, d1 = self._score(K[1:], E, s0, x, T_pilot, pilot)
        total = np.concatenate([total, t1]); viol = np.concatenate([viol, v1])
        pfall = np.concatenate([pfall, p1]); dT = np.concatenate([dT, d1])
        for _ in range(c["iters"] - 1):
            el = np.argsort(total)[:c["elites"]]
            mu = K[el].mean(0)
            n2 = max(N // 2, c["elites"])
            K2 = mu[None] + self.rng.standard_normal((n2, 2, J)) * self.sig * 0.5
            t2, v2, p2, d2 = self._score(K2, E, s0, x, T_pilot, pilot)
            K = np.concatenate([K, K2]); total = np.concatenate([total, t2])
            viol = np.concatenate([viol, v2]); pfall = np.concatenate([pfall, p2])
            dT = np.concatenate([dT, d2])
        self.stats.setdefault("pfall", []).append(float(pfall.min()))
        self.stats.setdefault("pfall_best", []).append(float(pfall.min()))
        el = np.argsort(total)[:c["elites"]]
        z_ = total[el] - total[el].min()
        wts = np.zeros(len(K))
        wts[el] = np.exp(-z_ / max(c["temp"] * (z_.max() + 1e-9), 1e-9)); wts /= wts.sum()
        corr0 = (wts[:, None] * dT[:, 0]).sum(0)
        self.prev = np.stack([(wts[:, None] * dT[:, min(1, H - 1)]).sum(0),
                              (wts[:, None] * K[:, 1]).sum(0)])
        self.stats["interventions"] += 1
        self.stats["pred_viol_sent"].append(float((wts * viol).sum()))
        self.stats["dev"].append(float(np.abs(corr0).mean()))
        return np.clip(T_pilot + corr0, self.lo, self.hi), True

    def _score(self, K, E, s0, x, T_pilot, pilot):
        from priors import next_obs
        import torch
        c, H = self.c, self.c["H"]
        n, J = len(K), len(T_pilot)
        S = len(E)
        w = np.linspace(0, 1, H)[None, :, None]
        dT = (1 - w) * K[:, 0][:, None] + w * K[:, 1][:, None]            # [n, H, J]
        dTb = np.repeat(dT, S, 0); Eb = np.tile(E, (n, 1, 1)); B = n * S
        X = np.repeat(x[None], B, 0)
        st = np.repeat(s0[None], B, 0)
        viol = np.zeros(B); fallen = np.zeros(B, bool)
        parts = np.zeros((B, 5)); stop = np.zeros(B, bool)
        for k in range(H):
            Tp = np.tile(T_pilot, (B, 1)) if k == 0 else pilot(X)
            Ts = np.clip(Tp + dTb[:, k] + Eb[:, k], self.lo, self.hi)
            ctrl = np.zeros((B, self.decim, self.nu))
            ctrl[:, :, self.act] = Ts[:, None]
            st = self._rollout(st, ctrl)                                    # [B, ns]
            qpos = st[:, 1:1 + self.nq]; qvel = st[:, 1 + self.nq:1 + self.nq + self.nv]
            p = np.stack([self._pilot_proprio(qpos[i], qvel[i]) for i in range(B)])
            for i in range(B):
                if stop[i]:
                    continue
                dist, up, z, spin = self._features(qpos[i], qvel[i])
                if (z < 0.45 or up < 0.5) and not fallen[i]:
                    fallen[i] = True
                    if c["fall"]:
                        parts[i, 0] += c["w_fall"] * (H - k); stop[i] = True; continue
                parts[i, 1:] += (c["w_cp"] * max(dist - c["cp_tol"], 0) ** 2,
                                 c["w_up"] * max(c["up_min"] - up, 0) ** 2,
                                 c["w_z"] * max(c["z_min"] - z, 0) ** 2,
                                 c["w_spin"] * max(spin - c["spin_max"], 0) ** 2)
            viol = parts.sum(1)
            X = next_obs(torch.as_tensor(X), torch.as_tensor(p),
                         torch.as_tensor((Ts - self.off) / self.sc),
                         torch.as_tensor(self.off), torch.as_tensor(self.sc)).numpy()
        viol = viol.reshape(n, S).mean(1); pfall = fallen.reshape(n, S).mean(1)
        self._parts = parts.reshape(n, S, 5).mean(1)
        dev = (dT ** 2).mean(axis=(1, 2)) / (self.sig ** 2).mean()
        return viol + c["w_dev"] * dev, viol, pfall, dT

    def reset(self):
        self.prev[:] = 0.0

    def check_prior(self, d, T):
        """one-step prediction of the world (call before stepping it) - verifies prior exactness."""
        ctrl = np.zeros((1, self.decim, self.nu)); ctrl[:, :, self.act] = T
        st = self._rollout(self._state(d)[None], ctrl)
        return st[0, 1:1 + self.nq].copy()

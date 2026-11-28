#!/usr/bin/env python3
"""dance_moves.py - separate calculated functions per dance MOVE, composed at call time (owner idea, 2026-11-24).

One switch set for every motion forces a compromise: the single-leg functions that save a knee raise break pull rope, the stepping
functions that help a walk break the standing clips. Here each move keeps its OWN function (its own wbc.py switch set) and the policy
picks the move at every 50 Hz call from the reference look-ahead in the observation (blocks +1, +2, +4, +8 steps = 160 ms):

  hold   both feet stay down for the whole look-ahead and the body barely turns  -> support + DCM band (calc_band, proven on gestures)
  step   a foot lifts in the look-ahead, body stays over the feet (in-place steps, shuffles, side-to-side, salsa in place)
  travel a foot lifts and the reference body moves over the ground faster than v_travel (salsa forward, disco travel)
  turn   the reference torso yaws faster than w_turn (twirls, spins)

Selection uses only the observation (same query as a trained policy). Hysteresis: a move is kept for at least `dwell` calls, and
`hold` is entered only after the look-ahead has been all-stance for `dwell` calls, so a foot that is about to land is not dropped.
Saved as a .pt like every calculated policy: cfg = base switches + {"moves": {name: overrides}}; no weights.
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wbc
from wbc import WBC, FUT, GR, tan_norm

MOVE_NAMES = ("hold", "step", "travel", "turn")
SEL_DEFAULT = dict(v_travel=0.25, w_turn=1.5, dwell=5)


class DanceWBC(WBC):
    def __init__(self, cfg=None):
        super().__init__(cfg)
        self.base = dict(self.cfg)
        moves = self.base.get("moves", {}) or {}
        self.sel = dict(SEL_DEFAULT); self.sel.update(self.base.get("select", {}) or {})
        self.cfgs = {n: dict(self.base, **(moves.get(n) or {})) for n in MOVE_NAMES}
        self.move = "hold"; self.move_k = 0; self.calm_k = 0; self.feat = {}
        self.forced = self.base.get("force_move")                                         # diagnostics: one move everywhere

    # -- features from the reference look-ahead ------------------------------------------------------------------------------
    def _yaw(self, x, k, up):
        R = tan_norm(x[64 + 64 * k:70 + 64 * k].astype(np.float64))                        # reference torso relative to current torso
        e1 = np.array([1.0, 0, 0]) - up[0] * up; e1 /= np.linalg.norm(e1); e2 = np.cross(up, e1)
        h = R[:, 0]; return float(np.arctan2(h @ e2, h @ e1))

    def features(self, x):
        q, g_t = x[wbc.Q].astype(np.float64), x[GR].astype(np.float64)
        self.cfg = self.base
        self._pose(q, g_t); self.gp_now = self.gp.copy()
        plan = np.array([self.ref_stance(x, k) for k in range(4)])
        up = -g_t / np.linalg.norm(g_t)
        y = [self._yaw(x, k, up) for k in range(4)]
        wyaw = float(np.angle(np.exp(1j * (y[3] - y[0])))) / ((FUT[3] - FUT[0]) * self.base["dt"])
        # reference body speed over the ground: COM relative to a foot that stays planted over blocks +1..+4 (else the lower foot)
        keep = plan[0] & plan[2]
        if not keep.any(): keep = plan[0]
        i0 = int(np.argmin(np.where(keep, self._refh[0], 9.0))); sel = np.array([i0 == 0, i0 == 1])
        def rel(k):
            comk, Sk = self._refo[k]; pk, Rk = self._anchor(Sk, sel); return Rk.T @ (comk[:2] - pk[:2])
        v = float(np.linalg.norm(rel(2) - rel(0)) / ((FUT[2] - FUT[0]) * self.base["dt"]))
        return dict(plan=plan, lift=not plan.all(), wyaw=wyaw, v=v, yaw0=y[0])

    def select(self, x):
        f = self.features(x); self.feat = f; s = self.sel
        if self.forced: return self.forced
        if abs(f["wyaw"]) > s["w_turn"]: want = "turn"
        elif f["lift"]: want = "travel" if f["v"] > s["v_travel"] else "step"
        else: want = "hold"
        self.calm_k = self.calm_k + 1 if want == "hold" else 0
        if want == self.move: self.move_k += 1; return self.move
        if self.move_k < s["dwell"] and want != "turn" and self.move != "hold": self.move_k += 1; return self.move
        if want == "hold" and self.calm_k < s["dwell"] and self.move != "hold": self.move_k += 1; return self.move
        self.move, self.move_k = want, 0
        return want

    def torque(self, x, landing=False):
        name = self.select(x)
        self.cfg = self.cfgs[name]
        tau = super().torque(x, landing)
        self.last["move"] = name
        return tau

    def act(self, x):
        q = x[wbc.Q]
        if self.prev_q is None or np.abs(q - self.prev_q).max() > 0.3:
            self.move, self.move_k, self.calm_k = "hold", 0, 0
        return super().act(x)

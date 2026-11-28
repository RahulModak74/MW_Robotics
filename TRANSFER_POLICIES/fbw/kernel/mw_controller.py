"""mw_controller.py - the whole per-step decision in C++ (fbw_kernel): student + MW gate + flight computer.

    from mw_controller import CppController
    ctl = CppController(sim, DOF_NAMES, FEET, student)             # student = a student_prob LastLayer checkpoint (r7c)
    T, gate, corrected = ctl.step(sim.data, x)                     # x = the 349-d observation; T = joint targets to send

One native call replaces, per control step: the torch student (action and the epistemic warning epi), fbw_2.GatedFBW (gate,
latch, follow-through) and fbw.FlyByWire.filter (sampling, look-ahead, elite blend, warm start), plus the optional two-level
envelope. Python builds the observation and steps the world; nothing else.

Random draws (FBW_RNG):
  numpy  (default) the candidate and noise draws come from numpy's generator, in fbw.py's order, so the decisions can be compared
         with the Python flight computer one for one (bench/verify_controller.py). Costs one extra call on gated steps.
  native the kernel draws its own (std::mt19937_64): one call per step, no Python in the decision. A different random stream, so
         individual rescues can differ from fbw.py's.
Settings: every FBW_* of fbw.py, FBW2_* of fbw_2.py, FBW_PID_SOFT / _LO / _FULL (with FBW_PID=1) for the envelope, and
FBW_LA_DT / FBW_H_CORR / FBW_KEEP_WARM of fbw_fast.py.
"""
import os, time
import numpy as np
from fbw_fast import FlyByWireCpp
from fbw_2 import CFG2


class CppController:
    def __init__(self, sim, dof_names, feet, student, cfg=None, cfg2=None):
        self.fbw = f = FlyByWireCpp(sim, dof_names, feet, cfg, student=student)
        self.c2 = dict(CFG2, **(cfg2 or {}))
        if self.c2["sig"] != "epi":
            raise NotImplementedError("the native controller gates on epi (FBW2_SIG=epi)")
        self.rng_mode = os.environ.get("FBW_RNG", "numpy")
        env = dict(env_soft=float(os.environ.get("FBW_PID_SOFT", 0)) if os.environ.get("FBW_PID") == "1" else 0.0,
                   env_lo=float(os.environ.get("FBW_PID_LO", 0.0136)), env_full=float(os.environ.get("FBW_PID_FULL", 0.025)))
        self.c = dict(f.c, **{"fbw2_" + k: v for k, v in self.c2.items()}, **env, rng=self.rng_mode, full_cpp=1)
        self.k = f.k
        self.k.configure(dict(f.ccfg, N=f.c["N"], H=f.c["H"], S=f.c["S"], elites=f.c["elites"], iters=f.c["iters"], h_corr=f.c["h_corr"],
                              la_noise=f.c["la_noise"], temp=f.c["temp"], w_dev=f.c["w_dev"], quiet=f.c["quiet"], sig=f.sig,
                              thr=self.c2["thr"], latch=self.c2["latch"], release=self.c2["release"], calm=self.c2["calm"],
                              seed=f.c["seed"], **env))
        self.log = dict(sig=[], gate=[], inter=[], viol=[], t_fbw=[], t_pilot=[])

    def step(self, d, x):
        """d = the world's MjData (read only); x = the 349-d observation. Returns (joint targets [29], gate_open, corrected)."""
        f, x = self.fbw, np.ascontiguousarray(x, dtype=np.float64)
        if self.rng_mode == "native":
            T, gate, inter, sig, ts, tf = self.k.step(d._address, x); viol = np.nan
        else:
            gate, sig, T, ts = self.k.begin(d._address, x); inter, viol, tf = False, np.nan, 0.0
            if gate:
                t0 = time.perf_counter()
                zK = f.rng.standard_normal((f.c["N"], 2, len(f.sig))); zE = f.rng.standard_normal((f.c["S"], f.c["H"], len(f.sig)))
                T, inter, viol = self.k.finish(zK, zE)
                tf = time.perf_counter() - t0
        L = self.log
        L["sig"].append(float(sig)); L["gate"].append(bool(gate)); L["inter"].append(bool(inter)); L["viol"].append(viol)
        L["t_fbw"].append(tf); L["t_pilot"].append(ts)
        return np.asarray(T), bool(gate), bool(inter)

    def reset(self):
        self.k.reset()

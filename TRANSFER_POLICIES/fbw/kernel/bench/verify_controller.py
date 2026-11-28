"""verify_controller.py - the full C++ controller (mw_controller.CppController) against the Python stack it replaces
(torch student.uq -> fbw_2.GatedFBW -> fbw.FlyByWire.filter), tick for tick on the same moving robot, with numpy's random draws.
Three gate settings: always open, never open, and a threshold at the median warning so the gate opens and closes."""
import sys, os
import numpy as np
from bench_setup import *
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "..", "gate"))
from fbw_2 import GatedFBW
from mw_controller import CppController

st = make_student(); ys = st.base.ys


def epi_of(x):
    u = st.uq(torch.as_tensor(x[None], dtype=torch.float32)); return float((u["sig_epi"] / ys).mean()), u["action"][0].numpy().astype(np.float64)


def run(thr, la_noise, ticks=40):
    os.environ["FBW_LA_NOISE"] = str(la_noise)
    import fbw; fbw.CFG["la_noise"] = la_noise
    sim = FakeSim(); d = standing(sim, 0.3); pilot = make_pilot(st)
    c2 = dict(thr=thr, release=1, latch=3, calm=3)
    py = GatedFBW(sim, DOF_NAMES, FEET, cfg2=c2); cc = CppController(sim, DOF_NAMES, FEET, st, cfg2=c2)
    same_gate = same_inter = 0; dT = dS = 0.0; sigs = []
    for t in range(ticks):
        x = observation(py.fbw, d)
        sig, a = epi_of(x); T0 = OFF + SC * a
        Tp, gp, ip = py.filter(d, x, T0, pilot, sig)
        Tc, gc, ic = cc.step(d, x)
        same_gate += gp == gc; same_inter += ip == ic; dT = max(dT, np.abs(Tp - Tc).max()); dS = max(dS, abs(sig - cc.log["sig"][-1]) / sig)
        sigs.append(sig)
        d.ctrl[py.fbw.act] = Tp
        for _ in range(sim.decimation):
            mujoco.mj_step(sim.model, d)
    print(f"thr {thr:9.4g} la_noise {la_noise}: gate same {same_gate}/{ticks} (open {int(np.sum(py.log['gate']))}), corrected same {same_inter}/{ticks} "
          f"(py {int(np.sum(py.log['inter']))}), max |command diff| {dT:.2e} rad, max rel |epi diff| {dS:.1e}")
    return np.median(sigs)


med = run(0.0, 0.0)
run(1e9, 0.0)
run(med, 0.0)
run(med, 0.2)

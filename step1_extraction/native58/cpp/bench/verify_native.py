"""verify_native.py - the whole-C++ filter against fbw.py's filter(), plus its own-RNG mode.
  A. parity   (iters 1, shared draws): sent command + decision over 40 ticks of a moving robot, and the warm start carried between ticks
  B. quiet    (robot standing, strong pass): hands-off decisions + command returned unchanged
  C. own RNG  (iters 2, C++ draws): runs, stays inside the joint limits, decisions agree with fbw.py on >= 90 % of ticks (it is a
              different random stream, so not bit-identical), stats consistent
  D. reset    prev cleared"""
import os, sys
import numpy as np
from bench_setup import *
import fbw as FB
from fbw import FlyByWire
from fbw_fast import FlyByWireNative

sim = FakeSim(); d = standing(sim, 0.3); st = make_student(); pilot = make_pilot(st)
fails = []
def check(name, ok, msg):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {msg}")
    if not ok: fails.append(name)

def run(f, n, mod=None):
    out = []
    dd = standing(sim, 0.3)
    for t in range(n):
        x = observation(f, dd); T = pilot(x[None])[0]
        Tc, hit = f.filter(dd, x, T, pilot); out.append((Tc.copy(), hit, T.copy()))
        dd.ctrl[f.act] = Tc
        for _ in range(sim.decimation): mujoco.mj_step(sim.model, dd)
    return out

# A. parity (config D has iters 1)
fp = FlyByWire(sim, DOF_NAMES, FEET); fn = FlyByWireNative(sim, DOF_NAMES, FEET, student=st)
assert fn.native_rng == 0 and fp.c["iters"] == 1
a, b = run(fp, 40), run(fn, 40)
dm = max(np.abs(x[0] - y[0]).max() for x, y in zip(a, b)); agree = sum(x[1] == y[1] for x, y in zip(a, b))
check("A parity", agree == 40 and dm < 1e-6, f"same decision {agree}/40, interventions py {fp.stats['interventions']} native {fn.stats['interventions']}, max|sent diff| {dm:.2e} rad")
dv = max(abs(x - y) for x, y in zip(fp.stats['pred_viol_sent'], fn.stats['pred_viol_sent']))
check("A stats", dv < 1e-6 * max(1, max(fp.stats['pred_viol_sent'])), f"max|pred_viol_sent diff| {dv:.2e}")

# B. quiet: a big tolerance -> hands off, command is the pilot's, bit for bit
fq = FlyByWireNative(sim, DOF_NAMES, FEET, cfg=dict(quiet=1e9), student=st)
q = run(fq, 5)
check("B quiet", all((not h) and np.array_equal(Tc, T) for Tc, h, T in q) and fq.stats["interventions"] == 0, "5/5 hands-off, command == pilot exactly")

# C. own RNG, iters 2
os.environ["FBW_NATIVE_RNG"] = "1"
fr = FlyByWireNative(sim, DOF_NAMES, FEET, cfg=dict(iters=2), student=st); assert fr.native_rng == 1
fe = FlyByWire(sim, DOF_NAMES, FEET, cfg=dict(iters=2))
c, e = run(fr, 20), run(fe, 20)
inside = all((Tc >= fr.lo - 1e-9).all() and (Tc <= fr.hi + 1e-9).all() for Tc, _, _ in c)
ag = sum(x[1] == y[1] for x, y in zip(c, e))
check("C own-RNG", inside and ag >= 18 and np.isfinite(fr.stats["pred_viol_sent"]).all(), f"inside joint limits {inside}, same decision as fbw.py {ag}/20, interventions {fr.stats['interventions']} vs {fe.stats['interventions']}")
v_n = np.mean(fr.stats["pred_viol_sent"]); v_p = np.mean(fe.stats["pred_viol_sent"])
check("C quality", v_n <= 2.0 * v_p + 1.0, f"mean predicted violation sent: native {v_n:.3f} vs py {v_p:.3f}")

# D. reset
fr.reset(); check("D reset", not fr.k.prev().any() and not fr.prev.any(), "warm start cleared")
print("\nALL PASS" if not fails else f"\nFAILED: {fails}"); sys.exit(1 if fails else 0)

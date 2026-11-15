import sys, time, numpy as np
import os; REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, f"{REPO}/kernel/bench"); sys.path.insert(0, f"{REPO}/kernel")
from bench_setup import *
from fbw_fast import FlyByWireNative
sim = FakeSim(); d = standing(sim, 0.3); st = make_student(); pilot = make_pilot(st)
def timeit(cfg, n=15):
    f = FlyByWireNative(sim, DOF_NAMES, FEET, cfg=cfg, student=st)
    x = observation(f, d); T = pilot(x[None])[0]
    f.filter(d, x, T, pilot)                      # warm up
    ts = []; hits = 0
    for _ in range(n):
        t = time.perf_counter(); _, h = f.filter(d, x, T, pilot); ts.append((time.perf_counter() - t) * 1e3); hits += h
    return np.array(ts), hits
for name, cfg in (("quiet (pass)", dict(quiet=1e9)), ("correction (search)", {})):
    for thr in (1, 4, 6):
        os.environ["FBW_THREADS"] = str(thr)
        ts, h = timeit(dict(cfg, threads=thr))
        print(f"{name:20s} threads {thr}: median {np.median(ts):7.1f} ms  p90 {np.percentile(ts,90):7.1f}  max {ts.max():7.1f}  (interventions {h}/15)")

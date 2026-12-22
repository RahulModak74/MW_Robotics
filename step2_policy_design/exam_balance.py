"""exam_balance.py - held-out exam for the balance policy: conditions that were not used to design, tune or train it. CPU, about a minute.

    python3 exam_balance.py [--seconds 30] [--jobs 8]       writes runs/exam_balance.json

Each case runs four pilots for the full time with one fixed random seed per case:
  old     the 80 ms look-ahead policy as it was, with motors, units and start pose repaired
  prior   the balance policy on physics alone, no data
  trained runs/balance_g1.pt (trained on the unloaded robot)
  hold    no control: motors hold the standing pose
A case is passed only if the robot is still standing at the end.                                        *MW = Modak-Walawalkar"""
import os; os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
import argparse, contextlib, io, json, multiprocessing as mp
import numpy as np
from collections import deque
from cpu_policy_trainer_standalone import Belief, CFG, DT, F_G, F_QD, F_Q, F_W, G1Sim, MPC, physics_prior
from balance_policy import BalancePolicy, Linear, load, reference, stance

HERE = os.path.dirname(os.path.abspath(__file__)); XML = os.path.expanduser("~/ProtoMotions/protomotions/data/assets/mjcf/g1_holo_compat.xml")
CASES = {"quiet": {}, "joint sensor noise 0.01 rad, 0.2 rad/s": dict(noise=1.0), "tilt error 1 deg": dict(tilt=1.0), "delay 20 ms": dict(delay=1),
         "delay 40 ms": dict(delay=2), "motors 15 % weak": dict(motor=0.85), "motors 15 % strong": dict(motor=1.15), "+3 kg on torso": dict(payload=3.0),
         "+6 kg on torso": dict(payload=6.0), "+2 kg in the right hand": dict(hand=2.0), "slippery floor (friction 0.4)": dict(mu=0.4),
         "shoves every 3 s, up to 0.15 m/s": dict(shove=0.15), "shoves every 3 s, up to 0.20 m/s": dict(shove=0.20),
         "all at once: noise, 20 ms, 10 % weak, +2 kg, shoves 0.10": dict(noise=1.0, delay=1, motor=0.9, payload=2.0, shove=0.10)}


def one(job):
    name, c, pilot, secs, seed = job; rng = np.random.default_rng(1000 + seed)
    with contextlib.redirect_stdout(io.StringIO()): s = G1Sim(XML)
    if pilot in ("trained", "hold"): pol, _ = load(os.path.join(HERE, "runs", "balance_g1.pt"))
    elif pilot == "prior": pol = BalancePolicy(Linear(s, stance()))
    else:
        s2 = np.concatenate([np.full(29, 1e-4), np.full(29, 0.25), np.full(3, 0.09), np.full(3, 4e-4)]); pol = MPC(CFG).build(Belief(*physics_prior(s.kp, s.kd, s.I, s2)).W)
    m = s.m; import mujoco                                             # now change the world; the policy is not told
    if "motor" in c: m.actuator_gainprm[:, 0] *= c["motor"]; m.actuator_biasprm[:, 1:3] *= c["motor"]
    if "payload" in c: m.body_mass[s.torso] += c["payload"]
    if "hand" in c: m.body_mass[m.body("right_wrist_yaw_link").id] += c["hand"]
    if "mu" in c: m.geom_friction[:, 0] = c["mu"]
    mujoco.mj_setConst(m, s.d)
    q0 = stance() + rng.normal(0, 0.01, 29); s.reset(q=q0); prev = stance(); lag = deque([stance()] * (c.get("delay", 0) + 1), maxlen=c.get("delay", 0) + 1)
    tilt = np.radians(c.get("tilt", 0)) * np.array([1, 1, 0]) / np.sqrt(2); err = []; n = int(secs / DT)
    for k in range(n):
        rq, rv = reference(k * DT); x = s._obs(rq, rv, prev)
        if "noise" in c: x[F_Q] += rng.normal(0, 0.01, 29); x[F_QD] += rng.normal(0, 0.2, 29); x[F_W] += rng.normal(0, 0.05, 3); x[F_G] += rng.normal(0, 0.01, 3)
        x[F_G] += tilt
        T = np.clip(rq, s.lo, s.hi) if pilot == "hold" else pol.act(x, s.lo, s.hi); lag.append(T); prev = T
        if "shove" in c and k % 150 == 149: a = rng.uniform(0, 2 * np.pi); s.d.qvel[:2] += c["shove"] * rng.uniform(0.5, 1) * np.array([np.cos(a), np.sin(a)])
        s.step(lag[0]); err.append(np.abs(s.d.qpos[s.qad] - rq).mean())
        if s.d.qpos[2] < 0.45: break
    return name, pilot, seed, round((k + 1) * DT, 2), bool(s.d.qpos[2] >= 0.45), round(float(np.mean(err)), 4)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--seconds", type=float, default=30); ap.add_argument("--jobs", type=int, default=8); ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args(); P = ("old", "hold", "prior", "trained")
    jobs = [(n, c, p, a.seconds, sd) for n, c in CASES.items() for p in P for sd in range(a.seeds)]
    with mp.Pool(a.jobs) as pool: res = pool.map(one, jobs, chunksize=1)
    out = {}
    for n, p, sd, t, ok, e in res: out.setdefault(n, {}).setdefault(p, []).append(dict(seed=sd, stood_s=t, passed=ok, track_err_rad=e))
    print(f"{'condition':58s}" + "".join(f"{p:>16s}" for p in P))
    for n, r in out.items(): print(f"{n:58s}" + "".join(f"{sum(z['passed'] for z in r[p]):>4d}/{len(r[p])} {np.mean([z['stood_s'] for z in r[p]]):6.1f} s" for p in P))
    print(f"{'TOTAL still standing after ' + str(a.seconds) + ' s':58s}" + "".join(f"{sum(z['passed'] for r in out.values() for z in r[p]):>4d}/{len(out) * a.seeds}         " for p in P))
    os.makedirs(os.path.join(HERE, "runs"), exist_ok=True); json.dump(out, open(os.path.join(HERE, "runs", "exam_balance.json"), "w"), indent=1)

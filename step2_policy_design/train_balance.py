"""train_balance.py - teacher-free training of the MW* balance policy on a CPU (seconds, no GPU, no RL).

    python3 train_balance.py [--rounds 4] [--steps 1000] [--payload KG] [--name balance_g1]

Round 0 acts on the physics prior alone. Each round then adds its transitions to the belief and re-solves the policy. --payload puts an
unknown load on the robot's torso: the prior does not know about it, the notes have to find it.             *MW = Modak-Walawalkar"""
import argparse, json, os, time
import numpy as np
from cpu_policy_trainer_standalone import Belief, DT, F_G, F_Q, F_QD, F_T, G1Sim, NJ, features
from balance_policy import BalancePolicy, Linear, reference, save, stance

XML = os.path.expanduser("~/ProtoMotions/protomotions/data/assets/mjcf/g1_holo_compat.xml")
HERE = os.path.dirname(os.path.abspath(__file__))


def episode(sim, pol, steps, rng, noise, T0):
    sim.reset(q=stance()); prev = T0.copy(); X, T, ok = [], [], True
    for k in range(steps):
        rq, rv = reference(k * DT); x = sim._obs(rq, rv, prev)
        Tk = np.clip(pol.act(x, sim.lo, sim.hi) + noise * rng.standard_normal(NJ), sim.lo, sim.hi)
        sim.step(Tk); X.append(x); T.append(Tk); prev = Tk
        if sim.d.qpos[2] < 0.45: ok = False; break
    return np.array(X), np.array(T), ok


def train(rounds=4, steps=1000, payload=0.0, noise=0.01, seed=0):
    t0 = time.time(); rng = np.random.default_rng(seed); model, world = G1Sim(XML), G1Sim(XML, payload=payload)
    lin = Linear(model, stance()); bel = Belief(*lin.prior()); pol = BalancePolicy(lin).build(bel.W); log = []
    print(f"physics prior ready in {time.time() - t0:.1f} s")
    for r in range(rounds + 1):
        X, T, ok = episode(world, pol, steps, rng, noise, lin.T0)
        _, Phi = features(X[:-1]); Phi[:, F_T] = T[:-1]; Y = X[1:, :64]; e = bel.predict(Phi) - Y
        rec = dict(round=r, notes_before=int(bel.n), stood_s=round(len(X) * DT, 2), fell=not ok,
                   track_err_rad=round(float(np.abs(X[:, F_Q] - X[:, 99:128]).mean()), 4),
                   lean_deg=round(float(np.degrees(np.arcsin(np.clip(X[len(X) // 2:, F_G.start].mean(), -1, 1)))), 2),
                   pred_rmse_q=float(f"{np.sqrt((e[:, F_Q] ** 2).mean()):.2e}"), pred_rmse_qd=float(f"{np.sqrt((e[:, F_QD] ** 2).mean()):.2e}"))
        log.append(rec); print(json.dumps(rec), flush=True)
        if r < rounds: bel.add(Phi, Y); bel.refit(); pol.build(bel.W)
    return lin, bel, log, time.time() - t0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--rounds", type=int, default=4); ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--payload", type=float, default=0.0); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="balance_g1"); a = ap.parse_args()
    lin, bel, log, secs = train(a.rounds, a.steps, a.payload, seed=a.seed)
    os.makedirs(os.path.join(HERE, "runs"), exist_ok=True); path = os.path.join(HERE, "runs", a.name + ".pt"); save(path, lin, bel, log)
    json.dump(log, open(path[:-3] + "_rounds.json", "w"), indent=1); print(f"saved {path}  ({bel.n} notes, {secs:.0f} s in total)")

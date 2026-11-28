#!/usr/bin/env python3
"""cmaes_tune.py - calibrate the calculated policy's physical gains with CMA-ES on the evaluator replica (CPU, no network).

Reviewer conditions (REVIEWER_2.md, Q7): tune on a held-out split, validate on the rest, one tuning run, never tune simulator/env
quantities (env kp/kd, action offset, spawn). Objective per candidate: mean survived fraction over the training clips + 0.5 x the worst
clip's fraction (a pass counts as 1). Output: results/cmaes/<tag>.json (best gains, history) + validation on held-out clips.

    python cmaes_tune.py <tag> [gens] [pop]
"""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import replay

TRAIN = ["fam00", "fam01", "fam03", "fam07", "fam14"]                       # reviewer's split
HELD = [f"fam{i:02d}" for i in range(21) if f"fam{i:02d}" not in TRAIN] + ["wave", "high5", "dance", "walk"]

BASE = dict(mode="hybrid", land_steps=0, cone=1, preview=1, anchor_one=1, gate=0, plan_corner=0)
# name: (low, high, start) - every one is a physical gain/threshold with a one-line meaning in wbc.py
SPACE = {
    "bal":          (0.3, 2.0, 1.0),    # balance force strength (x m a_com)
    "xi_max":       (0.1, 0.5, 0.2),    # capture-point error clip [m]
    "xi_band":      (0.0, 0.10, 0.06),  # stability band margin inside the support polygon [m]
    "k_dcm":        (1.0, 6.0, 2.0),    # DCM feedback gain [1/s]
    "kp_scale":     (1.5, 5.0, 3.0),    # joint stiffness multiple of the env PD
    "kd_scale":     (1.0, 3.0, 1.7),    # joint damping multiple
    "contact_h":    (0.02, 0.05, 0.04), # reference stance height band [m]
    "mu_plan":      (0.3, 0.9, 0.5),    # friction coefficient used in the contact cone
    "fz_max":       (1.2, 2.5, 1.5),    # per-foot force cap [x body weight]
    "min_load":     (0.02, 0.3, 0.1),   # residual force cap of a foot about to lift
    "step_k":       (0.0, 1.5, 0.0),    # swing-foot offset per metre of capture-point error
    "swing_gain":   (0.0, 1.5, 0.0),    # swing foot -> reference foothold (relative to stance foot); < 0.1 = off
    "catchup_frac": (0.0, 0.9, 0.0),    # hold a planted foot until COM speed reaches this fraction of the reference; < 0.1 = off
    "band_v":       (0.05, 1.0, 0.15),  # stability band only when reference body speed < this [m/s]
    "vgain":        (0.5, 1.5, 1.0),    # reference velocity gain in the DCM target
    "swing_v":      (0.2, 1.0, 1.0),    # reference foot sliding speed that marks a swing foot [m/s] (1.0 ~ off)
}
NAMES = list(SPACE); LO = np.array([SPACE[n][0] for n in NAMES]); HI = np.array([SPACE[n][1] for n in NAMES])


def decode(z):
    v = LO + (HI - LO) * (1 / (1 + np.exp(-z)))                            # unbounded search space -> box
    cfg = dict(BASE); cfg.update({n: float(x) for n, x in zip(NAMES, v)})
    cfg["swing_track"] = int(cfg["swing_gain"] >= 0.1); cfg["catchup"] = int(cfg["catchup_frac"] >= 0.1)
    return cfg


def encode(v):
    p = (np.asarray(v) - LO) / (HI - LO); p = np.clip(p, 1e-3, 1 - 1e-3); return np.log(p / (1 - p))


def frac(res):
    fell, n, _, _ = res; return 1.0 if fell is None else fell / n


def evaluate(pool, cfgs, clips):
    jobs = [(c, cfg) for cfg in cfgs for c in clips]
    out = pool.starmap(replay.run, jobs); k = len(clips)
    return [[frac(r) for r in out[i * k:(i + 1) * k]] for i in range(len(cfgs))]


def fitness(fr): return float(np.mean(fr) + 0.5 * np.min(fr))


def main():
    tag = sys.argv[1]; gens = int(sys.argv[2]) if len(sys.argv) > 2 else 15; lam = int(sys.argv[3]) if len(sys.argv) > 3 else 12
    out_dir = os.path.join(HERE, "..", "results", "cmaes"); os.makedirs(out_dir, exist_ok=True)
    from multiprocessing import Pool
    pool = Pool(int(os.environ.get("PAR", "3")))
    n = len(NAMES); mean = encode([SPACE[k][2] for k in NAMES]); sigma = 0.6
    mu = lam // 2; wts = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1)); wts /= wts.sum(); mueff = 1 / (wts ** 2).sum()
    cc = (4 + mueff / n) / (n + 4 + 2 * mueff / n); cs = (mueff + 2) / (n + mueff + 5)
    c1 = 2 / ((n + 1.3) ** 2 + mueff); cmu = min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((n + 2) ** 2 + mueff))
    damps = 1 + 2 * max(0, np.sqrt((mueff - 1) / (n + 1)) - 1) + cs; chin = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
    pc = np.zeros(n); ps = np.zeros(n); C = np.eye(n)
    base_fr = evaluate(pool, [decode(mean)], TRAIN)[0]; best = (fitness(base_fr), mean.copy(), base_fr)
    print(f"start fitness {best[0]:.3f} train {np.round(base_fr, 2)}", flush=True); hist = []
    t0 = time.time()
    for g in range(gens):
        D2, B = np.linalg.eigh(C); D = np.sqrt(np.maximum(D2, 1e-20))
        zs = np.random.randn(lam, n); ys = zs @ np.diag(D) @ B.T; xs = mean + sigma * ys
        frs = evaluate(pool, [decode(x) for x in xs], TRAIN); fits = np.array([fitness(f) for f in frs])
        order = np.argsort(-fits)
        if fits[order[0]] > best[0]: best = (float(fits[order[0]]), xs[order[0]].copy(), frs[order[0]])
        yw = wts @ ys[order[:mu]]; mean = mean + sigma * yw
        Cinvsqrt = B @ np.diag(1 / D) @ B.T
        ps = (1 - cs) * ps + np.sqrt(cs * (2 - cs) * mueff) * Cinvsqrt @ yw
        hsig = np.linalg.norm(ps) / np.sqrt(1 - (1 - cs) ** (2 * (g + 1))) / chin < 1.4 + 2 / (n + 1)
        pc = (1 - cc) * pc + hsig * np.sqrt(cc * (2 - cc) * mueff) * yw
        C = (1 - c1 - cmu) * C + c1 * (np.outer(pc, pc) + (1 - hsig) * cc * (2 - cc) * C) + cmu * (ys[order[:mu]].T * wts) @ ys[order[:mu]]
        sigma *= np.exp((cs / damps) * (np.linalg.norm(ps) / chin - 1))
        hist.append(dict(gen=g, best=float(fits.max()), mean=float(fits.mean()), best_so_far=best[0]))
        print(f"gen {g:2d} best {fits.max():.3f} mean {fits.mean():.3f} best-so-far {best[0]:.3f} train {np.round(best[2], 2)} sigma {sigma:.2f} ({time.time() - t0:.0f} s)", flush=True)
    cfg = decode(best[1])
    held = evaluate(pool, [cfg], HELD)[0]
    res = dict(tag=tag, cfg=cfg, train=dict(zip(TRAIN, best[2])), held=dict(zip(HELD, held)), fitness=best[0], history=hist,
               train_pass=int(sum(f >= 1 for f in best[2])), held_pass=int(sum(f >= 1 for f in held)))
    json.dump(res, open(os.path.join(out_dir, f"{tag}.json"), "w"), indent=1)
    print("BEST CFG", json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in cfg.items()}))
    print(f"TRAIN pass {res['train_pass']}/{len(TRAIN)}  HELD-OUT pass {res['held_pass']}/{len(HELD)}: " + " ".join(f"{c}:{'P' if f >= 1 else round(f, 2)}" for c, f in zip(HELD, held)))


if __name__ == "__main__":
    main()

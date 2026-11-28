#!/usr/bin/env python3
"""task_search.py <task> - a calculated policy for ONE task, chosen only on that task's clips (evaluator replica, exact rule).

Tasks: dance (30 generated dances; tuned on the 15 even ones, the 15 odd ones are held out), gesture, everyday, exercise, locomotion
(familiar library clips of that category, all used: too few to hold out). Greedy coordinate search, 2 passes:
  stage G - global physical settings (gains, DCM band, contact threshold, friction, sit-back, swing stiffness), one at a time
  stage M - per-move function sets (dance_moves.py: hold / step / travel / turn), one move at a time
Score = passes, tie-break = mean fraction of each clip survived. Writes results/task_policies/<task>.json and calc/task_<task>.pt.

    PAR=3 taskset -c 6,7,8 python3 task_search.py dance
"""
import os, sys, json, time
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import replay, wbc

BASE = dict(mode="hybrid", land_steps=0, contact_h=0.04, cone=1, xi_max=0.2, bal=1.0, xi_band=0.06)
GLOBAL = [("kp_scale", [2.0, 4.0]), ("kd_scale", [1.2, 2.5]), ("xi_band", [0.0, 0.03, 0.09]), ("k_dcm", [1.0, 3.0]),
          ("xi_max", [0.1, 0.3]), ("contact_h", [0.03, 0.06]), ("mu_plan", [0.7]), ("swing_kp", [0.5]), ("band_ss", [0.02]),
          ("sit_back", [dict(sit_back=1, sb_cap=0.0), dict(sit_back=1, sb_cap=-0.02)])]
SB = dict(sit_back=1, sb_cap=-0.02)
MOVES = {"hold": [dict(SB), dict(sit_back=1, sb_cap=0.0), dict(xi_band=0.09)],
         "step": [dict(SB), dict(gate_ahead=1, shift_ik=1), dict(gate_ahead=1, shift_ik=1, hold_ik=1), dict(swing_kp=0.5),
                  dict(band_ss=0.02), dict(edge=1), dict(xi_band=0.0)],
         "travel": [dict(SB), dict(preview=1, anchor_one=1), dict(preview=1, anchor_one=1, swing_track=1), dict(catchup=1),
                    dict(swing_kp=0.5), dict(xi_band=0.0)],
         "turn": [dict(SB), dict(mz_max=20.0), dict(mu_plan=0.7), dict(swing_kp=0.5), dict(xi_band=0.0)]}


def task_clips(task):
    if task == "dance":
        allc = [f"dnc{i:02d}" for i in range(30)]; return allc[0::2], allc[1::2]
    cat = json.load(open(os.path.join(HERE, "..", "results", "motion_catalog.json")))
    return [f"fam{i:02d}" for lib, i, f, mid, c, txt in cat if lib == "familiar" and c == task], []


def cfg_of(g, mv):
    c = dict(BASE, **g); mv = {k: v for k, v in mv.items() if v}
    if mv: c["moves"] = mv
    return c


def score(cfg, clips, pool):
    res = pool.starmap(replay.run, [(c, cfg) for c in clips])
    per = {c: (r[0] is None, (r[0] if r[0] is not None else r[1]) / r[1]) for c, r in zip(clips, res)}
    return sum(v[0] for v in per.values()), sum(v[1] for v in per.values()) / len(per), per


if __name__ == "__main__":
    task = sys.argv[1]; train, held = task_clips(task)
    outd = os.path.join(HERE, "..", "results", "task_policies"); os.makedirs(outd, exist_ok=True)
    g, mv, log = {}, {}, []
    with Pool(int(os.environ.get("PAR", "3"))) as pool:
        cur = score(cfg_of(g, mv), train, pool)
        print(f"[{task}] train {len(train)} clips, held-out {len(held)}; baseline (calc_band) {cur[0]}/{len(train)} frac {cur[1]:.3f}", flush=True)
        for p in range(2):
            improved = False
            for name, vals in GLOBAL:
                for v in vals:
                    tg = dict(g)
                    if name == "sit_back": tg.pop("sit_back", None); tg.pop("sb_cap", None); tg.update(v)
                    else: tg[name] = v
                    s = score(cfg_of(tg, mv), train, pool); log.append(dict(stage="G", pass_=p, set={name: v}, passes=s[0], frac=s[1]))
                    tag = "*" if (s[0], s[1]) > (cur[0], cur[1]) else " "
                    print(f" {tag} G{p} {name}={json.dumps(v):40s} {s[0]}/{len(train)} frac {s[1]:.3f}", flush=True)
                    if (s[0], s[1]) > (cur[0], cur[1]): cur, g, improved = s, tg, True
            for m in ("hold", "step", "travel", "turn"):
                for cand in MOVES[m]:
                    tm = dict(mv); tm[m] = cand
                    s = score(cfg_of(g, tm), train, pool); log.append(dict(stage="M", pass_=p, move=m, set=cand, passes=s[0], frac=s[1]))
                    tag = "*" if (s[0], s[1]) > (cur[0], cur[1]) else " "
                    print(f" {tag} M{p} {m:6s} {json.dumps(cand):40s} {s[0]}/{len(train)} frac {s[1]:.3f}", flush=True)
                    if (s[0], s[1]) > (cur[0], cur[1]): cur, mv, improved = s, tm, True
            if not improved: break
        cfg = cfg_of(g, mv)
        out = dict(task=task, cfg=cfg, train=dict(passes=cur[0], n=len(train), frac=cur[1], passed=sorted(c for c, v in cur[2].items() if v[0])), log=log)
        b0 = score(BASE, train + held, pool)
        if held:
            h = score(cfg, held, pool); out["held"] = dict(passes=h[0], n=len(held), frac=h[1], passed=sorted(c for c, v in h[2].items() if v[0]))
            hb = score(BASE, held, pool); out["held_base"] = dict(passes=hb[0], n=len(held))
            print(f"[{task}] held-out: task policy {h[0]}/{len(held)} vs calc_band {hb[0]}/{len(held)}", flush=True)
    json.dump(out, open(os.path.join(outd, f"{task}.json"), "w"), indent=1)
    wbc.CalcWBC(cfg).save(os.path.join(HERE, f"task_{task}.pt"))
    print(f"[{task}] train {cur[0]}/{len(train)} (calc_band on all {task} clips: {b0[0]}/{len(train) + len(held)}); cfg {json.dumps(cfg)}", flush=True)

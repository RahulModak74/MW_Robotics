#!/usr/bin/env python3
"""move_search.py - choose each dance move's OWN function set (dance_moves.py), one move at a time, in the evaluator replica.

Score = passes over the 30 generated dances + 21 familiar clips (exact evaluator rule in the replica), tie-break = mean fraction of
each clip survived. Greedy: for move in hold, step, travel, turn: try every candidate set for that move with the other moves fixed at
their current best; keep the best. Familiar clips are in the score so a dance gain cannot silently break a gesture.

    PAR=3 taskset -c 6,7,8 python3 move_search.py [out.json]
"""
import os, sys, json, time
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import replay

BASE = dict(mode="hybrid", land_steps=0, contact_h=0.04, cone=1, xi_max=0.2, bal=1.0, xi_band=0.06)
CLIPS = [f"dnc{i:02d}" for i in range(30)] + [f"fam{i:02d}" for i in range(21)]
SB = dict(sit_back=1, sb_cap=-0.02)
CAND = {
    "hold":   [{}, dict(SB), dict(sit_back=1, sb_cap=0.0)],
    "step":   [{}, dict(SB), dict(gate_ahead=1, shift_ik=1), dict(swing_kp=0.5), dict(band_ss=0.02), dict(edge=1),
               dict(SB, swing_kp=0.5)],
    "travel": [{}, dict(SB), dict(preview=1, anchor_one=1), dict(preview=1, anchor_one=1, swing_track=1), dict(catchup=1),
               dict(swing_kp=0.5)],
    "turn":   [{}, dict(SB), dict(mz_max=20.0), dict(mu_plan=0.7), dict(swing_kp=0.5)],
}


def score(moves, pool):
    cfg = dict(BASE, moves={k: v for k, v in moves.items()} or {"hold": {}})
    if not any(moves.values()): cfg["moves"] = {"hold": {}}
    res = pool.starmap(replay.run, [(c, cfg) for c in CLIPS])
    per = {c: (r[0] is None, (r[0] if r[0] is not None else r[1]) / r[1]) for c, r in zip(CLIPS, res)}
    d = sum(per[c][0] for c in CLIPS[:30]); f = sum(per[c][0] for c in CLIPS[30:])
    return d + f, sum(v[1] for v in per.values()) / len(per), d, f, per


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "results", "move_search.json")
    best = {k: {} for k in CAND}; log = []
    with Pool(int(os.environ.get("PAR", "3"))) as pool:
        s0 = score(best, pool); print(f"baseline: dances {s0[2]}/30 familiar {s0[3]}/21 frac {s0[1]:.3f}", flush=True)
        cur = s0
        for mv in ("hold", "step", "travel", "turn"):
            for cand in CAND[mv][1:]:
                trial = dict(best); trial[mv] = cand; t0 = time.time()
                s = score(trial, pool)
                print(f"  {mv:6s} {json.dumps(cand):60s} dances {s[2]:2d}/30 familiar {s[3]:2d}/21 frac {s[1]:.3f} ({time.time()-t0:.0f}s)", flush=True)
                log.append(dict(move=mv, cand=cand, dances=s[2], familiar=s[3], frac=s[1]))
                if (s[0], s[1]) > (cur[0], cur[1]): cur, best = s, trial
            print(f"=> {mv}: {json.dumps(best[mv])}  dances {cur[2]}/30 familiar {cur[3]}/21", flush=True)
    passed = sorted(c for c, v in cur[4].items() if v[0])
    json.dump(dict(base=BASE, moves=best, dances=cur[2], familiar=cur[3], frac=cur[1], passed=passed, log=log), open(out, "w"), indent=1)
    print("best moves:", json.dumps(best)); print("passed:", passed)

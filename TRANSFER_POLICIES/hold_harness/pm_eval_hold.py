#!/usr/bin/env python3
"""pm_eval_hold.py - the MW student in ProtoMotions' REAL evaluator with a slower control loop (dynamic-similarity deviation test).

The small robot (scale s) running its loop at f_real is, in G1 units, the G1 controlled at f_real*sqrt(s) (50 Hz at s 0.5 -> 35.4 Hz).
The evaluator runs at a fine tick (TICK_HZ, default 250 Hz: 1 kHz physics, PD unchanged) with the reference look-ahead kept at the
student's 20/40/80/160 ms (future steps scaled to ticks); the student decides every HOLD ticks and its PD target is held in between
(HOLD 5 = the normal 50 Hz, the sanity check; HOLD 7 = 28 ms = 35.7 Hz). Nothing in ProtoMotions or the student is modified.

    HOLD=7 python pm_eval_hold.py <pm_eval_student.py args>      (run through run_hold.sh)
"""
import os, sys
HOLD = int(os.environ.get("HOLD", "5"))
import importlib as _il
P = _il.import_module(os.environ.get("HOOK", "pm_eval_student"))   # installs the student hook (pm_eval_student, or pm_eval_fbw2 = MW-gated FBW_2)
from protomotions.agents.evaluators.base_evaluator import BaseEvaluator
inner = BaseEvaluator._policy_action
ST = {"n": 0, "a": None, "calls": 0}


def held(self, obs_td):
    if ST["a"] is None or ST["n"] % HOLD == 0:
        ST["a"] = inner(self, obs_td); ST["calls"] += 1
    ST["n"] += 1
    return ST["a"]


def _wrap(fn):
    def on_start(self, env_ids):               # new episode: decide on its first tick
        ST["n"] = 0; ST["a"] = None
        return fn(self, env_ids)
    return on_start


BaseEvaluator._policy_action = held

if P.use_fbw:
    # the FBW look-ahead must step one DECISION period (HOLD ticks), not one evaluator tick, and shift the reference by HOLD/5 of a
    # 20 ms step (its next_obs assumes exactly one 20 ms step); fbw.py and priors.py are not edited, only patched here
    import fbw, priors, torch
    _init = fbw.FlyByWire.__init__
    def _init_hold(self, sim, *a, **k):
        _init(self, sim, *a, **k); self.decim = int(sim.decimation) * HOLD
        print(f"[hold] FBW look-ahead step = {self.decim} physics steps", flush=True)
    fbw.FlyByWire.__init__ = _init_hold
    R = HOLD / 5.0; TAU = [1.0, 2.0, 4.0, 8.0]
    def next_obs_hold(x, p_next, a, off, sc):
        x2 = x.clone(); x2[:, :64] = p_next; x2[:, 320:349] = off + sc * a
        B = [x[:, 64 + 64 * k: 128 + 64 * k] for k in range(4)]
        for i, t in enumerate(TAU):
            t = t + R                                          # reference time of block i after one decision period
            if t >= TAU[-1]: x2[:, 64 + 64 * i: 128 + 64 * i] = B[3]; continue
            j = max(jj for jj in range(4) if TAU[jj] <= t); w = (t - TAU[j]) / (TAU[j + 1] - TAU[j])
            x2[:, 64 + 64 * i: 128 + 64 * i] = (1 - w) * B[j] + w * B[j + 1]
        return x2
    if HOLD != 5: priors.next_obs = next_obs_hold
import importlib
for mod, name in (("protomotions.agents.evaluators.base_evaluator", "BaseEvaluator"),
                  ("protomotions.agents.evaluators.mimic_evaluator", "MimicEvaluator")):
    try: cls = getattr(importlib.import_module(mod), name)
    except (ImportError, AttributeError): continue
    if "_on_episode_start" in cls.__dict__: cls._on_episode_start = _wrap(cls.__dict__["_on_episode_start"])

if __name__ == "__main__":
    from protomotions.inference_agent import main
    try: main(P.argv)
    finally:
        print(f"[hold] HOLD {HOLD} ticks {ST['n']} student calls {ST['calls']}", flush=True)
        if P.uq_out:
            import numpy as np
            np.savez_compressed(P.uq_out, obs=np.array(P.LOG["obs"]), a=np.array(P.LOG["a_student"]), fail_step=P.STATE["fail_step"])
        if P.qpos_out:                                     # one frame per DECISION (28.3 ms G1 time = 20 ms on the half-size robot)
            import numpy as np
            g_ = getattr(P, "FBW", {}).get("obj"); gate = np.array(g_.log["gate"]) if g_ is not None and hasattr(g_, "log") else np.zeros(0)
            np.savez_compressed(P.qpos_out, qpos=np.array(P.QPOS), fail_step=P.STATE["fail_step"], gate=gate, hold=HOLD)
            print(f"[qpos] {len(P.QPOS)} frames fail_step {P.STATE['fail_step']} -> {P.qpos_out}", flush=True)
        g = getattr(P, "FBW", {}).get("obj")
        if g is not None and hasattr(g, "log") and g.log["gate"]:
            import numpy as np
            print(f"[fbw2] decisions {len(g.log['gate'])} gate open {np.mean(g.log['gate']):.3f} interventions {np.mean(g.log['inter']):.3f}", flush=True)

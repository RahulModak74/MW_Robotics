"""run_eval_standalone.py - evaluate the standalone MW CPU policy alone vs + fly-by-wire,
recording per-step qpos (for side-by-side video) and fail_step. CPU only, no ProtoMotions.

Reuses the formula trainer (cpu_policy_trainer_standalone.py): Belief + MPC on the physics prior.

Usage:
    python3 run_eval_standalone.py [--rounds 6] [--steps 500] [--prior linear|eom]
        [--seed 0] [--act-noise 0.0] [--out runs/standalone_eval]
        [--fbw] [--fbw-tag fbwD] [--fbw-quiet 1.0] [--fbw-cp-tol 0.05] [--fbw-up-min 0.643]

Outputs (in --out):
    <tag>_qpos.npz        per-step qpos [T,36] (root+joints)
    <tag>_fbw.npz         per-step intervention flag + stats (fbw runs only)
    <tag>.json            per-episode summary + fail_step
    runs are named <tag>__alone / <tag>__fbwD so render_side_by_side.py can pair them.
"""
import os, sys, json, time, argparse
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cpu_policy_trainer_standalone import (G1Sim, Belief, MPC, physics_prior, features, refs,
                                           make_reference, CFG, DOF_NAMES, FEET, NF, NY,
                                           F_Q, F_QD, F_G, REF0, PREV, DT, NJ)
from fbw_standalone import FlyByWire
from balance_policy import load as load_balance, reference, stance


class BalancePilot:
    """trained balance policy (train_balance.py): the checkpoint alone, called one observation at a time or in batches by the fly-by-wire"""
    def __init__(self, path, lo, hi):
        self.pol, self.ck = load_balance(path); self.lo, self.hi, self.mpc = lo, hi, self.pol
    def __call__(self, X): return np.clip(self.pol(X), self.lo, self.hi)


def load_policy(ck_path):
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    sim_cfg = dict(CFG, H=ck["cfg"]["H"])
    mpc = MPC(sim_cfg).build(ck["W"])
    return mpc, ck


class Pilot:
    """Wraps the MPC policy so it can be called closed-loop inside FBW look-ahead:
    pilot(X [B,349]) -> joint targets [B,29]. Needs a live sim to read state; here we
    evaluate on the *current* observation only (FBW rolls the obs forward via next_obs)."""
    def __init__(self, mpc, lo, hi, off, sc):
        self.mpc, self.lo, self.hi, self.off, self.sc = mpc, lo, hi, off, sc
        self.prev_T = np.zeros(NJ)

    def __call__(self, X):
        out = np.stack([self.mpc.act(x, self.lo, self.hi) for x in X])
        return out

    def act(self, x, lo, hi):
        T = self.mpc.act(x, lo, hi)
        self.prev_T = T
        return T


def build_obs(sim, ref_q, ref_qd, prev_T):
    return sim._obs(ref_q, ref_qd, prev_T)


def run(tag, n_steps, sim, mpc, pilot, fbw=None, act_noise=0.0, seed=0,
        ref_period=4.0, disturb=None, out_dir="runs/standalone_eval"):
    """Run one episode, stepping the sim. Returns (qpos [T,36], fail_step or -1, rec)."""
    rng = np.random.default_rng(seed)
    os.makedirs(out_dir, exist_ok=True)
    lo, hi = sim.lo, sim.hi
    off, sc = sim.off, sim.sc
    prev_T = np.zeros(NJ)
    qpos_hist = []
    inter_hist = []
    parts_hist = []
    t_all = time.time()
    t = 0.0
    fail_step = -1
    ep_len = 0
    ref = reference if isinstance(pilot, BalancePilot) else (lambda t: make_reference(t, ref_period))
    sim.reset(q=ref(0.0)[0]); prev_T = ref(0.0)[0]          # start standing on the floor, at the reference
    k = 0
    while k < n_steps:
        t = k * DT
        rq, rqd = ref(t)
        x = sim._obs(rq, rqd, prev_T)
        if fbw is None:
            Tt = pilot.mpc.act(x, lo, hi)
        else:
            Tt = pilot.mpc.act(x, lo, hi)
            Tt, inter = fbw.filter(sim.d, x, Tt, pilot)
            inter_hist.append(bool(inter))
            parts_hist.append(fbw.stats["parts"][-1] if fbw.stats["parts"] else None)
        Tx = np.clip(Tt + act_noise * rng.standard_normal(NJ), lo, hi) if (act_noise > 0 and fbw is None) else Tt
        if disturb and k == disturb[0]:                      # shove: the whole robot gains this velocity (m/s), forward and sideways
            sim.d.qvel[:2] += disturb[1:]
        x_next = sim.step(Tx)
        qpos = sim.d.qpos.copy()
        qpos_hist.append(qpos)
        ep_len += 1
        root_z = float(qpos[2])
        up = 1.0 - 2.0 * (float(sim.d.qpos[4]) ** 2 + float(sim.d.qpos[5]) ** 2)
        if root_z < 0.45 or up < 0.5:
            fail_step = k
            break
        prev_T = Tx
        k += 1
    qpos = np.array(qpos_hist)
    secs = round(time.time() - t_all, 2)
    rec = dict(tag=tag, n_steps=int(k), fail_step=int(fail_step), ep_len=int(ep_len),
               root_z_mean=float(np.mean([q[2] for q in qpos_hist])) if qpos_hist else 0.0,
               secs=secs, fbw=fbw is not None,
               interventions=int(fbw.stats["interventions"]) if fbw is not None else 0,
               pred_viol_pilot_mean=float(np.mean(fbw.stats["pred_viol_pilot"])) if fbw and fbw.stats["pred_viol_pilot"] else 0.0,
               pred_viol_sent_mean=float(np.mean(fbw.stats["pred_viol_sent"])) if fbw and fbw.stats["pred_viol_sent"] else 0.0,
               dev_mean=float(np.mean(fbw.stats["dev"])) if fbw and fbw.stats["dev"] else 0.0)
    print(f"[{tag}] steps={k} fail_step={fail_step} interventions={rec['interventions']} "
          f"pred_viol_pilot={rec['pred_viol_pilot_mean']:.3f} pred_viol_sent={rec['pred_viol_sent_mean']:.3f} "
          f"dev={rec['dev_mean']:.3f} secs={secs}", flush=True)
    return qpos, fail_step, rec, inter_hist, parts_hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=6, help="(kept for CLI parity; single episode here)")
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--prior", default="linear", choices=["linear", "eom"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--act-noise", type=float, default=0.0)
    ap.add_argument("--out", default="runs/standalone_eval")
    ap.add_argument("--tag", default="standalone_eval")
    ap.add_argument("--fbw", action="store_true", help="also run with fly-by-wire")
    ap.add_argument("--fbw-tag", default="fbwD")
    ap.add_argument("--fbw-quiet", type=float, default=1.0)
    ap.add_argument("--fbw-cp-tol", type=float, default=0.05)
    ap.add_argument("--fbw-up-min", type=float, default=0.643)
    ap.add_argument("--fbw-w-cp", type=float, default=50.0)
    ap.add_argument("--fbw-w-up", type=float, default=50.0)
    ap.add_argument("--fbw-w-fall", type=float, default=1e3)
    ap.add_argument("--disturb", type=str, default="",
                    help="shove at a step: 'step,forward_m_s[,left_m_s]' e.g. 200,0.25")
    ap.add_argument("--ckpt", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", "balance_g1.pt"),
                    help="checkpoint of train_balance.py; 'old' = the 80 ms look-ahead policy, for comparison")
    a = ap.parse_args()

    xml = os.path.expanduser("~/ProtoMotions/protomotions/data/assets/mjcf/g1_holo_compat.xml")
    sim = G1Sim(xml)
    s2_out = np.concatenate([np.full(29, 0.01 ** 2), np.full(29, 0.5 ** 2),
                             np.full(3, 0.3 ** 2), np.full(3, 0.02 ** 2)])
    cfg = dict(CFG, H=4)
    def make_pilot(sm):
        if a.ckpt != "old": return BalancePilot(a.ckpt, sm.lo, sm.hi)
        return Pilot(MPC(cfg).build(Belief(*physics_prior(sm.kp, sm.kd, sm.I, s2_out)).W), sm.lo, sm.hi, sm.off, sm.sc)
    pilot = make_pilot(sim); mpc = pilot.mpc

    disturb = None
    if a.disturb:
        v = [float(u) for u in a.disturb.split(",")]
        disturb = (int(v[0]), v[1], v[2] if len(v) > 2 else 0.0)

    os.makedirs(a.out, exist_ok=True)

    # --- student ALONE
    qpos_a, fail_a, rec_a, _, _ = run(f"{a.tag}__alone", a.steps, sim, mpc, pilot, fbw=None,
                                act_noise=a.act_noise, seed=a.seed, disturb=disturb,
                                out_dir=a.out)
    np.savez_compressed(os.path.join(a.out, f"{a.tag}__alone_qpos.npz"), qpos=qpos_a,
                        joint_names=np.array(DOF_NAMES + ["root_x","root_y","root_z","qw","qx","qy","qz"][:7]),
                        dt=0.02, fail_step=fail_a)
    json.dump(rec_a, open(os.path.join(a.out, f"{a.tag}__alone.json"), "w"), indent=1)

    if a.fbw:
        sim2 = G1Sim(xml)                       # fresh sim for the FBW run (same reference)
        pilot2 = make_pilot(sim2); mpc2 = pilot2.mpc
        fbw = FlyByWire(sim2, DOF_NAMES, FEET, cfg=dict(quiet=a.fbw_quiet, cp_tol=a.fbw_cp_tol,
                                                        up_min=a.fbw_up_min, w_cp=a.fbw_w_cp,
                                                        w_up=a.fbw_w_up, w_fall=a.fbw_w_fall))
        qpos_b, fail_b, rec_b, inter_hist, parts_hist = run(f"{a.tag}__{a.fbw_tag}", a.steps, sim2, mpc2, pilot2,
                                    fbw=fbw, act_noise=a.act_noise, seed=a.seed,
                                    disturb=disturb, out_dir=a.out)
        np.savez_compressed(os.path.join(a.out, f"{a.tag}__{a.fbw_tag}_qpos.npz"), qpos=qpos_b,
                            joint_names=np.array(DOF_NAMES + ["root_x","root_y","root_z","qw","qx","qy","qz"][:7]),
                            dt=0.02, fail_step=fail_b)
        fbw_npz = dict(inter=np.array(inter_hist, dtype=np.float32),
                       pred_viol_pilot=np.array(fbw.stats["pred_viol_pilot"]),
                       pred_viol_sent=np.array(fbw.stats["pred_viol_sent"]),
                       dev=np.array(fbw.stats["dev"]),
                       pfall=np.array(fbw.stats.get("pfall", [])),
                       pfall_best=np.array(fbw.stats.get("pfall_best", [])),
                       parts=np.array(fbw.stats.get("parts", []) if fbw.stats.get("parts") else []),
                       cfg=json.dumps(fbw.c))
        np.savez_compressed(os.path.join(a.out, f"{a.tag}__{a.fbw_tag}_fbw.npz"), **fbw_npz)
        json.dump(rec_b, open(os.path.join(a.out, f"{a.tag}__{a.fbw_tag}.json"), "w"), indent=1)
        print(f"FBW: interventions={fbw.stats['interventions']} of {a.steps} "
              f"({100*fbw.stats['interventions']/max(1,a.steps):.1f} %)", flush=True)


if __name__ == "__main__":
    main()

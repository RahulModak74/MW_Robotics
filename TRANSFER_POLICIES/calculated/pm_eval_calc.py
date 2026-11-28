"""pm_eval_calc.py - score a CALCULATED policy (.pt, kind 'calc') with ProtoMotions' own evaluator, MuJoCo CPU. Nothing in ProtoMotions is modified:
only BaseEvaluator._policy_action is replaced so that the calculated policy answers the same query the trained tracker does.
    python pm_eval_calc.py --policy calc.pt [--act-noise 0.1] [--seed 0] <ProtoMotions inference args>"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "fbw"))
import torch, numpy as np
import pm_launch
from protomotions.agents.evaluators.base_evaluator import BaseEvaluator
argv = sys.argv[1:]
def pop(flag, cast=str, default=None):
    if flag in argv:
        i = argv.index(flag); v = cast(argv[i + 1]); del argv[i:i + 2]; return v
    return default
dbg = pop("--dbg"); LOGD = []; qpos_out = pop("--qpos-out"); QP = []; CORR = []
path = pop("--policy"); noise = pop("--act-noise", float, 0.0); seed = pop("--seed", int, 0)
torch.manual_seed(seed); np.random.seed(seed)
import calc_policy
_kind = torch.load(path, weights_only=False).get("kind", "calc")
if _kind == "calc_wbc":
    import wbc; pol = wbc.CalcWBC.load(path)
else:
    pol = calc_policy.load(path)
KEYS = ["noisy_reduced_coords_obs", "noisy_mimic_reduced_coords_target_poses", "historical_previous_processed_actions"]
@torch.no_grad()
def policy_action(self, obs_td):
    x = torch.cat([obs_td[k].reshape(obs_td[k].shape[0], -1) for k in KEYS], -1).cpu()
    a = pol(x).to(obs_td[KEYS[0]].device)
    if qpos_out:
        QP.append(np.array(self.env.simulator.data.qpos, dtype=np.float32))
        xi = getattr(pol, 'last_xi', torch.zeros(1, 3))[0]
        CORR.append([float(xi.norm()), float(pol.last_hip[0]), float(pol.last_wl[0])])
    if dbg and not LOGD:
        sim = self.env.simulator; mj = sim.model; import mujoco
        names = [mujoco.mj_id2name(mj, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(mj.njnt)]
        if os.environ.get("CALC_SAVE_MODEL"): mujoco.mj_saveModel(mj, os.environ["CALC_SAVE_MODEL"], None); print("PROBE saved model", flush=True)
        print("PROBE nv", mj.nv, "nu", mj.nu, "joints", names, flush=True)
        print("PROBE dof_convert_to_sim", sim.data_conversion.dof_convert_to_sim.tolist(), flush=True)
        print("PROBE obs q", x[0, :29].numpy().round(3).tolist(), flush=True)
        print("PROBE sim qpos[7:]", np.array(sim.data.qpos[7:]).round(3).tolist(), flush=True)
    if dbg and len(LOGD) in (0, 5, 10, 15):
        sim = self.env.simulator; mj = sim.model; import mujoco
        dn = np.array([0, 0, -1.0])
        Rp = sim.data.xmat[mj.body("pelvis").id].reshape(3, 3); Rt_ = sim.data.xmat[mj.body("torso_link").id].reshape(3, 3)
        print("PROBE step", len(LOGD), "obs g", x[0, 61:64].numpy().round(4).tolist(), "pelvis-frame g", (Rp.T @ dn).round(4).tolist(), "torso-frame g", (Rt_.T @ dn).round(4).tolist(), "waist", x[0, 12:15].numpy().round(3).tolist(), flush=True)
        v6 = np.zeros(6); mujoco.mj_objectVelocity(mj, sim.data, mujoco.mjtObj.mjOBJ_BODY, mj.body("torso_link").id, v6, 1)
        for bn in ("pelvis", "torso_link"):
            for loc in (0, 1):
                v = np.zeros(6); mujoco.mj_objectVelocity(mj, sim.data, mujoco.mjtObj.mjOBJ_BODY, mj.body(bn).id, v, loc)
                print("PROBE   ", bn, "local" if loc else "world", v[:3].round(3).tolist(), flush=True)
        print("PROBE qd obs vs sim max diff", float(np.abs(x[0, 29:58].numpy() - np.array(sim.data.qvel[6:35])).max()), "qvel[3:6]", np.array(sim.data.qvel[3:6]).round(3).tolist(), flush=True)
        print("PROBE gyro obs", x[0, 58:61].numpy().round(3).tolist(), "torso-local", v6[:3].round(3).tolist(), "world", (Rt_ @ v6[:3]).round(3).tolist(), flush=True)
    if dbg:
        sim = self.env.simulator; LOGD.append(np.concatenate([[sim.data.qpos[2]], x[0].numpy()[:29], x[0].numpy()[99:128], a[0].cpu().numpy(), pol.last_tau[0].numpy(), np.array(sim.data.qfrc_actuator[6:35]), [float(pol.last_wl[0])], x[0].numpy()[61:64], getattr(pol,'last_xi',torch.zeros(1,3))[0].numpy()]))
    return a + noise * torch.randn_like(a) if noise else a
_ORIG = BaseEvaluator._policy_action; SX = []
TEACH = os.environ.get("CALC_SHADOW") == "1"
def shadow_action(self, obs_td):
    """NVIDIA teacher drives; the calculated policy runs in shadow on the same state (its torque is logged, not applied)."""
    a = _ORIG(self, obs_td)
    x = torch.cat([obs_td[k].reshape(obs_td[k].shape[0], -1) for k in KEYS], -1).cpu()
    pol(x); sim = self.env.simulator; SX.append(x[0].numpy().copy())
    if qpos_out: QP.append(np.array(sim.data.qpos, dtype=np.float32)); CORR.append([0.0, 0.0, 0.0])
    LOGD.append(np.concatenate([[sim.data.qpos[2]], x[0].numpy()[:29], x[0].numpy()[99:128], a[0].detach().cpu().numpy(), pol.last_tau[0].numpy(),
                                np.array(sim.data.qfrc_actuator[6:35]), [float(pol.last_wl[0])], x[0].numpy()[61:64], x[0].numpy()[29:58]]))
    return a
BaseEvaluator._policy_action = shadow_action if TEACH else policy_action
if __name__ == "__main__":
    from protomotions.inference_agent import main
    try: main(argv)
    finally:
        if dbg: np.save(dbg, np.array(LOGD))
        if dbg and SX: np.save(dbg.replace('.npy', '_x.npy'), np.array(SX))
        if qpos_out: np.savez_compressed(qpos_out, qpos=np.array(QP), corr=np.array(CORR), dt=0.02)

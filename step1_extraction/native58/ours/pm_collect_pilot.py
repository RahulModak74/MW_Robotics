"""pm_collect_pilot.py - TEACHERLESS collection (PLAN_2 Phase A, step A1/A2). Same as pm_collect.py, but the label and the executed
action come from the inverse-dynamics PILOT (invdyn_pilot), not from the NVIDIA teacher. The teacher is never queried.

Per step: observation 349 (student input, unchanged) -> pilot target T from the true state + the reference in the observation -> label
action a = (T - pd_offset) / pd_scale. Execute a + DART noise so the data covers states the student drifts into.

Env vars: PM_OUT, PM_STEPS, PM_NOISES, PM_SEED, PM_ORDER (as pm_collect.py). ID_KP, ID_KD, ID_KXI tune the pilot.
Run via the same patched launcher as pm_collect (pm_launch import + inference_agent.main)."""
import os, sys, time, numpy as np, torch, mujoco
import pm_launch
from protomotions.agents.evaluators.base_evaluator import BaseEvaluator
from priors import pd_map
from g1_kin import DOF_NAMES, FEET
from invdyn_pilot import InvDynPilot
from clipref import ClipRef                                                     # full clip reference (CoM/footholds/orientations) for act_track
from full_cpu_trainer_mw_bayesian import refs                                   # reference joint angles/vels from the observation

KEYS = ["noisy_reduced_coords_obs", "noisy_mimic_reduced_coords_target_poses", "historical_previous_processed_actions"]


def student_obs(obs_td):
    return torch.cat([obs_td[k].reshape(obs_td[k].shape[0], -1) for k in KEYS], -1)


def env_f(k, d, cast=float):
    v = os.environ.get(k); return cast(v) if v is not None else d


@torch.no_grad()
def collect_pilot(self):
    out, steps = os.environ["PM_OUT"], int(os.environ.get("PM_STEPS", "20000"))
    noises = [float(x) for x in os.environ.get("PM_NOISES", "0,0.05,0.1,0.2").split(",")]
    torch.manual_seed(int(os.environ.get("PM_SEED", "0"))); rng = np.random.default_rng(int(os.environ.get("PM_SEED", "0")))
    self.agent.eval()
    sim = self.env.simulator; m, d = sim.model, sim.data
    off, sc = (t.numpy().astype(np.float64) for t in pd_map())
    jid = [m.joint(n).id for n in DOF_NAMES]; lo, hi = m.jnt_range[jid, 0].astype(np.float64), m.jnt_range[jid, 1].astype(np.float64)
    wlo, whi = off - 4 * sc, off + 4 * sc                                      # the env does not clamp targets; give the pilot the real range
    act_of = {int(m.actuator_trnid[i, 0]): i for i in range(m.nu)}; act = [act_of[j] for j in jid]
    pil = InvDynPilot(m, jid, act, m.body("pelvis").id, m.body("torso_link").id,
                      Kp=env_f("ID_KP", 30.), Kd=env_f("ID_KD", 20.), kxi=env_f("ID_KXI", .5)); pil.feet = [m.body(f).id for f in FEET]
    pil.d = mujoco.MjData(m)
    mode = os.environ.get("PILOT_MODE", "on")                                  # "track" = full-clip whole-body pilot (act_track, proven to hold the clip); "on" = joint-ref pilot
    if os.environ.get("PILOT_BOTH_FEET", "1") == "1":                          # double-support prior for standing / non-locomotion clips (default on)
        pil.stance_hold = [m.body(f).id for f in FEET]; pil.stance_hold_z = env_f("PILOT_STANCE_Z", .18)
    pil.kcz = env_f("ID_KCZ", 40.); pil.dcz = env_f("ID_KDCZ", 12.); pil.w_com = env_f("ID_WCOM", 1.)   # CoM-height arrest gains / CoM task weight (tunable to stop the reset-drop collapse)
    cref = ClipRef(m, DOF_NAMES, os.environ["PM_CLIP"], floor_shift=False) if mode == "track" else None   # env uses native motion heights, no re-floor
    if cref is not None: print(f"[collect-pilot] mode=track, clip {os.environ['PM_CLIP']} dur {cref.duration:.2f}s dz {cref.dz:.4f}", flush=True)

    X, A, EP, NZ, DONE, MID, RZ, UP = [], [], [], [], [], [], [], []
    mm = self.env.reference_motion.motion_manager
    done_idx, ep, t0 = None, 0, time.time()
    ordered = os.environ.get("PM_ORDER", "0") == "1" and mm is not None
    if ordered:
        n_mot = int(mm.motion_lib.num_motions())
        order = np.random.default_rng(int(os.environ.get("PM_SEED", "0"))).permutation(n_mot); nxt = 0
        print(f"[collect-pilot] ordered: {n_mot} motions, each visited once per pass", flush=True)
    ground = os.environ.get("PILOT_GROUND", "1") == "1"                        # drop the robot onto its feet at reset (the env reset lands it a few cm airborne; the transient destabilises a grounded-stable pilot)
    foot_geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] in [m.body(f).id for f in FEET] and m.geom_contype[g] | m.geom_conaffinity[g]]
    for step in range(steps):
        reset_now = step == 0 or (done_idx is not None and len(done_idx) > 0)
        if ordered and (step == 0 or len(done_idx)):
            ids = torch.arange(self.num_envs, device=self.device) if step == 0 else done_idx
            mm.assign(ids, motion_ids=torch.full_like(ids, int(order[nxt % n_mot])), motion_times=torch.zeros(len(ids), dtype=mm.motion_times.dtype, device=self.device))
            nxt += 1
            obs, _ = self.env.reset(None if step == 0 else done_idx, disable_motion_resample=True)
        else:
            obs, _ = self.env.reset(done_idx)
        if ground and reset_now:                                               # lowest sole to the floor, zero velocity -> start in contact, no drop
            mujoco.mj_forward(m, d)
            low = min(float(d.geom_xpos[g][2] - m.geom_size[g, 0]) for g in foot_geoms)
            d.qpos[2] -= low; d.qvel[:] = 0.; mujoco.mj_forward(m, d)
        self.agent.pre_collect_step(step)
        obs = self.agent.add_agent_info_to_obs(obs)
        obs_td = self.agent.obs_dict_to_tensordict(obs)
        x = student_obs(obs_td)[0].cpu().numpy().astype(np.float64)
        if cref is not None:
            t_m = float(mm.motion_times[0])
            if reset_now:                                                      # anchor the clip's absolute frame onto the env's actual robot frame (constant offset per episode) — fixes the ~6cm/far-xy mismatch
                mujoco.mj_comPos(m, d); r0 = cref.at(t_m)
                anc_com = d.subtree_com[pil.root].copy() - r0["com"]; anc_foot = np.array([d.xpos[f].copy() for f in pil.feet]) - r0["foot_p"]
            rfd = dict(cref.at(t_m)); rfd["com"] = rfd["com"] + anc_com; rfd["foot_p"] = rfd["foot_p"] + anc_foot
            T = pil.act_track(d, rfd, wlo, whi)                                # anchored full-clip whole-body pilot (act_track; survives where act_on collapses)
            if os.environ.get("PILOT_DBG") == "1" and step % 25 == 0:
                fz_rob = np.array([d.xpos[f][2] for f in pil.feet]); fz_ref = rfd["foot_p"][:, 2]
                print(f"[dbg] step {step:3d} t_m {t_m:.3f} rootz {float(d.qpos[2]):.3f} comz_ref {rfd['com'][2]:.3f} "
                      f"footz_rob {np.round(fz_rob,3)} footz_ref {np.round(fz_ref,3)} resid {pil.last_resid:.3f}", flush=True)
        else:
            rr = refs(x, 2)
            if os.environ.get("PILOT_STATIC") == "1":                         # diagnostic: hold the pose frozen at episode start, zero velocities (like id_stand)
                if reset_now: q_froz = d.qpos[pil.qad].copy()
                T = pil.act_on(d, None, wlo, whi, q_froz, np.zeros(29), np.zeros(29))
            else:
                T = pil.act_on(d, None, wlo, whi, rr[0][0], rr[0][1], rr[1][1])   # joint-ref pilot from the observation
            if os.environ.get("PILOT_DBG") == "1" and step % 20 == 0:
                g = pil.dbg; tau = g['tau']; ji = int(np.argmax(np.abs(tau))); vcz = float((g['Jc'] @ d.qvel)[2]) if 'Jc' in g else 0.
                print(f"[dbg] step {step:3d} rootz {float(d.qpos[2]):.3f} vcz {vcz:+.2f} stance {pil.stance} ncon {d.ncon} resid {pil.last_resid:.2f} |tau|max {np.abs(tau).max():.0f} @ {DOF_NAMES[ji][:-6]}={tau[ji]:+.0f}(lim{pil.eff[ji]:.0f})", flush=True)
        a = ((T - off) / sc).astype(np.float32)                               # label in the policy's action space
        sigma = noises[ep % len(noises)]
        X.append(x.astype(np.float32)); A.append(a); EP.append(ep); NZ.append(sigma)
        MID.append(int(mm.motion_ids[0]) if mm is not None else -1)
        q = d.qpos; RZ.append(float(q[2])); UP.append(float(1.0 - 2.0 * (q[4] ** 2 + q[5] ** 2)))
        a_t = torch.as_tensor(a + (sigma * rng.standard_normal(29)).astype(np.float32), device=self.device)[None]
        _, _, dones, _, _ = self.env.step(a_t)
        done_idx = dones.nonzero(as_tuple=False).squeeze(-1)
        DONE.append(bool(len(done_idx)))
        if len(done_idx): ep += 1
        if (step + 1) % 1000 == 0:
            print(f"[collect-pilot] {step + 1}/{steps} steps, {ep} episodes, {(step + 1) / (time.time() - t0):.0f} steps/s, mean ep steps {len(X)/max(ep,1):.0f}", flush=True)
    np.savez_compressed(out, X=np.array(X, np.float32), A=np.array(A, np.float32), ep=np.array(EP), sigma=np.array(NZ, np.float32),
                        done=np.array(DONE), motion=os.environ.get("PM_MOTION_NAME", ""), mid=np.array(MID),
                        root_z=np.array(RZ, np.float32), upright=np.array(UP, np.float32), source="pilot_invdyn",
                        motion_files=np.array([str(f) for f in getattr(mm.motion_lib, "motion_files", ())]) if mm is not None else np.array([]))
    print(f"[collect-pilot] saved {len(X)} pairs ({ep} episodes, {len(set(MID))} distinct motions) -> {out}", flush=True)


BaseEvaluator.simple_test_policy = collect_pilot
if __name__ == "__main__":
    from protomotions.inference_agent import main
    main()

"""id_stand.py - PLAN_10_Nov step 1: does a teacherless pilot hold the G1 standing, and recover from a push?
Plain MuJoCo on the env's exact compiled model (dumped by full_cpu_trainer_mw_bayesian.py with MWB_DUMP). No ProtoMotions, no teacher.
Reference = default standing pose (pd_offset), zero velocity. Push = horizontal force on the pelvis for 0.2 s at t = 1 s.

usage: python id_stand.py --pilot {pd,id} [--push N] [--dir deg] [--steps 200] [--kp 100 --kd 20 --kxi 2]
Fall = pelvis below 0.45 m or tilt past 60 deg (same rule as the trainer)."""
import os, sys, json, argparse, time
import numpy as np, mujoco
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from invdyn_pilot import InvDynPilot

ap = argparse.ArgumentParser()
ap.add_argument("--pilot", default="id"); ap.add_argument("--push", type=float, default=0.); ap.add_argument("--dir", type=float, default=0.)
ap.add_argument("--steps", type=int, default=200); ap.add_argument("--kp", type=float, default=30.); ap.add_argument("--kd", type=float, default=20.)
ap.add_argument("--kxi", type=float, default=.5); ap.add_argument("--track", type=int, default=1); ap.add_argument("--gain", nargs="*", default=[]); ap.add_argument("--reg", type=float, default=1e-2); ap.add_argument("--dump", default=os.path.join(HERE, "..", "eval_prob", "stand")); ap.add_argument("--diag", type=int, default=0); ap.add_argument("--noise", type=float, default=0.); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--wpost", type=float, default=1e-2); ap.add_argument("--wup", type=float, default=.5); ap.add_argument("--wpel", type=float, default=.5)
A = ap.parse_args()

m = mujoco.MjModel.from_binary_path(os.path.join(A.dump, "g1_env.mjb")); E = json.load(open(os.path.join(A.dump, "g1_env.json"))); d = mujoco.MjData(m)
DEC = E["decimation"]; jid = [m.joint(n).id for n in E["dof_names"]]; qad = np.array([m.jnt_qposadr[j] for j in jid]); dof = np.array([m.jnt_dofadr[j] for j in jid])
act_of = {int(m.actuator_trnid[i, 0]): i for i in range(m.nu)}; act = np.array([act_of[j] for j in jid]); lo, hi = np.array(E["lo"]), np.array(E["hi"]); po, ps = np.array(E["pd_offset"]), np.array(E["pd_scale"]); wlo, whi = po - 4 * ps, po + 4 * ps   # the env does not clamp targets; torque is limited by effort
q0 = np.clip(np.array(E["pd_offset"]), lo, hi); pelvis, torso = m.body("pelvis").id, m.body("torso_link").id; feet = [m.body(f).id for f in ("left_ankle_roll_link", "right_ankle_roll_link")]

# standing start: default pose, feet just on the floor
d.qpos[:] = 0; d.qpos[3] = 1; d.qpos[qad] = q0; d.qpos[2] = 1.0; d.qpos[36:43] = [0, 0, -2, 1, 0, 0, 0]; mujoco.mj_forward(m, d)
low = min(d.geom_xpos[g, 2] - (m.geom_size[g, 2] if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX else m.geom_rbound[g] * 0)
          for g in range(m.ngeom) if m.geom_bodyid[g] in feet and m.geom_contype[g] | m.geom_conaffinity[g])
d.qpos[2] -= low - 0.001; d.qvel[:] = 0; mujoco.mj_forward(m, d)

pil = None
if A.pilot == "id":
    pil = InvDynPilot(m, jid, act, pelvis, torso, Kp=A.kp, Kd=A.kd, kxi=A.kxi, reg=A.reg, w_post=A.wpost, w_up=A.wup, w_pel=A.wpel); pil.feet = feet
    pil.d = mujoco.MjData(m)                                                     # private copy; world d is read only

mujoco.mj_forward(m, d); REF = dict(com=d.subtree_com[pelvis].copy(), vcom=np.zeros(3), acom=np.zeros(3), pel_R=d.xmat[pelvis].reshape(3, 3).copy(), tor_R=d.xmat[torso].reshape(3, 3).copy(),
           pel_w=np.zeros(3), tor_w=np.zeros(3), qa=q0.copy(), qv=np.zeros(29), qacc=np.zeros(29), foot_p=np.array([d.xpos[f].copy() for f in feet]), foot_v=np.zeros((2, 3)),
           foot_R=[d.xmat[f].reshape(3, 3).copy() for f in feet], foot_c=np.array([True, True]))
zero = np.zeros(29); fall, log = None, []; RNG = np.random.default_rng(A.seed)
for k in range(A.steps):
    if pil is None: T = q0.copy()
    elif A.track: T = pil.act_track(d, REF, wlo, whi, {k_: float(v_) for k_, v_ in (g_.split('=') for g_ in A.gain)})
    else: T = pil.act_on(d, None, wlo, whi, q0, zero, zero)
    if A.noise > 0: T = T + A.noise * RNG.standard_normal(29)
    d.ctrl[act] = T
    if A.diag > 1 and not A.track and pil is not None and k % 5 == 0:
        g = pil.dbg; vc0 = d.subtree_linvel[pelvis].copy()
        print(f"  k {k:3d} com {g['com'][0]:+.3f} xi {g['xi'][0]:+.3f} ctr {g['ctr'][0]:+.3f} p {g['p'][0]:+.3f} sup x [{g['sup'][0][0]:+.3f},{g['sup'][1][0]:+.3f}] ac {g['ac'][0]:+.3f} ac_qdd {g['ac_qdd'][0]:+.3f}", end="")
    if A.diag > 2 and not A.track and pil is not None and k % 10 == 0:
        mujoco.mj_forward(m, d); g = pil.dbg; qa = d.qacc.copy(); fa = d.actuator_force[act]
        print(f"  k {k:3d} CoM acc cmd {g['ac_qdd'][0]:+.3f} got {(g['Jc'] @ qa)[0]:+.3f} | joint qdd err rms {np.sqrt(np.mean((qa[dof]-g['qdd'][dof])**2)):.2f} (cmd rms {np.sqrt(np.mean(g['qdd'][dof]**2)):.2f}) | tau err max {np.abs(fa-g['tau']).max():.2f} sat {int((np.abs(fa) >= np.array(E['forcerange'])[act,1]-1e-6).sum())}")
    for s in range(DEC):
        t = d.time; on = A.push > 0 and 1.0 <= t < 1.2
        d.xfrc_applied[pelvis, :3] = [A.push * np.cos(np.radians(A.dir)), A.push * np.sin(np.radians(A.dir)), 0] if on else 0
        mujoco.mj_step(m, d)
    if A.diag > 1 and not A.track and pil is not None and k % 5 == 0: print(f" realised acc {(d.subtree_linvel[pelvis][0]-vc0[0])/(DEC*m.opt.timestep):+.3f}")
    z = d.qpos[2]; up = 1 - 2 * (d.qpos[4] ** 2 + d.qpos[5] ** 2)
    com = d.subtree_com[pelvis]; fp = np.array([d.xpos[f][:2] for f in feet]).mean(0)
    log.append((k, z, up, *(com[:2] - fp)));
    if A.diag and A.track and k % A.diag == 0:
        g = pil.dbg; print(f"  k {k:3d} z {z:.3f} up {up:.3f} p {np.round(g['p'], 3)} com {np.round(g['com'][:2], 3)} sup {None if g.get('sup') is None else np.round(np.array(g['sup']), 3).tolist()} stance {g['stance']} ncon {d.ncon} feet z {[round(float(d.xpos[f][2]), 3) for f in feet]} resid {pil.last_resid:.3f}")
    if A.diag and not A.track and (k < 5 or k % A.diag == 0): print(f"  k {k:3d} z {z:.3f} up {up:.3f} com-feet {com[0]-fp[0]:+.3f} {com[1]-fp[1]:+.3f} ncon {d.ncon} |T-q0| {np.abs(T-q0).max():.3f} resid {getattr(pil, 'last_resid', 0):.3f}", flush=True)
    if A.diag == 4 and k >= 50 and k % 4 == 0:
        q = d.qpos[qad]; dev = q - q0; j = np.argsort(-np.abs(dev))[:3]; nl = sum(1 for i in range(d.ncon) if m.geom_bodyid[d.contact[i].geom2] == feet[0] or m.geom_bodyid[d.contact[i].geom1] == feet[0]); nr = d.ncon - nl
        tu = d.xmat[torso].reshape(3, 3)[2]; pu = d.xmat[pelvis].reshape(3, 3)[2]
        print(f"  k {k} z {z:.3f} pelvis up {pu.round(2)} torso up {tu.round(2)} ncon L{nl} R{nr} top dev " + ", ".join(f"{E['dof_names'][i][:-6]} {dev[i]:+.2f}" for i in j) + f" | stance {pil.stance}")
    if z < 0.45 or up < 0.5: fall = k; break
L = np.array(log)
print(json.dumps(dict(pilot=A.pilot, push=A.push, dir=A.dir, kp=A.kp, kd=A.kd, kxi=A.kxi, steps=len(L), fell_at=fall, z_min=round(float(L[:, 1].min()), 3),
                      up_min=round(float(L[:, 2].min()), 3), com_off_max=round(float(np.abs(L[:, 3:5]).max()), 3),
                      ms_per_step=round(1000 * np.mean(pil.t_solve), 2) if pil is not None and pil.t_solve else None)), flush=True)

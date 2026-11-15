"""id_track.py - PLAN_10_Nov step 3a: teacherless tracking of a motion clip on the G1 with the inverse-dynamics pilot (invdyn_pilot.act_track).
Plain MuJoCo on the env's exact compiled model (eval_prob/stand/g1_env.mjb, dumped by full_cpu_trainer_mw_bayesian.py with MWB_DUMP).
Development clips only: never the exam motions (output_dance.motion, lib_proto_eval_familiar.pt, lib_proto_eval_dance.pt).

usage: python id_track.py --motion <file.motion> [--pilot {replay,id}] [--noise 0.0] [--seeds 1] [--start 0] [--gain k=v ...]
Fall = pelvis below 0.45 m or tilt past 60 deg. Reports steps survived per episode, out of the clip length at 50 Hz."""
import os, sys, json, argparse
import numpy as np, mujoco, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from invdyn_pilot import InvDynPilot, plan_com, sole_points

ap = argparse.ArgumentParser()
ap.add_argument("--motion", required=True); ap.add_argument("--pilot", default="id"); ap.add_argument("--noise", type=float, default=0.); ap.add_argument("--seeds", type=int, default=1)
ap.add_argument("--start", type=float, default=0.); ap.add_argument("--kp", type=float, default=30.); ap.add_argument("--kd", type=float, default=20.); ap.add_argument("--wpost", type=float, default=1e-2)
ap.add_argument("--wup", type=float, default=.5); ap.add_argument("--wpel", type=float, default=.5); ap.add_argument("--gain", nargs="*", default=[]); ap.add_argument("--diag", type=int, default=0)
ap.add_argument("--plan", type=int, default=1); ap.add_argument("--pw", nargs=3, type=float, default=[1., .1, 1e-3]); ap.add_argument("--joint", type=int, default=1); ap.add_argument("--horizon", type=float, default=1.0); ap.add_argument("--margin", type=float, default=.02); ap.add_argument("--dump", default=os.path.join(HERE, "..", "eval_prob", "stand")); ap.add_argument("--video", default=""); ap.add_argument("--save", default=""); ap.add_argument("--zero_vel", type=int, default=0); ap.add_argument("--diag2", type=int, default=0); ap.add_argument("--ground", type=int, default=0); ap.add_argument("--cp_filter", type=int, default=0); ap.add_argument("--cp_tol", type=float, default=.4); ap.add_argument("--cp_k", type=float, default=2.); ap.add_argument("--diag_cam", type=int, default=0)
A = ap.parse_args(); GAINS = {k: float(v) for k, v in (g.split("=") for g in A.gain)}
for ex in ("output_dance", "lib_proto_eval"): assert ex not in A.motion, "exam motion: not for development"

m = mujoco.MjModel.from_binary_path(os.path.join(A.dump, "g1_env.mjb")); E = json.load(open(os.path.join(A.dump, "g1_env.json"))); d = mujoco.MjData(m)
DEC = E["decimation"]; DT = DEC * m.opt.timestep; jid = [m.joint(n).id for n in E["dof_names"]]; qad = np.array([m.jnt_qposadr[j] for j in jid]); dof = np.array([m.jnt_dofadr[j] for j in jid])
act_of = {int(m.actuator_trnid[i, 0]): i for i in range(m.nu)}; act = np.array([act_of[j] for j in jid]); lo, hi = np.array(E["lo"]), np.array(E["hi"]); po, ps = np.array(E["pd_offset"]), np.array(E["pd_scale"]); wlo, whi = po - 4 * ps, po + 4 * ps   # the env does not clamp targets; torque is limited by effort
pelvis, torso = m.body("pelvis").id, m.body("torso_link").id; feet = [m.body(f).id for f in ("left_ankle_roll_link", "right_ankle_roll_link")]

# ---- reference from the clip (kinematics on the same model, so frames match) ----
X = torch.load(A.motion, weights_only=False); fps = float(X["fps"]); F = X["dof_pos"].shape[0]
dpos, dvel = X["dof_pos"].numpy().astype(float), X["dof_vel"].numpy().astype(float); rp, rr = X["rigid_body_pos"].numpy().astype(float), X["rigid_body_rot"].numpy().astype(float)
rv, rw, rc = X["rigid_body_vel"].numpy().astype(float), X["rigid_body_ang_vel"].numpy().astype(float), X["rigid_body_contacts"].numpy()
sc = mujoco.MjData(m); COM, FP, FR, PR, TR = [], [], [], [], []
UPPER = [b for b in ([m.body("head").id] + list(range(m.body("waist_yaw_link").id, m.body("right_rubber_hand").id + 1)))]  # head + waist + torso + both arms (CAM authority set)
UPMASS = np.array([m.body_mass[b] for b in UPPER]); UPX = []
def qpos_of(i):
    qp = np.zeros(m.nq); qp[:3] = rp[i, 0]; qp[3:7] = rr[i, 0][[3, 0, 1, 2]]; qp[qad] = dpos[i]; return qp
for i in range(F):
    sc.qpos[:] = qpos_of(i); mujoco.mj_kinematics(m, sc); mujoco.mj_comPos(m, sc)
    COM.append(sc.subtree_com[pelvis].copy()); FP.append([sc.xpos[f].copy() for f in feet]); FR.append([sc.xmat[f].reshape(3, 3).copy() for f in feet])
    PR.append(sc.xmat[pelvis].reshape(3, 3).copy()); TR.append(sc.xmat[torso].reshape(3, 3).copy())
    UPX.append([sc.xipos[b].copy() for b in UPPER])
COM, FP = np.array(COM), np.array(FP)
# floor: lowest foot collision geom at the lowest frame touches z = 0
def foot_low(qp):
    sc.qpos[:] = qp; mujoco.mj_kinematics(m, sc)
    lowz = 9.
    for g in range(m.ngeom):
        if m.geom_bodyid[g] in feet and (m.geom_contype[g] | m.geom_conaffinity[g]):
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE: lowz = min(lowz, sc.geom_xpos[g, 2] - m.geom_size[g, 0])
            elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE:
                R = sc.geom_xmat[g].reshape(3, 3); lowz = min(lowz, sc.geom_xpos[g, 2] - m.geom_size[g, 0] - abs(R[2, 2]) * m.geom_size[g, 1])
            elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
                R = sc.geom_xmat[g].reshape(3, 3); lowz = min(lowz, sc.geom_xpos[g, 2] - np.abs(R[2] * m.geom_size[g]).sum())
            else: lowz = min(lowz, sc.geom_xpos[g, 2] - m.geom_rbound[g])
    return lowz
FC0 = np.stack([rc[:, 6] | rc[:, 7], rc[:, 12] | rc[:, 13]], 1) > 0
def sole_low(qp, f):
    sc.qpos[:] = qp; mujoco.mj_kinematics(m, sc); lz = 9.
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == f and (m.geom_contype[g] | m.geom_conaffinity[g]) and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE:
            R = sc.geom_xmat[g].reshape(3, 3); lz = min(lz, sc.geom_xpos[g, 2] - m.geom_size[g, 0] - abs(R[2, 2]) * m.geom_size[g, 1])
    return lz
SL = [sole_low(qpos_of(i), feet[k]) for i in range(F) for k in range(2) if FC0[i, k]]
dz = -float(np.median(SL)) + 0.0005 if SL else -min(foot_low(qpos_of(i)) for i in range(0, F, 3)) + 0.0005
print(f"floor: contact-frame sole heights median {np.median(SL):+.3f} min {np.min(SL):+.3f} max {np.max(SL):+.3f}; all-frame min {min(foot_low(qpos_of(i)) for i in range(0, F, 3)):+.3f}", flush=True); rp[:, :, 2] += dz; COM[:, 2] += dz; FP[:, :, 2] += dz
grad = lambda a: np.gradient(a, 1 / fps, axis=0)
VCOM = grad(COM); ACOM = grad(VCOM); QACC = grad(dvel); FV = grad(FP)
FC = np.stack([rc[:, 6] | rc[:, 7], rc[:, 12] | rc[:, 13]], 1) > 0
SBOX = []                                                                          # [F, 2(lo,hi), 2(x,y)]: bounding box of the reference support
for i in range(F):
    sc.qpos[:] = qpos_of(i); sc.qpos[2] += dz; mujoco.mj_kinematics(m, sc); pts = []
    for k, f in enumerate(feet):
        for g in range(m.ngeom):
            if m.geom_bodyid[g] == f and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE:
                R = sc.geom_xmat[g].reshape(3, 3); a = R[:, 2] * m.geom_size[g, 1]
                for e in (sc.geom_xpos[g] + a, sc.geom_xpos[g] - a):
                    if FC[i, k] or e[2] - m.geom_size[g, 0] < .015: pts.append(e[:2])
    SBOX.append(np.array([np.min(pts, 0), np.max(pts, 0)]) if pts else SBOX[-1] if SBOX else np.array([COM[i, :2] - .05, COM[i, :2] + .05]))
SBOX = np.array(SBOX)

# --- reference diagnostic features (for PLAN v3 Step-0; measurement only, no control effect) ---
_UPX = np.array(UPX)                                                   # (F, nUp, 3) upper-body world CoM
_vUP = grad(_UPX)                                                      # per-body world velocity
_Hup = np.sum(UPMASS[None, :, None] * np.cross(_UPX - COM[:, None, :], _vUP), axis=1)  # upper-body centroidal angular momentum (translational term dominates arm swing)
REF_ARM_DHDT = float(np.abs(grad(_Hup)).sum(axis=1).max()) if F > 2 else 0.
_supctr = (0.5 * (SBOX[:, 0, :] + SBOX[:, 1, :])).mean(0)              # mean support-box center (xy)
REF_COM_EXC = float(np.linalg.norm(COM[:, :2] - _supctr, axis=1).max())
REF_FOOT_TRAVEL = float(max(np.ptp(FP[:, k, :2], axis=0).max() for k in range(2)))
REF_SUP_HALF = float((0.5 * (SBOX[:, 1, :] - SBOX[:, 0, :])).mean())   # mean support half-size (foot authority scale)

def ref_at(t):
    u = np.clip(t * fps, 0, F - 1.001); i = int(u); a = u - i; L = lambda x: (1 - a) * x[i] + a * x[i + 1]; N = lambda x: x[i] if a < .5 else x[i + 1]
    return dict(com=L(COM), vcom=L(VCOM), acom=L(ACOM), qa=L(dpos), qv=L(dvel), qacc=L(QACC), foot_p=L(FP), foot_v=L(FV), foot_R=N(FR), foot_c=N(FC),
                pel_R=N(PR), tor_R=N(TR), pel_w=L(rw[:, 0]), tor_w=L(rw[:, 16]))

NSTEP = int((F - 1) / fps / DT) - 2
res = []
for seed in range(A.seeds):
    rng = np.random.default_rng(seed); i0 = int(A.start * fps)
    mujoco.mj_resetData(m, d); d.qpos[:] = qpos_of(i0); d.qpos[2] = rp[i0, 0, 2]; d.qpos[36:43] = [0, 0, -2, 1, 0, 0, 0]   # projectile parked as in the env (no collisions)
    R0 = PR[i0]; d.qvel[:3] = rv[i0, 0]; d.qvel[3:6] = R0.T @ rw[i0, 0]; d.qvel[dof] = dvel[i0]; mujoco.mj_forward(m, d)
    if A.zero_vel: d.qvel[:] = 0.; mujoco.mj_forward(m, d)
    if A.ground: d.qpos[2] -= foot_low(d.qpos.copy()); mujoco.mj_forward(m, d)                # lowest sole exactly on the floor
    pil = InvDynPilot(m, jid, act, pelvis, torso, Kp=A.kp, Kd=A.kd, w_post=A.wpost, w_up=A.wup, w_pel=A.wpel, joint=bool(A.joint)); pil.feet = feet; pil.d = mujoco.MjData(m)
    pil.cp_filter = bool(A.cp_filter); pil.cp_tol = A.cp_tol; pil.cp_k = A.cp_k
    fall = None; n = NSTEP - int(A.start / DT); err = []; REC = []; sat_steps = 0; roll_com_exc = 0.
    for k in range(n):
        t = A.start + k * DT; r1 = ref_at(t + DT)
        rf = ref_at(t) | dict(qa=r1["qa"], qv=r1["qv"]); gk = dict(GAINS)
        if A.pilot == "id" and A.plan:                                             # re-plan the CoM so its centre of pressure stays on the planned feet
            mujoco.mj_forward(m, d); mujoco.mj_subtreeVel(m, d); c0, v0 = d.subtree_com[pelvis].copy(), d.subtree_linvel[pelvis].copy(); om = np.sqrt(9.81 / max(c0[2], .3))
            Kh = int(A.horizon / DT); ts = t + DT * np.arange(1, Kh + 1); ii = np.clip((ts * fps).round().astype(int), 0, F - 1)
            ac = np.zeros(3)
            rc0 = ref_at(t)["foot_c"]; down = [kk for kk in range(2) if rc0[kk]]
            off = np.mean([d.xpos[feet[kk]][:2] - ref_at(t)["foot_p"][kk][:2] for kk in down], 0) if down else np.zeros(2)   # where the robot's feet really are vs the clip
            same = np.array([(FC[j] == rc0).all() for j in ii]); now = np.array([q_ for kk in down for q_ in sole_points(m, d, feet[kk])]) if down else None
            for ax in range(2):
                lo_, hi_ = SBOX[ii, 0, ax] + off[ax] + A.margin, SBOX[ii, 1, ax] + off[ax] - A.margin
                if now is not None:
                    run = np.cumprod(same).astype(bool); lo_[run] = now[:, ax].min() + A.margin; hi_[run] = now[:, ax].max() - A.margin
                p_, ac[ax] = plan_com(c0[ax], v0[ax], COM[ii, ax], VCOM[ii, ax], lo_, hi_, om, DT, w_c=A.pw[0], w_v=A.pw[1], w_dp=A.pw[2])
            if A.diag and k % A.diag == 0: print(f"    plan: c0 {c0[:2].round(3)} v0 {v0[:2].round(2)} ref c {COM[ii[0], :2].round(3)} v {VCOM[ii[0], :2].round(2)} box now {SBOX[ii[0]].round(3).tolist()} ac {ac[:2].round(2)}")
            rf["acom"] = np.array([ac[0], ac[1], rf["acom"][2]]); rf["com"] = np.array([c0[0], c0[1], rf["com"][2]]); rf["vcom"] = np.array([v0[0], v0[1], rf["vcom"][2]])
        T = r1["qa"].copy() if A.pilot == "replay" else pil.act_track(d, rf, wlo, whi, gk)
        if A.noise > 0: T = np.clip(T + A.noise * rng.standard_normal(29), lo, hi)
        d.ctrl[act] = T; REC.append((d.qpos.copy(), d.qvel.copy(), d.ctrl.copy()))
        for _ in range(DEC): mujoco.mj_step(m, d)
        z = d.qpos[2]; up = 1 - 2 * (d.qpos[4] ** 2 + d.qpos[5] ** 2); err.append(np.abs(d.qpos[qad] - ref_at(t + DT)["qa"]).mean())
        if A.diag_cam:
            _af = d.actuator_force[act][[4, 5, 10, 11]]                             # ankle pitch/roll both legs
            if np.abs(_af).max() > 0.98 * 50.: sat_steps += 1
            _fc = np.mean([d.xpos[f][:2] for f in feet], 0); roll_com_exc = max(roll_com_exc, float(np.linalg.norm(d.subtree_com[pelvis][:2] - _fc)))
        if A.diag and k % A.diag == 0:
            mujoco.mj_forward(m, d); rr_ = ref_at(t + DT); g = getattr(pil, "dbg", {})
            print(f"  k {k:3d} p {np.round(g.get('p', [0, 0]), 3)} sup {None if g.get('sup') is None else np.round(np.array(g['sup']), 3).tolist()} ac {np.round(g.get('ac', [0, 0, 0]), 2)} z {z:.3f} up {up:.3f} com-ref {np.round(d.subtree_com[pelvis] - rr_['com'], 3)} stance {g.get('stance')} ref_c {rr_['foot_c'].astype(int)} feet z {[round(d.xpos[f][2], 3) for f in feet]} ref {np.round(rr_['foot_p'][:, 2], 3)} resid {pil.last_resid:.3f} sat {[E['dof_names'][j][:-6] for j in np.where(np.abs(d.actuator_force[act]) > .98 * np.array(E['forcerange'])[act, 1])[0]]}")
        if A.diag2 and k % A.diag2 == 0:
            mujoco.mj_forward(m, d); mujoco.mj_subtreeVel(m, d); g = getattr(pil, "dbg", {}); Fz = 0.; cop = np.zeros(2); fr = np.zeros(6)
            for i in range(d.ncon):
                c = d.contact[i]; mujoco.mj_contactForce(m, d, i, fr); Fz += fr[0]; cop += fr[0] * c.pos[:2]
            cop = cop / max(Fz, 1e-6); cm = d.subtree_com[pelvis]; vcm = d.subtree_linvel[pelvis]; frc = d.actuator_force[act]; T_ = d.ctrl[act]
            print(f"  k {k:3d} com {cm[:2].round(3)} v {vcm[:2].round(3)} | cmd ac {np.round(g['ac'][:2], 2)} qp ac {np.round(g['ac_qdd'][:2], 2)} | cop cmd {np.round(g['p'], 3)} real {cop.round(3)} Fz {Fz:.0f} | sup x [{g['sup'][0][0]:.3f},{g['sup'][1][0]:.3f}] | resid {pil.last_resid:.3f} sat {[E['dof_names'][j][:-6] for j in np.where(np.abs(frc) > .98 * np.array(E['forcerange'])[act, 1])[0]]} Tclip {int(((T_ <= wlo + 1e-9) | (T_ >= whi - 1e-9)).sum())} ank tau {frc[[4, 5, 10, 11]].round(1)}")
        if z < 0.45 or up < 0.5: fall = k; break
    if A.save and seed == 0: np.savez(A.save, qpos=np.array([r_[0] for r_ in REC]), qvel=np.array([r_[1] for r_ in REC]), ctrl=np.array([r_[2] for r_ in REC]), decim=DEC)
    res.append(dict(seed=seed, steps=k + 1, of=n, fell_at=fall, track_err=round(float(np.mean(err)), 3), sat_frac=round(sat_steps / max(k + 1, 1), 3), roll_com_exc=round(roll_com_exc, 4)))
    print(json.dumps(res[-1]), flush=True)
done = sum(r["fell_at"] is None for r in res); med = float(np.median([r["steps"] for r in res]))
_diag = dict(ref_arm_dhdt=round(REF_ARM_DHDT, 1), ref_com_exc=round(REF_COM_EXC, 4), ref_foot_travel=round(REF_FOOT_TRAVEL, 4), ref_sup_half=round(REF_SUP_HALF, 4),
             sat_frac=round(float(np.mean([r["sat_frac"] for r in res])), 3), roll_com_exc=round(float(np.max([r["roll_com_exc"] for r in res])), 4)) if A.diag_cam else {}
print(json.dumps(dict(pilot=A.pilot, motion=os.path.basename(A.motion), noise=A.noise, finished=f"{done}/{len(res)}", median_steps=med, of=res[0]["of"],
                      ms_per_step=round(1000 * float(np.mean(pil.t_solve)), 2) if pil.t_solve else None, gains=GAINS, **_diag)), flush=True)

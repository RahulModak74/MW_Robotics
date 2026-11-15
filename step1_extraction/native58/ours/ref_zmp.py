"""ref_zmp.py - is a motion clip dynamically feasible for the G1? Computes the reference's zero-moment point (from whole-body CoM, linear and angular
momentum, by finite differences of the kinematics) and checks it against the reference's own foot support. Development clips only."""
import os, sys, json, numpy as np, mujoco, torch
HERE = os.path.dirname(os.path.abspath(__file__))
mot = sys.argv[1]; dump = os.path.join(HERE, "..", "eval_prob", "stand")
m = mujoco.MjModel.from_binary_path(os.path.join(dump, "g1_env.mjb")); E = json.load(open(os.path.join(dump, "g1_env.json"))); sc = mujoco.MjData(m)
jid = [m.joint(n).id for n in E["dof_names"]]; qad = np.array([m.jnt_qposadr[j] for j in jid]); dof = np.array([m.jnt_dofadr[j] for j in jid])
pel = m.body("pelvis").id; feet = [m.body(f).id for f in ("left_ankle_roll_link", "right_ankle_roll_link")]
X = torch.load(mot, weights_only=False); fps = float(X["fps"]); F = X["dof_pos"].shape[0]
dp, dv = X["dof_pos"].numpy().astype(float), X["dof_vel"].numpy().astype(float); rp, rr, rv, rw = (X[k].numpy().astype(float) for k in ("rigid_body_pos", "rigid_body_rot", "rigid_body_vel", "rigid_body_ang_vel"))
rc = X["rigid_body_contacts"].numpy(); FC = np.stack([rc[:, 6] | rc[:, 7], rc[:, 12] | rc[:, 13]], 1) > 0
G = 9.81; MODE = sys.argv[2] if len(sys.argv) > 2 else 'label'; FLOOR = []; Mtot = float(m.body_subtreemass[pel]); C, L, SUP = [], [], []
for i in range(F):
    sc.qpos[:3] = rp[i, 0]; sc.qpos[3:7] = rr[i, 0][[3, 0, 1, 2]]; sc.qpos[qad] = dp[i]; mujoco.mj_kinematics(m, sc)
    FLOOR.append(min(sc.geom_xpos[g, 2] - m.geom_size[g, 0] - abs(sc.geom_xmat[g].reshape(3, 3)[2, 2]) * m.geom_size[g, 1] for g in range(m.ngeom) if m.geom_bodyid[g] in feet and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE))
FLOOR = [float(np.percentile(FLOOR, 20))]
for i in range(F):
    sc.qpos[:3] = rp[i, 0]; sc.qpos[3:7] = rr[i, 0][[3, 0, 1, 2]]; sc.qpos[qad] = dp[i]
    sc.qvel[:3] = rv[i, 0]; sc.qvel[3:6] = sc.xmat[pel].reshape(3, 3).T @ rw[i, 0] if i else 0; sc.qvel[dof] = dv[i]
    mujoco.mj_forward(m, sc); mujoco.mj_subtreeVel(m, sc); C.append(sc.subtree_com[pel].copy()); L.append(sc.subtree_angmom[pel].copy())
    pts = []; H = []
    for k, f in enumerate(feet):
        for g in range(m.ngeom):
            if m.geom_bodyid[g] == f and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE:
                R = sc.geom_xmat[g].reshape(3, 3); a = R[:, 2] * m.geom_size[g, 1]
                for e in (sc.geom_xpos[g] + a, sc.geom_xpos[g] - a): H.append((k, e[2] - m.geom_size[g, 0], e[:2]))
    floor = np.median(FLOOR) if FLOOR else 0.
    if MODE == "label": pts = [p for k, z, p in H if FC[i, k]]
    else: pts = [p for k, z, p in H if z - floor < .015]
    SUP.append(np.array(pts) if pts else None)
C, L = np.array(C), np.array(L); A = np.gradient(np.gradient(C, 1 / fps, axis=0), 1 / fps, axis=0); Ld = np.gradient(L, 1 / fps, axis=0)
from scipy.spatial import ConvexHull, Delaunay
out, dist = 0, []
for i in range(2, F - 2):
    fz = Mtot * (A[i, 2] + G); zmp = C[i, :2] - C[i, 2] * A[i, :2] * Mtot / fz + np.array([-Ld[i, 1], Ld[i, 0]]) / fz      # ground at z = 0 approx (feet heights subtracted below)
    if SUP[i] is None: dist.append(np.nan); continue
    P = SUP[i]; ctr = P.mean(0)
    try: inside = Delaunay(P).find_simplex(zmp) >= 0
    except Exception: inside = np.linalg.norm(zmp - ctr) < .05
    dd = 0. if inside else float(np.min(np.linalg.norm(P - zmp, axis=1))); dist.append(dd); out += not inside
dist = np.array(dist); ok = ~np.isnan(dist)
print(json.dumps(dict(mode=MODE, motion=os.path.basename(mot), frames=F - 4, flight_frames=int((~ok).sum()), zmp_outside=f"{out}/{int(ok.sum())}", mean_out_cm=round(100 * float(dist[ok].mean()), 1),
                      p90_out_cm=round(100 * float(np.percentile(dist[ok], 90)), 1), max_out_cm=round(100 * float(dist[ok].max()), 1))))

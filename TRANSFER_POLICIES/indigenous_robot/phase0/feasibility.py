#!/usr/bin/env python3
"""feasibility.py - Phase 0: can the scaled robot do the 58-test motions, and which motors does it need? (calculated, CPU)

Source motions: the NVIDIA teacher's recorded runs on the G1 (TRANSFER_POLICIES/results/pm/replay: dance clip, familiar 00-20,
generated dances 00-29), i.e. physically realised trajectories with real foot contacts. For a uniformly scaled body the joint
angles carry over exactly; base position x s. Timing: clip timing (tf 1) and dynamically similar Froude timing (tf sqrt(s)).

Per frame (inverse dynamics, push-only feet): qvel/qacc by smoothed finite differences; touching sole corners get linearised
friction cones; foot forces by bounded least squares so the base wrench (M a + h)_base is produced; joint torque
tau = (M a + h)_joints - (J^T F)_joints. Unmet base wrench / (m g) = balance infeasibility.

Validation: at s = 1 the calculated torques are compared with the torques the teacher's PD actually applied in the evaluator.

    python3 feasibility.py <s> <M kg> <tag>      (writes results/<tag>.json and results/<tag>.md)
"""
import os, sys, json
import numpy as np, mujoco
from multiprocessing import Pool
from scipy.optimize import lsq_linear
from scipy.signal import savgol_filter
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import robot_model
TP = os.path.abspath(os.path.join(HERE, "..", ".."))                          # TRANSFER_POLICIES
REPLAY = os.environ.get("REPLAY_DIR", os.path.join(TP, "results", "pm", "replay"))   # teacher replays (calculated/replay.py layout)
EVAL_MJB = os.environ.get("EVAL_MJB", os.path.join(TP, "g1_eval_model.mjb"))        # the evaluator's compiled G1 (local, not committed)
MOTIONS = ["dance"] + [f"fam{i:02d}" for i in range(21)] + [f"dnc{i:02d}" for i in range(30)]
CORNERS = [np.array([x, y, -0.035]) for x in (-0.050, 0.125) for y in (-0.033, 0.033)]   # sole corners, ankle-roll frame (G1)
MU = 0.7; DT = 0.02; SKIP = 25                                                            # skip the 0.5 s spawn drop
NJ = 29


def motion_frames(name):
    QP = np.load(os.path.join(REPLAY, f"{name}_qpos.npz"))["qpos"][:, :36].astype(float)
    ok = np.ones(len(QP), bool); ok[:SKIP] = False
    jump = np.r_[False, (np.abs(np.diff(QP[:, 7:], axis=0)).max(1) > 0.5) | (np.linalg.norm(np.diff(QP[:, :3], axis=0), axis=1) > 0.1)]
    for k in np.where(jump)[0]: ok[max(0, k - 4):k + SKIP] = False                     # teleports at library segment cuts
    return QP, ok


def analyse(args):
    name, s, M, tf, validate = args
    m, _ = robot_model.build(s, M); d = mujoco.MjData(m)
    QP, ok = motion_frames(name); QP = QP.copy(); QP[:, :3] *= s
    dt = DT * tf; n = len(QP)
    V = np.zeros((n, m.nv))
    for k in range(1, n): mujoco.mj_differentiatePos(m, V[k], dt, QP[k - 1], QP[k])
    Vc = np.zeros_like(V); Vc[1:-1] = 0.5 * (V[1:-1] + V[2:]); Vc[0] = V[1]; Vc[-1] = V[-1]
    Vc = savgol_filter(Vc, 7, 2, axis=0); A = np.gradient(Vc, dt, axis=0); A = savgol_filter(A, 7, 2, axis=0)
    feet = [m.body(b).id for b in ("left_ankle_roll_link", "right_ankle_roll_link")]
    corners = [c * s for c in CORNERS]; gidx = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    # floor level in the recorded run (soft contact: corners sink slightly)
    zc = []
    for k in range(SKIP, n, 5):
        d.qpos[:] = QP[k]; mujoco.mj_kinematics(m, d)
        zc.append(min((d.xpos[b] + d.xmat[b].reshape(3, 3) @ c)[2] for b in feet for c in corners))
    z0 = float(np.percentile(zc, 5)); thr = z0 + 0.012 * s
    TAU, RES, QD, PWR = [], [], [], []
    Mm = np.zeros((m.nv, m.nv)); jp = np.zeros((3, m.nv))
    for k in range(n):
        if not ok[k]: continue
        d.qpos[:] = QP[k]; d.qvel[:] = Vc[k]; mujoco.mj_forward(m, d); mujoco.mj_fullM(m, d, Mm)
        need = Mm @ A[k] + d.qfrc_bias
        cols = []
        for b in feet:
            R = d.xmat[b].reshape(3, 3)
            for c in corners:
                p = d.xpos[b] + R @ c
                if p[2] > thr: continue
                mujoco.mj_jac(m, d, jp, None, p, b)
                for t in (np.array([1, 0, 0.]), np.array([-1, 0, 0.]), np.array([0, 1, 0.]), np.array([0, -1, 0.])):
                    g = np.array([0, 0, 1.0]) + MU * t; g /= np.linalg.norm(g); cols.append(jp.T @ g)
        mg = float(m.body_mass.sum()) * 9.81
        if cols:
            Cm = np.array(cols).T                                                            # nv x ngen
            Ab = Cm[:6]; reg = 1e-4 * mg
            w = lsq_linear(np.vstack([Ab, reg * np.eye(Ab.shape[1]) / mg]), np.r_[need[:6], np.zeros(Ab.shape[1])], bounds=(0, np.inf), method="bvls").x
            res = float(np.linalg.norm(Ab @ w - need[:6])) / mg; tau = need[6:] - (Cm @ w)[6:]
        else:
            res = float(np.linalg.norm(need[:6])) / mg; tau = need[6:]                       # airborne: only free motion
        TAU.append(tau); RES.append(res); QD.append(Vc[k, 6:]); PWR.append(np.abs(tau * Vc[k, 6:]))
    TAU, RES, QD, PWR = map(np.array, (TAU, RES, QD, PWR))
    out = dict(name=name, frames=int(len(TAU)), tau_p995=np.percentile(np.abs(TAU), 99.5, 0).tolist(), tau_max=np.abs(TAU).max(0).tolist(),
               tau_rms=np.sqrt((TAU ** 2).mean(0)).tolist(), qd_p995=np.percentile(np.abs(QD), 99.5, 0).tolist(),
               pwr_p995=np.percentile(PWR, 99.5, 0).tolist(), res_med=float(np.median(RES)), res_p95=float(np.percentile(RES, 95)),
               infeasible_frac=float((RES > 0.05).mean()))
    if True:                                                                                 # teacher's applied PD torque in the evaluator (G1)
        X = np.load(os.path.join(REPLAY, f"{name}_x.npy")).astype(float); me = mujoco.MjModel.from_binary_path(EVAL_MJB)
        kp = me.actuator_gainprm[:NJ, 0]; kd = -me.actuator_biasprm[:NJ, 2]; lim = me.actuator_forcerange[:NJ, 1] if me.actuator_forcelimited.any() else me.jnt_actfrcrange[1:30, 1]
        T = []
        for k in range(n - 1):
            if not ok[k] or k + 1 >= len(X): continue
            T.append(np.clip(kp * (X[k + 1, 320:349] - X[k, 0:29]) - kd * X[k, 29:58], -lim, lim))
        T = np.array(T); _, info = robot_model.build(s, M); f = info["ms"] * s                   # dynamic similarity (Froude timing)
        out["pd_rms"] = np.sqrt((T ** 2).mean(0)).tolist(); out["pd_p995"] = np.percentile(np.abs(T), 99.5, 0).tolist()
        out["pd_at_limit"] = float((np.abs(T) >= 0.99 * lim).any(1).mean())
        out["fr_p995"] = (f * np.array(out["pd_p995"])).tolist(); out["fr_rms"] = (f * np.array(out["pd_rms"])).tolist()
        out["fr_qd_p995"] = (np.percentile(np.abs(X[:, 29:58]), 99.5, 0) / np.sqrt(s)).tolist()
    return out


JOINTS = None


def report(R, s, M, tf, tag, validate):
    import robot_model as rm
    global JOINTS
    m, info = rm.build(s, M); JOINTS = [m.joint(i).name.replace("_joint", "") for i in range(1, m.njnt)]
    me = mujoco.MjModel.from_binary_path(EVAL_MJB); lim_g1 = me.jnt_actfrcrange[1:30, 1]
    P = np.array([r["tau_p995"] for r in R]); MX = np.array([r["tau_max"] for r in R]); RMS = np.array([r["tau_rms"] for r in R])
    QDm = np.array([r["qd_p995"] for r in R]); PW = np.array([r["pwr_p995"] for r in R])
    lines = [f"# Phase 0 feasibility - {tag}", "",
             f"Scale s = {s}, mass {M} kg, timing factor {tf:.3f} (1 = clip timing; {np.sqrt(s):.3f} = Froude). Calculated inverse dynamics",
             f"with push-only feet (friction cone mu {MU}) over {len(R)} motions = the 58-test set (dance clip, 21 familiar, 30 dances),",
             f"{sum(r['frames'] for r in R)} frames. Source: NVIDIA teacher's recorded G1 runs (joint angles carry over exactly).", "",
             "## Per joint (worst motion)", "",
             "Two estimates per joint: (A) calculated inverse dynamics at clip timing (centre of pressure from an even spread over the",
             "touching sole corners: under-estimates knee and ankle roll at s = 1, see validation); (B) the teacher's applied G1 torque",
             "scaled by dynamic similarity, exact at Froude timing: torque x (mass ratio x s) = x %.4f, speed x 1/sqrt(s)." % (info["ms"] * s), "",
             "| joint | (A) peak p99.5 (Nm) | (A) worst RMS | (B) peak p99.5 (Nm) | (B) worst RMS | peak speed A / B (rad/s) | **motor need = 1.3 x max(A, B) (Nm)** | G1 limit (Nm) |",
             "|---|---|---|---|---|---|---|---|"]
    FP = np.array([r["fr_p995"] for r in R]); FR = np.array([r["fr_rms"] for r in R]); FQ = np.array([r["fr_qd_p995"] for r in R])
    NEED = 1.3 * np.maximum(P.max(0), FP.max(0))
    for j in range(NJ):
        lines.append(f"| {JOINTS[j]} | {P[:, j].max():.2f} | {RMS[:, j].max():.2f} | {FP[:, j].max():.2f} | {FR[:, j].max():.2f} | {QDm[:, j].max():.1f} / {FQ[:, j].max():.1f} | **{NEED[j]:.2f}** | {lim_g1[j]:.0f} |")
    lines += ["", f"Teacher torque at its G1 limit on {100 * np.mean([r['pd_at_limit'] for r in R]):.2f} % of frames (where (B) is capped by the G1 motor)."]
    lines += ["", "## Per motion", "", "| motion | frames | balance infeasible frames (unmet base wrench > 5 % mg) | median / p95 unmet | worst joint (p99.5 / need) |", "|---|---|---|---|---|"]
    need = NEED
    for r in R:
        jw = int(np.argmax(np.maximum(np.array(r["tau_p995"]), np.array(r["fr_p995"])) / need))
        lines.append(f"| {r['name']} | {r['frames']} | {100 * r['infeasible_frac']:.1f} % | {100 * r['res_med']:.1f} / {100 * r['res_p95']:.1f} % | {JOINTS[jw]} |")
    if validate:
        PD = np.array([r["pd_rms"] for r in R if "pd_rms" in r]); IDr = np.array([r["tau_rms"] for r in R if "pd_rms" in r])
        PDp = np.array([r["pd_p995"] for r in R if "pd_rms" in r]); IDp = np.array([r["tau_p995"] for r in R if "pd_rms" in r])
        lines += ["", "## Validation at s = 1: calculated vs the teacher's applied PD torque (evaluator), legs + waist", "",
                  "| joint | RMS calc / PD (Nm) | p99.5 calc / PD (Nm) |", "|---|---|---|"]
        for j in range(15):
            lines.append(f"| {JOINTS[j]} | {np.median(IDr[:, j]):.1f} / {np.median(PD[:, j]):.1f} | {np.median(IDp[:, j]):.1f} / {np.median(PDp[:, j]):.1f} |")
        lines.append("")
        lines.append("(median over motions; the PD torque is sampled once per 20 ms at the start of each hold, so it is an approximation)")
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    open(os.path.join(HERE, "results", f"{tag}.md"), "w").write("\n".join(lines) + "\n")
    json.dump(dict(s=s, M=M, tf=tf, motions=R), open(os.path.join(HERE, "results", f"{tag}.json"), "w"))
    print("\n".join(lines[:16 + NJ]))


if __name__ == "__main__":
    s, M, tag = float(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
    tf = float(os.environ.get("TF", "1.0")); validate = s == 1.0 and os.environ.get("VALIDATE", "1") == "1"
    names = os.environ.get("MOTIONS", " ".join(MOTIONS)).split()
    with Pool(int(os.environ.get("PAR", "3"))) as p:
        R = p.map(analyse, [(nm, s, M, tf, validate) for nm in names])
    report(R, s, M, tf, tag, validate)

"""lqr_truth.py lib.npz clip k0 steps mode - closed loop in the evaluator replica with TRUE state.
mode ff: u = teacher target only (no feedback) | lqr: u = teacher target + K (x_teacher - x) | est: K dx with dx from LibWBC's estimate"""
import os, sys, json, numpy as np, mujoco
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import replay, gainlib, wbc
lib, clip, k0, n, mode = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
Z = np.load(lib); K = Z["K"][0].astype(float); NV = 35; KEEP = gainlib.KEEP
m = mujoco.MjModel.from_binary_path(replay.MODEL); d = mujoco.MjData(m)
X = np.load(os.path.join(replay.DATA, f"{clip}_x.npy")); QP = np.load(os.path.join(replay.DATA, f"{clip}_qpos.npz"))["qpos"].astype(float)
def vel(k): v = np.zeros(m.nv); mujoco.mj_differentiatePos(m, v, 0.02, QP[k - 1], QP[k]); return v
d.qpos[:] = QP[k0]; d.qvel[:] = vel(k0); mujoco.mj_forward(m, d)
if mode == "est": w = wbc.make({"mode":"hybrid","land_steps":0,"contact_h":0.04,"cone":1,"xi_max":0.2,"bal":1.0,"xi_band":0.06,"lib":os.path.abspath(lib)}); w.prev_q = X[k0, :29].astype(float); w.k = 50
prev = X[k0, 320:349].astype(float); errs = []
for k in range(k0, min(k0 + n, len(X) - 1)):
    e = np.zeros(m.nv); mujoco.mj_differentiatePos(m, e, 1.0, d.qpos, QP[k]); ev = vel(k) - d.qvel   # true teacher - current
    dx_true = np.r_[e[:NV], ev[:NV]][KEEP]
    u = X[k + 1, 320:349].astype(float)
    if mode == "lqr": u = u + np.clip(K @ dx_true, -0.5, 0.5)
    if mode in ("selfT", "selfT_nokd"):
        # OUR feed-forward formula evaluated at the TEACHER's state: support/gravity torque there, target = q_T + (tau + kd qd_T)/kp
        if k == k0: w = wbc.make({"mode":"hybrid","land_steps":0,"contact_h":0.04,"cone":1,"xi_max":0.2,"bal":0.0,"xi_band":0.06,"kp_scale":0.0,"kd_scale":0.0}); w.k = 50
        dT = mujoco.MjData(m); dT.qpos[:] = QP[k]; dT.qvel[:] = vel(k); mujoco.mj_forward(m, dT)
        xT = replay.obs(m, dT, X[k], X[k, 320:349].astype(float)).astype(float); w.prev_q = xT[:29].copy()
        tau = w.torque(xT); qT, qdT = xT[0:29], xT[29:58]
        u = qT + (tau + (w.kd_env * qdT if mode == "selfT" else 0)) / w.kp_env + np.clip(K @ dx_true, -0.5, 0.5)
        errs.append(np.abs(u - X[k + 1, 320:349]).mean())
    if mode == "est":
        x = replay.obs(m, d, X[k], prev); a, _ = w.act(x); u = w.offset + w.scale * a
        TR = os.environ.get("TRUE", "")
        if TR:
            dx = w.last_dx.copy(); P = dict(z=[0], tilt=[1, 2], q=list(range(3, 32)), vb=list(range(32, 38)), qd=list(range(38, 67)))
            for part in TR.split(","):
                if part in P: dx[P[part]] = dx_true[P[part]]
            uff = X[k + 1, 320:349].astype(float) if "ff" in TR.split(",") else u - np.clip(w.k_scale * (w.K[0] @ w.last_dx), -w.du_lim, w.du_lim)
            u = uff + np.clip(K @ dx, -0.5, 0.5)
        errs.append(np.abs(w.last_dx[[1, 2]] - dx_true[[1, 2]]).max())
    if mode.startswith("inv"):
        # calculated feed-forward by INVERTING the evaluator's 20 ms step from the current (true) state: Gauss-Newton on
        # min |W (x(k+1; u) - x_T(k+1))|^2 + |du|^2_R, with the operating point's B (no fitting; the model is the calculator)
        import gainlib
        Bm = Z["B"] if "B" in Z.files else None
        if k == k0:
            A_, B_, _ = gainlib.linearise(clip, k0); Bm = B_; globals()["BM"] = B_
        Bm = globals()["BM"]; Qw, Rw = gainlib.weights(); Wd = np.sqrt(np.diag(Qw))
        dsim = mujoco.MjData(m)
        def roll(uu):
            dsim.qpos[:] = d.qpos; dsim.qvel[:] = d.qvel; dsim.ctrl[:] = uu; mujoco.mj_forward(m, dsim)
            for _ in range(replay.SUB): mujoco.mj_step(m, dsim)
            e1 = np.zeros(m.nv); mujoco.mj_differentiatePos(m, e1, 1.0, dsim.qpos, QP[k + 1]); return np.r_[e1[:NV], (vel(k + 1) - dsim.qvel)[:NV]][KEEP]
        u = prev.copy() if mode == "inv" else X[k + 1, 320:349].astype(float)
        if "PM" not in globals():
            import scipy.linalg as sl; globals()["PM"] = sl.solve_discrete_are(A_, B_, Qw, Rw)
        Pm = globals()["PM"]
        for it in range(int(os.environ.get("GN", "2"))):
            r = roll(u)
            u = u + np.linalg.solve(Bm.T @ Pm @ Bm + Rw, Bm.T @ Pm @ r)        # cost-to-go weighted: LQR-consistent one-step choice
        errs.append(np.abs(u - X[k + 1, 320:349]).mean())
    prev = u; d.ctrl[:] = u
    for _ in range(replay.SUB): mujoco.mj_step(m, d)
    if d.qpos[2] < 0.4: print(f"{mode}: FELL at +{k - k0}"); break
else: print(f"{mode}: survived {n}; final pelvis gap to teacher {np.linalg.norm(d.qpos[:3]-QP[k+1][:3]):.3f} m")
if errs: print(("  tilt estimate error vs truth: median %.1f deg" % np.degrees(np.median(errs))) if mode == "est" else "  |u - teacher u| mean %.3f rad" % np.median(errs))

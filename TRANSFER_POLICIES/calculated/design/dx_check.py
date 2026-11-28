import os, sys, json, numpy as np, mujoco
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import replay, wbc, gainlib
cfg = {"mode":"hybrid","land_steps":0,"contact_h":0.04,"cone":1,"xi_max":0.2,"bal":1.0,"xi_band":0.06,"lib":os.path.abspath("../results/gainlib/lib0.npz")}
w = wbc.make(cfg); m = mujoco.MjModel.from_binary_path(replay.MODEL); d = mujoco.MjData(m)
clip = sys.argv[1] if len(sys.argv) > 1 else "dnc06"
X = np.load(os.path.join(replay.DATA, f"{clip}_x.npy")); QP = np.load(os.path.join(replay.DATA, f"{clip}_qpos.npz"))["qpos"].astype(float)
R = []
for k in range(60, len(X) - 1, 10):
    d.qpos[:] = QP[k]; v = np.zeros(m.nv); mujoco.mj_differentiatePos(m, v, 0.02, QP[k-1], QP[k]); d.qvel[:] = v; mujoco.mj_forward(m, d)
    x = replay.obs(m, d, X[k], X[k, 320:349].astype(float)); w.prev_q = x[0:29].astype(float); w.k = 50
    a, _ = w.act(x.astype(float)); dx = w.last_dx
    # true teacher pelvis tilt change over the next step vs what dx says (sign check): reference-vs-current roll/pitch
    tgt = w.offset + w.scale * a; teach = X[k + 1, 320:349]
    R.append([abs(dx[0]), np.degrees(abs(dx[1])), np.degrees(abs(dx[2])), np.abs(dx[3:32]).mean(), np.abs(dx[32:35]).mean(), np.abs(tgt - teach)[:12].mean(), np.abs(tgt - teach)[12:].mean()])
R = np.array(R); print(clip, "median |dz| %.3f m  roll %.1f deg  pitch %.1f deg  joints %.3f rad  base lin vel %.2f m/s | target - teacher target: legs %.3f, rest %.3f rad" % tuple(np.median(R, 0)))

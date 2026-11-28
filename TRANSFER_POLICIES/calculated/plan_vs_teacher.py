import os, sys, json, numpy as np, mujoco
sys.path.insert(0, os.getcwd()); import replay, wbc
SC = np.array([0.039, 0.0, -0.035])
cfg = json.loads(sys.argv[1]); tot = np.zeros(4)
for clip in sys.argv[2:]:
    m = mujoco.MjModel.from_binary_path(replay.MODEL); d = mujoco.MjData(m); dt = mujoco.MjData(m)
    X = np.load(os.path.join(replay.DATA, f"{clip}_x.npy")); QP = np.load(os.path.join(replay.DATA, f"{clip}_qpos.npz"))["qpos"].astype(float)
    feet = [m.body(n).id for n in ("left_ankle_roll_link", "right_ankle_roll_link")]
    w = wbc.make(cfg); n = [0, 0, 0, 0]   # teacher-DS steps, of them our plan drops a foot, teacher-DS steps where load<1
    for k in range(40, len(X) - 1):
        # TEACHER drives (we only query the plan on the teacher's own state)
        d.qpos[:] = QP[k]; v = np.zeros(m.nv); mujoco.mj_differentiatePos(m, v, 0.02, QP[k - 1], QP[k]); d.qvel[:] = v; mujoco.mj_forward(m, d)
        x = replay.obs(m, d, X[k], X[k, 320:349].astype(np.float64)); w.prev_q = x[0:29].copy(); w.k = 50; w.act(x)
        dt.qpos[:] = QP[k + 1]; mujoco.mj_kinematics(m, dt)
        tc = np.array([(dt.xpos[b] + dt.xmat[b].reshape(3, 3) @ SC)[2] < 0.03 for b in feet])
        st = w.last["stance"]; ld = w.last["load"]
        if tc.all():
            n[0] += 1; n[1] += int(not st.all()); n[2] += int(ld.min() < 1)
        else:
            n[3] += int(st.all())
    tot += n; print(clip, "teacher both-down steps", n[0], "| our plan lifts a foot", n[1], "| we unload a foot", n[2], "| teacher steps, we plan both down", n[3])
print("TOTAL", tot)

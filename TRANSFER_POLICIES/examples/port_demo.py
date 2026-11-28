#!/usr/bin/env python3
"""port_demo.py - working example: the same distilled student on the G1 and on a 1 ft / 10 kg humanoid of the same shape.

Task: stand in the default pose for 3 s (G1 time) and take a sideways shove on the pelvis at 1.0 s.
  * G1 run:     student_g1.npz, G1 model, 50 Hz control, 1 ms physics, shove 60 N for 0.10 s.
  * ported run: student_1ft_10kg.npz (port_policy.py), scaled model (scale_model.py), control at 50/sqrt(s) Hz,
                physics step x sqrt(s), shove scaled as a force (x ms) for 0.10 s x sqrt(s).
The two runs are compared at matching instants (t_port = sqrt(s) t_G1): joint angles directly, pelvis position divided by s.
Exact similarity predicts the same trajectory up to float rounding. The script also runs two deviations of the small robot:
  (a) its control loop at 50 Hz instead of 104 Hz;  (b) torque caps 30 % below the scaled G1 caps.

    G1_MJB=<g1_eval_model.mjb> python3 port_demo.py ../student_g1.npz ../student_1ft_10kg.npz
"""
import os, sys
import numpy as np, mujoco

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
from npz_policy import NpzPolicy
from scale_model import scaled_model

MJB = os.environ.get("G1_MJB", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "g1_eval_model.mjb"))
T_G1, PUSH_T, PUSH_DT, PUSH_N = 3.0, 1.0, 0.10, 60.0


def obs(m, d, pol, prev, torso, pelvis_q_slice=slice(7, 36)):
    x = np.zeros(349)
    x[0:29] = d.qpos[7:36]; x[29:58] = d.qvel[6:35]; x[58:61] = d.qvel[3:6]           # MuJoCo free-joint ang vel is in the body frame
    Rt = d.xmat[torso].reshape(3, 3); x[61:64] = Rt.T @ np.array([0, 0, -1.0])
    Rr = Rt.T                                                                         # reference torso: upright, facing +x (world identity)
    for b in range(4):
        o = 64 + 64 * b
        x[o:o + 6] = np.r_[Rr[:, 0], Rr[:, 2]]; x[o + 6:o + 35] = 0.0; x[o + 35:o + 64] = pol.offset   # stand still in the default pose
    x[320:349] = prev
    return x


def run(m, pol, s, ms, hz, cap_frac=1.0):
    rt = np.sqrt(s); m = scaled_model(m, s, ms) if s != 1.0 or ms != 1.0 else m
    if cap_frac != 1.0:
        m.actuator_forcerange[:29] *= cap_frac
    d = mujoco.MjData(m)
    d.qpos[:] = m.qpos0; d.qpos[7:36] = pol.offset; d.qpos[2] = 0.80 * s
    if m.nq > 36:
        d.qpos[36:39] = np.array([5.0, 5.0, 0.2]) * s                                  # park the scene's free object out of the way
    mujoco.mj_forward(m, d)
    torso, pel = m.body("torso_link").id, m.body("pelvis").id
    sub = max(1, int(round((1.0 / hz) / m.opt.timestep)))
    prev = pol.offset.copy(); k, K = 0, int(round(T_G1 / 0.001))                    # physics steps (1 ms on the G1, 1 ms x sqrt(s) here)
    k_on, k_off = int(round(PUSH_T / 0.001)), int(round((PUSH_T + PUSH_DT) / 0.001))
    log_t, log_q, log_p, log_tau = [], [], [], []
    while k < K:
        x = obs(m, d, pol, prev, torso)
        q_star = pol.targets(x)[0]; prev = q_star; d.ctrl[:29] = q_star
        for _ in range(sub):
            d.xfrc_applied[pel, :3] = [0, PUSH_N * ms if k_on <= k < k_off else 0.0, 0]
            mujoco.mj_step(m, d); k += 1
        log_t.append(k * 0.001); log_q.append(d.qpos[7:36].copy()); log_p.append(d.qpos[0:3] / s); log_tau.append(d.actuator_force[:29].copy())
    return np.array(log_t), np.array(log_q), np.array(log_p), np.array(log_tau)


def main():
    g1_npz, port_npz = sys.argv[1], sys.argv[2]
    g1, pt = NpzPolicy(g1_npz), NpzPolicy(port_npz)
    P = dict(np.load(port_npz)); H, M = float(P["port_height_m"]), float(P["port_mass_kg"])
    m = mujoco.MjModel.from_binary_path(MJB)
    pel = m.body("pelvis").id; M0 = float(sum(m.body_mass[b] for b in range(1, m.nbody) if m.body_rootid[b] == pel))
    s, ms = H / 1.32, M / M0
    print(f"G1 {M0:.3f} kg, 1.32 m  ->  port {M} kg, {H} m:  s = {s:.4f}, ms = {ms:.4f}, control {50 / np.sqrt(s):.1f} Hz")
    a = run(m, g1, 1.0, 1.0, 50.0)
    b = run(m, pt, s, ms, 50.0 / np.sqrt(s))
    n = min(len(a[0]), len(b[0]))
    dq = np.abs(a[1][:n] - b[1][:n]).max(1); dp = np.linalg.norm(a[2][:n] - b[2][:n], axis=1)
    print(f"\nexact port (control {50 / np.sqrt(s):.1f} Hz):  {n} matched control steps")
    for tt in (0.5, 1.0, 1.2, 1.5, 2.0, 3.0):
        k = min(int(round(tt / 0.02)) - 1, n - 1)
        print(f"  t_G1 {tt:.1f} s | G1 pelvis y {a[2][k, 1]:+.4f} m, z {a[2][k, 2]:.4f} m | port pelvis/s y {b[2][k, 1]:+.4f}, z {b[2][k, 2]:.4f}"
              f" | max joint diff {dq[k]:.2e} rad")
    tau_ratio = np.abs(b[3][:n]).max(0) / np.maximum(np.abs(a[3][:n]).max(0), 1e-9)
    print(f"  peak torque ratio port/G1 per joint: min {tau_ratio.min():.4f}  max {tau_ratio.max():.4f}  (predicted ms*s = {ms * s:.4f})")
    print(f"  G1 peak knee torque {np.abs(a[3][:n, 3]).max():.1f} Nm  ->  port {np.abs(b[3][:n, 3]).max():.2f} Nm")
    up = lambda r: "stands" if r[2][-1, 2] > 0.6 else "FELL"
    print(f"  outcome: G1 {up(a)}, port {up(b)}")
    for name, hz, cap in (("deviation (a): port control at 50 Hz", 50.0, 1.0), ("deviation (b): torque caps -30 %", 50 / np.sqrt(s), 0.7)):
        c = run(m, pt, s, ms, hz, cap); k = min(len(c[0]), n) - 1
        nn = min(len(c[0]), n); dqc = np.abs(a[1][:nn] - c[1][:nn]).max(1) if hz == 50 / np.sqrt(s) else None
        sway = np.abs(c[2][:, 1] - c[2][0, 1]).max()
        extra = f", max joint diff vs G1 {dqc.max():.3f} rad" if dqc is not None else ""
        print(f"  {name}: {up(c)}, peak sideways sway {sway:.4f} (G1 units, G1 itself {np.abs(a[2][:, 1] - a[2][0, 1]).max():.4f}){extra}")


if __name__ == "__main__":
    main()

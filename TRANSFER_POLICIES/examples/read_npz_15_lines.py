import sys, numpy as np                                   # usage: read_npz_15_lines.py student_g1.npz recorded.npz
P = np.load(sys.argv[1])                                  # 23 arrays, 1,178,546 numbers
silu = lambda v: v / (1 + np.exp(-v))
def act(x):                                               # x: 349 sensed numbers -> 29 raw actions, 16-number body state
    xn = np.clip((x - P["xm"]) / P["xs"], -8, 8)
    h = silu(P["enc_0_weight"] @ xn + P["enc_0_bias"])
    h = silu(P["enc_2_weight"] @ h + P["enc_2_bias"])
    z = P["z_mu_weight"] @ h + P["z_mu_bias"]
    h = np.concatenate([xn, z])
    for i in (0, 2, 4): h = silu(P[f"body_{i}_weight"] @ h + P[f"body_{i}_bias"])
    return (P["mean_weight"] @ h + P["mean_bias"]) * P["ys"] + P["ym"], z
x = np.load(sys.argv[2])["X"][0]                          # one recorded state
a, z = act(x); q_star = P["pd_action_offset"] + P["action_scale"] * a
tau = np.clip(P["kp"] * (q_star - x[:29]) - P["kd"] * x[29:58], -P["effort_limit"], P["effort_limit"])
print("q* (rad)", q_star.round(3), "\ntau (Nm)", tau.round(1), "\n|z| =", np.linalg.norm(z).round(2))

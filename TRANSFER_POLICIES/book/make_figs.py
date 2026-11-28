#!/usr/bin/env python3
"""Figures for 'Distilled Student Policy and Porting to New Robots'. Run from book/: python3 make_figs.py
Needs ../student_g1.npz and ../student_1ft_10kg.npz (export_npz.py, port_policy.py) and the G1 model (G1_MJB)."""
import os, sys, json
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__)); TP = os.path.join(HERE, ".."); sys.path.insert(0, TP); sys.path.insert(0, os.path.join(TP, "examples"))
os.makedirs(os.path.join(HERE, "fig"), exist_ok=True)
BLUE, BLUED, NAVY, BL, BLL, AMBER, GREEN, MUT = "#8b1a2b", "#6b0f1f", "#3a0a12", "#e8a5a5", "#f8e3e3", "#c8792a", "#1f9d5c", "#62627a"
GREY = "#b9b0b2"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#888", "axes.spines.top": False, "axes.spines.right": False})
MJB = os.environ.get("G1_MJB", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "g1_eval_model.mjb"))


def save(f, n):
    f.savefig(os.path.join(HERE, "fig", f"{n}.png"), dpi=200, bbox_inches="tight", facecolor="white"); plt.close(f)


def box(ax, x, y, w, h, t, fc=BLL, ec=BLUE, fs=9, bold=False, tc=NAVY):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1.3))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, color=tc, fontweight="bold" if bold else "normal")


def arrow(ax, x0, y0, x1, y1, c=BLUE):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=c, lw=1.5))


# 1. pipeline -----------------------------------------------------------------------------------------------------------------
f, ax = plt.subplots(figsize=(11, 2.9)); ax.set_xlim(0, 11); ax.set_ylim(0, 2.9); ax.axis("off")
steps = [("TEACHER\nNVIDIA G1 tracker\n6 x 1,024 network\nPPO in a data centre", AMBER, "#fdf1dc"),
         ("RECORD\n349 inputs -> 29 actions\n204,051 pairs\nnoise on the executed action", BLUE, BLL),
         ("TRAIN STUDENT\nMW bundle, 1.83 M params\n6,000 steps, 126 s\nlaptop GPU", BLUE, BLL),
         ("EXPORT .npz\n1.18 M numbers, 4.7 MB\nNumPy only\nmatch 7.7e-7", BLUE, BLL),
         ("PORT\ncalculated translator\nsame shape, any\nheight and mass", GREEN, "#e3f4ea")]
for i, (t, ec, fc) in enumerate(steps):
    box(ax, 0.1 + i * 2.2, 0.55, 1.95, 1.9, t, fc=fc, ec=ec, fs=8.6)
    if i:
        arrow(ax, i * 2.2 + 0.07, 1.5, i * 2.2 + 0.1, 1.5)
ax.text(1.07, 0.22, "costly, done once by NVIDIA", ha="center", fontsize=8, color=AMBER, style="italic")
ax.text(5.5, 0.22, "our distillation: minutes on a laptop", ha="center", fontsize=8, color=BLUE, style="italic")
ax.text(9.98, 0.22, "this book, part 2", ha="center", fontsize=8, color=GREEN, style="italic")
save(f, "pipeline")

# 2. observation layout ---------------------------------------------------------------------------------------------------------
f, ax = plt.subplots(figsize=(11, 1.9)); ax.set_xlim(0, 349); ax.set_ylim(0, 2.2); ax.axis("off")
segs = [(0, 29, "joint\nangles", BLUE), (29, 58, "joint\nvelocities", BLUED), (58, 61, "", AMBER), (61, 64, "", GREEN),
        (64, 128, "reference +20 ms", "#c25a6a"), (128, 192, "reference +40 ms", "#cf7482"), (192, 256, "reference +80 ms", "#dc8f9a"),
        (256, 320, "reference +160 ms", "#e8a5a5"), (320, 349, "previous\ntargets", NAVY)]
for a, b, t, c in segs:
    ax.add_patch(plt.Rectangle((a, 0.8), b - a, 1.0, fc=c, ec="white", lw=1.5))
    if t:
        ax.text((a + b) / 2, 1.3, t, ha="center", va="center", color="white", fontsize=8.2, fontweight="bold")
    ax.text(a, 0.62, str(a), ha="center", fontsize=7, color=MUT)
ax.text(349, 0.62, "349", ha="center", fontsize=7, color=MUT)
ax.annotate("gyro (3)", (59.5, 1.8), (40, 2.15), fontsize=7.5, color=AMBER, arrowprops=dict(arrowstyle="-", color=AMBER))
ax.annotate("gravity in torso (3)", (62.5, 1.8), (75, 2.15), fontsize=7.5, color=GREEN, arrowprops=dict(arrowstyle="-", color=GREEN))
ax.text(96, 0.25, "each reference block = 6 torso rotation + 29 reference velocities + 29 reference angles", ha="center", fontsize=7.8, color=NAVY)
save(f, "obs_layout")

# 3. network --------------------------------------------------------------------------------------------------------------------
f, ax = plt.subplots(figsize=(11, 3.0)); ax.set_xlim(0, 11); ax.set_ylim(0, 3.0); ax.axis("off")
box(ax, 0.05, 1.0, 1.2, 1.0, "349 inputs\nstandardise\nclip +-8", fs=8.3)
box(ax, 1.55, 1.75, 1.35, 0.9, "encoder\n349-512-512", fs=8.3)
box(ax, 3.2, 1.75, 1.25, 0.9, "z: 16 numbers\nbody state", fc="#fdf1dc", ec=AMBER, fs=8.3, bold=True)
box(ax, 4.85, 1.0, 2.0, 1.0, "action trunk\n[349 + 16]-512-512-512\nSiLU", fs=8.3)
box(ax, 7.2, 1.0, 1.25, 1.0, "mean head\n512 -> 29\nx ys + ym", fs=8.3)
box(ax, 8.8, 1.0, 2.1, 1.0, "q* = offset + scale x a\n29 joint targets (rad)", fc="#e3f4ea", ec=GREEN, fs=8.3, bold=True)
arrow(ax, 1.25, 1.75, 1.55, 2.1); arrow(ax, 2.9, 2.2, 3.2, 2.2); arrow(ax, 4.45, 2.0, 4.85, 1.7); arrow(ax, 1.25, 1.3, 4.85, 1.3)
arrow(ax, 6.85, 1.5, 7.2, 1.5); arrow(ax, 8.45, 1.5, 8.8, 1.5)
ax.text(5.5, 0.45, "kept in the .npz: 1,178,546 numbers (18 network arrays + 5 deployment constants)", ha="center", fontsize=8.5, color=NAVY)
ax.text(5.5, 0.12, "left out (training / monitoring only): dynamics head, observation decoder, variance head, last-layer Laplace factor = 920,374 numbers",
        ha="center", fontsize=7.8, color=MUT)
save(f, "network")

# 4. joint tree (front view of the G1 in its default pose) ---------------------------------------------------------------------
import mujoco
from npz_policy import JOINTS, NpzPolicy
m = mujoco.MjModel.from_binary_path(MJB); d = mujoco.MjData(m)
pol = NpzPolicy(os.path.join(TP, "student_g1.npz"))
d.qpos[:] = m.qpos0; d.qpos[7:36] = pol.offset; d.qpos[2] = 0.8; mujoco.mj_kinematics(m, d)
f, ax = plt.subplots(figsize=(7.5, 7.6)); ax.set_aspect("equal"); ax.axis("off")
pel = m.body("pelvis").id
for b in range(1, m.nbody):
    if m.body_rootid[b] != pel or b == pel:
        continue
    p = m.body_parentid[b]
    ax.plot([d.xpos[p, 1], d.xpos[b, 1]], [d.xpos[p, 2], d.xpos[b, 2]], color=GREY, lw=5, solid_capstyle="round", zorder=1)
col = {"hip": BLUE, "kne": BLUE, "ank": BLUE, "wai": AMBER, "sho": GREEN, "elb": GREEN, "wri": GREEN}
placed = {}
for j in range(1, 30):
    a = d.xanchor[j]; c = col[JOINTS[j - 1].split("_")[1][:3] if JOINTS[j - 1].startswith(("left", "right")) else "wai"]
    ax.scatter([a[1]], [a[2]], s=46, color=c, zorder=3, edgecolor="white")
    key = (round(a[1], 2), round(a[2], 2)); k = placed.get(key, 0); placed[key] = k + 1
    side = 1 if a[1] >= 0 else -1
    ax.text(a[1] + side * (0.035 + 0.07 * k), a[2] + 0.012, str(j - 1), fontsize=8.2, color=c, ha="center", fontweight="bold")
ax.text(0.0, 1.32, "front view, default pose (the robot's left is on the right)", ha="center", fontsize=8.5, color=MUT)
for t, c, y in (("legs 0-11", BLUE, 0.10), ("waist 12-14", AMBER, 0.05), ("arms 15-28", GREEN, 0.0)):
    ax.text(-0.42, y, t, color=c, fontsize=9.5, fontweight="bold")
save(f, "joint_tree")

# 5. action -> target -> torque, knee and wrist ---------------------------------------------------------------------------------
f, ax = plt.subplots(1, 2, figsize=(10.5, 3.3))
a = np.linspace(-1, 1, 50)
for j, c, n in ((3, BLUE, "left knee (3)"), (18, GREEN, "left elbow (18)"), (20, AMBER, "left wrist pitch (20)")):
    ax[0].plot(a, pol.offset[j] + pol.scale[j] * a, color=c, lw=2, label=f"{n}: {pol.offset[j]:+.3f} + {pol.scale[j]:.3f} a")
ax[0].set_xlabel("raw action a (unitless)"); ax[0].set_ylabel("target angle q* (rad)"); ax[0].legend(fontsize=7.5, frameon=False)
ax[0].set_title("Step 1: action -> target angle", color=NAVY, fontsize=10.5, fontweight="bold")
P = pol.P; e = np.linspace(-0.3, 0.3, 50)
for j, c, n in ((3, BLUE, "knee"), (18, GREEN, "elbow"), (20, AMBER, "wrist pitch")):
    ax[1].plot(e, np.clip(P["kp"][j] * e, -P["effort_limit"][j], P["effort_limit"][j]), color=c, lw=2, label=f"{n}: kp {P['kp'][j]:.1f}, cap {P['effort_limit'][j]:.0f} Nm")
ax[1].set_xlabel("q* - q (rad), joint at rest"); ax[1].set_ylabel("motor torque (Nm)"); ax[1].legend(fontsize=7.5, frameon=False)
ax[1].set_title("Step 2: target -> torque (PD, 1 kHz)", color=NAVY, fontsize=10.5, fontweight="bold")
save(f, "action_map")

# 6. scaling factors vs height for a 10 kg and a geometric-mass robot --------------------------------------------------------------
from port_policy import factors
H = np.linspace(0.25, 1.32, 100)
f, ax = plt.subplots(1, 2, figsize=(10.5, 3.3))
for M, c, ls in ((10, BLUE, "-"), (None, AMBER, "--")):
    tq = [factors(h, M if M else 33.344 * (h / 1.32) ** 3)["torque"] * 139 for h in H]
    ax[0].plot(H, tq, color=c, ls=ls, lw=2, label="10 kg at any height" if M else "G1 density (mass ~ height^3)")
ax[0].set_xlabel("robot height (m)"); ax[0].set_ylabel("knee torque cap (Nm)"); ax[0].legend(fontsize=8, frameon=False)
ax[0].scatter([0.305], [factors(0.305, 10)["torque"] * 139], color=BLUE, zorder=3); ax[0].annotate("1 ft, 10 kg: 9.6 Nm", (0.305, 9.6), (0.45, 25), fontsize=8, color=BLUE, arrowprops=dict(arrowstyle="-", color=BLUE))
ax[0].set_title("Torque scales with mass x height", color=NAVY, fontsize=10.5, fontweight="bold")
ax[1].plot(H, [factors(h, 10)["control_hz"] for h in H], color=GREEN, lw=2)
ax[1].scatter([0.305, 0.65, 1.32], [factors(h, 10)["control_hz"] for h in (0.305, 0.65, 1.32)], color=GREEN, zorder=3)
for h in (0.305, 0.65, 1.32):
    ax[1].annotate(f"{h} m: {factors(h, 10)['control_hz']:.0f} Hz", (h, factors(h, 10)["control_hz"]), (h + 0.06, factors(h, 10)["control_hz"] + 6), fontsize=8, color=GREEN)
ax[1].set_xlabel("robot height (m)"); ax[1].set_ylabel("control loop for exact port (Hz)")
ax[1].set_title("Loop rate scales with 1 / sqrt(height)", color=NAVY, fontsize=10.5, fontweight="bold")
save(f, "scaling")

# 7. port demo traces -------------------------------------------------------------------------------------------------------------
import port_demo
pt = NpzPolicy(os.path.join(TP, "student_1ft_10kg.npz"))
s, ms = 0.305 / 1.32, 10.0 / 33.344
A = port_demo.run(m, pol, 1.0, 1.0, 50.0)
B = port_demo.run(m, pt, s, ms, 50 / np.sqrt(s))
C = port_demo.run(m, pt, s, ms, 50.0)
n = min(len(A[0]), len(B[0]))
np.savez(os.path.join(HERE, "fig", "port_demo_traces.npz"), tA=A[0], pA=A[2], qA=A[1], tB=B[0], pB=B[2], qB=B[1], tC=C[0], pC=C[2])
f, ax = plt.subplots(1, 2, figsize=(10.5, 3.3))
ax[0].plot(A[0], A[2][:, 1] * 100, color=BLUE, lw=3.5, alpha=0.45, label="G1, 1.32 m, 33 kg, 50 Hz")
ax[0].plot(B[0], B[2][:, 1] * 100, color=NAVY, lw=1.2, ls="--", label="1 ft, 10 kg, 104 Hz (pelvis / s)")
ax[0].plot(C[0], C[2][:, 1] * 100, color=AMBER, lw=1.2, label="1 ft at 50 Hz (deviation)")
ax[0].axvspan(1.0, 1.1, color=BLL); ax[0].text(0.8, 2.6, "shove", ha="center", fontsize=8, color=BLUE)
ax[0].set_xlabel("time in G1 seconds"); ax[0].set_ylabel("pelvis sideways (cm, G1 units)"); ax[0].legend(fontsize=7.5, frameon=False, loc="lower right")
ax[0].set_title("Same student, two robots, one trajectory", color=NAVY, fontsize=10.5, fontweight="bold")
dq = np.abs(A[1][:n] - B[1][:n]).max(1)
ax[1].semilogy(A[0][:n], np.maximum(dq, 1e-13), color=BLUE, lw=1.5)
ax[1].axvspan(1.0, 1.1, color=BLL); ax[1].set_ylim(1e-12, 1e-2)
ax[1].set_xlabel("time in G1 seconds"); ax[1].set_ylabel("largest joint-angle gap (rad)")
ax[1].set_title("Gap stays at float rounding (< 1e-6 rad)", color=NAVY, fontsize=10.5, fontweight="bold")
save(f, "port_demo")

# 8. distillation error, trained vs held-out ------------------------------------------------------------------------------------
DP = os.environ.get("DATA_PM", os.path.expanduser("~/data_pm"))
errs = {}
for nme in ("high5", "jumpjack", "dance"):
    D = np.load(os.path.join(DP, f"{nme}_s0.npz")); cl = D["sigma"] == 0; X, Aa = D["X"][cl], D["A"][cl]
    S = np.concatenate([pol.raw_action(X[i:i + 4096])[0] for i in range(0, len(X), 4096)])
    errs[nme] = np.degrees(np.abs((S - Aa) * pol.scale).mean(0))
json.dump({k: v.tolist() for k, v in errs.items()}, open(os.path.join(HERE, "fig", "distill_err.json"), "w"))
f, ax = plt.subplots(figsize=(11, 3.2)); x = np.arange(29); w = 0.28
for i, (nme, c, lab) in enumerate((("high5", BLUE, "high-five (trained)"), ("jumpjack", BLUED, "jumping jacks (trained)"), ("dance", AMBER, "dance (held out)"))):
    ax.bar(x + (i - 1) * w, errs[nme], w, color=c, label=f"{lab}: mean {errs[nme].mean():.2f} deg")
ax.set_xticks(x); ax.set_xticklabels([str(i) for i in range(29)], fontsize=7.5); ax.set_xlabel("joint index (see chapter 5)")
ax.set_ylabel("student - teacher target (deg)"); ax.legend(fontsize=8, frameon=False)
ax.set_title("How closely the student copies the teacher, per joint", color=NAVY, fontsize=10.5, fontweight="bold")
save(f, "distill_err")

# 9. results -------------------------------------------------------------------------------------------------------------------
f, ax = plt.subplots(figsize=(10.5, 3.2))
rows = [("Student alone, 50 Hz\n(original runs)", 40, BLUE), ("FBW version A", 47, BLUED), ("FBW envelope D", 58, GREEN),
        ("Student alone, 50 Hz\n(hold harness)", 38, GREY), ("Student alone, 35 Hz\n(hold harness)", 46, AMBER)]
for i, (t, v, c) in enumerate(rows):
    ax.barh(i, v, color=c); ax.text(v + 0.6, i, f"{v}/58", va="center", fontsize=9, color=NAVY, fontweight="bold")
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows], fontsize=8.3); ax.invert_yaxis(); ax.set_xlim(0, 64)
ax.set_xlabel("tests passed of 58 (ProtoMotions evaluator, MuJoCo, CPU)")
save(f, "results")
print("figures ->", os.path.join(HERE, "fig"))

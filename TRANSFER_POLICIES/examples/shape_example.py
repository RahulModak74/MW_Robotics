#!/usr/bin/env python3
"""shape_example.py - the shape check on three robots: the ideal 1 ft / 10 kg copy, a copy with heavy motors in the shins and
forearms (a realistic build), and a copy with the wrist pitch/yaw joints removed (a different shape).

    G1_MJB=<g1_eval_model.mjb> python3 shape_example.py
"""
import os, sys, copy
import numpy as np, mujoco
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
import shape
from scale_model import scaled_model

MJB = os.environ.get("G1_MJB", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "g1_eval_model.mjb"))
H, M = 0.305, 10.0
g1 = mujoco.MjModel.from_binary_path(MJB)
ref = shape.load_g1_signature()
s, ms = H / 1.32, M / ref["mass"]
ideal = scaled_model(g1, s, ms)
print("1) ideal 1 ft / 10 kg copy:"); print(shape.format_report(shape.compare(shape.signature(ideal, H), ref)))

real = copy.deepcopy(ideal)
for n in ("left_knee_link", "right_knee_link", "left_elbow_link", "right_elbow_link"):
    b = real.body(n).id; real.body_mass[b] *= 1.6                               # motors placed at the joints below
for n in ("torso_link",):
    b = real.body(n).id; real.body_mass[b] *= 0.85
print("\n2) realistic build (shin and forearm links +60 % mass, torso -15 %):")
print(shape.format_report(shape.compare(shape.signature(real, H), ref)))

sig = shape.signature(ideal, H)
for j in ("left_wrist_pitch_joint", "left_wrist_yaw_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint"):
    sig["joints"].pop(j)
print("\n3) 25-joint robot (no wrist pitch/yaw):"); print(shape.format_report(shape.compare(sig, ref)))

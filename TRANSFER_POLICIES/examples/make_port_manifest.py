#!/usr/bin/env python3
"""make_port_manifest.py - the porting manifest: everything a new robot, or a new simulator such as NVIDIA IsaacLab, must match, per joint, in the policy's action order.
    python3 examples/make_port_manifest.py student_g1.npz g1_shape.json port_manifest_g1.json
Sign rule: a positive action turns the joint positively about its axis by the right-hand rule, in the parent link's frame.
Calibrate a new robot so its encoder reads 0 at the G1 zero pose and increases in that same direction."""
import sys, json, os
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from npz_policy import JOINTS
P, S = np.load(sys.argv[1]), json.load(open(sys.argv[2]))
rows = []
for j, n in enumerate(JOINTS):
    s = S["joints"][n + "_joint"]
    rows.append({"index": j, "joint": n, "parent": s["parent"], "axis_in_parent": s["axis"],
                 "positive_direction": "right-hand rule about axis_in_parent",
                 "limit_rad": s["range"], "standing_offset_rad": round(float(P["pd_action_offset"][j]), 4),
                 "action_scale_rad": round(float(P["action_scale"][j]), 4), "kp_Nm_per_rad": round(float(P["kp"][j]), 3),
                 "kd_Nms_per_rad": round(float(P["kd"][j]), 4), "torque_limit_Nm": round(float(P["effort_limit"][j]), 2),
                 "mass_fraction": round(s["mass_frac"], 5)})
sims = {"mujoco": {"physics_hz": 1000, "decimation": 20, "asset": "mjcf/g1_holo_compat.xml"},
        "isaaclab": {"physics_hz": 200, "decimation": 4, "asset": "the same MJCF, converted to USD by ProtoMotions",
                     "joint_order": "IsaacLab orders DOFs its own way: map by joint NAME to the 'index' above, never by position",
                     "quaternion": "xyzw (IsaacLab 3, same as ProtoMotions)", "pd": "built-in implicit PD with the kp, kd, torque limits above",
                     "run": "ProtoMotions evaluator with --simulator isaaclab"}}
json.dump({"robot": "Unitree G1 (29 actions)", "control_hz": 50, "observation": 349, "actions": 29,
           "simulators": sims, "joints": rows}, open(sys.argv[3], "w"), indent=1)
print(f"{sys.argv[3]}: {len(rows)} joints")

#!/usr/bin/env python3
"""npz_policy.py - the distilled G1 student as plain NumPy (no PyTorch at run time).

The whole policy, every control step:
    xn = clip((x - xm) / xs, -8, 8)                       349 inputs, standardised
    h  = silu(W_enc0 xn + b);  h = silu(W_enc2 h + b)     encoder
    z  = W_zmu h + b                                      16-number body state (the MW manifold point)
    h  = silu(W_body0 [xn, z] + b) ... 3 layers           action trunk
    a  = (W_mean h + b) * ys + ym                         29 raw actions (unitless, mostly -1..1)
    q* = pd_action_offset + action_scale * a              29 joint target angles (rad)
The joint motors then apply tau = kp (q* - q) - kd qdot, capped at the effort limit (1 kHz on the G1).

Observation layout (349 numbers) - see LAYOUT below. Action order = JOINTS below.
"""
import numpy as np

JOINTS = ["left_hip_pitch", "left_hip_roll", "left_hip_yaw", "left_knee", "left_ankle_pitch", "left_ankle_roll",
          "right_hip_pitch", "right_hip_roll", "right_hip_yaw", "right_knee", "right_ankle_pitch", "right_ankle_roll",
          "waist_yaw", "waist_roll", "waist_pitch",
          "left_shoulder_pitch", "left_shoulder_roll", "left_shoulder_yaw", "left_elbow",
          "left_wrist_roll", "left_wrist_pitch", "left_wrist_yaw",
          "right_shoulder_pitch", "right_shoulder_roll", "right_shoulder_yaw", "right_elbow",
          "right_wrist_roll", "right_wrist_pitch", "right_wrist_yaw"]

LAYOUT = {                                   # name: (start, stop, unit)
    "dof_pos":          (0, 29, "rad"),
    "dof_vel":          (29, 58, "rad/s"),
    "pelvis_ang_vel":   (58, 61, "rad/s, pelvis frame (IMU gyro)"),
    "gravity_in_torso": (61, 64, "unit vector, torso frame"),
    # 4 future reference blocks at +20, +40, +80, +160 ms; each 64 = 6 rot (tan-norm, relative to own torso) + 29 ref vel + 29 ref pos
    "ref_block_1":      (64, 128, "+20 ms"),
    "ref_block_2":      (128, 192, "+40 ms"),
    "ref_block_3":      (192, 256, "+80 ms"),
    "ref_block_4":      (256, 320, "+160 ms"),
    "prev_targets":     (320, 349, "rad, last step's q*"),
}
VEL_SLICES = [slice(29, 58), slice(58, 61)] + [slice(64 + 64 * b + 6, 64 + 64 * b + 35) for b in range(4)]


def silu(v):
    return v / (1.0 + np.exp(-v))


class NpzPolicy:
    def __init__(self, path):
        P = dict(np.load(path))
        self.P = P
        self.offset, self.scale = P["pd_action_offset"].astype(np.float64), P["action_scale"].astype(np.float64)
        # porting header (absent = the G1 itself): velocity inputs are multiplied by vel_in_scale before the network
        self.vel_in_scale = float(P["vel_in_scale"]) if "vel_in_scale" in P else 1.0

    def raw_action(self, x):
        P = self.P
        x = np.atleast_2d(np.asarray(x, np.float64)).copy()
        if self.vel_in_scale != 1.0:
            for s in VEL_SLICES:
                x[:, s] *= self.vel_in_scale
        xn = np.clip((x - P["xm"]) / P["xs"], -8, 8)
        h = silu(xn @ P["enc_0_weight"].T + P["enc_0_bias"])
        h = silu(h @ P["enc_2_weight"].T + P["enc_2_bias"])
        z = h @ P["z_mu_weight"].T + P["z_mu_bias"]
        h = np.concatenate([xn, z], -1)
        for i in (0, 2, 4):
            h = silu(h @ P[f"body_{i}_weight"].T + P[f"body_{i}_bias"])
        a = (h @ P["mean_weight"].T + P["mean_bias"]) * P["ys"] + P["ym"]
        return a, z

    def targets(self, x):
        """29 joint target angles (rad) for one observation (or a batch)."""
        a, _ = self.raw_action(x)
        return self.offset + self.scale * a

    def pd_torque(self, q_target, q, qd):
        P = self.P
        tau = P["kp"] * (q_target - q) - P["kd"] * qd
        return np.clip(tau, -P["effort_limit"], P["effort_limit"])

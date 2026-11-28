#!/usr/bin/env python3
"""port_policy.py - the calculated translator: port the distilled G1 student to a new humanoid of the SAME SHAPE.

    python3 port_policy.py student_g1.npz --height 0.305 --mass 10 --out student_1ft_10kg.npz [--check-model new_robot.xml]

Same shape (defined in shape.py): the G1's 29 hinge joints in the same tree, same axes and limits, every length a fixed fraction
of the height, every link mass a fixed fraction of the total. Then with
    s  = height / 1.32 m (G1)         length scale
    ms = mass / 33.344 kg (G1)        mass scale (independent of s: density does not matter)
    time scale sqrt(s)                (gravity is the same on both robots)
the equations of motion of the new robot are the G1's, re-measured in other units, and the G1 student runs on it exactly if:
    inputs   joint velocities, gyro and reference velocities  x sqrt(s)  (into G1 units); angles, gravity, rotations unchanged
    outputs  joint target angles unchanged (q* = offset + scale * a)
    motors   kp x ms s,  kd x ms s sqrt(s),  torque limit x ms s,  rotor inertia x ms s^2,  joint friction x ms s
    timing   control period and physics step x sqrt(s)  (50 Hz -> 50 / sqrt(s) Hz);  reference motion played 1/sqrt(s) faster
The network weights are not touched. The output npz is the input npz with the ported constants and a porting header.
"""
import os, sys, json, argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from npz_policy import JOINTS

G1_HEIGHT, G1_MASS, G1_HZ = 1.32, 33.344, 50.0          # Unitree G1 standing height (m); mass of the evaluator model (kg); control rate


def factors(height, mass):
    s, ms = height / G1_HEIGHT, mass / G1_MASS
    rt = np.sqrt(s)
    return dict(s=s, ms=ms, sqrt_s=rt, torque=ms * s, kp=ms * s, kd=ms * s * rt, armature=ms * s * s, friction=ms * s,
                time=rt, control_hz=G1_HZ / rt, speed=1 / rt, force=ms, power=ms * s / rt)


def port(src, height, mass, out):
    P = dict(np.load(src))
    f = factors(height, mass)
    for k in ("kp", "effort_limit"):
        P[k] = (P[k] * f["torque"]).astype(np.float32)
    P["kd"] = (P["kd"] * f["kd"]).astype(np.float32)
    # pd_action_offset and action_scale are angles: unchanged (action_scale = effort/kp keeps its meaning: a = 1 -> full torque)
    P["vel_in_scale"] = np.float32(f["sqrt_s"])
    P["control_hz"] = np.float32(f["control_hz"])
    P["port_height_m"], P["port_mass_kg"] = np.float32(height), np.float32(mass)
    np.savez(out, **P)
    return P, f


def spec_sheet(P, f, g1_peak_speed=None):
    lines = [f"length scale s = {f['s']:.4f}   mass scale = {f['ms']:.4f}   torque scale = {f['torque']:.4f}   time scale = {f['time']:.4f}",
             f"control loop: {f['control_hz']:.1f} Hz (G1: 50 Hz)   motion plays {f['speed']:.2f}x faster   physics step {f['time']:.3f} ms (G1: 1 ms)",
             "", f"{'joint':22s} {'kp Nm/rad':>10s} {'kd Nm s/rad':>12s} {'torque cap Nm':>14s}" + ("  peak speed rad/s" if g1_peak_speed is not None else "")]
    for j, n in enumerate(JOINTS):
        row = f"{n:22s} {P['kp'][j]:10.3f} {P['kd'][j]:12.4f} {P['effort_limit'][j]:14.3f}"
        if g1_peak_speed is not None:
            row += f"  {g1_peak_speed[j] * f['speed']:10.1f}"
        lines.append(row)
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz"); ap.add_argument("--height", type=float, required=True); ap.add_argument("--mass", type=float, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--peak-speeds", help="json list of 29 G1 peak joint speeds (rad/s) to scale into the motor sheet")
    ap.add_argument("--check-model", help="MJCF/.mjb of the new robot: check it has the G1 shape (shape.py)")
    a = ap.parse_args()
    P, f = port(a.npz, a.height, a.mass, a.out)
    pk = np.array(json.load(open(a.peak_speeds))) if a.peak_speeds else None
    print(spec_sheet(P, f, pk))
    print(f"\nported policy -> {a.out}  (network weights unchanged; vel_in_scale {f['sqrt_s']:.4f})")
    if a.check_model:
        import shape
        rep = shape.compare(shape.signature_from_path(a.check_model), shape.load_g1_signature())
        print(shape.format_report(rep))


if __name__ == "__main__":
    main()

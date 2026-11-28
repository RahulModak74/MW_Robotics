#!/usr/bin/env python3
"""robot_model.py - parametric model of the indigenous humanoid: the G1 layout (29 joints) scaled by s, total mass M.

Geometry (body/joint/geom/site positions, geom sizes) x s; masses x M/M_G1; inertias x (M/M_G1) s^2. Joint ranges unchanged.
Armature (motor rotor inertia through the gearbox) is a motor property: x arm_scale (placeholder until motors are chosen).
    python3 robot_model.py [s] [M] [out.xml]     -> writes the MJCF and prints the mass / height summary
"""
import os, sys
import numpy as np, mujoco
G1_XML = os.path.join(os.environ.get("PM_ROOT", os.path.expanduser("~/ProtoMotions")), "protomotions/data/assets/mjcf/g1_holo_compat.xml")


def build_spec(s=0.5, M=3.5, arm_scale=None):
    sp = mujoco.MjSpec.from_file(G1_XML)
    for g in list(sp.geoms):
        if g.type == mujoco.mjtGeom.mjGEOM_MESH: sp.delete(g)
    for m_ in list(sp.meshes): sp.delete(m_)
    f = sp.worldbody.add_geom(); f.name = "floor"; f.type = mujoco.mjtGeom.mjGEOM_PLANE; f.size = [10, 10, .1]   # contact pairs name it
    m0 = sp.compile(); M0 = float(m0.body_mass.sum()); ms = M / M0
    if arm_scale is None: arm_scale = ms * s * s                         # same rotor-to-link inertia ratio as the G1 (placeholder)
    for b in sp.bodies:
        if b.name == "world": continue
        b.pos = np.array(b.pos) * s; b.ipos = np.array(b.ipos) * s
        b.mass = b.mass * ms; b.inertia = np.array(b.inertia) * ms * s * s
        if np.any(np.array(b.fullinertia) != 0): b.fullinertia = np.array(b.fullinertia) * ms * s * s
    for g in sp.geoms:
        if g.name == "floor": continue
        g.pos = np.array(g.pos) * s; g.size = np.array(g.size) * s
        if not np.isnan(np.array(g.fromto)).any() and np.any(np.array(g.fromto) != 0): g.fromto = np.array(g.fromto) * s
    for st in sp.sites: st.pos = np.array(st.pos) * s; st.size = np.array(st.size) * s
    for j in sp.joints:
        j.pos = np.array(j.pos) * s; j.armature = j.armature * arm_scale
        j.frictionloss = j.frictionloss * ms * s                          # Coulomb friction scales with the loads
    return sp, dict(s=s, M=M, M0=M0, ms=ms, arm_scale=arm_scale)


def build(s=0.5, M=3.5, arm_scale=None):
    sp, info = build_spec(s, M, arm_scale); return sp.compile(), info


if __name__ == "__main__":
    s = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5; M = float(sys.argv[2]) if len(sys.argv) > 2 else 3.5
    sp, info = build_spec(s, M); m = sp.compile(); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    zs = [d.geom_xpos[i][2] for i in range(m.ngeom)]
    print(f"scale {s}, mass {m.body_mass.sum():.2f} kg (G1 {info['M0']:.2f}), mass factor {info['ms']:.4f}, armature factor {info['arm_scale']:.5f}")
    print(f"standing height approx {d.xpos[m.body('torso_link').id][2] - min(zs) + 0.3 * s:.2f} m (head est.)")
    if len(sys.argv) > 3: open(sys.argv[3], "w").write(sp.to_xml()); print("wrote", sys.argv[3])

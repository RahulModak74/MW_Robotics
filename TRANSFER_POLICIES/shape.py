#!/usr/bin/env python3
"""shape.py - what "the same shape as the G1" means, as numbers, and a checker for a new robot model.

A robot has the G1 shape when, after dividing every length by its height and every mass by its total mass, it matches the G1:
  1. topology   the same 29 hinge joints (names below), in the same parent -> child tree, pelvis as the floating root;
  2. axes       each joint turns about the same local axis (pitch = y, roll = x, yaw = z);
  3. limits     the same joint ranges in radians (angles do not scale);
  4. lengths    every joint position relative to its parent body, divided by the height (G1: 1.32 m);
  5. masses     every link mass divided by the total mass (G1: 33.344 kg);
  6. inertias   every principal inertia divided by (link mass x height^2);
  7. motors     rotor inertia, joint friction and PD gains scale as in port_policy.py (checked there, not here).
Tolerance: within TOL (default 5 %) the translation is treated as exact; above it, the item is a DEVIATION to test (book, ch. 7).

    python3 shape.py --dump g1_eval_model.mjb        # write g1_shape.json (the reference signature) from the G1 model
    python3 shape.py new_robot.xml                    # compare a new robot with the G1 signature
"""
import os, sys, json, argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REF = os.path.join(HERE, "g1_shape.json")
G1_HEIGHT = 1.32
TOL = 0.05


def _load(path):
    import mujoco
    return mujoco.MjModel.from_binary_path(path) if path.endswith(".mjb") else mujoco.MjModel.from_xml_path(path)


def signature(m, height=None):
    import mujoco
    pel = m.body("pelvis").id
    robot = [b for b in range(m.nbody) if b != 0 and m.body_rootid[b] == pel]
    M = float(sum(m.body_mass[b] for b in robot))
    H = height or G1_HEIGHT
    joints = {}
    for j in range(m.njnt):
        if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE or m.body_rootid[m.jnt_bodyid[j]] != pel:
            continue
        b = int(m.jnt_bodyid[j])
        joints[m.joint(j).name] = dict(
            parent=m.body(int(m.body_parentid[b])).name, child=m.body(b).name,
            axis=[float(v) for v in m.jnt_axis[j]], range=[float(v) for v in m.jnt_range[j]],
            pos_over_h=[float(v) / H for v in m.body_pos[b]],
            mass_frac=float(m.body_mass[b]) / M,
            inertia_over_mh2=[float(v) / (max(m.body_mass[b], 1e-9) * H * H) for v in m.body_inertia[b]])
    return dict(height=H, mass=M, pelvis_mass_frac=float(m.body_mass[pel]) / M, joints=joints)


def signature_from_path(path, height=None):
    return signature(_load(path), height)


def load_g1_signature():
    return json.load(open(REF))


def compare(new, ref, tol=TOL):
    rep = dict(missing=[], extra=[], topology=[], axis=[], limits=[], lengths=[], masses=[], inertias=[])
    rep["missing"] = [j for j in ref["joints"] if j not in new["joints"]]
    rep["extra"] = [j for j in new["joints"] if j not in ref["joints"]]
    for j, r in ref["joints"].items():
        n = new["joints"].get(j)
        if n is None:
            continue
        if (n["parent"], n["child"]) != (r["parent"], r["child"]):
            rep["topology"].append(f"{j}: {n['parent']}->{n['child']} vs {r['parent']}->{r['child']}")
        if not np.allclose(n["axis"], r["axis"], atol=1e-3):
            rep["axis"].append(f"{j}: {n['axis']} vs {r['axis']}")
        if not np.allclose(n["range"], r["range"], atol=0.02):
            rep["limits"].append(f"{j}: {np.round(n['range'], 3).tolist()} vs {np.round(r['range'], 3).tolist()}")
        dl = np.linalg.norm(np.subtract(n["pos_over_h"], r["pos_over_h"])) / max(np.linalg.norm(r["pos_over_h"]), 1e-3)
        if dl > tol:
            rep["lengths"].append(f"{j}: {100 * dl:.0f} % off")
        dm = abs(n["mass_frac"] - r["mass_frac"]) / max(r["mass_frac"], 1e-4)
        if dm > tol:
            rep["masses"].append(f"{j} link: {100 * n['mass_frac']:.2f} % of mass vs {100 * r['mass_frac']:.2f} %")
        di = np.max(np.abs(np.subtract(n["inertia_over_mh2"], r["inertia_over_mh2"])) / np.maximum(np.abs(r["inertia_over_mh2"]), 1e-9))
        if di > 4 * tol:
            rep["inertias"].append(f"{j} link: {100 * di:.0f} % off")
    exact = not any(rep[k] for k in ("missing", "extra", "topology", "axis"))
    rep["verdict"] = ("SAME SHAPE: translation exact" if exact and not any(rep[k] for k in ("limits", "lengths", "masses", "inertias"))
                      else "SAME TOPOLOGY: translation runs, listed items are deviations to test" if exact
                      else "DIFFERENT SHAPE: translation does not apply (retarget + re-distil)")
    return rep


def format_report(rep):
    out = [f"shape check: {rep['verdict']}"]
    for k in ("missing", "extra", "topology", "axis", "limits", "lengths", "masses", "inertias"):
        if rep[k]:
            out.append(f"  {k} ({len(rep[k])}): " + "; ".join(rep[k][:6]) + (" ..." if len(rep[k]) > 6 else ""))
    return "\n".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model"); ap.add_argument("--dump", action="store_true"); ap.add_argument("--height", type=float)
    a = ap.parse_args()
    sig = signature_from_path(a.model, a.height)
    if a.dump:
        json.dump(sig, open(REF, "w"), indent=1)
        print(f"G1 signature -> {REF}: {len(sig['joints'])} hinge joints, mass {sig['mass']:.3f} kg")
    else:
        print(format_report(compare(sig, load_g1_signature())))

#!/usr/bin/env python3
"""render_indigenous_video.py - MP4 of the half-size indigenous robot (0.65 m, wood links, a motor at every joint) running the MW
student converted from the Unitree G1 by dynamic similarity: student alone (left) vs student + MW fly-by-wire 2 (right).

Input (video_jobs.sh): results/video/<motion>_{alone,fbw2}_qpos.npz, one frame per decision of the G1-equivalent run at 35.7 Hz.
Under dynamic similarity the small robot does the SAME joint angles with lengths x s and time x sqrt(s): one decision = 28 ms of
G1 time = 20 ms on the small robot, so the frames play at 50 fps = real time for the 0.65 m robot. Visual model only (no physics here).

    python3 render_indigenous_video.py out.mp4 [motions...]
"""
import os, sys, json
import numpy as np, mujoco, imageio
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
PM = os.environ.get("PM_ROOT", os.path.expanduser("~/ProtoMotions"))           # NVIDIA ProtoMotions clone (see ../../env.sh)
XML = os.path.join(PM, "protomotions/data/assets/mjcf/g1_holo_compat.xml")
MESHES = os.path.join(PM, "protomotions/data/assets/mesh/G1")
S = 0.5; W, H, FPS = 640, 720, 50
DIR = os.environ.get("VIDEO_DIR", os.path.join(HERE, "..", "results", "video"))
WOOD = ([0.74, 0.55, 0.34, 1], [0.62, 0.44, 0.26, 1]); MOTOR = [0.16, 0.17, 0.19, 1]
F = lambda n: ImageFont.load_default(size=n)


def model(s=S):
    sp = mujoco.MjSpec.from_file(XML); sp.meshdir = MESHES
    sp.visual.global_.offwidth, sp.visual.global_.offheight = 2 * W, H
    for me in sp.meshes: me.scale = [x * s for x in me.scale]
    depth = {}
    for b in sp.bodies:
        if b.name == "world": continue
        b.pos = [x * s for x in b.pos]
        p = b.parent; depth[b.name] = 0 if p is None or p.name == "world" else depth.get(p.name, 0) + 1
    for g in sp.geoms:
        g.pos = [x * s for x in g.pos]
        if g.type != mujoco.mjtGeom.mjGEOM_MESH: g.size = [x * s for x in g.size]
        ft = np.array(g.fromto, float)
        if np.all(np.isfinite(ft)): g.fromto = ft * s
        b = g.parent; g.rgba = WOOD[depth.get(b.name, 0) % 2] if b is not None else WOOD[0]
        g.material = ""
        if g.name in ("torso_link_visual", "logo_link_visual"): g.rgba = [0, 0, 0, 0]                 # plain wood torso: no maker's mesh/logo on our robot
        if g.name.startswith("torso_collision"): g.group = 1; g.rgba = WOOD[1]
    for st in sp.sites: st.pos = [x * s for x in st.pos]
    for j in sp.joints:
        j.pos = [x * s for x in j.pos]
        if j.type == mujoco.mjtJoint.mjJNT_HINGE:                     # the local motor: a dark drum on the joint axis
            g = j.parent.add_geom(); g.type = mujoco.mjtGeom.mjGEOM_CYLINDER; g.size = [0.042 * s, 0.03 * s, 0]
            g.pos = j.pos; ax = np.array(j.axis, float); ax /= np.linalg.norm(ax)
            q = np.zeros(4); mujoco.mju_quatZ2Vec(q, ax); g.quat = q; g.rgba = MOTOR; g.contype = 0; g.conaffinity = 0
    sk = sp.add_texture(); sk.name = "sky"; sk.type = mujoco.mjtTexture.mjTEXTURE_SKYBOX; sk.builtin = mujoco.mjtBuiltin.mjBUILTIN_GRADIENT
    sk.rgb1, sk.rgb2, sk.width, sk.height = [0.93, 0.95, 0.98], [0.62, 0.70, 0.80], 256, 1536
    t = sp.add_texture(); t.name = "grid"; t.type = mujoco.mjtTexture.mjTEXTURE_2D; t.builtin = mujoco.mjtBuiltin.mjBUILTIN_CHECKER
    t.rgb1, t.rgb2, t.width, t.height = [0.86, 0.87, 0.89], [0.76, 0.78, 0.81], 512, 512
    mt = sp.add_material(); mt.name = "grid"; mt.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"; mt.texrepeat = [16, 16]
    f = sp.worldbody.add_geom(); f.name = "floor"; f.type = mujoco.mjtGeom.mjGEOM_PLANE; f.size = [20, 20, 0.1]; f.material = "grid"
    for pos in ([0, 0, 4], [2, -2, 3]):
        l = sp.worldbody.add_light(); l.pos = pos; l.dir = [-p for p in pos]; l.diffuse = [0.65, 0.65, 0.65]
    return sp.compile()


def load(m_name, arm):
    z = np.load(os.path.join(DIR, f"{m_name}_{arm}_qpos.npz"))
    q = z["qpos"][:, :36].astype(np.float64); fail = int(z["fail_step"]); gate = z["gate"] if len(z["gate"]) else None
    q[:, 0:3] *= S                                                    # positions x s (angles unchanged)
    if fail >= 0: q = q[:fail + 25]
    return q, fail, gate


def panel(m, r, q, fail, gate, label, n, motion):
    d = mujoco.MjData(m); cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance, cam.azimuth, cam.elevation = 3.4 * S, 150, -12
    q = q.copy(); q[:, :2] -= q[0, :2]; out = []
    for t in range(n):
        qt = q[min(t, len(q) - 1)]; d.qpos[:36] = qt; mujoco.mj_forward(m, d); cam.lookat[:] = [qt[0], qt[1], 0.75 * S]
        r.update_scene(d, cam); img = Image.fromarray(r.render()); g = ImageDraw.Draw(img)
        g.text((16, 12), label, fill=(30, 30, 30), font=F(24)); g.text((16, 44), motion, fill=(60, 60, 60), font=F(20))
        g.text((16, H - 36), f"t = {t / FPS:4.1f} s  (real time, 0.65 m robot)", fill=(40, 40, 40), font=F(20))
        if fail >= 0 and t >= fail: g.text((W // 2 - 60, H // 2 - 200), "FELL", fill=(220, 30, 30), font=F(56))
        if gate is not None and t < len(gate):
            on = bool(gate[t]); g.rectangle([W - 250, 12, W - 12, 46], fill=(200, 120, 0) if on else (40, 140, 60))
            g.text((W - 240, 16), "MW warning: FBW on" if on else "pilot unchanged", fill=(255, 255, 255), font=F(20))
        out.append(np.asarray(img))
    return out


def card(lines, secs=3.5):
    img = Image.new("RGB", (2 * W, H), (24, 26, 30)); g = ImageDraw.Draw(img); y = 150
    for txt, size, col in lines:
        g.text((70, y), txt, fill=col, font=F(size)); y += int(size * 1.7)
    return [np.asarray(img)] * int(secs * FPS)


def main():
    out = sys.argv[1]; motions = sys.argv[2:] or ["locomotion_010_00", "exercise_020_00", "locomotion_050_00", "exercise_060_00"]
    res = json.load(open(os.path.join(HERE, "results", "video", "scores.json"))) if os.path.exists(os.path.join(DIR, "scores.json")) else {}
    m = model(); r = mujoco.Renderer(m, H, W)
    W_, G_, B_ = (240, 240, 240), (170, 175, 185), (255, 190, 90)
    video = card([("Democratization of Robotics - the Humanoid Body", 40, W_),
                  ("A half-size humanoid: 0.65 m, 3.5 kg, wood links, a local motor at every joint (G1 layout, 29 joints)", 24, G_),
                  ("Its controller: the MW student distilled from NVIDIA's G1 teacher, transferred by dynamic similarity", 24, G_),
                  ("No retraining. No GPU. Same joint angles; lengths x 0.5, time x 0.71, torques x 0.0525.", 24, B_),
                  ("Left: student alone.   Right: student + MW fly-by-wire 2 (MW fall warning gates a physics look-ahead).", 24, G_)], 5.0)
    for mo in motions:
        a, fa, _ = load(mo, "alone"); b, fb, gb = load(mo, "fbw2"); n = max(len(a), len(b))
        L = panel(m, r, a, fa, None, "Student alone", n, mo); R = panel(m, r, b, fb, gb, "Student + MW fly-by-wire 2", n, mo)
        video += [np.concatenate([x, y], 1) for x, y in zip(L, R)]
        print(f"{mo}: alone {'fell at %.1f s' % (fa / FPS) if fa >= 0 else 'ok'}, FBW2 {'fell at %.1f s' % (fb / FPS) if fb >= 0 else 'ok'}, "
              f"gate open {gb.mean() * 100 if gb is not None else float('nan'):.0f} %, {n / FPS:.1f} s")
    lines = [("NVIDIA's ProtoMotions evaluator, 58 tests, CPU, the small robot's 50 Hz loop", 30, W_)]
    for k, v in res.items(): lines.append((f"{k}: {v}", 26, B_ if "fly-by-wire" in k else G_))
    lines.append(("Design a body, scale the similarity spec, test it in simulation before building.", 24, G_))
    video += card(lines, 6.0)
    imageio.mimwrite(out, video, fps=FPS, codec="libx264", quality=8, macro_block_size=8)
    print(f"{out} ({len(video)} frames, {len(video) / FPS:.1f} s)")


if __name__ == "__main__":
    main()

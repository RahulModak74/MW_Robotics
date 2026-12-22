#!/usr/bin/env python3
"""render_side_by_side.py - side-by-side MP4: student ALONE (left) vs same student + fly-by-wire (right).

Inputs: <dir>/<tag>__alone_qpos.npz and <dir>/<tag>__<fbw-tag>_qpos.npz (from run_eval_standalone.py),
plus the matching __alone.json / __<fbw-tag>.json (fail_step) and __<fbw-tag>_fbw.npz (per-step interventions).

    python3 render_side_by_side.py out.mp4 <dir> <tag> [fbw-tag]

Renders MuJoCo directly (CPU, no ProtoMotions, no display needed - offscreen renderer).
"""
import os, sys, json
import numpy as np
import mujoco
from PIL import Image, ImageDraw, ImageFont


def load_qpos(d, tag):
    z = np.load(os.path.join(d, f"{tag}__alone_qpos.npz"))
    qpos = z["qpos"][:, :36].astype(np.float64)
    names = [str(n) for n in z.get("joint_names", [])]
    dt = float(z.get("dt", 0.02))
    fail_a = int(json.load(open(os.path.join(d, f"{tag}__alone.json")))["fail_step"])
    return qpos, names, dt, fail_a


def load_fbw(d, tag, fbw_tag):
    z = np.load(os.path.join(d, f"{tag}__{fbw_tag}_qpos.npz"))
    qpos = z["qpos"][:, :36].astype(np.float64)
    fail_b = int(json.load(open(os.path.join(d, f"{tag}__{fbw_tag}.json")))["fail_step"])
    inter = None
    fbw_path = os.path.join(d, f"{tag}__{fbw_tag}_fbw.npz")
    if os.path.exists(fbw_path):
        inter = np.load(fbw_path)["inter"]
    return qpos, fail_b, inter


def main():
    out, d, tag = sys.argv[1], sys.argv[2], sys.argv[3]
    fbw_tag = sys.argv[4] if len(sys.argv) > 4 else "fbwD"

    qpos_a, names, dt, fail_a = load_qpos(d, tag)
    qpos_b, fail_b, inter = load_fbw(d, tag, fbw_tag)

    xml = os.path.expanduser("~/ProtoMotions/protomotions/data/assets/mjcf/g1_holo_compat.xml")
    import sys as _s
    _s.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
    from cpu_policy_trainer_standalone import G1Sim
    sim = G1Sim(xml)
    m = sim.m

    W, H, FPS = 640, 480, 50
    r = mujoco.Renderer(m, H, W)
    cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance, cam.azimuth, cam.elevation = 3.4, 150, -12
    FONT = ImageFont.load_default(size=22)
    SMALL = ImageFont.load_default(size=18)

    def render(q, fail, inter, label, motion, n):
        d_ = mujoco.MjData(m)
        out_frames = []
        for t in range(n):
            qt = q[min(t, len(q) - 1)].copy()
            qt[:2] -= q[0, :2]          # keep robot centred
            d_.qpos[:36] = qt
            mujoco.mj_forward(m, d_)
            cam.lookat[:] = [qt[0], qt[1], 0.75]
            r.update_scene(d_, cam)
            img = Image.fromarray(r.render())
            g = ImageDraw.Draw(img)
            g.text((16, 12), label, fill=(255, 255, 255), font=FONT)
            g.text((16, 44), motion, fill=(235, 235, 235), font=SMALL)
            g.text((16, H - 36), f"t = {t * dt:4.1f} s", fill=(40, 40, 40), font=SMALL)
            if fail >= 0 and t >= fail:
                g.text((W // 2 - 70, H // 2 - 200), "FELL", fill=(220, 30, 30), font=ImageFont.load_default(size=56))
            if inter is not None and t < len(inter):
                on = bool(inter[t])
                g.rectangle([W - 210, 12, W - 12, 46], fill=(200, 120, 0) if on else (40, 140, 60))
                g.text((W - 200, 16), "FBW correcting" if on else "pilot unchanged", fill=(255, 255, 255), font=SMALL)
            out_frames.append(np.asarray(img))
        return out_frames

    n = max(len(qpos_a), len(qpos_b))
    motion = tag
    L = render(qpos_a, fail_a, None, "Student alone (no flight computer)", motion, n)
    Rr = render(qpos_b, fail_b, inter, "Student + fly-by-wire (envelope D)", motion, n)
    video = [np.concatenate([x, y], 1) for x, y in zip(L, Rr)]
    import imageio
    imageio.mimwrite(out, video, fps=FPS, codec="libx264", quality=8, macro_block_size=8)
    fa = f"fell at {fail_a * dt:.1f}s" if fail_a >= 0 else "ok"
    fb = f"fell at {fail_b * dt:.1f}s" if fail_b >= 0 else "ok"
    ic = f"{100 * float(inter.mean()):.0f}%" if inter is not None else "n/a"
    print(f"{out} ({len(video)} frames, {len(video) / FPS:.1f} s)")
    print(f"  alone: {fa}   FBW: {fb}   FBW corrected {ic} of steps")


if __name__ == "__main__":
    main()

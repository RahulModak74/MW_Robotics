"""render_before_after.py out.mp4 - left: the policy as Nemotron left it (22 Dec 2026); right: the balance policy, same robot, shoved every 4 s."""
import contextlib, importlib.util, io, os, sys
import numpy as np, mujoco
from PIL import Image, ImageDraw, ImageFont
from cpu_policy_trainer_standalone import DT, G1Sim, F_G
from balance_policy import load, reference, stance
HERE = os.path.dirname(os.path.abspath(__file__)); XML = os.path.expanduser("~/ProtoMotions/protomotions/data/assets/mjcf/g1_holo_compat.xml")
sp = importlib.util.spec_from_file_location("before", os.path.join(HERE, "before_fix_22dec", "cpu_policy_trainer_standalone.py")); B = importlib.util.module_from_spec(sp); sp.loader.exec_module(B)
N, SH = 700, {200: (0.25, 0), 400: (0, 0.2), 600: (-0.25, 0)}
with contextlib.redirect_stdout(io.StringIO()): a, b = B.G1Sim(XML), G1Sim(XML)
s2 = np.concatenate([np.full(29, 1e-4), np.full(29, .25), np.full(3, .09), np.full(3, 4e-4)]); old = B.MPC(B.CFG).build(B.Belief(*B.physics_prior(a.kp, a.kd, a.I, s2)).W)
new, _ = load(os.path.join(HERE, "runs", "balance_g1.pt")); b.reset(q=stance()); pa, pb = np.zeros(29), stance(); QA, QB, fell = [], [], None
for k in range(N):
    q, v = B.make_reference(k * DT); pa = old.act(a._obs(q, v, pa), a.lo, a.hi); a.step(pa); QA.append(a.d.qpos.copy())
    if fell is None and a.d.qpos[2] < 0.45: fell = k
    q, v = reference(k * DT)
    if k in SH: b.d.qvel[:2] += SH[k]
    pb = new.act(b._obs(q, v, pb), b.lo, b.hi); b.step(pb); QB.append(b.d.qpos.copy())
b.m.vis.headlight.ambient[:] = 0.55; b.m.vis.headlight.diffuse[:] = 0.8; b.m.geom_rgba[:] = [0.35, 0.62, 0.95, 1]; b.m.geom_matid[:] = -1; b.m.geom_rgba[b.m.geom("floor").id] = [0.55, 0.56, 0.58, 1]
W, H = 640, 480; r = mujoco.Renderer(b.m, H, W); d = mujoco.MjData(b.m); cam = mujoco.MjvCamera(); cam.distance, cam.azimuth, cam.elevation = 3.0, 130, -12; cam.lookat[:] = [0, 0, 0.7]
opt = mujoco.MjvOption(); opt.geomgroup[:] = 1; F = ImageFont.load_default(size=24)
import imageio; ff = imageio.get_writer(sys.argv[1], fps=25, codec="libx264", quality=8, macro_block_size=8)
for k in range(0, N, 2):
    im = Image.new("RGB", (2 * W, H)); g = ImageDraw.Draw(im)
    for i, Q in enumerate((QA, QB)):
        d.qpos[:] = Q[k]; mujoco.mj_forward(b.m, d); r.update_scene(d, cam, opt); im.paste(Image.fromarray(r.render()), (i * W, 0))
    g.text((14, 10), "BEFORE" + (f": fell at {fell * DT:.2f} s" if fell is not None and k >= fell else ""), font=F, fill=(255, 90, 90)); g.text((W + 14, 10), f"AFTER: standing, {k * DT:4.1f} s", font=F, fill=(90, 255, 120))
    hit = [j for j in SH if 0 <= k - j < 30]
    if hit: g.text((W + 14, 42), "SHOVE %.2f m/s" % np.hypot(*SH[hit[0]]), font=F, fill=(255, 210, 60))
    ff.append_data(np.asarray(im))
    if k == 460: im.save(sys.argv[1][:-4] + ".png")
ff.close(); print("before fell at", None if fell is None else fell * DT, "| after pelvis height at the end", round(QB[-1][2], 3), "|", sys.argv[1])

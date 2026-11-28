#!/usr/bin/env python3
"""Distilled Policies - Detailed Study: 'Distilled Student Policy and Porting to New Robots - Without GPU Clusters'. Same format and colours as MW Edition 2.
Build (from book/):  python3 make_figs.py && python3 build_book.py && python3 render.py $PWD/book.html $PWD/Distilled_Student_Policy_And_Porting.pdf
Results of the 35 Hz runs are read from the hold harness summaries if present (HOLD_RESULTS, default ../hold_harness/results/58; copy a new run's summary.txt there)."""
import os, json, re
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
css = open(os.path.join(HERE, "assets", "base.css")).read()
css = css.replace("url(fira-sans", "url(assets/fira-sans")
css = css.replace("Xtreme Analytics · for NMC and Na-ion batteries", "Distilled Student Policy and Porting · Without GPU Clusters")
css += """:root{--blue:#8b1a2b;--blued:#6b0f1f;--navy:#3a0a12;--bl:#e8a5a5;--bll:#f8e3e3;--blx:#fdf4f4;--amber:#e3a33f;--amberl:#fdf1dc}
tr:nth-child(even) td{background:#fffafa}
.note,.good,.ans{break-inside:avoid}
.st{display:inline-block;border-radius:6px;padding:2pt 7pt;font-weight:700;font-size:8.2pt;white-space:nowrap}
.st-g{background:var(--greenl);color:var(--green)}.st-b{background:var(--bll);color:var(--blued)}.st-a{background:var(--amberl);color:#a5650f}
.dev{background:#f4f2f2;border-left:4px solid #a99;border-radius:6px;padding:7pt 11pt;margin:8pt 0;font-style:italic;font-size:9.1pt;color:#3a2a2c;break-inside:avoid}
.dev .t{font-style:normal;color:#6e5557;font-weight:800;font-size:8.2pt;letter-spacing:.1em}
.dev pre{font-style:normal;background:#fff;border:1px solid var(--line);border-radius:5px;padding:6pt 8pt;font-size:8.2pt;white-space:pre-wrap;margin:5pt 0 0}
.we{background:#fff;border:2px solid var(--blue);border-radius:8px;padding:8pt 12pt;margin:9pt 0;break-inside:avoid}
.we .t{color:var(--blue);font-weight:800;font-size:8.5pt;letter-spacing:.1em}
.we pre,pre.code{font-size:8pt;background:#f6f4f4;border:1px solid var(--line);border-radius:5px;padding:5pt 7pt;white-space:pre-wrap;margin:4pt 0}
.lvl{border-radius:8px;padding:8pt 12pt;margin:9pt 0;break-inside:avoid}
.lvl .t{font-weight:800;font-size:9pt;letter-spacing:.08em}
.lvl.u{background:#e3f4ea;border-left:5px solid var(--green)}.lvl.u .t{color:var(--green)}
.lvl.g{background:var(--amberl);border-left:5px solid var(--amber)}.lvl.g .t{color:#a5650f}
.lvl.p{background:var(--bll);border-left:5px solid var(--blue)}.lvl.p .t{color:var(--blue)}
.quote{font-size:15pt;font-weight:600;color:var(--blue);margin:10pt 0 10pt 6pt;border-left:4px solid var(--amber);padding-left:10pt}
.who{color:var(--mut);font-size:9.4pt;margin:0 0 6pt}
.fig img{max-height:none}
table.small{font-size:8pt}table.small td,table.small th{padding:2pt 4pt}
pre.log{font-size:7.2pt;background:#f6f4f4;border:1px solid var(--line);border-radius:5px;padding:5pt 7pt;white-space:pre-wrap;word-break:break-all;margin:2pt 0 6pt;break-inside:avoid}
.cover .repos{position:relative;z-index:2;background:#fff;color:var(--navy);border-radius:10px;padding:8pt 12pt;margin-top:7mm;max-width:150mm}
.cover .repos .rt{color:var(--blue);font-weight:800;font-size:8pt;letter-spacing:.08em;margin-bottom:3pt}
.cover .repos table{margin:0;font-size:9.2pt}.cover .repos td{padding:2pt 4pt;border:0;background:#fff!important}
.cover .repos td.lk{font-weight:600;width:42%}.cover .repos a{color:var(--blue);text-decoration:none;font-weight:600}
.cover .auth{margin-top:7mm!important}.cover .eyebrow{margin-top:10mm!important}.cover{padding-top:18mm!important}.cover .logo img{height:28mm!important}.cover h1{font-size:40pt!important}.cover .foot{bottom:8mm!important}"""


def fig(n, cap, w=None):
    st = f' style="max-width:{w}%"' if w else ""
    return f'<div class="fig"><img src="fig/{n}.png"{st}><div class="c">{cap}</div></div>'
def ban(k, t, sub): return f'<section class="chap"><div class="ban"><div class="k">{k}</div><h1>{t}</h1><i>{sub}</i></div>'
def part(k, t, sub): return f'<section class="pt"><div class="k">{k}</div><h1>{t}</h1><p>{sub}</p></section>'
def ans(t): return f'<div class="ans"><div class="t">IN ONE PARAGRAPH</div>{t}</div>'
def good(h, t): return f'<div class="good"><div class="t">{h}</div>{t}</div>'
def note(h, t): return f'<div class="note"><div class="t">{h}</div>{t}</div>'
def we(h, t): return f'<div class="we"><div class="t">WORKED EXAMPLE · {h}</div>{t}</div>'
def dev(t, code=None):
    c = f"<pre>{code}</pre>" if code else ""
    return f'<div class="dev"><div class="t">FOR DEVELOPERS</div>{t}{c}</div>'
def lvl(k, h, t): return f'<div class="lvl {k}"><div class="t">{h}</div>{t}</div>'
def tbl(head, rows, cls=""):
    h = "<tr>" + "".join(f"<th>{x}</th>" for x in head) + "</tr>" if head else ""
    return f'<table class="{cls}">' + h + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</table>"
G = '<span class="st st-g">{}</span>'.format
A = '<span class="st st-a">{}</span>'.format
Bd = '<span class="st st-b">{}</span>'.format

# ------------------------------------------------------------------ live numbers
import sys
sys.path.insert(0, os.path.join(HERE, ".."))
from npz_policy import JOINTS
from port_policy import factors
P = dict(np.load(os.path.join(HERE, "..", "student_g1.npz")))
Q = dict(np.load(os.path.join(HERE, "..", "student_1ft_10kg.npz")))
F = factors(0.305, 10.0)
ERR = json.load(open(os.path.join(HERE, "fig", "distill_err.json")))
TR = np.load(os.path.join(HERE, "fig", "port_demo_traces.npz"))
n_ = min(len(TR["qA"]), len(TR["qB"])); GAP = float(np.abs(TR["qA"][:n_] - TR["qB"][:n_]).max())
PEAK = json.load(open(os.path.join(HERE, "..", "examples", "g1_peak_speed_p995.json")))
HR = os.environ.get("HOLD_RESULTS", os.path.join(HERE, "..", "hold_harness", "results", "58"))


def hold(tag):
    p = os.path.join(HR, tag, "summary.txt")
    if not os.path.exists(p):
        return None
    t = open(p).read()
    m = re.search(r"dance clip (\d+)/7, familiar (\d+)/21, generated dances (\d+)/30, TOTAL (\d+)/58", t)
    return [int(x) for x in m.groups()] if m else None


H5, H7, H7F2 = hold("h5_50hz"), hold("h7_35hz"), hold("h7_35hz_fbw2")
def hrow(name, r, what):
    if r is None:
        return [name, A("RUNNING"), "–", "–", "–", what + " Running on this machine now; the next build of this book fills the row in."]
    return [name, f"{r[0]}/7", f"{r[1]}/21", f"{r[2]}/30", f"<b>{r[3]}/58</b>", what]

B = []
# ================================================================ cover
B.append('''<section class="cover"><div class="logo"><img src="assets/logo.png"></div>
<div class="eyebrow">DISTILLED POLICIES · DETAILED STUDY</div>
<h1>Distilled Student Policy<br>and Porting to New Robots</h1>
<div style="font-size:22pt;font-weight:800;color:var(--amber);margin:2pt 0 4pt">— Without GPU Clusters</div>
<div class="sub">From an NVIDIA teacher to a 4.7 MB NumPy policy, and onto any humanoid of the same shape, by calculation</div>
<div class="chip">DISTILLATION · NPZ · 29 JOINTS · DYNAMIC SIMILARITY · PORTING</div>
<div style="font-weight:800;font-size:15pt;margin-top:2pt">For final-year undergraduates, graduate students and PhD researchers</div>
<div class="auth">Rahul Modak<br>Dr Rahul Walawalkar<span>Co-developers of the Modak–Walawalkar (MW) framework · Bayesian Cybersecurity</span></div>
<div class="repos"><div class="rt">OPEN REPOSITORY · tap the link to open it</div><table>
<tr><td class="lk">Robotics (this book's code: TRANSFER_POLICIES/)</td><td><a href="https://github.com/RahulModak74/MW_Robotics">github.com/RahulModak74/MW_Robotics</a></td></tr>
<tr><td class="lk">Theory</td><td><a href="https://github.com/RahulModak74/MW_Geometric_Intelligence">github.com/RahulModak74/MW_Geometric_Intelligence</a></td></tr></table></div>
<div class="foot">Bayesian Cybersecurity Pvt Ltd, Thane · November 2026</div><div class="circle"></div></section>''')

# ================================================================ introduction
B.append(f'''<section><h1 style="font-size:22pt;color:var(--blue)">Introduction</h1>
<p class="big">A humanoid robot that dances needs a controller that turns what it feels into what its motors do, fifty times a second. This book shows how such a controller is copied from a big teacher into a small student, what every number in the student means, and how the same student is moved onto a new robot of a different size and weight without training it again.</p>
<p>NVIDIA trained a <b>teacher</b> policy for the Unitree G1 humanoid. That took reinforcement learning on data-centre GPUs: the robot tried millions of motions in simulation and slowly learned which motor commands keep it upright while it follows a dance, a wave or a walk. We did not repeat that step. We recorded the teacher at work, 204,051 times, and trained a much smaller <b>student</b> to give the same answers. That copying step is called <b>distillation</b>. It took 126 seconds on a laptop GPU.</p>
<p>The student is a function with 349 numbers in and 29 numbers out. The 29 outputs are target angles for the robot's 29 joints. Saved as a plain NumPy <code>.npz</code> file it is 4.7 MB and 1,178,546 numbers, and it runs with fifteen lines of NumPy. On ProtoMotions' own test of 58 held-out motions it passes <b>40/58 alone</b> and <b>58/58</b> with our physics fly-by-wire filter.</p>
<p>The second half of the book is about <b>porting</b>. A robot that has the G1's shape (the same 29 joints in the same places, with every length and mass in the same proportion) obeys the G1's equations of motion re-measured in other units. So the student can be moved onto it with arithmetic: scale a few inputs, scale the motor gains and limits, and run the control loop at a different rate. The network weights are not touched. We show this on a <b>1 ft (0.305 m), 10 kg</b> robot: the student keeps it standing through a shove, and its joint angles stay within {GAP:.0e} rad of the G1's over 3 s, which is float rounding.</p>
<h2>Without GPU clusters</h2>
<p>NVIDIA trains the teacher once, on a GPU cluster. Nothing after that needs one. Distillation takes about two minutes on a consumer laptop GPU. The 4.7 MB NumPy student, the port to a new robot by dynamic similarity, the MW fly-by-wire flight computer and the 58-test exam all run on a laptop CPU. You cannot do robotics without GPU clusters if you do not understand the policy. So this book opens the policy up and explains every number inside it.</p>
<h2>The base project: an NVIDIA teacher on a Unitree body</h2>
<p>Everything in this book stands on two professional foundations. The robot is the <b>Unitree G1</b>, a production humanoid with 29 actuated joints. The teacher is <b>NVIDIA's ProtoMotions</b> G1 motion tracker (<code>g1-bones-deploy</code>), trained in IsaacLab and released with its checkpoint, its configuration and a deployment pipeline. We add three things on top: a distilled student you can read as numbers, a calculated translator that moves it onto a robot of another size, and a physics fly-by-wire filter.</p>
<p>This matters most for students in the <b>Global South</b>. A college team can build a complete humanoid stack end to end on one laptop: the policy, the port to their own size and weight, the motor sizing and the 58-motion exam. The hardware then follows at a fraction of a commercial humanoid's bill of materials, because a smaller robot of the same shape needs far smaller motors. The 1 ft, 10 kg robot of chapter 7 needs 6.9 % of the G1's joint torques. Nothing in the method needs a data centre: NVIDIA has already done that step, once, for everyone.</p>
<p>Because the base is NVIDIA's and Unitree's own, the skills carry straight into professional robotics. The joint order, the 349-number observation, the PD gains and the 50 Hz loop are the same contract NVIDIA ships for G1 deployment. A team that masters this book on a home-built robot is working in the same stack it would use on a G1 when that hardware is in the room.</p>
<h2>How to read this book</h2>
{tbl(["Part", "What it gives you"], [
["<b>Part 1 · Distillation</b>", "Inside the NVIDIA teacher, the teacher-vs-student contract sheet, how the data is recorded, how the student is trained, and the student as numbers (the .npz, readable in 15 lines), each with worked examples on real data"],
["<b>Part 2 · Porting</b>", "What “same shape” means as numbers (all 29 joints), the porting manifest with calibration steps for a new robot and for NVIDIA Isaac, the calculated translator, a working simulation, and what stops being exact"],
["<b>Part 3 · Results</b>", "The 58 held-out tests, including the new 35 Hz runs on this laptop, and the role of MW: the FBW_2 flight computer, its architecture, the 18 motions it rescues and its guidelines"],
["<b>Part 4 · The calculated-policy challenge</b>", "How to replace the student with a fully calculated policy, packaged as an .npz and validated in MuJoCo and in NVIDIA Isaac: the steps, the evidence so far, and the open challenge"],
["<b>Part 5 · How to use this book</b>", "Project tracks for an undergraduate final-year project, a graduate thesis and a PhD"],
["<b>Appendix</b>", "Every command with its real output, the file map of <code>MW_Robotics/TRANSFER_POLICIES/</code>, and the licence map for clean reuse"]])}
<p>Boxes marked <b>Worked example</b> use real numbers from our runs. Grey italic boxes marked <i>For developers</i> hold the code.</p>
<h2>What you need</h2>
<p>A Linux laptop with Python 3.10, NumPy, MuJoCo 3 and Matplotlib. PyTorch is needed only to export a checkpoint. Re-running the 58-test results needs NVIDIA's ProtoMotions with its public G1 tracker. Everything in this book was run on one laptop with an Intel i5-12450H.</p></section>''')

B.append(f'''<section class="chap"><h1 style="font-size:22pt;color:var(--blue)">Status at a glance</h1>
<p class="big">Where each piece stands, 28 November 2026.</p>
{tbl(["Piece", "Status", "In one line"], [
["<b>Distilled student</b>", G("DONE"), "1.83 M parameters, trained in 126 s; 40/58 alone and 58/58 with the fly-by-wire filter on held-out motions"],
["<b>.npz export</b>", G("DONE · VERIFIED"), "1,178,546 numbers, 4.7 MB; NumPy matches PyTorch to 7.7 × 10<sup>-7</sup> on 2,000 inputs"],
["<b>Calculated translator</b>", G("DONE · VERIFIED"), f"Ports to any height and mass of the same shape; 1 ft / 10 kg run matches the G1 to {GAP:.0e} rad"],
["<b>Shape checker</b>", G("DONE"), "Reads any MuJoCo model and says: same shape, same topology with deviations, or different shape"],
["<b>Fully calculated policy</b>", A("OPEN CHALLENGE"), "No network at all: 12/58 today (gestures 7/8, walking 0/8); the route to a calculated .npz is chapter 11"],
["<b>Slower control loop</b>", Bd("MEASURED"), (f"G1 at 35 Hz (the 0.65 m robot's 50 Hz loop): {H7[3]}/58 alone against {H5[3]}/58 at 50 Hz in the same harness" + (f"; {H7F2[3]}/58 with MW fly-by-wire 2" if H7F2 else "") if H7 and H5 else "running")],
["<b>Real hardware</b>", A("NEXT"), "Motors, mass distribution, latency and backlash are the real-life deviations; each maps to a G1 run (chapter 8)"]])}</section>''')

TOC = [("PART 1 · DISTILLATION", ["1 · Teacher and student: what is distilled, and why", "2 · Recording the teacher", "3 · Training the student", "4 · The student as numbers: the .npz and the 29 actions"]),
       ("PART 2 · PORTING TO A NEW HUMANOID", ["5 · What “the same shape” means: the 29 joints", "6 · The calculated translator", "7 · Working example: a 1 ft, 10 kg humanoid", "8 · What stops being exact, and how to test it"]),
       ("PART 3 · RESULTS", ["9 · The 58 held-out tests, at 50 Hz and 35 Hz", "10 · The role of MW: the student's own warning and the FBW_2 flight computer"]),
       ("PART 4 · THE CALCULATED-POLICY CHALLENGE", ["11 · A fully calculated policy: build the .npz equivalent, validate it on Isaac"]),
       ("PART 5 · HOW TO USE THIS BOOK", ["12 · Undergraduate, graduate and PhD project tracks"]),
       ("BACK MATTER", ["Conclusion · without GPU clusters", "Appendix · Commands, run outputs, licences", "Glossary · Sources"])]
t = '<section class="chap"><h1 style="font-size:22pt;color:var(--blue)">Contents</h1><table class="toc">'
for h, it in TOC:
    t += f'<tr><td class="p">{h}</td></tr>' + "".join(f"<tr><td>{x}</td></tr>" for x in it)
B.append(t + "</table></section>")

# ================================================================ PART 1
B.append(part("PART 1", "Distillation", "How a 1.83 M-parameter student learns to give the teacher's answers, and what it is once it has."))

B.append(ban("PART 1 · CHAPTER 1", "Teacher and student: what is distilled, and why", "The expensive learning is done once. The copy is cheap."))
B.append(f'''{ans("A <b>policy</b> is a function from what the robot senses to what its motors do. The <b>teacher</b> is a large policy learned by trial and error on data-centre GPUs. The <b>student</b> is a smaller policy trained to copy the teacher's answers on recorded examples. Copying is ordinary supervised learning, so it is fast: 126 seconds against weeks of reinforcement learning.")}
{fig("pipeline", "Figure 1.1 — From teacher to ported policy. Only the first box needs a data centre, and NVIDIA has already paid for it.")}
<h2>The two networks</h2>
{tbl(["", "Teacher", "Student r7c_mwv3ctl_s100"], [
["Made by", "NVIDIA (ProtoMotions, <code>g1-bones-deploy</code>)", "Us"],
["Learned by", "PPO reinforcement learning with a motion-tracking reward, in IsaacLab", "Copying the teacher (supervised)"],
["Learned from", "Motions retargeted from the BONES-SEED library (about 142,000 motions)", "100 Kimodo-generated motions + 4 originals: 204,051 recorded steps"],
["Network", "6 layers of 1,024 units", "MW bundle: encoder, 16-number body state, 3 × 512 action trunk; 1,834,836 parameters"],
["Input / output", "349 numbers / 29 joint targets", "The same 349 numbers / the same 29 joint targets"],
["Training cost", "Data-centre GPUs (ProtoMotions cites 24 A100s for a related run)", "126 s, laptop GPU; trains on a CPU too"]])}
<h2>Why the teacher is expensive and the student is not</h2>
<p>The teacher is given a motion to follow: where every joint should be at every instant. Nobody tells it which motor command achieves that. It has to discover the commands by trying, falling and trying again, millions of times. That search is what needs the data centre.</p>
<p>The student is never asked to discover anything. For every recorded state it is shown the teacher's answer, and it adjusts its weights so its own answer comes closer. That is a regression problem, the same kind of problem as fitting a line through points, just with 349 inputs and 29 outputs.</p>
{note("WHY NOT JUST USE THE TEACHER?", "The teacher works, but it is a large network tied to NVIDIA's runtime and checkpoint. The student is ours: small enough to read as numbers, to run in plain NumPy on a CPU, to carry an uncertainty signal that warns before falls (AUROC 0.987), and, as Part 2 shows, to port to a new robot by calculation.")}
<h2>What “MW” adds to the student</h2>
<p><b>MW stands for the Modak–Walawalkar framework</b>, developed by the two authors of this book. Its idea in one line: a physical system's states lie on a curved surface, a <i>manifold</i>, shaped by the laws it obeys. Learn or calculate that surface, put Bayesian uncertainty on it, and use the governing physics as iron-clad priors. Then a small model on a CPU can do what otherwise needs scale. In this book MW appears in three places: the student's 16-number body state (below), the student's calibrated sense of its own doubt (chapter 3), and the fly-by-wire flight computer that applies the robot's exact physics at run time (chapter 10). The theory is in the MW_Geometric_Intelligence repository.</p>
<p>A plain student would be a stack of layers from 349 inputs to 29 outputs. Ours first squeezes the 349 inputs into a <b>16-number body state z</b>. This is a point on a learned surface, a <i>manifold</i>, of the states the teacher visits. The action trunk then sees both the full input and z. Two by-products come from this design. A state that sits far from the surface is flagged as unusual, and that is the fall warning. The 16 numbers also give a compact summary of what the robot is doing.</p></section>''')

B.append(f'''<section class="chap"><h1 style="font-size:20pt;color:var(--blue)">Inside the NVIDIA teacher</h1>
<p class="big">Read from NVIDIA's own files shipped with <code>g1-bones-deploy</code>: the model card, <code>experiment_config.py</code> and the checkpoint.</p>
<h2>How it was trained</h2>
{tbl(["Item", "Value"], [
["Simulator", "IsaacLab (GPU physics), 8,192 G1 robots in parallel"],
["Method", "PPO motion tracking with adversarial motion-prior (AMP) regularisation"],
["PPO settings", "discount γ = 0.99, GAE λ = 0.95, clip 0.2, 32 steps per robot per update, batch 16,384, 2 epochs per update"],
["Motions", "BONES-SEED, retargeted to the G1"],
["Actor (the policy)", "349 inputs → 6 layers of 1,024 ReLU units → 29 outputs: <b>5,636,853 numbers</b>"],
["Critic (training only)", "4 layers of 1,024 units; sees clean, fuller state the actor never sees"],
["Checkpoint", "12,573,643 numbers in all, 50 MB"],
["Actor's sensors", "deliberately noisy: joint angle ±0.01 rad, joint speed ±0.5 rad/s, IMU orientation ±0.05, gyro ±0.2 rad/s"]], "small")}
<h2>What it was rewarded for</h2>
<p>Each reward term has the form <b>exp(−e²/σ²)</b>, where e is a tracking error. A perfect step scores 1. An error of one σ scores 0.37. The rewards are added up with their weights, and PPO pushes the policy toward the motor commands that earn more of it over time.</p>
{tbl(["Term", "What it measures", "Weight", "σ"], [
["global anchor orientation", "torso orientation vs the reference", "0.5", "0.4"],
["relative body position", "where each body part sits relative to the torso", "1.0", "0.3 m"],
["relative body orientation", "how each body part is turned", "1.0", "0.4"],
["body linear velocity", "how fast each part moves", "1.0", "1.0 m/s"],
["body angular velocity", "how fast each part turns", "1.0", "3.14 rad/s"],
["action rate", "penalty on jumpy commands", "−0.1", "–"],
["self contact", "penalty on limbs hitting each other", "−0.1", "–"],
["joint limits", "penalty near the joint stops", "−10", "–"]], "small")}
<h2>What it was made robust to</h2>
{tbl(["Randomised in training", "Range"], [
["Ground friction", "static 0.3–1.6, dynamic 0.3–1.2, bounce 0–0.5"],
["Torso centre of mass", "±2.5 cm forward, ±5 cm sideways and up"],
["Pushes", "every 1–3 s: up to 0.5 m/s horizontal and 0.2 m/s vertical; 0.52 rad/s in roll and pitch, 0.78 rad/s in yaw"],
["Command noise", "±0.025 on every action"]], "small")}
{we("THE TEACHER'S REWARD FOR ONE ERROR", """<p>The body-position term has σ = 0.3 m. Three cases:</p>
<pre>error 0.10 m   reward exp(-0.01/0.09) = 0.895   (close: almost full credit)
error 0.30 m   reward exp(-0.09/0.09) = 0.368   (one sigma off)
error 0.60 m   reward exp(-0.36/0.09) = 0.018   (lost the motion: almost nothing)</pre>
<p>The credit falls off smoothly, so PPO is always told which direction is better. It never sees a flat zero until the robot is far off the motion.</p>""")}
{we("WHAT ONE DECISION COSTS", """<p>Multiply-adds per decision, from the layer shapes:</p>
<pre>teacher  349x1024 + 5 x (1024x1024) + 1024x29          = 5,629,952
student  512x349 + 512x512 + 16x512                     (encoder and z)
       + 512x365 + 512x512 + 512x512 + 29x512           (trunk and head)  = 1,175,040</pre>
<p>The student does 4.8 times less arithmetic for the same 349 → 29 answer. At 50 Hz that is 59 million multiply-adds per second, within reach of a single small CPU core.</p>""")}
<h2>The contract sheet: teacher against student</h2>
{tbl(["", "NVIDIA teacher", "MW student (r7c)"], [
["Cost to make", "PPO in IsaacLab on data-centre GPUs, done once by NVIDIA", "126 s of supervised copying on a laptop GPU (a CPU works)"],
["Size", "5,636,853 numbers (actor); 50 MB checkpoint", "1,178,546 numbers; 4.7 MB .npz"],
["Inputs", "349: joint angles, joint speeds, gyro, gravity direction, 4 reference look-aheads, last action", "the same 349, the same order"],
["Outputs", "29 raw actions → PD target angles", "the same 29"],
["Loop", "50 Hz policy, 1 kHz PD", "the same"],
["Runs on", "PyTorch or ONNX", "15 lines of NumPy"],
["58 held-out tests", "58/58", "40/58 alone; 58/58 with the FBW filter"],
["Extra outputs", "–", "16-number body state z; fall warning (AUROC 0.987)"],
["<b>Invariant when porting</b>", "–", "every network weight; the 349/29 layout; all angles and joint limits; the action values a"],
["<b>Scaled when porting</b>", "–", "joint and gyro speeds × √s at the input; kp and torque limits × m s; kd × m s √s; loop rate 50/√s Hz"]], "small")}
{note("WHAT THIS EXPLANATION LEAVES OUT", """<ul style="margin:2pt 0 0 14pt;padding:0">
<li><b>Reward design.</b> We list NVIDIA's terms and weights. Why these weights work is NVIDIA's research, not derived here.</li>
<li><b>Motion retargeting.</b> Turning human motion capture into G1 joint angles (BONES-SEED → G1) was done by NVIDIA. We use the result.</li>
<li><b>Contact and friction.</b> Our tests use MuJoCo's contact model at friction 1.0. The teacher trained across 0.3–1.6. A real floor needs its own check.</li>
<li><b>Actuator dynamics.</b> The motor is an ideal PD law with a torque cap. Rotor inertia, friction, back-EMF and heating are not modelled (chapter 8 maps them).</li>
<li><b>Latency.</b> The simulated sensors are read with no delay. Chapter 8 gives the scaled latency test.</li>
<li><b>Safety.</b> No emergency stop, no fall-safe posture and no certification. A real robot needs all three.</li>
<li><b>Licensing.</b> Covered once, in the appendix licence map.</li></ul>""")}</section>''')

B.append(ban("PART 1 · CHAPTER 2", "Recording the teacher", "Run the teacher, write down what it saw and what it did, and push it off course on purpose."))
B.append(f'''{ans("The teacher drives the G1 in MuJoCo through the training motions. At every 20 ms control step we save the 349 numbers it sees and the 29 numbers it answers. The command actually sent to the robot gets extra random noise, so the robot drifts into imperfect states and the teacher shows how to recover from them. The label stays the teacher's clean answer.")}
<h2>The 349 inputs</h2>
{fig("obs_layout", "Figure 2.1 — The 349-number observation. Everything is measurable on a real robot: encoders, an IMU and the reference motion.")}
{tbl(["Index", "Count", "What", "Unit / frame"], [
["0–28", "29", "joint angles", "rad"], ["29–57", "29", "joint velocities", "rad/s"],
["58–60", "3", "pelvis angular velocity (IMU gyro)", "rad/s, pelvis frame"], ["61–63", "3", "gravity direction (tilt)", "unit vector, torso frame"],
["64–319", "4 × 64", "reference motion at +20, +40, +80, +160 ms", "6 torso rotation (relative to own torso) + 29 velocities + 29 angles"],
["320–348", "29", "previous joint targets", "rad (last step's output)"]], "small")}
<h2>Pushing the robot off course: the noise schedule</h2>
<p>If we only recorded perfect runs, the student would never see a state slightly off the path. Its own small errors would then carry it into states it has never seen. This failure is well known in imitation learning, and the fix is called DART. Each recorded episode adds Gaussian noise to the command that is actually executed, with σ cycling through 0, 0.05, 0.1 and 0.2. The label is still the teacher's clean answer for the state the robot actually reached.</p>
{tbl(["Dataset", "Value"], [["Training motions", "4 originals (walk, wave, high-five, jumping jacks) + 100 Kimodo motions (25 each of locomotion, exercise, everyday, gesture)"],
["Recorded transitions", "204,051 training + 10,739 validation"], ["Noise levels on the executed action", "σ = 0, 0.05, 0.1, 0.2 (cycled per episode)"],
["Held out", "All dance prompts, and every 10th prompt of the other categories"], ["Dropped", "Episodes where the teacher itself fell"]], "small")}
{we("ONE RECORDED STATE", f"""<p>A real row from <code>high5_s0.npz</code> (step 13,061, clean). What the teacher saw, in part:</p>
<pre>joint angles   L hip pitch +0.026, L knee +0.018, R knee -0.049, L elbow +1.145 rad
joint vel      L knee -1.407 rad/s       gyro [0.048, -0.348, -0.012] rad/s
gravity        [0.022, -0.043, -0.999]   (torso almost upright)
reference      L knee +0.166 rad at +20 ms, +0.180 rad at +160 ms</pre>
<p>What the teacher answered, and what our student answers for the same 349 numbers:</p>
{tbl(["Joint", "teacher a", "student a", "teacher q* (rad)", "student q* (rad)"], [
["left hip pitch (0)", "+0.161", "+0.163", "+0.041", "+0.045"], ["left knee (3)", "−0.579", "−0.582", "−0.143", "−0.147"],
["left ankle pitch (4)", "+0.257", "+0.247", "+0.088", "+0.070"], ["waist pitch (14)", "+0.057", "+0.051", "+0.100", "+0.089"],
["left shoulder pitch (15)", "+0.052", "+0.039", "+0.292", "+0.269"], ["left elbow (18)", "+0.349", "+0.335", "+1.212", "+1.188"]], "small")}
<p>The raw action <i>a</i> is unitless; q* is the joint target angle it stands for (chapter 4). The student is within about 1.4° of the teacher on every joint shown.</p>""")}
{dev("Recording: <code>TRANSFER_POLICIES/distill/pm_collect.py</code> (the teacher's answer is taken at line 49; the noisy command is executed at line 55). Reproduce the table: <code>python3 examples/distill_example.py student_g1.npz high5_s0.npz</code>.")}</section>''')

TRAIN_CMD = dev("Training command (from <code>TRANSFER_POLICIES/distill/s100_priors.sh</code>):", "python3 train_student_priors.py --name r7c_mwv3ctl_s100 --lam 0 \\\n  --motion_subset s100_motions.txt --train_motions walk,wave,high5,jumpjack,m500 \\\n  --seed 0 --lastlayer --steps 6000 --tol_q 0.8 --horizon 10 --law_weights 1,1,0.5,0.5")
B.append(ban("PART 1 · CHAPTER 3", "Training the student", "Regression to the teacher's answers, with a body-state manifold in the middle."))
B.append(f'''{ans("The student is trained by stochastic variational inference (Pyro) for 6,000 steps with batches of 1,024. The main term pulls the student's action towards the teacher's. Smaller terms train the 16-number body state, an action-variance head and a next-state head. The best checkpoint on held-out validation steps is kept. Physics priors exist in the code but were <b>off</b> for this student (λ = 0); with them on, the same model scored worse.")}
{fig("network", "Figure 3.1 — The student's driving path. Only these layers are needed to act.")}
<h2>The loss, term by term</h2>
{tbl(["Term", "What it does", "Weight"], [
["action mean", "Gaussian log-likelihood of the teacher's action around the student's mean (σ = 0.1 in standardised units): the copying term", "1"],
["body state z", "16-d latent with a standard-normal prior, KL warmed up from 0 to 1 over the first ~1,800 steps", "β ramp"],
["observation decoder", "rebuilds the 349 inputs from z; gives the “how unusual is this state” distance", "0.05"],
["action variance", "learns how uncertain each joint's answer is (mean detached, so it cannot cost accuracy)", "0.1"],
["next-state head", "predicts the next 64 proprioception numbers from (inputs, z, action)", "1"],
["range and rate laws", "soft penalties for actions beyond 1.2 × the teacher's 99.9th percentile, or jumps beyond 1.5 × the teacher's mean change", "soft"],
["physics priors", "balance, upright, joint limits, follow-the-reference on the predicted next state", "<b>0 for r7c</b>"]], "small")}
{tbl(["Setting", "Value"], [["Optimiser", "Adam via Pyro SVI, 6,000 steps, batch 1,024"], ["Hidden width / latent", "512 / 16"],
["Best validation error", "0.0239 (mean squared action error in units of the teacher's per-joint spread)"], ["Wall time", "126 s"],
["Parameters / file", "1,834,836 / 8.41 MB"], ["Last-layer Laplace", "fitted after training: gives the epistemic uncertainty used by the fall warning"]], "small")}
<h2>How close is the copy?</h2>
{fig("distill_err", "Figure 3.2 — Mean gap between the student's and the teacher's target angle per joint, on clean recorded steps. Trained motions: about 0.6–0.9°. The held-out dance: 6.4°, worst on the ankles and hips.")}
{we("TRAINED AGAINST HELD-OUT", f"""<p>Student vs teacher target angle on every clean step of three recordings (10,000+ steps each):</p>
{tbl(["Recording", "In training?", "Mean gap", "95th percentile", "Worst joints"], [
["high-five", "yes", f"{np.mean(ERR['high5']):.2f}°", "1.90°", "ankle pitch R 1.0°, L 0.9°"],
["jumping jacks", "yes", f"{np.mean(ERR['jumpjack']):.2f}°", "2.53°", "ankle pitch R 1.4°, L 1.3°"],
["dance", "<b>no</b>", f"{np.mean(ERR['dance']):.2f}°", "17.57°", "R ankle pitch 12.9°, R hip pitch 10.0°"]], "small")}
<p>The lesson for a project: copying is near-perfect where the student has seen data, and it degrades where it has not. That is why the 58 tests are all held out, and why the fly-by-wire filter (chapter 10) exists.</p>""")}
{note("WHY THE PRIORS WERE SWITCHED OFF", "With strong physics priors in the loss (λ = 140), the same model (<code>r7_mwpri_s100</code>) passed 0/7 dance runs against 3/7 for this control. A prior says what must not happen, not what to do. In this work physics is applied at run time in the fly-by-wire filter, not in the loss.")}
{TRAIN_CMD}</section>''')

rows = []
for j, n in enumerate(JOINTS):
    rows.append([str(j), n.replace("_", " "), f"{P['pd_action_offset'][j]:+.3f}", f"{P['action_scale'][j]:.3f}", f"{P['kp'][j]:.1f}", f"{P['kd'][j]:.2f}", f"{P['effort_limit'][j]:.0f}", f"{P['ym'][j]:+.3f}", f"{P['ys'][j]:.3f}"])
B.append(ban("PART 1 · CHAPTER 4", "The student as numbers: the .npz and the 29 actions", "Seven matrix multiplies and one line of arithmetic per joint."))
B.append(f'''{ans("The .npz keeps only what drives the robot: input normalisation (349 + 349), the encoder, the 16-number body state, the action trunk, the mean head and the output scaling (29 + 29). That is 1,178,546 numbers. We add five deployment constants per joint: offset, scale, kp, kd and torque limit. The dynamics head, observation decoder and uncertainty factor (920,374 numbers) are left out. Add them back with <code>--monitor</code> if you want the fall warning.")}
<h2>The whole policy</h2>
<pre class="code">xn = clip((x - xm) / xs, -8, 8)                   # 349 standardised inputs
h  = silu(W1 xn + b1);  h = silu(W2 h + b2)       # encoder, 512 wide
z  = Wz h + bz                                    # 16-number body state
h  = silu(W3 [xn, z] + b3); h = silu(W4 h + b4); h = silu(W5 h + b5)
a  = (Wm h + bm) * ys + ym                        # 29 raw actions
q* = offset + scale * a                           # 29 target angles (rad)
tau = clip(kp (q* - q) - kd qdot, -limit, limit)  # what each motor does, 1 kHz</pre>
<p>It runs on a CPU with NumPy alone: no GPU cluster, no GPU at all, and no deep-learning framework. <code>silu(v) = v / (1 + e<sup>−v</sup>)</code>. That is about 1.2 million multiply-adds per decision, or 60 million per second at 50 Hz. A Raspberry Pi-class CPU handles it.</p>
{tbl(["Array", "Shape", "Role"], [["xm, xs", "349, 349", "input mean and spread"], ["enc_0, enc_2", "512×349, 512×512", "encoder"], ["z_mu", "16×512", "body state"],
["body_0, body_2, body_4", "512×365, 512×512, 512×512", "action trunk"], ["mean", "29×512", "action head"], ["ym, ys", "29, 29", "average action and spread"],
["pd_action_offset, action_scale", "29, 29", "action → target angle"], ["kp, kd, effort_limit", "29 each", "motor PD gains and torque caps"]], "small")}
<h2>What the 29 actions mean</h2>
<p>Each raw action <i>a</i> is one joint's command. It maps to a target angle <b>q* = offset + scale × a</b>. The motor then pulls toward q* with stiffness kp and damping kd, capped at the torque limit. The scale is <b>effort limit ÷ kp</b>, so <b>a = 1 means “push with the full torque limit”</b> when the joint is at rest at its offset. The offset is the default standing pose. <i>ym</i> is the student's average action: its typical posture bias.</p>
{tbl(["#", "Joint", "offset (rad)", "scale (rad/a)", "kp (Nm/rad)", "kd (Nm·s/rad)", "limit (Nm)", "ym", "ys"], rows, "small")}
{fig("action_map", "Figure 4.1 — Left: the same action moves the knee, elbow and wrist by different angles because their scales differ. Right: the torque the motor then applies, capped at its limit.")}
{we("ONE JOINT, START TO FINISH", """<p>The left knee in the recorded high-five state (chapter 2). The student's raw action is a = −0.582.</p>
<pre>target   q* = 0.669 + 1.403 × (−0.582) = −0.148 rad
motor    tau = 99.1 × (−0.148 − 0.018) − 6.31 × (−1.407)
             = −16.4 + 8.9 = −7.5 Nm      (well inside the 139 Nm cap)</pre>
<p>The student asks the knee to straighten, and the damping term softens the pull because the knee is already moving that way.</p>""")}
{we("THE STUDENT OFF COURSE: WHAT THE NOISE BOUGHT", """<p>Student vs teacher target angle, mean over all 29 joints, split by the noise level used while recording. Each row is about 10,000 steps.</p>
<table class="small"><tr><th>Noise σ on the executed command</th><th>high-five (trained)</th><th>dance (held out)</th></tr>
<tr><td>0 (on the path)</td><td>0.59° (p95 1.90°)</td><td>6.36° (p95 17.6°)</td></tr>
<tr><td>0.05</td><td>0.86° (p95 2.65°)</td><td>6.42° (p95 17.8°)</td></tr>
<tr><td>0.10</td><td>1.44° (p95 4.23°)</td><td>6.70° (p95 18.5°)</td></tr>
<tr><td>0.20 (pushed well off)</td><td>2.86° (p95 8.14°)</td><td>7.93° (p95 22.3°)</td></tr></table>
<p>Pushed off course on a motion it knows, the student still agrees with the teacher's recovery to under 3° on average. This is the DART data at work: it has seen these recoveries. On the held-out dance the gap is set by the motion being new, and the noise adds only about 1.6° on top.</p>""")}
{we("A HELD-OUT STATE, AND HOW THE STUDENT KNOWS", """<p>A hard step from the held-out dance (step 15,896, clean, 90th percentile of difficulty), set against a hard step from the high-five (step 9,985):</p>
<table class="small"><tr><th>Joint</th><th>dance: teacher q*</th><th>student q*</th><th>gap</th><th>high-five gap</th></tr>
<tr><td>left knee (3)</td><td>+0.844</td><td>+0.693</td><td>8.7°</td><td>1.5°</td></tr>
<tr><td>right ankle pitch (10)</td><td>+0.326</td><td>+0.158</td><td>9.6°</td><td>0.2°</td></tr>
<tr><td>waist pitch (14)</td><td>−0.006</td><td>+0.269</td><td>15.7°</td><td>1.4°</td></tr>
<tr><td>left elbow (18)</td><td>−1.118</td><td>−1.014</td><td>5.9°</td><td>2.9°</td></tr></table>
<p>Now look at the body state z. Its length |z| is 3.08 at the hard high-five step against a median of 2.21 for that motion. At the dance step it is 5.56, and the dance's median is 4.70. The student's own 16 numbers sit further from the familiar surface exactly where its answers are worse. That distance, measured properly (chapter 3: decoder and uncertainty), is the fall warning the FBW filter uses.</p>""")}
<h2>Read the .npz in 15 lines</h2>
<p>This is the whole student, with nothing imported but NumPy. It is <code>examples/read_npz_15_lines.py</code>, and it matches <code>npz_policy.py</code> to 7 × 10<sup>-8</sup> rad.</p>
<pre class="code">import sys, numpy as np                       # usage: read_npz_15_lines.py student_g1.npz recorded.npz
P = np.load(sys.argv[1])                      # 23 arrays, 1,178,546 numbers
silu = lambda v: v / (1 + np.exp(-v))
def act(x):                                   # 349 sensed numbers -> 29 raw actions, 16-number body state
    xn = np.clip((x - P["xm"]) / P["xs"], -8, 8)
    h = silu(P["enc_0_weight"] @ xn + P["enc_0_bias"])
    h = silu(P["enc_2_weight"] @ h + P["enc_2_bias"])
    z = P["z_mu_weight"] @ h + P["z_mu_bias"]
    h = np.concatenate([xn, z])
    for i in (0, 2, 4): h = silu(P[f"body_{{i}}_weight"] @ h + P[f"body_{{i}}_bias"])
    return (P["mean_weight"] @ h + P["mean_bias"]) * P["ys"] + P["ym"], z
x = np.load(sys.argv[2])["X"][0]              # one recorded state
a, z = act(x); q_star = P["pd_action_offset"] + P["action_scale"] * a
tau = np.clip(P["kp"] * (q_star - x[:29]) - P["kd"] * x[29:58], -P["effort_limit"], P["effort_limit"])
print("q* (rad)", q_star.round(3), "\\ntau (Nm)", tau.round(1), "\\n|z| =", np.linalg.norm(z).round(2))</pre>
{dev("Export and verify: <code>python3 export_npz.py r7c_mwv3ctl_s100.pt unified_pipeline.yaml student_g1.npz</code> prints <code>max |numpy - torch| = 7.68e-07 -> PASS</code>. Run: <code>from npz_policy import NpzPolicy; q_star = NpzPolicy('student_g1.npz').targets(x)</code>.")}</section>''')

# ================================================================ PART 2
B.append(part("PART 2", "Porting to a new humanoid", "If the new robot has the G1's shape, the student moves onto it by calculation, with no new training."))

jrows = [[str(j), n.replace("_", " "), ["pitch (y)", "roll (x)", "yaw (z)"][["pitch", "roll", "yaw"].index(n.split("_")[-1])] if n.split("_")[-1] in ("pitch", "roll", "yaw") else "pitch (y)"] for j, n in enumerate(JOINTS)]
SH = json.load(open(os.path.join(HERE, "..", "g1_shape.json")))
for r in jrows:
    s = SH["joints"][JOINTS[int(r[0])] + "_joint"]
    r += [s["parent"].replace("_", " "), f"{s['range'][0]:+.2f} … {s['range'][1]:+.2f}", f"{100 * s['mass_frac']:.1f} %"]
B.append(ban("PART 2 · CHAPTER 5", "What “the same shape” means: the 29 joints", "Divide every length by the height and every mass by the total mass. If what is left matches the G1, the robot has the G1's shape."))
B.append(f'''{ans("Two robots have the same shape when they differ only in size and weight. Same 29 hinge joints, in the same tree, turning about the same axes, through the same angle ranges. Every length is the same fraction of the height, and every link mass is the same fraction of the total mass. Material does not matter. Plastic, wood or aluminium is fine, because only the ratios enter the equations.")}
{fig("joint_tree", "Figure 5.1 — The G1's 29 joints, numbered in action order, in the default pose. Joint 14 (waist pitch) sits at the same point as 13.", 62)}
<h2>The seven conditions</h2>
{tbl(["#", "Condition", "Tolerance used by <code>shape.py</code>"], [
["1", "Topology: the 29 hinge joints below, same parent → child tree, pelvis as the floating root", "exact"],
["2", "Axes: each joint turns about the same local axis", "exact"],
["3", "Limits: same joint ranges in radians (angles never scale)", "0.02 rad"],
["4", "Lengths: every joint position ÷ height matches", "5 %"],
["5", "Masses: every link mass ÷ total mass matches", "5 %"],
["6", "Inertias: every principal inertia ÷ (link mass × height²) matches", "20 %"],
["7", "Motors: rotor inertia, friction and PD gains scale as in chapter 6", "set by the translator"]], "small")}
<p>If conditions 1 and 2 fail, the translation does not apply. The robot needs its motions retargeted and a new student distilled. If only 3–6 drift, the translation still runs, and each drift is a deviation to test (chapter 8).</p>
<h2>The 29 joints</h2>
{tbl(["#", "Joint", "Axis", "Parent body", "Range (rad)", "Link mass share"], jrows, "small")}
<p>The G1 reference: 1.32 m standing height, 33.344 kg (the evaluator model), pelvis {100 * SH['pelvis_mass_frac']:.1f} % and torso {100 * SH['joints']['waist_pitch_joint']['mass_frac']:.1f} % of the mass. The full signature (positions, masses, inertias) is <code>TRANSFER_POLICIES/g1_shape.json</code>.</p>
<h2>The porting manifest: what your robot must match</h2>
<p><code>python3 examples/make_port_manifest.py student_g1.npz g1_shape.json port_manifest_g1.json</code> writes one JSON record per joint, in action order. Each record has the joint, its parent body, its axis, its positive direction, its limits, its standing offset, its action scale, kp, kd, its torque limit and its mass share. Hand this file to whoever wires the robot. A new robot is ready for the student when every line of it checks out.</p>
<p><b>Sign rule:</b> a positive action turns a joint positively about its axis by the right-hand rule, in the parent body's frame. The joint limits are the quickest sign check, because many are lopsided:</p>
{tbl(["Joint", "Limits (rad)", "Sign check"], [
["knees (3, 9)", "−0.09 … +2.88", "bending the knee must read <b>positive</b>; a knee that reads negative when bent has its sign flipped"],
["left hip roll (1) / right hip roll (7)", "−0.52 … +2.97 / −2.97 … +0.52", "mirror images: moving either leg outward must read toward the large end of its range"],
["left / right shoulder roll (16 / 23)", "−1.59 … +2.25 / −2.25 … +1.59", "the same mirror rule for the arms"],
["ankle pitch (4, 10)", "−0.87 … +0.52", "the large end is toes-up or toes-down: check it against the G1 model before the first power-on"]], "small")}
<p><b>Calibration, in order:</b></p>
<ol style="margin:0 0 0 16pt;padding:0;font-size:9.4pt">
<li><b>Order.</b> Map each motor to its action index 0–28. Move one joint by hand and confirm the right index changes in <code>x[0:29]</code>.</li>
<li><b>Zero.</b> Set the encoder so it reads 0 at the G1's zero pose (all joints at 0 rad, not the standing pose).</li>
<li><b>Sign.</b> Apply the sign checks above, joint by joint.</li>
<li><b>Limits.</b> Drive each joint slowly to both hardware stops. The stops must lie at or beyond the manifest limits.</li>
<li><b>Standing offset.</b> Command a = 0 on all joints. The robot should settle in the standing pose (knees +0.669, hips −0.312, ankles −0.363 rad).</li>
<li><b>Gains and caps.</b> Load kp, kd and the torque limits from <code>port_policy.py</code> for your height and mass. Do not use the G1 values.</li>
<li><b>Sensors.</b> Check that the gyro reads in rad/s in the pelvis frame and that the gravity vector reads about (0, 0, −1) when the torso is upright.</li>
<li><b>Loop rate.</b> Run the policy at 50/√s Hz and the PD loop at the matching rate (chapter 6).</li></ol>
<h2>Porting to Isaac: the simulator manifest</h2>
<p>The same manifest moves the policy from MuJoCo into <b>NVIDIA IsaacLab</b>, the simulator the teacher was trained in. This is a port with s = 1: same robot, same numbers, different physics engine. The <code>simulators</code> block of <code>port_manifest_g1.json</code> holds what changes.</p>
{tbl(["Item", "MuJoCo (this book's runs)", "IsaacLab", "What to check"], [
["Robot asset", "<code>mjcf/g1_holo_compat.xml</code>", "the same MJCF, converted to USD by ProtoMotions", "29 hinge joints with the same names, axes and limits"],
["Joint order", "the manifest's index 0–28", "IsaacLab's own internal order", "<b>map by joint name, never by position</b>; ProtoMotions builds this map (<code>build_isaaclab_joint_name_map</code>)"],
["Physics rate", "1,000 Hz, 20 physics steps per decision", "200 Hz, 4 physics steps per decision", "the policy stays at 50 Hz"],
["Motors", "position PD with the manifest's kp, kd and torque caps", "IsaacLab's built-in PD with the same kp, kd and caps", "a = 0 holds the standing pose in both"],
["Orientation", "quaternions as ProtoMotions reads them", "xyzw (IsaacLab 3)", "the gravity reading is about (0, 0, −1) standing upright"],
["Floor friction", "1.0", "1.0 (evaluation setting)", "no randomisation in the exam"],
["How to run", "ProtoMotions evaluator, <code>--simulator mujoco</code>", "the same evaluator, <code>--simulator isaaclab</code>", "nothing else in the command changes"]], "small")}
<p><b>Isaac checklist, in order:</b></p>
<ol style="margin:0 0 0 16pt;padding:0;font-size:9.4pt">
<li><b>Name map.</b> Print IsaacLab's joint names and check that each maps to the manifest's index by name. All 29 must map, and none may map twice.</li>
<li><b>Stand.</b> Send a = 0 for 2 s. The robot must hold the standing pose (knees +0.669, hips −0.312, ankles −0.363 rad).</li>
<li><b>Same state, same inputs.</b> Put both simulators in the same standing state and build the 349 inputs in each. Joint angles, gravity and the reference blocks must agree. Any difference points to a mapping or sign error.</li>
<li><b>Same answer.</b> Feed both input vectors to the .npz. The 29 actions must agree to float rounding.</li>
<li><b>Short motion.</b> Run one gesture (a wave) in both. Expect small differences from contact physics, not from the policy.</li>
<li><b>Full exam.</b> Run the 58 held-out tests with <code>--simulator isaaclab</code> and report the paired count against MuJoCo.</li></ol>
<p>IsaacLab needs an NVIDIA RTX GPU to simulate. The policy itself is unchanged. The same <code>.npz</code> runs in NumPy whichever engine is the exam room.</p></section>''')

mrows = []
for j in (0, 1, 3, 4, 12, 13, 15, 18, 19, 20):
    mrows.append([f"{j} {JOINTS[j].replace('_', ' ')}", f"{P['kp'][j]:.1f} → <b>{Q['kp'][j]:.2f}</b>", f"{P['kd'][j]:.2f} → <b>{Q['kd'][j]:.3f}</b>",
                  f"{P['effort_limit'][j]:.0f} → <b>{Q['effort_limit'][j]:.2f}</b>", f"{PEAK[j]:.1f} → <b>{PEAK[j] * F['speed']:.1f}</b>"])
B.append(ban("PART 2 · CHAPTER 6", "The calculated translator", "Three scale factors, one table of rules, no training."))
B.append(f'''{good("WITHOUT GPU CLUSTERS", "Porting is mathematics: scaling by dynamic similarity. There is no retraining, so moving the student onto a new robot needs no GPU cluster, and in fact runs on a laptop CPU.")}
{ans("Choose the new height and mass. Then s = height ÷ 1.32 m, m = mass ÷ 33.344 kg, and time scales by √s because gravity is the same on both robots. In these units the new robot's equations of motion are the G1's. The student runs unchanged if its velocity inputs are multiplied by √s, its target angles are used as they are, the motors are scaled by m·s, and the control loop runs √s times faster in clock time.")}
<h2>Why it is exact, in five lines</h2>
<p>A rigid robot obeys <b>M(q) q̈ + C(q, q̇) q̇ + g(q) = τ + contact forces</b>. Scale lengths by s, masses by m and time by √s:</p>
<pre class="code">inertia terms   M q̈       ~ (m s²) × (1/s)       = m s
gravity terms   g(q)       ~ m × g × s            = m s     (g unchanged)
contact forces  F × lever  ~ (m g) × s            = m s
so every torque scales by m s, and angles (q) do not scale at all
velocities      q̇ ~ 1/√s   so the policy must see q̇ × √s to see G1 numbers</pre>
<p>Every term picks up the same factor m·s, so the motion is identical once time is stretched by √s. Height and mass are independent. A dense 1 ft robot and a light 1 ft robot both work, only with different motor torques.</p>
<h2>The rules</h2>
{tbl(["Quantity", "Rule", "1 ft, 10 kg"], [
["Joint angles, gravity, reference rotations (inputs)", "unchanged", "—"],
["Joint velocities, gyro, reference velocities (inputs)", "× √s before the network", f"× {F['sqrt_s']:.4f}"],
["Previous targets (input), target angles (output)", "unchanged", "—"],
["Network weights", "unchanged", "—"],
["kp (stiffness)", "× m s", f"× {F['kp']:.4f}"],
["kd (damping)", "× m s √s", f"× {F['kd']:.4f}"],
["Torque limits", "× m s", f"× {F['torque']:.4f}"],
["Rotor inertia (armature)", "× m s²", f"× {F['armature']:.5f}"],
["Joint friction", "× m s", f"× {F['friction']:.4f}"],
["Control loop rate", "× 1/√s", f"50 → <b>{F['control_hz']:.1f} Hz</b>"],
["Physics step (simulation)", "× √s", f"1 → {F['time']:.3f} ms"],
["Reference motion", "positions × s, played 1/√s faster", f"{F['speed']:.2f}× faster"],
["Joint speeds the motors must reach", "× 1/√s", f"× {F['speed']:.2f}"],
["Pass rule of the tracking test (0.5 m body error)", "× s", f"{0.5 * F['s'] * 100:.1f} cm"]], "small")}
{fig("scaling", "Figure 6.1 — Left: the knee torque cap against height, for a 10 kg robot and for a robot as dense as the G1. Right: the control rate needed for an exact port.")}
{we("THE MOTOR SHEET FOR 1 FT, 10 KG", f"""<p>s = {F['s']:.4f}, m = {F['ms']:.4f}, torque factor m·s = <b>{F['torque']:.4f}</b>, time factor √s = {F['sqrt_s']:.4f}. Peak speeds are the 99.5th percentile of the teacher's joint speeds over the 100-motion recordings, × {F['speed']:.2f}.</p>
{tbl(["Joint", "kp (Nm/rad)", "kd (Nm·s/rad)", "Torque cap (Nm)", "Speed p99.5 (rad/s)"], mrows, "small")}
<p>Reading it as a shopping list: knees and hip-roll motors need about <b>9.6 Nm</b> and <b>{PEAK[3] * F['speed']:.0f} rad/s</b>. Ankles need 3.5 Nm, shoulders and elbows 1.7 Nm, and wrists 0.35 Nm. The control loop runs at {F['control_hz']:.0f} Hz.</p>""")}
{we("THE SAME KNEE, ON THE SMALL ROBOT", f"""<p>The knee of chapter 4, now on the 1 ft robot in the matching state. The robot's encoder reads {-1.407 / F['sqrt_s']:.3f} rad/s, because it moves {F['speed']:.2f}× faster. The translator feeds the network {-1.407 / F['sqrt_s']:.3f} × {F['sqrt_s']:.4f} = −1.407. The network gives the same a = −0.582, so the same target q* = −0.148 rad.</p>
<pre>tau = {Q['kp'][3]:.3f} × (−0.166) − {Q['kd'][3]:.4f} × ({-1.407 / F['sqrt_s']:.3f}) = {Q['kp'][3] * -0.166 - Q['kd'][3] * (-1.407 / F['sqrt_s']):.3f} Nm
    = −7.5 Nm × {F['torque']:.4f}  (the G1 torque, scaled)</pre>""")}
{dev("<code>python3 port_policy.py student_g1.npz --height 0.305 --mass 10 --out student_1ft_10kg.npz --peak-speeds examples/g1_peak_speed_p995.json</code> writes the ported .npz, with weights unchanged, scaled kp/kd/limits and a header holding <code>vel_in_scale</code> and <code>control_hz</code>, and prints the motor sheet. <code>NpzPolicy</code> applies <code>vel_in_scale</code> itself.")}</section>''')

B.append(ban("PART 2 · CHAPTER 7", "Working example: a 1 ft, 10 kg humanoid", "Two robots, one student, one trajectory."))
B.append(f'''{ans(f"We build the 1 ft, 10 kg robot in MuJoCo by scaling every constant of the G1 model. We run the ported student on it at {F['control_hz']:.0f} Hz and the original student on the G1 at 50 Hz. Both stand for 3 s and take a sideways shove on the pelvis at 1.0 s: 60 N for 0.1 s on the G1, and the same shove scaled on the small robot. Compared at matching instants, the joint angles never differ by more than {GAP:.0e} rad, and every joint's peak torque is exactly {F['torque']:.4f} × the G1's.")}
{fig("port_demo", "Figure 7.1 — Left: pelvis sideways motion in G1 units. The ported robot (dashed) lies on the G1 (thick). The amber line runs the small robot's loop at 50 Hz instead of 104 Hz. Right: the largest joint-angle gap between the two exact runs.")}
{we("THE RUN, AS PRINTED", f"""<pre class="log">G1 33.344 kg, 1.32 m  ->  port 10.0 kg, 0.305 m:  s = 0.2311, ms = 0.2999, control 104.0 Hz
exact port (control 104.0 Hz):  150 matched control steps
  t_G1 0.5 s | G1 pelvis y +0.0018 m, z 0.7847 m | port pelvis/s y +0.0018, z 0.7847 | max joint diff 1.07e-10 rad
  t_G1 1.0 s | G1 pelvis y +0.0005 m, z 0.7870 m | port pelvis/s y +0.0005, z 0.7870 | max joint diff 1.81e-10 rad
  t_G1 1.2 s | G1 pelvis y +0.0291 m, z 0.7870 m | port pelvis/s y +0.0291, z 0.7870 | max joint diff 1.36e-08 rad
  t_G1 1.5 s | G1 pelvis y +0.0330 m, z 0.7865 m | port pelvis/s y +0.0330, z 0.7865 | max joint diff 6.44e-09 rad
  t_G1 2.0 s | G1 pelvis y -0.0087 m, z 0.7880 m | port pelvis/s y -0.0087, z 0.7880 | max joint diff 4.72e-09 rad
  t_G1 3.0 s | G1 pelvis y +0.0047 m, z 0.7889 m | port pelvis/s y +0.0047, z 0.7889 | max joint diff 6.67e-08 rad
  peak torque ratio port/G1 per joint: min 0.0693  max 0.0693  (predicted ms*s = 0.0693)
  G1 peak knee torque 22.8 Nm  ->  port 1.58 Nm
  outcome: G1 stands, port stands
  deviation (a): port control at 50 Hz: stands, peak sideways sway 0.0332 (G1 units, G1 itself 0.0342)
  deviation (b): torque caps -30 %: stands, peak sideways sway 0.0342 (G1 units, G1 itself 0.0342)</pre>
<p>Reading it: the pelvis is 3.3 cm off centre in G1 units after the shove. On the small robot that is 3.3 × 0.231 = 0.77 cm. Standing and recovering needs 1.58 Nm at the knee, far below the 9.6 Nm cap, so the 30 % lower caps change nothing in this test. The 50 Hz loop also stands. Those two deviations matter in the harder motions of chapter 9.</p>""")}
<h2>The shape check on three robots</h2>
<pre class="log">1) ideal 1 ft / 10 kg copy:
shape check: SAME SHAPE: translation exact

2) realistic build (shin and forearm links +60 % mass, torso -15 %):
shape check: SAME TOPOLOGY: translation runs, listed items are deviations to test
  masses (29): ... left_knee_joint link: 8.78 % of mass vs 5.79 % ...
  inertias (4): left_knee_joint link: 37 % off; right_knee_joint link: 37 % off; ...

3) 25-joint robot (no wrist pitch/yaw):
shape check: DIFFERENT SHAPE: translation does not apply (retarget + re-distil)
  missing (4): left_wrist_pitch_joint; left_wrist_yaw_joint; right_wrist_pitch_joint; right_wrist_yaw_joint</pre>
{dev("<code>G1_MJB=g1_eval_model.mjb python3 examples/port_demo.py student_g1.npz student_1ft_10kg.npz</code> takes 8 s on the laptop. <code>python3 examples/shape_example.py</code> prints the three checks. <code>scale_model.py</code> builds the scaled MuJoCo robot: lengths, masses, inertias, contact time constants and widths, actuator gains, limits, armature, friction and time step.")}</section>''')

B.append(ban("PART 2 · CHAPTER 8", "What stops being exact, and how to test it", "Every real-robot difference is the same as one change to the G1, testable in NVIDIA's own evaluator."))
B.append(f'''{ans("A real 1 ft robot will not be a perfect copy. Its loop rate, motors and mass layout will differ. Each difference translates back into a change of the G1. So the full 58-test protocol in ProtoMotions' own evaluator measures its effect before anything is built.")}
{tbl(["Real-robot deviation", "The equivalent G1 run", "Status"], [
["Control loop at 50 Hz instead of 104 Hz (1 ft robot)", "G1 decided every 41.6 ms (24 Hz); the target is held in between", A("NEXT RUN")],
["Control loop at 50 Hz instead of 70.7 Hz (0.65 m robot)", "G1 decided every 28 ms (35.7 Hz, HOLD 7)", G("MEASURED") + " chapter 9"],
["Motor torque cap C (Nm)", "G1 cap C ÷ (m s)", "harness ready"],
["Motor speed limit", "G1 speed limit × √s", "harness ready"],
["Mass layout (motors at joints, light shells)", "G1 link masses moved the same way", "shape.py lists it"],
["Rotor inertia, friction, backlash", "same changes, scaled, on the G1", "to run"],
["Sensor and bus latency L (ms)", "G1 latency L ÷ √s", "to run"],
["Different joint count or limb proportions", "not a translation: retarget the motions and distil a new student", "—"]], "small")}
<h2>How the slower-loop test is done</h2>
<p>The evaluator's tick is raised to 250 Hz, with physics and PD still at 1 kHz. The student decides every HOLD ticks and its target is held in between. HOLD 5 is 50 Hz, the baseline in the same harness. HOLD 7 is 28 ms, the 0.65 m robot's 50 Hz loop. The reference look-ahead stays at 20, 40, 80 and 160 ms, and the evaluation window stays at 12 s. Nothing in ProtoMotions, the student or the filter is edited. Only configuration overrides and hooks are used.</p>
{note("ONE CAUTION FOR STUDENTS", "A dance is chaotic. Two runs that agree to 10<sup>-5</sup> at step 10 can end differently by 0.8 s, from float rounding alone. Compare arms that ran in the same harness (paired), and count over all 58 tests. One pass or fail on one clip proves nothing.")}</section>''')

# ================================================================ PART 3
B.append(part("PART 3", "Results", "ProtoMotions' own evaluator, MuJoCo on a CPU, 58 motions the student never trained on."))
B.append(ban("PART 3 · CHAPTER 9", "The 58 held-out tests, at 50 Hz and 35 Hz", "Student alone, student with the physics fly-by-wire filter, and the student at a slower loop."))
B.append(f'''{ans(f"The 58 tests are the held-out dance clip 7 times (clean, then action noise 0.1 and 0.2 with 3 seeds each), 21 held-out familiar motions, and 30 held-out generated dances. The student alone passes 40/58. With the physics fly-by-wire filter it passes 58/58. Run at 35 Hz, which is the 0.65 m robot's 50 Hz loop, it passes " + (f"<b>{H7[3]}/58</b> against {H5[3]}/58 at 50 Hz in the same harness. The slower loop did not cost anything." if H7 and H5 else "(running)."))}
{fig("results", "Figure 9.1 — Tests passed of 58. Grey and amber: the paired control-rate test on this laptop, 28 November 2026.")}
{tbl(["Run", "Dance clip (7)", "Familiar (21)", "Dances (30)", "Total", "Notes"], [
["Student alone, 50 Hz", "3", "17", "20", "<b>40/58</b>", "original runs"],
["+ FBW version A", "5", "18", "24", "47/58", ""],
["+ FBW envelope D", "7", "21", "30", "<b>58/58</b>", "physics check every step, offline (about 3 s per correcting step)"],
["+ FBW_2 (gated by the student's own warning)", "7", "21", "30", "<b>58/58</b>", "look-ahead on 21 % of steps; median decision 2.6 ms"],
hrow("Student alone, 50 Hz (hold harness)", H5, "HOLD 5, paired baseline."),
hrow("Student alone, 35 Hz (hold harness)", H7, "HOLD 7 = 0.65 m robot at 50 Hz."),
hrow("Student + FBW_2, 35 Hz", H7F2, "HOLD 7 with the gated filter.")], "small")}
<h2>What the 35 Hz result means for porting</h2>
<p>A 0.65 m robot of the G1's shape should, for an exact port, run its loop at 70.7 Hz. Running it at a plain 50 Hz equals the G1 at 35.7 Hz. The paired test shows the student is not hurt by that: {f"{H7[3]}/58 against {H5[3]}/58" if H7 and H5 else "see the table"}. The gain sits in the dance clip ({f"{H7[0]}/7 against {H5[0]}/7" if H7 and H5 else ""}) and the generated dances ({f"{H7[2]}/30 against {H5[2]}/30" if H7 and H5 else ""}). The familiar motions dropped slightly ({f"{H7[1]}/21 against {H5[1]}/21" if H7 and H5 else ""}). The 50 Hz harness baseline (38/58) sits 2 below the original 40/58 because the dance clip is rounding-chaotic. The paired comparison is the honest one. {f"With MW fly-by-wire 2 on the same 35.7 Hz loop the small robot scores <b>{H7F2[3]}/58</b> ({H7F2[1]}/21 familiar, {H7F2[2]}/30 dances, {H7F2[0]}/7 dance clip). On the familiar motions and dances the gate opens on 12–17 % of decisions and the filter changes the action on 5–8 %; the student flies the rest. The G1 at 50 Hz reaches 58/58, so the slower loop costs at most 2 tests with the flight computer on." if H7F2 else ""}</p>
<p>For the 1 ft robot, a 50 Hz loop equals the G1 at 24 Hz (HOLD 10). That is the next run of the same harness. Alternatively the small robot runs its loop at 104 Hz, which a microcontroller-plus-CPU stack can do.</p></section>''')

FBW_ARCH = """ 349 sensed numbers x
        │
        ▼
 MW student (pilot, frozen) ──► target T_pilot = offset + scale·a      16-number body state z
        │                                                                epistemic uncertainty epi
        ▼
 ┌─ GATE: is the student's own warning on?  epi > 0.0136 ─────────────────────────────┐
 │  no  → send T_pilot unchanged                       (about 79 % of steps, 2.6 ms)  │
 │  yes → FLIGHT COMPUTER (envelope D)                                                │
 │        1. copy the world into a private, exact MuJoCo model of the robot           │
 │        2. roll 64 candidate commands 20 steps (0.4 s) ahead, 4 noise draws each,   │
 │           with the student reacting inside every simulated future                  │
 │        3. score each future: capture point, torso tilt, predicted fall,            │
 │           plus how far it strays from the student's own command                    │
 │        4. pilot's plan inside the envelope → pass it; otherwise send the           │
 │           cost-weighted blend of the best corrections (MPPI, 2 refinement passes)  │
 │        5. follow-through: keep control until the look-ahead needs no correction    │
 │           AND the warning is quiet, 10 steps in a row                              │
 └────────────────────────────────────────────────────────────────────────────────────┘
        │
        ▼
 target sent ──► 1 kHz PD on the motors"""
B.append(ban("PART 3 · CHAPTER 10", "The role of MW: the student's own warning and the FBW_2 flight computer", "The student flies. MW knows when it is unsure, and exact physics takes over only then."))
B.append(f'''{ans("MW, the Modak–Walawalkar framework (chapter 1), treats a robot's states as points on a manifold shaped by its physics, with Bayesian uncertainty on top and the governing equations as iron-clad priors. It plays three roles in this stack. First, it shapes the student: the 349 inputs pass through a 16-number body state on a learned manifold. Second, it gives the student a <b>calibrated sense of its own doubt</b>: a Bayesian last layer whose uncertainty rises before a fall, with AUROC 0.987. Third, it supplies the <b>iron-clad prior</b>: the robot's exact equations of motion, used at run time by a fly-by-wire flight computer. <b>FBW_2</b> joins the second and third roles. The student's own warning decides when the flight computer acts. On the 58 held-out tests it lifts the student from <b>40/58 to 58/58</b>. It rescues 18 tests, makes none worse, and runs the physics look-ahead on only 21 % of steps.")}
<h2>MW, the Modak–Walawalkar framework, in this chapter</h2>
<p>The framework has three working parts, and this chapter uses all three together. The <b>manifold</b> is the surface of states the robot can safely be in. The student's 16-number body state locates the robot on it. The <b>Bayesian layer</b> puts calibrated uncertainty on the student's answers, so the model knows when it is off the surface it learned. The <b>iron-clad priors</b> are laws that cannot be broken: the equations of motion, the capture point inside the feet, the joint limits. MW does not ask a network to learn these laws. It applies them exactly, at run time. FBW_2 is the three parts wired together. The Bayesian layer spots the danger, the priors check the futures, and the manifold defines what “safe” means.</p>
<h2>The fighter-jet idea</h2>
<p>A modern fighter is unstable by design. The pilot states an intent. The flight computer holds an exact model of the airframe and keeps the aircraft inside its flight envelope, overruling the pilot only as much as needed. Here the pilot is the distilled student. The airframe model is a private copy of the robot's MuJoCo model, with contacts, friction, gravity and the position actuators, stepped exactly like the real control step. The flight envelope is the set of states a standing humanoid can recover from. The teacher is never asked anything. The flight computer works from physics alone.</p>
<h2>Architecture</h2>
<pre class="code">{FBW_ARCH}</pre>
<h2>The envelope: which laws, how strict</h2>
{tbl(["Law", "Limit (envelope D)", "Weight in the cost", "What it protects"], [
["Capture point", "within 5 cm of the support area of the feet", "50", "balance: where the body would come to rest if it stopped now"],
["Torso upright", "within 50° of vertical", "50", "the trunk does not fold over"],
["Predicted fall", "pelvis below 0.45 m or uprightness below 0.5", "1,000 per remaining step", "the evaluator's own fall rule"],
["Pelvis height, spin", "off", "0", "–"],
["Step in", "only when the pilot's expected violation exceeds 1.0 (“quiet”)", "–", "the pilot is left alone near the envelope's centre"]], "small")}
<p>The whole MW fly-by-wire 2 safety layer runs on a laptop CPU, one core per job, with no GPU cluster. Its look-ahead is plain MuJoCo on the processor. The look-ahead model is exact: its one-step prediction matches the world to 10<sup>-7</sup>. So every correction is made against the real equations of motion, not a learned guess.</p>
<h2>The warning that opens the gate</h2>
{tbl(["Fall signal (fall within 25 steps, all 58 tests)", "AUROC"], [
["<b>epistemic uncertainty epi</b> (Bayesian last layer)", "<b>0.987</b>"],
["MW manifold distance", "0.915"],
["aleatoric (action-variance head)", "0.898"]], "small")}
<p>The gate threshold, epi > 0.0136, is the 95th percentile of epi on the student's <b>training</b> states. It was never tuned on the exam. At that threshold the warning is on for 99 % of the steps that come before falls, and it fires about 0.2–0.8 s ahead. That lead time is the flight computer's budget.</p>
<h2>How many motions it helps</h2>
{tbl(["Version", "Dance clip (7)", "Familiar (21)", "Dances (30)", "Total", "Physics look-ahead runs on"], [
["Student alone", "3", "17", "20", "40/58", "–"],
["A: predicted falls only", "5", "18", "24", "47/58", "every step"],
["B: falls + tilt, no capture point (dance clip only)", "4", "–", "–", "4/7", "every step"],
["<b>D: full envelope</b>", "7", "21", "30", "<b>58/58</b>", "every step (3.1 s median per step, offline)"],
["FBW_2, 10-step latch", "7", "21", "29", "57/58", "gated"],
["<b>FBW_2 + follow-through</b>", "7", "21", "30", "<b>58/58</b>", "<b>21.3 % of steps; median 2.6 ms per decision</b>"]], "small")}
<p>Paired per motion, against the student alone: <b>18 rescued</b> (4 on the dance clip, 4 familiar, 10 generated dances), <b>0 made worse</b>, 40 that passed both ways. The capture-point law is the one that matters. Without it (B) the dance clip drops to 4/7. With it, almost every takeover on the dance runs comes from the capture point, well before a fall is predicted.</p>
<p>Follow-through was the owner's fix. With a plain 10-step latch, one generated dance (<code>dance_009_00</code>) still fell, at step 368 instead of step 173. Keeping control until both the physics and the student agree that all is calm closed it. The full 58-test rerun with the fix is 58/58.</p>
{we("WHAT THE GATE SAVES", """<p>Same laptop, envelope D with the gate always open, against FBW_2 on all 58 tests:</p>
<pre>                       median per step   mean per step   steps within 20 ms
D, always on               3,125 ms          1,856 ms            0 %
FBW_2, gated                  2.6 ms            540 ms           79-83 %</pre>
<p>On a typical step the student flies alone, and the decision takes 2.6 ms, inside the 20 ms budget of a 50 Hz loop. On the familiar motions the gate is open only 11.8 % of the time. On the dance clip at the heaviest noise (0.2) it is open 82–92 %, because there the robot really is in trouble most of the time.</p>""")}
<h2>General guidelines: how to build an MW flight computer for any robot</h2>
{tbl(["#", "Guideline", "Why (measured here)"], [
["1", "Put physics at <b>run time</b>, not in the training loss", "the same laws as a loss (λ = 140): dance clip 0/7; as a run-time envelope: 7/7"],
["2", "Never edit the pilot. Edit only the target the motors see, and only as much as needed", "0 of 58 tests made worse"],
["3", "Make the look-ahead model <b>exact</b>: the robot's own equations, the same control step", "prediction error 10<sup>-7</sup>, so corrections are trusted"],
["4", "Keep the pilot <b>in the loop</b> inside every simulated future", "the correction is judged on how the student will actually react to it"],
["5", "Guard balance first: the capture point inside the feet", "without it, 4/7 on the dance clip; with it, 7/7"],
["6", "Let the student's <b>own uncertainty</b> open the gate, with a threshold set on training states only", "AUROC 0.987; physics runs on 21 % of steps instead of 100 %"],
["7", "Hand control back only when <b>both</b> physics and the warning are calm (follow-through)", "57/58 → 58/58"],
["8", "Score everything as paired counts: rescued, made worse, both pass, both fail", "18 / 0 / 40 / 0 is the claim, not a single clip"]], "small")}
<h2>The frontier</h2>
<p>The gated steps are where the work is. When the warning is on, a decision takes a mean of 3.2 s on this laptop, so the flight computer is real time on most steps but not yet on every step. Three levers are already identified. One noise draw instead of four at noise 0, where all four are identical, gives the same decisions at a quarter of the cost. A smaller candidate count and horizon on gated steps is the second. The third is to spread the search across the warning's 0.2–0.8 s lead time instead of finishing it inside one 20 ms step. The look-ahead has also been written in C (<code>fbw_kernel</code>), checked exact against the Python version, as the base for this. The 35 Hz run with FBW_2 (chapter 9) tests the same flight computer at the 0.65 m robot's loop rate.</p>
{dev("Code, all in <code>TRANSFER_POLICIES/fbw/</code>: <code>fbw.py</code> (flight computer, envelope D), <code>fbw_2.py</code> (the gate and follow-through), <code>pm_eval_fbw2.py</code> (evaluator hook), <code>kernel/fbw_kernel.cpp</code> (the look-ahead in C). Scripts: <code>scripts/fbw_D_full.sh</code> (D, 58/58), <code>scripts/fbw2_followthru.sh</code> (FBW_2, 58/58). Paths: <code>source env.sh</code>. D settings for the 58/58 run: H = 20, N = 64, S = 4, quiet = 1.0, capture point and upright weight 50, fall weight 1,000.")}</section>''')

# ================================================================ PART 4
B.append(part("PART 4", "The calculated-policy challenge", "Replace the learned student with a policy that is calculated from physics, end to end, with no GPU anywhere in making or running it."))
B.append(ban("PART 4 · CHAPTER 11", "A fully calculated policy: build the .npz equivalent, validate it on Isaac", "The student shows which decisions are needed. Physics supplies the numbers. The challenge is open."))
B.append(f'''{ans("This book gives you a <b>translator</b>: the distilled student moves onto any smaller or larger humanoid of the <b>same shape</b> by calculation, with no new training (chapters 5–7). The shape restriction is the price of borrowing NVIDIA's teacher, because the teacher only ever learned the G1. A fully <b>calculated policy</b>, run on a CPU, removes that restriction: every number comes from the new robot's own equations of motion, so its shape can be anything. We have built the first version and measured it. Gestures work; walking does not yet. It is packaged as an <code>.npz</code> with the student's contract (349 in, 29 out, the same offsets, scales and gains), and it sits the same 58-motion exam, first in MuJoCo on a CPU and then in <b>NVIDIA Isaac</b>, the simulator the teacher was trained in. The steps below are the route, and we set them as an open challenge.")}
<h2>What the translator gives, and what a calculated policy adds</h2>
{tbl(["", "This book: the translator", "Next step: fully calculated on a CPU"], [
["Robots it serves", "any height and mass of the G1's <b>shape</b> (same 29 joints, axes, limits and proportions)", "<b>any shape</b>: other joint counts, limb ratios, feet"],
["Where the numbers come from", "the NVIDIA teacher, through the distilled student, rescaled by dynamic similarity", "the new robot's own equations of motion"],
["GPU needed", "none to port or run; the teacher's GPU work was done once, by NVIDIA", "none at all"],
["Status", "done and verified (chapter 7: matches the G1 to float rounding)", "first version: 12/58; route and challenge below"]], "small")}
<h2>A new shape today: possible, and a one-time job</h2>
<p>You can already put this method on a robot of a <b>different</b> shape. It means doing once, for that shape, what NVIDIA and we did for the G1:</p>
<ul><li><b>New data.</b> Retarget the motion library to the new body: its joints, its limb lengths, its feet.</li>
<li><b>New policy and teacher.</b> Train a teacher for the new body (reinforcement learning on GPUs), then distil a student from it as in chapters 2–3. That is 126 s once the teacher exists.</li>
<li><b>New physics calculations.</b> A new shape signature, new motor gains and limits, and a new fly-by-wire model, all from the new robot's model file.</li>
<li><b>Isaac validator changes.</b> A new robot asset with its own joint-name map, PD gains and contact bodies, and a new 58-motion exam retargeted to that body.</li></ul>
<p>None of this is critical for a team. It is a once-in-a-lifetime exercise for any one shape: after it, every size of that shape ports by calculation, exactly as the G1 does in this book. What the CPU-only calculated policy adds is that even this one-time GPU step disappears. That is the next step, and it widens access further still: any lab with a laptop could bring up any humanoid it can build.</p>
<h2>Where it stands today</h2>
{tbl(["Policy", "How its numbers are made", "Size", "58 tests", "Per task (56 motions, each alone)"], [
["NVIDIA teacher", "PPO in IsaacLab, data-centre GPUs", "5.6 M numbers", "58/58", "–"],
["MW student alone", "copied from the teacher, 126 s", "1.18 M numbers", "40/58", "–"],
["<b>Calculated policy</b> <code>calc_band</code>", "physics only: balance law, contact forces, rigid-body dynamics", "1.8 kB", "<b>12/58</b>", "<b>14/56</b>: gestures 7/8, everyday 3/5, dance 4/31, exercise 0/4"],
["Walking (its own track)", "same calculated policy", "–", "–", "<b>locomotion 0/8</b>: walk, fast walk, backward, circle, turn, stop, sidestep, walk clip"]], "small")}
<p>The calculated policy already does what nobody taught it: it points, waves, salutes, crosses its arms, picks something up from the floor, pulls a rope, catches a ball, and gets through four dances. Each 50 Hz step it reads only the 349 numbers. It estimates tilt and body speed, plans which feet carry the load, solves for foot forces inside the friction cone, steers the capture point back inside the feet, and turns the required forces into joint torques through the exact rigid-body equations. Then it converts those torques into the PD target that the robot's motors expect.</p>
<h2>Why 1.8 kB is not enough, measured</h2>
<p>We measured how the student decides. At 551 teacher states we took its local gain, the change in each joint target per change in each input. The answer is a different kind of controller from ours:</p>
{tbl(["Property", "MW student", "calc_band"], [
["Off-diagonal share of joint feedback", "<b>90 %</b> (every joint listens to every other)", "joint-by-joint PD plus a support solve"],
["Legs listening to body tilt", "<b>2.9</b> (strong)", "small"],
["Legs listening to joint speed", "0.09 (almost unused)", "large, through a target held for 20 ms"],
["Gain matrices needed to explain it", "1 → 62 %, 8 → 83 %, 32 → 91 %, <b>128 → 97 %</b>", "one fixed law"]], "small")}
<p>So the student is a smooth, cross-coupled, tilt-driven feedback law that changes with the situation, and about a hundred gain matrices describe almost all of it. Our dances are lost to exactly the missing piece. Every 1-second piece of a dance works when we restart it from the teacher's state (218 of 242 pieces), but over 1–3 s the torso pitch rocks with growing swing, and the robot falls backward. The fix is more calculated rules, not a network.</p>
<h2>Can physics calculate those matrices? The first evidence</h2>
<p>Yes. Linearise the evaluator's own 20 ms control step (1 kHz PD, target held, MuJoCo contacts) at a teacher state, and solve the discrete LQR problem. At two dance states the robot left alone is unstable (growth factor 1.059 and 1.050 per step). Under the calculated gains it is stable (0.991). The calculated matrices come out cross-coupled (79 % and 87 % off-diagonal) and with strong tilt-to-leg feedback (14.0 and 27.4), the same structure as the student's. With the teacher's targets as feed-forward, these gains track a dance for 3 s within 4–9 mm. The remaining gap is our own feed-forward, which is 0.16–0.25 rad off. That is step 4 below.</p>
<h2>The route, step by step</h2>
{tbl(["Step", "What to do", "How you know it worked"], [
["1 · Fix the contract", "Same 349 inputs, same 29 raw actions, same offsets, scales, kp, kd, torque limits and 50 Hz loop as <code>student_g1.npz</code>. Anything that reads the student can then read your policy.", "the chapter 4 worked example runs unchanged on your file"],
["2 · Map the decisions", "Use the student only as a map: measure its local gains at teacher states, and cluster them. This tells you <i>which</i> rules are needed, not their values.", "k clusters explain ≥ 95 % of the student's gains"],
["3 · Calculate each rule", "Per cluster: linearise the robot's own control step at that state and solve discrete LQR. One rule is a 29 × 67 gain matrix (pelvis height, roll, pitch, 29 joints, 35 speeds) plus its operating point.", "closed loop stable (growth factor < 1) at every rule's state"],
["4 · Calculate the feed-forward", "Reference inverse dynamics or iLQR over the four look-ahead blocks: the torques the motion itself needs, legs, waist and base reaction included.", "3 s dance tracking within 1 cm, with no teacher targets used"],
["5 · Build the library", "Five contact modes (both feet flat, left, right, heel off, toe off) × about 20 posture clusters, pruned to about 96 rules: foot rules, bend and lean rules, torso rules, arm-load rules. About 8.4 kB each, about 800 kB in all.", "every recorded teacher state has a rule within its posture key range"],
["6 · Package the .npz", "Arrays: the rule keys, the K matrices, the operating points, plus the step 1 constants. The runtime picks the two nearest rules in the current contact mode and blends them by distance, so the policy is smooth.", "a NumPy runner under 100 lines, no PyTorch, no GPU"],
["7 · Validate in MuJoCo", "1-second and 2-second segment ladders first, then full runs, then NVIDIA's ProtoMotions evaluator on the 58 held-out tests and the 56 per-task motions, on a CPU.", "paired count against <code>calc_band</code> (12/58) and the student (40/58); walking reported on its own"],
["8 · Validate on Isaac", "Run the same 58 tests in IsaacLab, the teacher's own training simulator, with ProtoMotions' <code>--simulator isaaclab</code>, following the Isaac checklist in chapter 5. Nothing else changes.", "the pass count holds across both physics engines"]], "small")}
<p>Step 8 is the one that proves the policy is about the robot and not about one simulator. MuJoCo and IsaacLab compute contact differently. A policy calculated against MuJoCo's step that also passes in Isaac has learned physics, not a simulator's habits. Isaac needs an NVIDIA RTX GPU to <i>simulate</i>. The policy itself is still made and run without one: the GPU is only the exam room.</p>
{good("THE CHALLENGE", """<p><b>Build a calculated .npz policy for the G1 that beats 40/58, the distilled student alone, on the 58 held-out tests in both MuJoCo and IsaacLab.</b></p>
<ul style="margin:3pt 0 0 14pt;padding:0">
<li>Every number in the file comes from the robot model and physics. The teacher and the student may tell you <i>which</i> situations need a rule, never its values.</li>
<li>No GPU is used to make or run the policy.</li>
<li>Use the same 349 → 29 contract, so the file drops into <code>npz_policy</code>-style runners and the chapter 6 translator ports it to any robot of the G1's shape.</li>
<li>Report paired counts against <code>calc_band</code> in the same harness, walking as its own line (8 locomotion motions), and every command that produced a number.</li></ul>
<p>Milestones worth publishing on the way: walking above 0/8; dances above 4/31; 58/58 with the FBW filter on top of a calculated policy, which would make the whole stack GPU-free from design to deployment.</p>""")}
{dev("Today's calculated policy and its tools, all in <code>TRANSFER_POLICIES/calculated/</code> (<code>wbc.py</code> the policy, <code>calc_band.pt</code> the 1.8 kB file, <code>run58.sh</code> and <code>run_tasks.sh</code> the exams, <code>segment_ladder.py</code> the 1 s and 2 s windows, <code>design/student_gains.py</code> and <code>design/lqr_probe.py</code> the step 2 and step 3 evidence, <code>design/DESIGN_GAIN_LIBRARY.md</code> the full library design).")}</section>''')

B.append(part("PART 5", "How to use this book", "Three project tracks: a final-year undergraduate project, a graduate thesis, and a PhD."))
B.append(ban("PART 5 · CHAPTER 12", "Undergraduate, graduate and PhD project tracks", "The same code base, three depths."))
B.append(f'''{ans("Every track starts from the same four commands: export, port, demo, shape check. An undergraduate project reproduces and extends them in simulation and on one physical joint. A graduate thesis measures the real-robot deviations in NVIDIA's evaluator and closes them. A PhD attacks the open problems: porting across different shapes, teacher-free labels, and guarantees.")}
{lvl("u", "UNDERGRADUATE · FINAL-YEAR PROJECT (one or two semesters, laptop CPU)", f"""<p><b>Goal:</b> design a small humanoid of the G1 shape on paper and in simulation, and show the distilled student runs it.</p>
{tbl(["Weeks", "Work", "Deliverable"], [
["1–2", "Install Python, MuJoCo and NumPy; run <code>export_npz.py</code> (or use a provided .npz) and <code>npz_policy.py</code>; reproduce the chapter 4 worked example by hand for 3 joints", "a one-page hand calculation that matches the code"],
["3–4", "Pick a height and mass (for example 0.5 m, 6 kg); run <code>port_policy.py</code>; turn the motor sheet into a motor shortlist from real datasheets (torque, speed, mass)", "motor shortlist table with margins"],
["5–7", "Run <code>port_demo.py</code> for your robot; vary the shove force until it falls, on the G1 and on your robot", "plot: fall threshold, G1 vs ported (should match after scaling)"],
["8–10", "Deviations: lower torque caps, a 50 Hz loop and heavier shins, one at a time; find which one breaks standing first", "a ranked list of what matters most"],
["11–14", "Optional hardware: one 3D-printed leg joint with a hobby servo or BLDC, running the PD law at the scaled kp, kd and rate; compare its step response with the simulation", "measured vs simulated step response"]], "small")}
<p><b>Skills learned:</b> how a policy maps to motor commands, PD control, dimensional analysis, simulation. <b>Assessment checkpoints:</b> hand calculation matches code (week 2); motor sheet justified (week 4); fall threshold scales as predicted (week 7).</p>""")}
{lvl("g", "GRADUATE · MS THESIS (6–12 months, laptop + optional consumer GPU)", """<p><b>Goal:</b> quantify and close the gap between the exact port and a buildable robot.</p>
<ul><li><b>Deviation study in the real evaluator.</b> Run the full 58 tests for each deviation in chapter 8: loop rate (HOLD 7, 10, 14), torque caps, motor speed limits, latency, backlash and mass layout. Plot a pass-count surface. Hand in which motors and loop rate are good enough, with numbers.</li>
<li><b>Robust re-distillation.</b> Record the teacher on randomised G1 variants (mass layout, latency, caps) and train the student on them. It takes 126 s per student. Check whether the paired 58-test count holds under the deviations.</li>
<li><b>The filter at the robot's timing.</b> FBW_2 decides in a median 2.6 ms. Scale its look-ahead by √s and measure how often it must act on the small robot.</li>
<li><b>System identification.</b> On a built leg or robot, fit kp, kd, friction and rotor inertia, then map them back to G1 units with the chapter 6 rules.</li></ul>
<p><b>Expected thesis chapters:</b> background (distillation and dynamic similarity), method (translator + deviation map), experiments (58 tests per deviation), hardware (system ID), conclusions (buildable spec).</p>""")}
{lvl("p", "PhD · RESEARCH QUESTIONS (3–4 years)", """<ul><li><b>Porting across different shapes.</b> Fewer joints, other limb ratios, other feet. Can the 16-number body state z act as a shared space, with a map between two robots' manifolds (a fibre-bundle morphism) replacing the scale factors? Test: a 25-joint robot without re-recording the teacher.</li>
<li><b>Teacher-free labels.</b> Replace the teacher with inverse dynamics on reference motions projected onto the manifold. Then the same distillation runs with no NVIDIA checkpoint. The benchmark is the same 58 tests.</li>
<li><b>Guarantees.</b> Turn “deviation δ in the robot” into a bound on tracking error, using Lipschitz constants of the 1.18 M-number policy and the filter's envelope. When is a port provably safe?</li>
<li><b>Real-time physics filter.</b> The full envelope D takes seconds per correction offline. Use the student's uncertainty and the manifold to cut the search, so 58/58 holds at the robot's loop rate.</li>
<li><b>What z means.</b> Relate the 16 latent numbers to physical quantities: centre-of-mass state, contact phase, angular momentum. Test whether they are invariant under the translator, as the theory predicts.</li></ul>""")}
<p><b>Every project in this chapter needs only a laptop, with a consumer GPU optional.</b> The GPU-cluster work was done once, by NVIDIA, and no track needs a cluster.</p>
<h2>Common ground rules for every track</h2>
<ul><li>Report the paired 58-test count against a same-harness baseline, never a single clip.</li>
<li>Keep held-out motions held out. Never tune a threshold on the exam.</li>
<li>Write every claim as a measured number with the command that produced it, as the appendix does.</li></ul></section>''')

B.append(f'''<section class="chap"><h1 style="font-size:22pt;color:var(--blue)">Conclusion</h1>
<p class="big">One training run on a GPU cluster, done once by NVIDIA, is enough. From there a laptop, with a consumer GPU optional, distils the student, and a laptop CPU ports it to a new body by calculation, keeps it safe with the MW flight computer and puts it through the full exam. That is robotics without GPU clusters, open to every student with a laptop.</p></section>''')

# ================================================================ appendix
B.append(ban("BACK MATTER", "Appendix · Commands and run outputs", "Everything in this book, reproducible from MW_Robotics/TRANSFER_POLICIES/."))
B.append(f'''<h2>File map</h2>
{tbl(["File", "What it does"], [
["<code>npz_policy.py</code>", "the student in NumPy: observation layout, joint order, targets, PD torque"],
["<code>export_npz.py</code>", ".pt → .npz, with the NumPy vs PyTorch check (<code>--monitor</code> keeps the uncertainty arrays)"],
["<code>port_policy.py</code>", "the calculated translator and motor sheet"],
["<code>scale_model.py</code>", "builds the dynamically similar MuJoCo robot"],
["<code>shape.py</code>, <code>g1_shape.json</code>", "the shape definition and checker; the G1 reference signature"],
["<code>examples/port_demo.py</code>", "G1 vs 1 ft robot: stand, shove, compare (chapter 7)"],
["<code>examples/shape_example.py</code>", "the three shape checks"],
["<code>examples/distill_example.py</code>", "student vs teacher on recorded data (chapters 2–3)"],
["<code>examples/read_npz_15_lines.py</code>", "the whole student in 15 lines of NumPy (chapter 4)"],
["<code>examples/make_port_manifest.py</code>, <code>port_manifest_g1.json</code>", "the porting manifest: per joint (order, axis, sign, limits, offsets, gains) and per simulator (MuJoCo, IsaacLab) (chapter 5)"],
["<code>env.sh</code>", "every path in one place: ProtoMotions clone, motion libraries, recordings, students, run outputs"],
["<code>distill/</code>", "recording the teacher (<code>pm_collect.py</code>) and training the student (<code>train_student_priors.py</code>, <code>s100_priors.sh</code>), chapters 2–3"],
["<code>fbw/</code>", "the MW flight computer: <code>fbw.py</code> (envelope D), <code>fbw_2.py</code> (gate and follow-through), evaluator hooks, scoring, scripts, and the C look-ahead in <code>kernel/</code>, chapter 10"],
["<code>calculated/</code>", "the fully calculated policy: <code>wbc.py</code>, <code>calc_band.pt</code>, the exams <code>run58.sh</code> and <code>run_tasks.sh</code>, <code>segment_ladder.py</code>, and <code>design/</code> for the gain library, chapter 11"],
["<code>hold_harness/</code>", "the slower-loop (HOLD) exam and its results, chapter 9"],
["<code>book/</code>", "this book: <code>make_figs.py</code>, <code>build_book.py</code>, <code>render.py</code>"]], "small")}
<h2>Licence map: what you can reuse, and how</h2>
<p>Open-source labs need clean reuse rights. This is the map for every piece used in this book.</p>
{tbl(["Piece", "Licence", "How to reuse it"], [
["Our code: <code>MW_Robotics</code>, including <code>TRANSFER_POLICIES/</code>", "Apache 2.0", "use, change and ship freely, also commercially"],
["NVIDIA ProtoMotions source code", "Apache 2.0", "the same"],
["NVIDIA teacher checkpoint <code>g1-bones-deploy</code>", "NVIDIA Open Model License", "include NVIDIA's <code>LICENSE.pdf</code> and <code>NOTICE.txt</code> when you pass it on"],
["The distilled student <code>.npz</code>", "travels with the teacher's licence (it is trained on the teacher's answers)", "each user builds it locally with <code>export_npz.py</code>; it is not in our repository"],
["Kimodo-G1 generated motions", "NVIDIA Open Model License", "the same as the checkpoint"],
["BONES-SEED motions and the G1 robot model files", "their own terms, separate from the checkpoint's", "read each one's licence before you redistribute the files"],
["MuJoCo", "Apache 2.0", "use freely"],
["<b>A fully calculated policy (chapter 11)</b>", "<b>yours</b>: no NVIDIA weights inside", "this is the cleanest route of all: a calculated .npz can ship under Apache 2.0 with your robot"]], "small")}
<h2>Run outputs (Intel i5-12450H, 28 November 2026)</h2>
<pre class="log">$ python3 export_npz.py r7c_mwv3ctl_s100.pt unified_pipeline.yaml student_g1.npz
checkpoint: 41 tensors, 2,098,920 numbers  ->  npz: 23 arrays, 1,178,546 numbers, 4.72 MB
verify: max |numpy - torch| over 2000 x 29 actions = 7.68e-07  ->  PASS

$ python3 port_policy.py student_g1.npz --height 0.305 --mass 10 --out student_1ft_10kg.npz
length scale s = 0.2311   mass scale = 0.2999   torque scale = 0.0693   time scale = 0.4807
control loop: 104.0 Hz (G1: 50 Hz)   motion plays 2.08x faster   physics step 0.481 ms (G1: 1 ms)
left_knee  kp 6.867  kd 0.2101  cap 9.632 Nm   (29 rows)

$ python3 examples/distill_example.py student_g1.npz high5_s0.npz jumpjack_s0.npz dance_s0.npz
high5_s0.npz      10168 clean steps | target error mean 0.59 deg, p95 1.90 deg
jumpjack_s0.npz   10098 clean steps | target error mean 0.85 deg, p95 2.53 deg
dance_s0.npz      10168 clean steps | target error mean 6.36 deg, p95 17.57 deg

$ cat results/58/h5_50hz/summary.txt results/58/h7_35hz/summary.txt results/58/h7_35hz_fbw2/summary.txt
h5_50hz (HOLD 5 ): dance clip 0/7, familiar 18/21, generated dances 20/30, TOTAL 38/58
h7_35hz (HOLD 7 ): dance clip 5/7, familiar 16/21, generated dances 25/30, TOTAL 46/58
h7_35hz_fbw2 (HOLD 7 --fbw2): dance clip 6/7, familiar 21/21, generated dances 29/30, TOTAL 56/58</pre>
<h2>Getting a student checkpoint</h2>
<p>Install ProtoMotions with NVIDIA's public G1 tracker (<code>g1-bones-deploy</code>). Record with <code>pm_collect.py</code> and train with the chapter 3 command. That gives your own <code>r7c</code>-style student in minutes. The distilled weights derive from NVIDIA's checkpoint and travel under the NVIDIA Open Model License with it, so each user builds the .npz locally with <code>export_npz.py</code>.</p></section>''')

B.append(ban("BACK MATTER", "Glossary · Sources", "Terms and references."))
B.append(tbl(["Term", "Meaning"], [
["Policy", "A function from sensed state to motor command."], ["Teacher / student", "The large policy that knows the task, and the small one trained to copy it."],
["Distillation", "Training a student on a teacher's answers (supervised), instead of by trial and error."],
["DART", "Adding noise to the executed command during recording, so the data covers recoveries from small errors."],
["PD control", "Motor law τ = kp (q* − q) − kd q̇: a spring of stiffness kp toward the target with damping kd."],
["Dynamic similarity", "Two systems whose equations become identical after rescaling units; here lengths × s, masses × m, time × √s."],
["Same shape", "Same joints, axes and limits, and the same length and mass ratios (chapter 5)."],
["Manifold, body state z", "The surface of states the teacher visits; the student's 16 numbers locate the robot on it."],
["FBW (fly-by-wire)", "A physics filter that simulates ahead and corrects the student's command if a fall is predicted."],
["HOLD", "Number of 4 ms evaluator ticks one decision is held: 5 = 50 Hz, 7 = 35.7 Hz, 10 = 25 Hz."]]))
B.append(tbl(["Source", "Link"], [
["MW_Robotics (this book's code, TRANSFER_POLICIES/)", "github.com/RahulModak74/MW_Robotics"],
["NVIDIA ProtoMotions and the G1 tracker g1-bones-deploy", "github.com/NVlabs/ProtoMotions"],
["NVIDIA Kimodo-G1 motion generator (motions for training)", "NVIDIA Open Model License"],
["Laskey et al., DART: noise injection for robust imitation learning", "CoRL 2017"],
["Ross, Gordon, Bagnell, DAgger: reduction of imitation learning to no-regret online learning", "AISTATS 2011"],
["Hinton, Vinyals, Dean, Distilling the knowledge in a neural network", "arXiv:1503.02531"],
["Alexander and Jayes, A dynamic similarity hypothesis for the gaits of quadrupedal mammals (Froude scaling)", "J. Zool. 201, 135 (1983)"],
["MuJoCo physics engine", "mujoco.org"],
["MW framework theory", "github.com/RahulModak74/MW_Geometric_Intelligence"]]) + '<p class="meta">Code implementation was assisted by AI coding tools; modelling choices and claims are the authors\'.</p></section>')

html = f'<!doctype html><html><head><meta charset="utf-8"><title>Distilled Student Policy and Porting to New Robots — Without GPU Clusters</title><style>{css}</style></head><body>{"".join(B)}</body></html>'
open(os.path.join(HERE, "book.html"), "w").write(html)
print("book.html", len(html), "| 35 Hz rows:", H5, H7, H7F2)

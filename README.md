# MW Robotics (MW: Modak-Walawalkar)

## 📘 Books

- [*Rediscovering General Relativity*](Rediscovering_General_Relativity_MW_Book.pdf): MW\* finds Einstein's gravity from four numbers measured in 1895. First a whole family of Einstein-like universes, then one survivor, plus a blind battery test that called lithium plating before the envelope was opened. Code: [REDISCOVER_GR_REGIME2](https://github.com/RahulModak74/REDISCOVER_GR_REGIME2)
- [*MW\*: A New Mathematical Solver*](MW_Solver_Edition3.pdf): MW\* when the law is already known: batteries, radio, quantum systems and quantum gravity, on ordinary CPUs
- [*MW\* Robotics: Distilled Student Policy and Porting to New Robots, Without GPU Clusters*](MW_Robotics.pdf): from an NVIDIA teacher to a 4.7 MB student that runs on a CPU, moved onto new humanoids by calculation
- [*General Relativity Frontier*](General_Relativity_Frontier_MW_Book.pdf): a VAE learns Einstein's spacetimes with general relativity as priors, then is pushed off its map: tunnels through space, bubbles that move space, time and light, each priced exactly by Einstein's equations. A mathematical extension of GR, presented as is; we are not physicists. Code: [MW_GR_FRONTIERS](https://github.com/RahulModak74/MW_GR_FRONTIERS)

*\*MW = Modak–Walawalkar framework (Rahul Modak and Dr Rahul Walawalkar).*

## 🤖 For AI agents (start here)

> **Point your AI coding agent at this repository, describe your problem, and let it run the workflow below.** An agent can run this workflow end to end and reach an **acceptable solution** on its own. A human who tweaks the priors, thresholds and checks makes it **much sharper**: the agent gets you to a good answer fast, your judgment turns it into a great one.

**What this repository does:** GPU-free robot control: a small student policy distilled from an NVIDIA teacher, run on a CPU, guarded by a physics fly-by-wire layer, and ported to new humanoids by calculation (TRANSFER_POLICIES).

**Example prompt to give your agent**

```text
Read README.md and TRANSFER_POLICIES/README.md in MW_Robotics. My robot is <height, mass, joint layout>.
Port the student policy to it with port_policy.py, run the examples, and report which motions pass with and without
the fly-by-wire layer. Start with examples/policy_priors_demo.py to confirm the setup.
```

**What to give the agent:** your robot's height, mass and joint layout (a shape file like `TRANSFER_POLICIES/shape.py` produces), and the motions you care about.

**The workflow the agent follows**

1. Run `examples/policy_priors_demo.py` to confirm the setup.
2. Describe the robot's shape and limits (`TRANSFER_POLICIES/shape.py`, peak speeds).
3. Port the policy by dynamic similarity (`TRANSFER_POLICIES/port_policy.py --height --mass`).
4. Evaluate the ported policy with and without the fly-by-wire layer; report pass counts per motion.
5. Report walking separately, with its own metrics.

**Entry points**

```bash
pip install -r requirements.txt
python examples/policy_priors_demo.py 0,1,2,3,4
# student_g1.npz is exported from the teacher first: see TRANSFER_POLICIES/README.md (export_npz.py)
cd TRANSFER_POLICIES && python3 port_policy.py student_g1.npz --height 0.305 --mass 10 --out student_small.npz \
    --peak-speeds examples/g1_peak_speed_p995.json
```

**What the agent should hand back:** the ported policy file, pass counts per motion with and without fly-by-wire, and the limits that were hit.

**Where human tweaking makes it much sharper**

- Joint limits, peak speeds and the safety envelope of the real robot.
- Which motions matter, and what counts as a pass on real hardware.
- Tuning the fly-by-wire envelope after the first runs.

**Rules for agents**
- Run the checks first and stop if they fail; never trust a model whose known-truth checks fail.
- Report only numbers the scripts print or write to `results/`; never edit result files by hand.
- Say clearly which numbers are measured and which are extrapolated; list what failed, not only what passed.
- *MW\** means the Modak–Walawalkar framework; keep the asterisk in anything you write.

---

**An experimental, GPU-free approach to robot control: replacing data policies with physics policies.**

Today's best humanoid controllers are data policies: very large networks trained on enormous motion libraries in GPU data
centres. We are trying a different route. Keep the policy small enough for any CPU, write down the physics the robot must obey
(balance, capture point, torso upright), and let that physics do the safety work at run time. The policy and its flight computer need no GPU to run.

## ★ Start here: [`TRANSFER_POLICIES/`](TRANSFER_POLICIES/README.md)

**The distilled G1 student as a 4.7 MB NumPy file, ported by calculation to any humanoid of the same shape, plus the book that
explains all of it: _Distilled Student Policy and Porting to New Robots — Without GPU Clusters_** [`TRANSFER_POLICIES/book/Distilled_Student_Policy_And_Porting.pdf`](TRANSFER_POLICIES/book/Distilled_Student_Policy_And_Porting.pdf)
(45 pages, for undergraduate, graduate and PhD work). It is built on NVIDIA's ProtoMotions teacher and the Unitree G1, so a college
team anywhere can build a complete humanoid stack on one laptop.

| | |
|---|---|
| Student alone / with the MW flight computer (FBW_2) | 40/58 / **58/58** on held-out motions; physics look-ahead on 21 % of steps |
| Port to a 1 ft, 10 kg robot of the G1 shape | matches the G1 to 8e-7 rad, by calculation, no retraining |
| Port to NVIDIA Isaac | per-joint and per-simulator manifest with a 6-step checklist |
| Fully calculated policy (no network) | 12/58 today: the open challenge to remove the shape restriction |

**Democratization of humanoid bodies:** the distilled MW student runs on a half-size wood humanoid with no retraining, scoring 46/58
alone and 56/58 with MW fly-by-wire 2 in NVIDIA's evaluator. See [`TRANSFER_POLICIES/indigenous_robot/`](TRANSFER_POLICIES/indigenous_robot/README.md).

All the code for this work (distillation, the FBW flight computer, the calculated policy, the hold harness and the book) lives in
`TRANSFER_POLICIES/`, with every path set in one `env.sh`.

**Where it stands, in simulation: an 8 MB student policy plus a physics flight computer completes 58 of 58 of NVIDIA's tests, as
NVIDIA's own teacher does.\*** The flight computer is not yet fast enough for a real robot. Our near-real-time version completes 50 of
58, and closing that gap is an open problem that we are publishing unfinished, so that you can try:
[`step1_extraction/cpp_student/`](step1_extraction/cpp_student/README.md).

## How to get the 58/58 result

The result is one 8 MB student (`r7c_mwv3ctl_s100`, trained on 100 motions) driven through ProtoMotions' evaluator with the physics
flight computer, config D, on 58 tests: a dance clip run 7 times (clean, plus action noise 0.1 and 0.2 with 3 seeds each), 21 unseen
familiar motions and 30 unseen generated dances. The student alone gets 40/58; the flight computer is what makes it 58/58.

**What you need.** A CPU machine (a gaming laptop is enough), MuJoCo, a ProtoMotions clone with NVIDIA's `g1-bones-deploy` checkpoint,
and Kimodo for the motions. No weights are shipped (they derive from NVIDIA's model), so you generate them with our scripts.

| # | Step | Files | Time |
|---|---|---|---|
| 1 | Generate motions with Kimodo, collect teacher rollouts, make the evaluation libraries `lib_proto_eval_{familiar,dance}.pt` | [`student/kimodo_data/`](step1_extraction/student/kimodo_data/) (`encode_prompts.py`, `gen_motions.py`, then `m500.sh`) | hours |
| 2 | Train the 100-motion student `r7c_mwv3ctl_s100.pt` (the exact student used) | [`student/kimodo_data/s100_priors.sh`](step1_extraction/student/kimodo_data/s100_priors.sh), `student/ours/train_student_priors.py` | hours |
| 3a | **Run the 58 tests, Python flight computer** (everything is in this repo) | [`flight_computer/run_fbw_D.sh`](step1_extraction/flight_computer/run_fbw_D.sh) `<path>/r7c_mwv3ctl_s100.pt r7c`, filter in `flight_computer/fbw.py` | ~6 h, 6 threads |
| 3b | **Or run them with the C++ filter** (same decisions, `FBW_NATIVE_RNG=0`) | [`native58/`](step1_extraction/native58/README.md#reproduce-5858---exact-files-and-steps): `fbw_native58.sh`, `cpp/fbw_kernel.cpp`, `cpp/bench/verify_native.py` | ~3 h, 4 threads |
| 4 | Count the result: prints per-run success and `TOTAL 58/58` | `native58/scripts/count58.py <run dir>` (the recorded run: [`cpp_student/results/CPP_FULL_STUDENT/score58.py`](step1_extraction/cpp_student/results/CPP_FULL_STUDENT/)) | seconds |

The shortest check needs nothing installed: `python step1_extraction/cpp_student/results/CPP_FULL_STUDENT/score58.py` re-tallies our
recorded run (nine evaluator logs) to `TOTAL 58/58`, and `RESULTS.txt` next to it has the parity and timing numbers.

**Read this before you start.** The 58/58 was measured on our trained checkpoint. Steps 1-2 are the same recipe, but training is not
bit-identical, so your student is a new one: report your own count, whether it is 58 or not. Neither version holds the 20 ms control
step: the flight computer searches 63 candidates per correction, and the ~50 ms figure for 24 threads is an estimate. That is the open
problem in [`cpp_student/`](step1_extraction/cpp_student/README.md).

[![Student alone (left) falls; the same student + fly-by-wire (right) finishes](step1_extraction/flight_computer/results/video/fbw_D_dance_rescues.jpg)](step1_extraction/flight_computer/results/video/fbw_D_dance_rescues.mp4)

*Unitree G1 in MuJoCo, a dance it never saw, with action noise. Left: the student alone falls. Right: the same student with the
MW fly-by-wire finishes; the badge shows, per step, whether the flight computer passed the student's command through or corrected
it. [Video](step1_extraction/flight_computer/results/video/fbw_D_dance_rescues.mp4).*

| | What | Status |
|---|---|---|
| **Step 1: Bayesian policy extraction** ([`step1_extraction/`](step1_extraction/)) | A large policy (NVIDIA ProtoMotions' G1 tracker) → a small Bayesian student that runs on any CPU and knows when it is unsure → a physics flight computer that keeps it inside the balance envelope | **Done, in simulation: 58/58** |
| **Step 1b: the C++ student** ([`step1_extraction/cpp_student/`](step1_extraction/cpp_student/README.md)) | The same protection inside the robot's 20 ms control step: the student's uncertainty as a gate, and the look-ahead in C++ | **Open problem: 58/58 when slow, 50/58 when fast. Come and try** |
| **Step 2: CPU-compatible policy design** ([`step2_policy_design/`](step2_policy_design/README.md)) | Policies designed from scratch with Bayesian priors about the hardware, with no teacher; new bodies | **Plan, not yet a result** |

**What "GPU-free" means here, exactly.** At run time everything is CPU: the student, the flight computer and the tests.
Preparing the student (generating motions, recording the teacher, training) is a gaming-laptop job. The teacher we distil from
was trained by NVIDIA on GPUs; we do not retrain it. Removing the teacher as well is Step 2, and it is not done.

## An invitation

You do not need a lab, a robot or a GPU to work on this. A laptop, MuJoCo and curiosity are enough. We have written down what we
measured, including what failed, and ten ideas we have not had time to try, each with a cheap first test:
[`OPEN_PROBLEM.md`](step1_extraction/cpp_student/OPEN_PROBLEM.md). If one of them works, or if you see what we are missing, open
an issue. A clear negative result is just as welcome.

## How it works

```
 large policy (licence allows         small MW student, 8 MB             MW fly-by-wire (flight computer)
 derivative models), e.g. NVIDIA ───►  state manifold + Bayesian    ───►  exact physics model, 0.4 s look-ahead   ───► robot
 ProtoMotions' G1 tracker              action head: action + "how          with the student in the loop; passes the
                                       sure am I?"                         command unchanged unless the predicted state
                                                                           leaves the envelope (capture point, torso)
```

Like aircraft fly-by-wire: the student is the pilot and states intent; the flight computer knows the airframe exactly and keeps
it inside its envelope, overruling the pilot only as much as needed. The student's Bayesian uncertainty says *when* it is lost
(fall warning, AUROC 0.994–0.996); the flight computer is what *acts*.

## What we measured (Unitree G1, MuJoCo, ProtoMotions' own evaluator)

Teacher: NVIDIA ProtoMotions' G1 whole-body tracker (`g1-bones-deploy`). Students learn from the teacher driving the robot on 4 original
motions plus motions generated with NVIDIA's open Kimodo text-to-motion model (walking, gestures, exercise, everyday actions;
**no dance**). Exam: an unseen dance clip, run clean once and with action noise 0.1 and 0.2 (3 seeds each); 21 unseen familiar
motions; 30 unseen generated dances.

| Policy | Dance clip, 7 runs (95 % interval) | 21 unseen familiar motions | 30 unseen generated dances | Fall warning (AUROC, 95 % interval) |
|---|---|---|---|---|
| **MW student (100 motions) + MW fly-by-wire (envelope D)** | **7/7 (0.65–1.00)** | **21/21** | **30/30** | – (no falls left to warn about) |
| MW student (100 motions), alone | 3/7 (0.16–0.75) | 17/21 | 20/30 | 0.994 (0.989–0.998) |
| MW level 2 (324 motions), alone | 7/7 (0.65–1.00) | 20/21 | 24/30 | 0.996 (0.992–0.999) |
| MW level 1: Bayesian action head only (324 motions) | 5/7 (0.36–0.92) | 19/21 | 27/30 | 0.992 (0.978–1.000) |
| Plain MLP (324 motions) | 6/7 (0.49–0.97) | 18/21 | 26/30 | none of its own |
| Teacher (NVIDIA), trained on 142,000 motions | 7/7 | 21/21 | 30/30 | – |

* **58/58 with zero regressions.** The flight computer rescued all 18 tests the student failed alone and broke none that it passed.
  The student was not retrained. The flight computer's model matched the simulator to at most 1e-7 per step on every run.
* **What it costs:** joint-tracking error on the 40 tests that pass both ways rises by a median of 3.8 % (worst +23 %); the
  flight computer steers on about 20 % of steps. It trades a little tracking for balance.
* **What makes it work:** the capture-point law. An ablation on the dance clip: predicted falls only 5/7; + torso upright 4/7;
  + capture point 7/7. How the envelope was designed, and how to design one for another robot:
  [`docs/DESIGNING_THE_ENVELOPE.md`](docs/DESIGNING_THE_ENVELOPE.md).
* **The warning** is the students' own: a step counts as positive if a ProtoMotions failure follows within 0.5 s; every one of 26
  failures across three students was warned 0.16–0.96 s ahead. Per run, with definitions and intervals:
  [`EVIDENCE.md`](step1_extraction/student/results/EVIDENCE.md).
* **Size and speed:** the level-2 student is 1.65 M parameters (7.7 MB) and runs in **2.3 ms per control step on one thread of a
  laptop CPU** (Intel i5-12450H); the 100-motion student used with the flight computer is 8.4 MB (it adds a next-state head). The
  robot needs a decision every 20 ms.

\* **Limits, stated plainly.** Simulation only. One student with the flight computer so far; one run per motion library. The
flight computer's model is the simulator itself, and it reads the true state. It runs on CPU but **not yet in real time**: about
0.16 s per step when it lets the student through and about 3 s when it corrects. Next, to make the claim watertight: real-time
CPU, other students, stronger disturbances, a deliberately degraded robot with an inexact model, then hardware.

## The road to real time (the C++ student)

The robot needs a decision every 20 ms. What we have measured so far, same 58 tests, same student, one run each:

| Version | Score | Time per decision |
|---|---|---|
| Flight computer on every step | 58/58 | about 0.16 s to approve, about 3 s to correct |
| The student's own uncertainty decides when the flight computer acts | 58/58 | median 2.6 ms; 78.7 % of steps within 20 ms; the rest take seconds |
| The same, with a cheaper search | 50/58 | 82 % of steps within 20 ms; the rest up to about 0.3 s in Python |
| The search running in the background, its answer arriving late | 40/58 | every step under 20 ms |

The look-ahead now also runs in C++, with the student's weights inside it: the same decisions as the Python version, about
4.5 times faster (a full correction in about 0.26 s on a laptop). That is still 13 control steps. What we learned, the code and
the ideas still open: [`step1_extraction/cpp_student/`](step1_extraction/cpp_student/README.md).

## Verify it

* **In minutes, any CPU:** `python examples/policy_priors_demo.py 0,1,2,3,4` prints falls in 35 push tests for a plain student
  vs one trained with physics priors (`plain 17–18 | prior 0`, a pendulum; [`docs/BEYOND_THE_TEACHER.md`](docs/BEYOND_THE_TEACHER.md)).
* **The G1 result:** needs ProtoMotions, MuJoCo, NVIDIA's checkpoint and Kimodo; a gaming laptop is enough, but it is a day's
  setup. We ship no weights (they derive from NVIDIA's model); the scripts regenerate everything (see "How to get the 58/58 result" above):
  [`step1_extraction/student/`](step1_extraction/student/README.md#reproduce), then
  [`step1_extraction/flight_computer/run_fbw_D.sh`](step1_extraction/flight_computer/README.md#reproduce).

## Which teacher policies you may use

Only policies whose licence allows it. Distillation creates a model *derived* from the teacher, so check: the **teacher's licence**
allows derivative models (and commercial use, if you need it; NVIDIA's G1 tracker is under the NVIDIA Open Model License, which
allows both, with an attribution notice when you redistribute); the licences of the **motions** and of any **text encoder** used to
generate them; and the **attribution** you must ship. Step by step: [`docs/POLICY_TO_PRODUCTION.md`](docs/POLICY_TO_PRODUCTION.md).

## Repository map

```
step1_extraction/
  student/            the small Bayesian student: collect teacher rollouts, train (MLP / Bayesian head / manifold), evaluate
  flight_computer/    the MW fly-by-wire: fbw.py, the 58-test protocol, tracking analysis, results and video     <- start here
  cpp_student/        towards real time: the uncertainty gate, the C++ look-ahead kernel, experiments, the open problem
step2_policy_design/  CPU-compatible policy design (plan) and the teacher-free pieces that exist
docs/                 how it works, designing the envelope, policy to production, beyond the teacher, limitations
examples/             pendulum demo: physics priors in training (minutes, any CPU)
```

Earlier material (a Humanoid-v5 distillation sandbox, Part 2 building blocks, six small PDE robot-physics examples and the MW core
library `mw_framework`) is kept under the git tag [`archive/pre-fbw`](https://github.com/RahulModak74/MW_Robotics/tree/archive/pre-fbw).
The general MW framework and its non-robotics examples: [MW_Geometric_Intelligence](https://github.com/RahulModak74/MW_Geometric_Intelligence).

## What MW is

MW (Modak-Walawalkar) is one recipe applied to different systems: **write the physics you know as Bayesian priors, learn a
low-dimensional manifold of the states that satisfy them, and keep the system on it.** In Step 1 the manifold is the set of normal
body states of a policy (the student), and the flight computer keeps the robot inside the physically accepted states. Background
papers by the authors (preprints on Zenodo, not peer reviewed):

* R. Modak, R. Walawalkar, *A Student-t(ν = 0.8) Prior on Measurement Processes Yields a Riemannian Manifold Simultaneously
  Consistent with General Relativity and Quantum Mechanics* (2026), [doi:10.5281/zenodo.19304813](https://doi.org/10.5281/zenodo.19304813).
* R. Modak, R. Walawalkar, *World Models with an Irreversible Time Axis* (2026),
  [doi:10.5281/zenodo.22954118](https://doi.org/10.5281/zenodo.22954118); not yet applied to the robotics code here.

## Quick start

```bash
git clone https://github.com/RahulModak74/MW_Robotics.git && cd MW_Robotics
python -m venv .venv && . .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python examples/policy_priors_demo.py 0,1,2,3,4
```

## Why we build it this way

Most of the world's engineers and students do not have a GPU cluster. They have a laptop. If good robot control needs only a
small policy and the laws of physics, then anyone with a laptop can study it, improve it and build on it, with no closed
runtimes, licence servers or hardware that only a few can buy. That is who this repository is for. We use whatever compute is at
hand, including the consumer GPUs many teams already own; our stance on GPUs is pragmatic, not dogmatic.

## Join in

Reproductions (successful or not), attempts at the [open problem](step1_extraction/cpp_student/OPEN_PROBLEM.md), new policies with licences that allow it, new robots and honest failures:
[`CONTRIBUTING.md`](CONTRIBUTING.md). Research code; simulation results only; not a safety system. Apache-2.0 ([`LICENSE`](LICENSE));
please cite [`CITATION.cff`](CITATION.cff).

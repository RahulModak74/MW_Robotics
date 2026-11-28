# TRANSFER_POLICIES — the distilled G1 student as numbers, porting it to new humanoids, and the road to a fully calculated policy

MW = the **Modak–Walawalkar framework**: a robot's states lie on a manifold shaped by its physics. Put Bayesian uncertainty on it and
apply the governing equations as iron-clad priors at run time, and a small model on a CPU does what otherwise needs scale.

**Book: _Distilled Student Policy and Porting to New Robots — Without GPU Clusters_** [`book/Distilled_Student_Policy_And_Porting.pdf`](book/Distilled_Student_Policy_And_Porting.pdf) (45 pages). NVIDIA trains the teacher once on a GPU cluster; distillation takes about two minutes on a consumer laptop GPU, and everything else runs on a laptop CPU. It is written for
final-year undergraduates, graduate students and PhD researchers, and was built on NVIDIA's ProtoMotions teacher and the Unitree G1, so
a college team anywhere can build a complete humanoid stack on one laptop and move straight to professional hardware.

| Result | Number |
|---|---|
| Student `r7c_mwv3ctl_s100` on 58 held-out motions | 40/58 alone, **58/58** with the MW fly-by-wire flight computer |
| FBW_2: the student's own uncertainty opens the gate | 58/58; physics look-ahead on 21 % of steps; median decision 2.6 ms on a CPU |
| `.pt` → `.npz` | 1,178,546 numbers, 4.72 MB; NumPy matches PyTorch to 7.7e-7; readable in 15 lines |
| Port to a 1 ft (0.305 m), 10 kg humanoid of the G1 shape | joint angles match the G1 run to 8e-7 rad over 3 s with a shove; torques exactly × 0.0693 |
| G1 at 35 Hz (= 0.65 m robot at 50 Hz), ProtoMotions evaluator | 46/58 alone vs 38/58 at 50 Hz in the same harness; **56/58 with MW fly-by-wire 2** |
| Fully calculated policy (no network, 1.8 kB) | 12/58; gestures 7/8; walking 0/8. The open challenge, chapter 11 |

**What this folder gives you and what comes next.** The translator ports the student to any size of the G1's *shape* by calculation.
A fully calculated CPU policy removes the shape restriction, because its numbers come from the new robot's own equations. A new shape
works today as a one-time job (new motions, teacher, physics numbers and Isaac validator for that body). After that, every size of that
shape ports by calculation.

### A new body, the same policy: the indigenous robot
The MW student distilled from NVIDIA's G1 teacher runs on a **half-size humanoid (0.65 m, ~3.5 kg, wood links, a motor at every joint) with no retraining**. It is moved to the new body by dynamic similarity (lengths × s, masses × ms, time × √s), and tested in NVIDIA's own ProtoMotions evaluator. On the small robot's 50 Hz loop the student alone scores **46/58** (38/58 for the G1 at 50 Hz in the same harness), so the slower loop costs nothing. With MW fly-by-wire 2 it scores **56/58** (21/21 familiar, 29/30 dances), and on the video it turns the one fall (exercise_060) into a finish. Phase 0 sizes the motors from the teacher's own torques: legs ≤ 8.1 Nm, arms ≤ 1.6 Nm. With the teacher already trained, the hard part of humanoid robotics is the body, and this lets anyone design a smaller plastic or wood body in the G1's shape and test it in simulation with a working policy on day one. → [indigenous_robot/](indigenous_robot/README.md) · [video](indigenous_robot/results/video/indigenous_robot_mw_student.mp4)

## Layout
| Path | What |
|---|---|
| `env.sh` | every path in one place (`PM_ROOT`, `PM_PY`, `G1_LIB`, `DATA_PM`, `STUDENTS`, `RUNS`); `source env.sh` first |
| `npz_policy.py`, `export_npz.py` | the student in NumPy; `.pt` → `.npz` with verification (`--monitor` keeps the uncertainty arrays) |
| `port_policy.py`, `scale_model.py` | the calculated translator (height, mass → ported `.npz` + motor sheet); dynamically similar MuJoCo G1 |
| `shape.py`, `g1_shape.json` | the definition of "same shape" and the checker |
| `port_manifest_g1.json` | per joint (order, axis, sign, limits, offsets, gains) and per simulator (MuJoCo, IsaacLab) |
| `examples/` | `read_npz_15_lines.py`, `make_port_manifest.py`, `port_demo.py`, `shape_example.py`, `distill_example.py` |
| `distill/` | record the teacher (`pm_collect.py`) and train the student (`train_student_priors.py`, `s100_priors.sh`) |
| `fbw/` | MW flight computer: `fbw.py` (envelope D), `fbw_2.py` (gate + follow-through), evaluator hooks, scoring, `scripts/`, C look-ahead in `kernel/` |
| `calculated/` | the fully calculated policy: `wbc.py`, `calc_band.pt`, `run58.sh`, `run_tasks.sh`, `segment_ladder.py`, `design/` (gain library) |
| `indigenous_robot/` | the half-size wood humanoid: spec, phase 0 motor sizing, `convert/` (student → new body), video |
| `hold_harness/` | slower-control-loop exam in ProtoMotions' own evaluator (`run58_hold.sh <HOLD> <tag> [--fbw]`), summaries in `results/58/` |
| `results/` | `motion_catalog.json` for the per-task exam |
| `book/` | `make_figs.py`, `build_book.py`, `render.py` (Playwright), assets |

## Run
```bash
cd TRANSFER_POLICIES && source env.sh          # set PM_ROOT etc. first if your paths differ
python3 export_npz.py $STUDENTS/r7c_mwv3ctl_s100.pt $PM_ROOT/data/pretrained_models/motion_tracker/g1-bones-deploy/compiled_models/unified_pipeline.yaml student_g1.npz
python3 examples/read_npz_15_lines.py student_g1.npz $DATA_PM/high5_s0.npz
python3 port_policy.py student_g1.npz --height 0.305 --mass 10 --out student_1ft_10kg.npz --peak-speeds examples/g1_peak_speed_p995.json
python3 examples/port_demo.py student_g1.npz student_1ft_10kg.npz          # needs g1_eval_model.mjb here (see below)
python3 examples/shape_example.py
python3 examples/make_port_manifest.py student_g1.npz g1_shape.json port_manifest_g1.json
# the calculated policy on the 58 tests (CPU):  calculated/run58.sh $PWD/calculated/calc_band.pt my_run
# the book
cd book && python3 make_figs.py && python3 build_book.py && python3 render.py $PWD/book.html $PWD/Distilled_Student_Policy_And_Porting.pdf
```
`g1_eval_model.mjb` is the evaluator's compiled G1 model (1 kHz, built-in PD actuators). Dump it once with
`CALC_SAVE_MODEL=$PWD/g1_eval_model.mjb calculated/run_calc.sh calculated/calc_band.pt <motion file>`.
The student `.pt`, the `.npz` files and the `.mjb` derive from NVIDIA's checkpoint and the G1 model, so they are built locally and not
committed (`.gitignore`). `distill/` records the teacher and trains your own student in minutes. The licence map is in the book's appendix.

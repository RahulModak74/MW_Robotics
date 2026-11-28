# Indigenous robot: a new humanoid body, the same student policy

A half-size humanoid (0.65 m, about 3.5 kg, wood links, a motor at every joint) in the G1's 29-joint layout. It runs the MW
student that was distilled from NVIDIA's G1 teacher, **with no retraining**. The student is moved to the new body by dynamic
similarity (lengths × s, masses × ms, time × √s), and the small robot is tested in NVIDIA's own ProtoMotions evaluator.

The point: the expensive part of humanoid robotics stops being the GPU-trained teacher (it already exists) and becomes the
**body**. With this method you can design a smaller, cheaper body, even plastic or wood in the G1's shape, size its motors
first, and try it in simulation with a working policy on day one.

[![Half-size robot, exercise_060: the student alone falls (left); with MW fly-by-wire 2 it finishes (right)](results/video/still_exercise_060.png)](results/video/indigenous_robot_mw_student.mp4)

▶ [Watch the video (34 s, MP4)](results/video/indigenous_robot_mw_student.mp4): four motions, student alone vs student + MW fly-by-wire 2.

## Results (NVIDIA's evaluator, MuJoCo CPU)

**58-test** (dance clip × 7, 21 familiar motions, 30 generated dances):

| Run | Dance clip | Familiar | Dances | Total |
|---|---|---|---|---|
| Student alone, G1 at 50 Hz (same harness) | 0/7 | 18/21 | 20/30 | 38/58 |
| **Student alone, small robot's 50 Hz loop** | **5/7** | **16/21** | **25/30** | **46/58** |
| **Student + MW fly-by-wire 2, small robot's 50 Hz loop** | **6/7** | **21/21** | **29/30** | **56/58** |

With fly-by-wire 2 the small robot passes every familiar motion and 29 of 30 dances. On the familiar motions and dances, its warning is on for 12–17 % of decisions and it changes the action on only 5–8 %, so the student does nearly all the flying. (On the G1 at 50 Hz, the same setup scores 58/58.) Single runs of the dance clip are sensitive to rounding, so the +8 for
the small robot's loop is not claimed as a gain until repeat seeds confirm it. What it does show: the slower loop costs nothing.

**Video motions** (`results/video/`, real time for the 0.65 m robot):

| Motion | Student alone | Student + fly-by-wire 2 |
|---|---|---|
| locomotion_010 | pass | pass (never intervened) |
| exercise_020 | pass | pass (never intervened) |
| locomotion_050 | pass | pass (never intervened) |
| exercise_060 | falls at 1.7 s | **pass** (gate open 15 %, intervened 6 %) |

**Motor sizing** (`phase0/REPORT.md`): with a 30 % margin, legs need ≤ 8.1 Nm peak at up to about 20 rad/s, arms ≤ 1.6 Nm and
wrists ≤ 0.3 Nm.

## Why it works

Scale every physical constant of the G1 consistently (kp × ms·s, kd × ms·s·√s, torque limits × ms·s, armature × ms·s², contact
time constants × √s) and the small robot becomes the *same dynamical system* as the G1, just faster. The student's joint angle
targets pass through unchanged, and only velocities in its observation are rescaled by √s. So the converted student scores on
the exactly scaled robot what it scores on the G1. That follows from the scaling itself, so it doesn't need a test.

The real-life question is how far the built robot **deviates** from the scaled G1. Each deviation maps to an equivalent change
of a G1 run in the real evaluator:

| Small-robot deviation | Equivalent G1 run |
|---|---|
| 50 Hz control loop (instead of 70.7 Hz) | G1 decided every 28 ms (35.7 Hz) — **tested: 46/58 alone, 56/58 with fly-by-wire 2** |
| Motor torque cap C | G1 cap C / (ms·s) |
| Real mass distribution (motors at joints) | G1 link masses moved the same way |
| Rotor inertia, friction, backlash, latency | The same changes, scaled, on the G1 |

## Files

| Path | What it is |
|---|---|
| `INDIGENOUS_ROBOT_SPEC.md` | The robot spec and phase plan |
| `phase0/` | Motor sizing: scaled G1 model (`robot_model.py`, `indigenous_s050.xml`), torque/speed feasibility over the 58 motions (`feasibility.py`), `REPORT.md` |
| `convert/convert_student.py` | `scaled_model()`: the evaluator's G1, every constant scaled for dynamic similarity |
| `convert/README.md` | The conversion maths, the control-rate test and its sanity checks |
| `convert/video_jobs.sh` | Records the four video motions, alone and with fly-by-wire 2 |
| `convert/render_indigenous_video.py` | Renders the side-by-side MP4 of the wood-finish 0.65 m robot |
| `../hold_harness/` | The control-rate harness in NVIDIA's evaluator (`run_hold.sh`, `run58_hold.sh`, `pm_eval_hold.py`); 58-test summaries in `results/58/<tag>/summary.txt` |
| `../fbw/` | MW fly-by-wire (`fbw_2.py`, `pm_eval_fbw2.py`) |

## Reproduce

Set your paths in `../env.sh` (ProtoMotions clone with the public `g1-bones-deploy` tracker, the Kimodo-G1 motion library, the
student checkpoint in `students/`). Then:

```bash
cd TRANSFER_POLICIES/hold_harness
./run58_hold.sh 5 h5_50hz                      # student alone, G1 at 50 Hz
./run58_hold.sh 7 h7_35hz                      # student alone, the small robot's 50 Hz loop
eval "export $(grep -oP '^F2="\K[^"]+' ../indigenous_robot/convert/video_jobs.sh)"   # the FBW_2 settings (gate, threshold, search)
PAR=2 BASE=10 ./run58_hold.sh 7 h7_35hz_fbw2 --fbw2   # + fly-by-wire 2, 2 jobs pinned to cores 10-11
cd ../indigenous_robot/convert
./video_jobs.sh nowait && python3 render_indigenous_video.py ../results/video/indigenous_robot_mw_student.mp4
```

Each evaluator job uses one core and about 1.7 GB of RAM. `PAR` sets how many run at once and `BASE` the first core.

## Next

Torque caps, mass distribution, rotor inertia and latency, each as
its equivalent G1 run. When all pass together, the body design is released with the rest of TRANSFER_POLICIES.

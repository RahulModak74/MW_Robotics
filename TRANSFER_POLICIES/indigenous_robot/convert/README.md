# Converting the MW student (G1) to the indigenous robot - status 2026-11-28

## The converter (exact under dynamic similarity)
Robot = G1 x s in length, masses x ms, inertias x ms s^2, same gravity and friction. Then a G1 policy runs unchanged if:
- obs: joint velocities and pelvis angular velocity x sqrt(s) (into G1 units); everything else unchanged. The reference block
  rotation is relative to the robot's own torso (verified: torso anchor reconstructs exactly, 0.00 deg; pelvis 0.8 deg off).
- action: PD joint targets pass through (angles).
- robot: kp x ms s, kd x ms s sqrt(s), torque limits x ms s, armature x ms s^2, joint friction x ms s, contact time
  constants x sqrt(s), contact widths x s, physics step and control period x sqrt(s) (50 Hz -> 70.7 Hz at s 0.5).
- pass rule: 0.5 m body error -> 0.5 s m.
`scaled_model()` in convert_student.py builds this scaled copy of the evaluator's compiled model.

## Consequence
The converted student on the exactly scaled robot is the SAME dynamical system as the student on the G1, so it scores what it
scores on the G1 in NVIDIA's evaluator: 40/58 alone, 58/58 with the FBW. That is math, not a test. The real-life question is how
much the robot DEVIATES from the scaled G1, and every deviation maps to an equivalent change of the G1 run:
| small-robot deviation | equivalent G1 run in the real evaluator |
|---|---|
| control loop 50 Hz instead of 70.7 Hz | G1 at 35.4 Hz (PD target held 28 ms) |
| motor torque cap C (Nm) | G1 cap C / (ms s) (= C / 0.0525 at 3.5 kg; the Phase 0 caps are >= 1.3 x the teacher's need) |
| real mass distribution (motors at joints, wood links) | G1 link masses re-distributed the same way |
| motor rotor inertia, friction, backlash, latency | same changes, scaled, on the G1 |

## Replica attempt (not usable for the student)
`convert_student.py` runs the student in the local evaluator replica (../calculated/replay.py) with the scaled model.
On the plain G1 it gets 1/6 on clips the student mostly passes in the real evaluator (best after rebuilding the reference
rotation and spawning moving). The replica was built for the calculated policy and does not reproduce the evaluator's spawn and
reference timing closely enough for the student. Its scores are NOT reported as results.

## Control-rate test in the REAL evaluator (`../../hold_harness/`: `pm_eval_hold.py`, `run_hold.sh`, `run58_hold.sh`)
The small robot running its loop at 50 Hz is, in G1 units, the G1 decided every 28.3 ms (35.4 Hz). The harness:
- ProtoMotions' own evaluator, MuJoCo CPU, the MW student r7c_mwv3ctl_s100 unchanged; nothing in ProtoMotions, the student or fbw.py
  is edited (config overrides + hooks only).
- Evaluator tick 250 Hz (1 kHz physics and PD unchanged); reference look-ahead kept at the student's 20/40/80/160 ms (future steps
  5/10/20/40 ticks); evaluation window kept at 12 s (max_eval_steps x5).
- The student decides every HOLD ticks and its PD target is held in between: HOLD 5 = 50 Hz (baseline in the same harness),
  HOLD 7 = 28 ms = 35.7 Hz (the small robot's 50 Hz loop, 1 % conservative).
- With FBW: its look-ahead steps one decision (HOLD x 4 ms of physics) and moves the reference by HOLD/5 of a 20 ms step
  (fractional shift; equals priors.next_obs exactly at HOLD 5).

Sanity (dance clip): observations at tick 50 / hold 1 and tick 100 / hold 2 are identical for the first steps, then drift from
float rounding (1e-5 by step 10) and the dance becomes chaotic by 0.8 s (step 40). A student-alone pass/fail on one run is
sensitive to rounding, so the result is the PAIRED 58-test count (HOLD 5 vs HOLD 7 in the same harness), not a bit match
to the 40/58 of the original 50 Hz runs.

### Result 2026-11-28: student alone, paired 58-test

| student alone, real evaluator | dance clip x7 | familiar 21 | dances 30 | total |
|---|---|---|---|---|
| HOLD 5 = 50 Hz baseline (same harness) | 0/7 | 18/21 | 20/30 | 38/58 |
| **HOLD 7 = 35.7 Hz = the small robot's 50 Hz loop** | **5/7** | **16/21** | **25/30** | **46/58** |

(The original 50 Hz runs: 40/58.) The converted student loses nothing overall on the small robot's 50 Hz loop. Single runs
are rounding-chaotic (the dance-clip block most), so the +8 is not claimed as a gain until repeat seeds confirm it.
Summaries: ../../hold_harness/results/58/<tag>/summary.txt. With FBW_2 at HOLD 7: tag h7_35hz_fbw2 (see ../README.md).

## Next
Paired 58-test with FBW_2 at HOLD 7, then torque caps, mass distribution, rotor inertia, latency, each as its equivalent G1 run.

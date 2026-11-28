# INDIGENOUS ROBOT SPEC - our own humanoid, trained once, run on CPU

2026-11-28. Status: Phase 0 step 1 DONE (phase0/REPORT.md: legs <= 8.1 Nm, arms <= 1.6 Nm with 30 % margin); next = motor shortlist. The fully calculated policy (../calculated/, best 12/58) is
PARKED. Its tools are reused here for design and safety, not as the controller.

## 1. Goal

Our own humanoid: wooden structure, locally sourced motors, our own torque limits. It must reach the same **58/58** on the
58-test protocol that the MW student + FBW gets on the G1, on **CPU**, and then **go live** on the real robot.
This replaces the whole Unitree robot (hardware + controller), which matters more than replacing one GPU training call.

Division of labour:

| piece | made by | runs on |
|---|---|---|
| robot design (dimensions, motors, joint ranges) | calculated feasibility (Phase 0) | CPU |
| teacher (motion tracker) | ProtoMotions training, ONE GPU run | A100, ~12 h |
| student (deployed policy) | MW distillation (MW_Robotics pipeline) | CPU |
| safety layer | MW fly-by-wire (FBW), envelope from calculated margins | CPU |

Budget: one 12 h A100 run is about USD 300-400 with iterations (owner estimate). Everything else is CPU.

## 2. Why this split (evidence)

- MW_Robotics on the G1: MW student alone 40/58, + FBW **58/58**, CPU, NVIDIA's open-source evaluator.
- The fully calculated policy (../calculated/, 2026-11-22..28): fully calculated policy 12/58. Calculated LQR gains track 3 s of dance to 4-9 mm when given
  the trained teacher's targets; the calculated feed-forward is 0.16-0.25 rad off. The trained policy carries the feed-forward for
  every situation; physics is best at design, envelopes and gains (../calculated/design/DESIGN_GAIN_LIBRARY.md).

## 3. Starting specification (placeholders until Phase 0 fixes them)

| item | starting value | decided by |
|---|---|---|
| height / mass | **0.65 m / ~3-4 kg** (test robot, half of the G1's 1.32 m; owner 2026-11-28) | Phase 0 sweep |
| degrees of freedom | 29, same layout as the G1 (6 per leg, 3 waist, 7 per arm), so the 58-test protocol, observation (349) and action (29) carry over | fixed |
| structure | wood links (density measured per species), metal at motor mounts, knees and ankles | Phase 0 + Phase 3 flex tests |
| actuators | quasi-direct-drive motors + low-ratio gearbox for legs/waist; smaller servos for arms; candidate list in Phase 0 | Phase 0 torque/speed report |
| sensing | joint encoders on every joint, pelvis IMU (gyro + gravity), foot contact (switches or force) | fixed |
| control | 50 Hz policy, 1 kHz joint PD on motor drivers (same interface as the G1 sim) | fixed |
| compute | x86 CPU board (target: student + FBW inside 20 ms) | Phase 4 |

### 3a. Why half size first (scaling, to be confirmed by the Phase 0 calculation)
- Mass scales with length cubed: 0.5^3 = 1/8 of a same-density robot; for wood, ~3-4 kg instead of the G1's ~35 kg.
- Joint torque scales with mass x lever = length^4: about 1/16 of the full-size need (rough knee peak ~6-10 Nm instead of
  ~100+ Nm). That brings the legs into the range of small, cheap, locally sourceable motors, and a fall breaks less.
- Time scales with sqrt(length) (Froude): the same motion looks dynamically alike when played ~1.4x faster. For the 58 tests,
  retarget poses to the smaller body and keep the clip timing (the evaluator's timing); Phase 0 reports both timings.
- The pipeline (teacher -> MW student -> FBW, 58-test protocol, 29 joints) is identical, so a pass at 0.65 m de-risks the full-size
  robot; only Phase 0 sizing and Phase 3 measurement are redone at full size.

## 4. Phases and gates

### Phase 0 - design in simulation (CPU, calculated) - "measure the angles where it fails"
1. Parametric MJCF of the robot: link lengths, wood masses from density and section, joint ranges, motor catalogue (peak/continuous
   torque, speed, gear ratio, rotor inertia -> armature).
2. Retarget the 58 test motions (dance clip, 21 familiar, 30 generated dances) to the new body.
3. Per motion, calculated with the existing tools (inverse dynamics + push-only friction-cone support, capture-point margin):
   torque and speed per joint vs the motor's curve; balance margin; foot slip; joint-range hits.
4. Sweep size / mass split / motors until every motion is feasible with margin.

Deliverable: robot spec + feasibility report (per joint: peak and RMS torque, speed, margin; per motion: pass/fail and why).
**Gate 0:** 58/58 motions physically feasible with >= 30 % torque margin on every joint.

### Phase 1 - teacher (one GPU run)
- ProtoMotions motion tracker on the new MJCF, same 58-test protocol.
- Domain randomisation over what Phase 3 will measure: link masses +-15 %, joint friction, armature, motor strength +-20 %,
  backlash, wood flex as joint compliance, 20-40 ms latency.
- Rent one A100 for ~12 h; iterate on CPU first (short runs) so the GPU time is spent once.

**Gate 1:** teacher 58/58 on the new body with NVIDIA's evaluator.

### Phase 2 - MW student + FBW (CPU)
- Distil with the MW_Robotics pipeline (step1_extraction/student), FBW envelope D from the calculated margins.
- Optional: the student learns only the residual on top of the calculated support torques and gains (gainlib.py), which should mean
  less data and a smaller student.

**Gate 2:** student alone >= 40/58; student + FBW **58/58** on CPU (1 run each, raw counts).

### Phase 3 - build and measure (system identification)
- Bench test every joint: friction, rotor inertia, backlash, torque limit and thermal limit, structural flex under load.
- Put the measured numbers into the MJCF; rerun Gate 2. If the measurements fall outside the Phase 1 randomisation, retrain once.
- Tethered tests on the real robot: stand, gestures, then the familiar motions, then dances.

**Gate 3:** sim with measured parameters still 58/58; tethered robot passes the standing and gesture motions.

### Phase 4 - go live (real time)
- Student + FBW inside the 20 ms control step on the onboard CPU. Known open problem from the G1 work: C++ FBW at near real-time speed
  is 50/58 (MW_Robotics/step1_extraction/cpp_student/OPEN_PROBLEM.md); the student's uncertainty gate skips physics on ~80 % of steps.

**Gate 4:** real time on the onboard CPU at 58/58 in sim with measured parameters; untethered on the real robot.

## 5. Risks (biggest first)

1. **Sim-to-real:** the model, not the policy, breaks real robots. Defence: Phase 3 measurement + Phase 1 randomisation.
2. **Wood:** flex, creep, loosening joints. Model it as compliance; metal at load paths; re-measure after wear.
3. **Motor torque density:** hobby servos cannot dance. Quasi-direct-drive motors can, but they drive cost and mass. Phase 0 sizes them.
4. **Real-time FBW:** 50/58 at near real-time today on the G1 (Phase 4).

## 6. Reused assets

- ../calculated/: inverse dynamics, friction-cone support, capture-point margins (wbc.py), LQR gains (gainlib.py),
  evaluator replica (replay.py), per-motion failure analysis -> Phase 0 and FBW envelope.
- MW_Robotics: student distillation, FBW D, C++ kernel, uncertainty gate -> Phases 2 and 4.
- ProtoMotions evaluator + 58-test protocol -> every gate.

## 7. Rules

Simulation results are reported as raw counts (X/N, 1 run each), run with NVIDIA's open-source evaluator. No 58/58 claim for the new
robot before Gate 2 passes. The student is "trained/distilled"; the Phase 0 numbers are "calculated".

## 8. Next action

Phase 0, step 1: parametric MJCF (start 0.65 m / ~3-4 kg, the G1 layout scaled by 0.5) and the torque/balance feasibility report over the
58 motions. Height confirmed (0.65 m test robot); motor candidates come out of the Phase 0 torque report.

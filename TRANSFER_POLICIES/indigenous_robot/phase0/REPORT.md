# Phase 0 report - half-size indigenous humanoid (0.65 m, 3.5 kg), 2026-11-28

Calculated on CPU over the 58-test motions (dance clip + 21 familiar + 30 generated dances = 52 distinct motions, 19.3k frames
after skipping spawn drops and segment cuts). Source: the NVIDIA teacher's recorded G1 runs in the ProtoMotions evaluator.
Tools: `robot_model.py` (G1 layout scaled by s, mass M), `feasibility.py` (two torque estimates, below).
Full tables: `results/s050_froude.md` (main), `results/s050_clip.md`, `results/g1_s100.md` (validation).

## Method and validation

- (A) **Inverse dynamics** with push-only feet (friction cone, mu 0.7) on the scaled model. At full size it matches the teacher's
  applied torques on 12 of 15 leg/waist joints within ~15 %. It under-estimates the knee (~2x) and ankle roll (~2-3x), because
  an even spread over the sole cannot know where the real centre of pressure sits.
- (B) **Dynamic similarity:** the teacher's real G1 torques x (mass ratio x s) = x 0.0525. This is exact when the small robot
  plays the motions 1.41x faster (Froude timing); speeds then scale x 1.41. The teacher hits a G1 motor limit on 0.46 % of frames.
- Motor need = 1.3 x max(A, B): a 30 % margin on the larger estimate.

## Motor requirements (peak, with 30 % margin; worst of 52 motions, p99.5)

| group | joints | torque need (Nm) | peak speed (rad/s) | G1 for comparison (Nm) |
|---|---|---|---|---|
| hip roll / knee | 4 | **4.4 - 8.1** | 5 - 18 | 139 |
| hip pitch / yaw | 4 | 2.9 - 5.7 | 7 - 11 | 88 |
| ankle pitch / roll | 4 | 2.8 - 3.8 | 12 - 20 | 50 |
| waist | 3 | 1.9 - 4.2 | 5 - 6 | 50-88 |
| shoulder / elbow | 8 | 0.5 - 1.6 | 10 - 31 | 25 |
| wrist | 6 | 0.2 - 0.3 | 4 - 11 | 5-25 |

- Legs and waist (15 joints) need **<= 8.1 Nm peak and up to ~20 rad/s**. That is the small brushless motor + planetary gearbox
  class (quasi-direct drive). Standard hobby servos have the torque but are too slow for the ankles and knees in dances.
- Arms need **<= 1.6 Nm**; wrists **<= 0.3 Nm**. That is high-speed servo class. The shoulder pitch speed (p99.5 28-31 rad/s) is
  the one arm number to verify; it may come from fast arm swings in dances or from finite-difference spikes.
- RMS (thermal) torques are 2-4x below peak: legs <= 2.1 Nm RMS.

## Balance

- By dynamic similarity, every motion the G1 teacher passed (58/58) is physically possible for the half-size robot at Froude
  timing, given these torques and the same foot friction.
- Calculated check (A): 50/52 motions have < 5 % frames where push-only feet cannot produce the needed base wrench (median 0.0-0.1 %).
  The two above that, shadow boxing (fam19, 11 % at clip timing) and dnc05 (7 %), have no airborne phase. Since the teacher passed
  both, the gap is my simple contact detection (fast toe/edge contacts), not the motions.
- Joint ranges are unchanged (same angles), so no new range limits.

## Gate 0

Gate: all 58 motions feasible with >= 30 % torque margin on every joint. **Met on paper for the motor classes above.**
Final sign-off needs the chosen motors' torque-speed curves checked against the per-joint peak torque AND speed (the next step).

## Next

1. Motor shortlist per joint group from the requirements above (local suppliers), with each candidate's torque-speed curve, mass
   and rotor inertia (armature) entered into `robot_model.py`.
2. Re-run `feasibility.py` with real motor masses (they shift the mass distribution) and armature; check torque AND speed per frame.
3. Wood: section sizes per link for stiffness. Then the MJCF for Phase 1 (teacher training).

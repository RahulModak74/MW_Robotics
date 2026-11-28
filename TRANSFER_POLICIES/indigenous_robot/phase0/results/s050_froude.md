# Phase 0 feasibility - s050_froude

Scale s = 0.5, mass 3.5 kg, timing factor 0.707 (1 = clip timing; 0.707 = Froude). Calculated inverse dynamics
with push-only feet (friction cone mu 0.7) over 52 motions = the 58-test set (dance clip, 21 familiar, 30 dances),
18969 frames. Source: NVIDIA teacher's recorded G1 runs (joint angles carry over exactly).

## Per joint (worst motion)

Two estimates per joint: (A) calculated inverse dynamics at clip timing (centre of pressure from an even spread over the
touching sole corners: under-estimates knee and ankle roll at s = 1, see validation); (B) the teacher's applied G1 torque
scaled by dynamic similarity, exact at Froude timing: torque x (mass ratio x s) = x 0.0525, speed x 1/sqrt(s).

| joint | (A) peak p99.5 (Nm) | (A) worst RMS | (B) peak p99.5 (Nm) | (B) worst RMS | peak speed A / B (rad/s) | **motor need = 1.3 x max(A, B) (Nm)** | G1 limit (Nm) |
|---|---|---|---|---|---|---|---|
| left_hip_pitch | 4.41 | 1.84 | 3.21 | 1.31 | 7.3 / 7.5 | **5.73** | 88 |
| left_hip_roll | 2.85 | 1.19 | 3.34 | 1.22 | 4.4 / 4.6 | **4.35** | 139 |
| left_hip_yaw | 2.01 | 0.56 | 2.19 | 0.60 | 9.8 / 10.6 | **2.85** | 88 |
| left_knee | 3.68 | 0.88 | 5.30 | 1.78 | 12.8 / 17.6 | **6.89** | 139 |
| left_ankle_pitch | 2.55 | 0.92 | 2.62 | 1.07 | 9.3 / 15.3 | **3.41** | 50 |
| left_ankle_roll | 0.81 | 0.21 | 2.15 | 0.52 | 7.9 / 19.8 | **2.79** | 50 |
| right_hip_pitch | 3.30 | 1.11 | 2.77 | 0.88 | 6.3 / 6.5 | **4.29** | 88 |
| right_hip_roll | 5.26 | 1.06 | 6.23 | 1.14 | 4.8 / 5.1 | **8.10** | 139 |
| right_hip_yaw | 3.07 | 0.55 | 4.00 | 0.66 | 7.0 / 6.9 | **5.20** | 88 |
| right_knee | 5.15 | 0.91 | 6.16 | 2.12 | 13.7 / 13.9 | **8.01** | 139 |
| right_ankle_pitch | 2.89 | 1.02 | 2.62 | 1.13 | 10.4 / 12.4 | **3.76** | 50 |
| right_ankle_roll | 0.81 | 0.22 | 2.31 | 1.05 | 9.2 / 18.9 | **3.01** | 50 |
| waist_yaw | 1.32 | 0.43 | 1.48 | 0.48 | 4.5 / 5.4 | **1.93** | 88 |
| waist_roll | 3.25 | 0.59 | 2.52 | 0.58 | 5.4 / 5.8 | **4.23** | 50 |
| waist_pitch | 2.79 | 1.10 | 1.85 | 0.67 | 5.6 / 5.8 | **3.63** | 50 |
| left_shoulder_pitch | 1.05 | 0.27 | 1.22 | 0.60 | 28.1 / 31.3 | **1.58** | 25 |
| left_shoulder_roll | 1.23 | 0.26 | 1.08 | 0.39 | 10.1 / 10.6 | **1.59** | 25 |
| left_shoulder_yaw | 0.62 | 0.10 | 0.55 | 0.19 | 14.7 / 17.2 | **0.80** | 25 |
| left_elbow | 0.47 | 0.09 | 0.62 | 0.27 | 13.6 / 13.0 | **0.80** | 25 |
| left_wrist_roll | 0.03 | 0.01 | 0.16 | 0.05 | 11.5 / 10.1 | **0.20** | 25 |
| left_wrist_pitch | 0.14 | 0.02 | 0.22 | 0.12 | 4.2 / 4.1 | **0.28** | 5 |
| left_wrist_yaw | 0.11 | 0.02 | 0.17 | 0.06 | 6.3 / 5.8 | **0.22** | 5 |
| right_shoulder_pitch | 0.87 | 0.31 | 1.01 | 0.31 | 21.9 / 21.5 | **1.31** | 25 |
| right_shoulder_roll | 0.86 | 0.22 | 0.85 | 0.38 | 9.8 / 11.0 | **1.11** | 25 |
| right_shoulder_yaw | 0.43 | 0.10 | 0.53 | 0.13 | 15.7 / 15.5 | **0.69** | 25 |
| right_elbow | 0.29 | 0.09 | 0.37 | 0.20 | 14.0 / 13.4 | **0.48** | 25 |
| right_wrist_roll | 0.04 | 0.01 | 0.17 | 0.05 | 10.3 / 9.6 | **0.22** | 25 |
| right_wrist_pitch | 0.08 | 0.02 | 0.22 | 0.05 | 5.2 / 4.8 | **0.28** | 5 |
| right_wrist_yaw | 0.07 | 0.01 | 0.15 | 0.06 | 7.7 / 7.0 | **0.19** | 5 |

Teacher torque at its G1 limit on 0.46 % of frames (where (B) is capped by the G1 motor).

## Per motion

| motion | frames | balance infeasible frames (unmet base wrench > 5 % mg) | median / p95 unmet | worst joint (p99.5 / need) |
|---|---|---|---|---|
| dance | 223 | 2.2 % | 0.0 / 1.3 % | left_ankle_pitch |
| fam00 | 456 | 0.7 % | 0.0 / 0.0 % | left_ankle_pitch |
| fam01 | 440 | 0.0 % | 0.0 / 0.0 % | left_ankle_pitch |
| fam02 | 345 | 0.0 % | 0.0 / 0.0 % | left_ankle_pitch |
| fam03 | 290 | 0.3 % | 0.0 / 0.8 % | right_hip_pitch |
| fam04 | 470 | 0.0 % | 0.0 / 0.0 % | left_wrist_pitch |
| fam05 | 336 | 0.3 % | 0.0 / 0.1 % | right_hip_pitch |
| fam06 | 335 | 0.0 % | 0.0 / 0.0 % | right_shoulder_roll |
| fam07 | 351 | 2.0 % | 0.0 / 0.8 % | right_hip_pitch |
| fam08 | 360 | 0.0 % | 0.0 / 0.0 % | left_elbow |
| fam09 | 425 | 0.0 % | 0.0 / 0.0 % | left_ankle_pitch |
| fam10 | 403 | 0.0 % | 0.0 / 0.5 % | left_hip_yaw |
| fam11 | 365 | 1.6 % | 0.0 / 0.3 % | left_hip_roll |
| fam12 | 456 | 0.0 % | 0.0 / 0.0 % | right_shoulder_roll |
| fam13 | 291 | 0.7 % | 0.0 / 0.1 % | left_ankle_pitch |
| fam14 | 371 | 4.0 % | 0.0 / 2.3 % | left_knee |
| fam15 | 455 | 0.0 % | 0.0 / 0.0 % | left_wrist_pitch |
| fam16 | 296 | 0.0 % | 0.0 / 0.0 % | waist_pitch |
| fam17 | 396 | 0.0 % | 0.0 / 0.0 % | right_wrist_yaw |
| fam18 | 421 | 0.0 % | 0.0 / 0.0 % | right_shoulder_roll |
| fam19 | 306 | 5.2 % | 0.0 / 5.0 % | left_hip_pitch |
| fam20 | 276 | 0.0 % | 0.0 / 0.0 % | right_wrist_roll |
| dnc00 | 386 | 0.0 % | 0.0 / 0.0 % | left_wrist_roll |
| dnc01 | 300 | 0.7 % | 0.0 / 0.7 % | left_ankle_pitch |
| dnc02 | 385 | 3.6 % | 0.0 / 3.0 % | left_ankle_pitch |
| dnc03 | 405 | 0.2 % | 0.0 / 0.0 % | right_elbow |
| dnc04 | 326 | 0.3 % | 0.0 / 0.4 % | left_shoulder_pitch |
| dnc05 | 426 | 7.3 % | 0.0 / 7.4 % | left_ankle_pitch |
| dnc06 | 356 | 0.0 % | 0.0 / 0.0 % | right_elbow |
| dnc07 | 278 | 0.0 % | 0.0 / 0.1 % | right_wrist_yaw |
| dnc08 | 280 | 0.0 % | 0.0 / 0.0 % | left_ankle_pitch |
| dnc09 | 350 | 0.0 % | 0.0 / 0.0 % | right_wrist_pitch |
| dnc10 | 400 | 0.0 % | 0.0 / 0.1 % | left_ankle_pitch |
| dnc11 | 291 | 0.0 % | 0.0 / 0.0 % | left_wrist_roll |
| dnc12 | 423 | 0.5 % | 0.0 / 0.9 % | right_shoulder_yaw |
| dnc13 | 383 | 0.3 % | 0.0 / 0.3 % | left_ankle_pitch |
| dnc14 | 440 | 0.5 % | 0.0 / 0.0 % | right_wrist_pitch |
| dnc15 | 365 | 0.0 % | 0.0 / 0.0 % | right_elbow |
| dnc16 | 288 | 0.0 % | 0.0 / 0.0 % | right_wrist_yaw |
| dnc17 | 306 | 0.0 % | 0.0 / 0.0 % | right_wrist_yaw |
| dnc18 | 463 | 0.2 % | 0.0 / 0.0 % | right_elbow |
| dnc19 | 365 | 0.3 % | 0.0 / 0.0 % | left_wrist_roll |
| dnc20 | 301 | 0.0 % | 0.0 / 0.0 % | left_hip_roll |
| dnc21 | 273 | 0.0 % | 0.0 / 0.0 % | right_elbow |
| dnc22 | 435 | 0.0 % | 0.0 / 0.0 % | right_elbow |
| dnc23 | 350 | 0.0 % | 0.0 / 0.0 % | right_ankle_pitch |
| dnc24 | 421 | 0.0 % | 0.0 / 0.0 % | left_wrist_roll |
| dnc25 | 393 | 0.0 % | 0.0 / 0.0 % | right_wrist_pitch |
| dnc26 | 433 | 0.0 % | 0.0 / 0.0 % | left_ankle_pitch |
| dnc27 | 303 | 1.3 % | 0.0 / 0.8 % | left_ankle_pitch |
| dnc28 | 471 | 0.0 % | 0.0 / 0.2 % | left_wrist_roll |
| dnc29 | 306 | 0.0 % | 0.0 / 0.0 % | left_ankle_pitch |

# Phase 0 feasibility - s050_clip

Scale s = 0.5, mass 3.5 kg, timing factor 1.000 (1 = clip timing; 0.707 = Froude). Calculated inverse dynamics
with push-only feet (friction cone mu 0.7) over 52 motions = the 58-test set (dance clip, 21 familiar, 30 dances),
18969 frames. Source: NVIDIA teacher's recorded G1 runs (joint angles carry over exactly).

## Per joint (worst motion)

Two estimates per joint: (A) calculated inverse dynamics at clip timing (centre of pressure from an even spread over the
touching sole corners: under-estimates knee and ankle roll at s = 1, see validation); (B) the teacher's applied G1 torque
scaled by dynamic similarity, exact at Froude timing: torque x (mass ratio x s) = x 0.0525, speed x 1/sqrt(s).

| joint | (A) peak p99.5 (Nm) | (A) worst RMS | (B) peak p99.5 (Nm) | (B) worst RMS | peak speed A / B (rad/s) | **motor need = 1.3 x max(A, B) (Nm)** | G1 limit (Nm) |
|---|---|---|---|---|---|---|---|
| left_hip_pitch | 4.34 | 1.91 | 3.21 | 1.31 | 5.1 / 7.5 | **5.64** | 88 |
| left_hip_roll | 2.35 | 1.08 | 3.34 | 1.22 | 3.1 / 4.6 | **4.35** | 139 |
| left_hip_yaw | 1.45 | 0.49 | 2.19 | 0.60 | 6.9 / 10.6 | **2.85** | 88 |
| left_knee | 2.34 | 0.80 | 5.30 | 1.78 | 9.0 / 17.6 | **6.89** | 139 |
| left_ankle_pitch | 2.25 | 1.01 | 2.62 | 1.07 | 6.5 / 15.3 | **3.41** | 50 |
| left_ankle_roll | 0.72 | 0.32 | 2.15 | 0.52 | 5.6 / 19.8 | **2.79** | 50 |
| right_hip_pitch | 2.48 | 1.16 | 2.77 | 0.88 | 4.4 / 6.5 | **3.61** | 88 |
| right_hip_roll | 3.34 | 1.12 | 6.23 | 1.14 | 3.4 / 5.1 | **8.10** | 139 |
| right_hip_yaw | 2.07 | 0.53 | 4.00 | 0.66 | 5.0 / 6.9 | **5.20** | 88 |
| right_knee | 3.56 | 0.88 | 6.16 | 2.12 | 9.7 / 13.9 | **8.01** | 139 |
| right_ankle_pitch | 2.22 | 0.88 | 2.62 | 1.13 | 7.4 / 12.4 | **3.41** | 50 |
| right_ankle_roll | 0.77 | 0.36 | 2.31 | 1.05 | 6.5 / 18.9 | **3.01** | 50 |
| waist_yaw | 0.66 | 0.22 | 1.48 | 0.48 | 3.2 / 5.4 | **1.93** | 88 |
| waist_roll | 1.71 | 0.36 | 2.52 | 0.58 | 3.8 / 5.8 | **3.28** | 50 |
| waist_pitch | 1.99 | 1.00 | 1.85 | 0.67 | 4.0 / 5.8 | **2.59** | 50 |
| left_shoulder_pitch | 0.54 | 0.27 | 1.22 | 0.60 | 19.9 / 31.3 | **1.58** | 25 |
| left_shoulder_roll | 0.68 | 0.22 | 1.08 | 0.39 | 7.2 / 10.6 | **1.40** | 25 |
| left_shoulder_yaw | 0.33 | 0.09 | 0.55 | 0.19 | 10.4 / 17.2 | **0.71** | 25 |
| left_elbow | 0.26 | 0.09 | 0.62 | 0.27 | 9.6 / 13.0 | **0.80** | 25 |
| left_wrist_roll | 0.01 | 0.01 | 0.16 | 0.05 | 8.1 / 10.1 | **0.20** | 25 |
| left_wrist_pitch | 0.07 | 0.02 | 0.22 | 0.12 | 3.0 / 4.1 | **0.28** | 5 |
| left_wrist_yaw | 0.06 | 0.01 | 0.17 | 0.06 | 4.5 / 5.8 | **0.22** | 5 |
| right_shoulder_pitch | 0.47 | 0.31 | 1.01 | 0.31 | 15.5 / 21.5 | **1.31** | 25 |
| right_shoulder_roll | 0.52 | 0.20 | 0.85 | 0.38 | 6.9 / 11.0 | **1.10** | 25 |
| right_shoulder_yaw | 0.24 | 0.10 | 0.53 | 0.13 | 11.1 / 15.5 | **0.69** | 25 |
| right_elbow | 0.19 | 0.08 | 0.37 | 0.20 | 9.9 / 13.4 | **0.48** | 25 |
| right_wrist_roll | 0.02 | 0.01 | 0.17 | 0.05 | 7.3 / 9.6 | **0.22** | 25 |
| right_wrist_pitch | 0.05 | 0.02 | 0.22 | 0.05 | 3.7 / 4.8 | **0.28** | 5 |
| right_wrist_yaw | 0.04 | 0.01 | 0.15 | 0.06 | 5.5 / 7.0 | **0.19** | 5 |

Teacher torque at its G1 limit on 0.46 % of frames (where (B) is capped by the G1 motor).

## Per motion

| motion | frames | balance infeasible frames (unmet base wrench > 5 % mg) | median / p95 unmet | worst joint (p99.5 / need) |
|---|---|---|---|---|
| dance | 223 | 4.5 % | 0.0 / 4.5 % | left_ankle_pitch |
| fam00 | 456 | 1.5 % | 0.0 / 2.1 % | right_ankle_pitch |
| fam01 | 440 | 0.0 % | 0.0 / 0.9 % | right_ankle_pitch |
| fam02 | 345 | 0.0 % | 0.0 / 0.0 % | right_hip_pitch |
| fam03 | 290 | 1.7 % | 0.6 / 3.0 % | right_hip_pitch |
| fam04 | 470 | 0.0 % | 0.0 / 0.0 % | left_wrist_pitch |
| fam05 | 336 | 0.3 % | 0.0 / 0.8 % | right_hip_pitch |
| fam06 | 335 | 0.0 % | 0.0 / 0.0 % | right_shoulder_roll |
| fam07 | 351 | 2.8 % | 0.1 / 3.6 % | right_hip_pitch |
| fam08 | 360 | 0.3 % | 0.0 / 0.0 % | left_shoulder_yaw |
| fam09 | 425 | 0.0 % | 0.0 / 0.7 % | left_ankle_pitch |
| fam10 | 403 | 1.0 % | 0.3 / 2.9 % | left_hip_yaw |
| fam11 | 365 | 3.3 % | 0.0 / 4.2 % | left_hip_roll |
| fam12 | 456 | 0.0 % | 0.0 / 0.0 % | right_shoulder_roll |
| fam13 | 291 | 1.7 % | 0.3 / 2.8 % | left_ankle_pitch |
| fam14 | 371 | 4.3 % | 0.0 / 4.0 % | left_knee |
| fam15 | 455 | 0.0 % | 0.0 / 0.0 % | left_wrist_pitch |
| fam16 | 296 | 0.0 % | 0.0 / 0.0 % | waist_pitch |
| fam17 | 396 | 0.0 % | 0.0 / 0.0 % | right_wrist_yaw |
| fam18 | 421 | 0.0 % | 0.0 / 0.0 % | right_shoulder_roll |
| fam19 | 306 | 11.1 % | 0.0 / 9.4 % | left_hip_pitch |
| fam20 | 276 | 0.0 % | 0.0 / 0.0 % | right_wrist_roll |
| dnc00 | 386 | 0.0 % | 0.0 / 0.0 % | waist_pitch |
| dnc01 | 300 | 1.7 % | 0.0 / 3.1 % | left_ankle_pitch |
| dnc02 | 385 | 3.6 % | 0.0 / 4.3 % | left_ankle_pitch |
| dnc03 | 405 | 0.5 % | 0.0 / 0.0 % | right_elbow |
| dnc04 | 326 | 0.3 % | 0.0 / 0.2 % | left_shoulder_pitch |
| dnc05 | 426 | 9.4 % | 0.0 / 9.8 % | left_ankle_pitch |
| dnc06 | 356 | 0.0 % | 0.0 / 0.0 % | right_elbow |
| dnc07 | 278 | 0.4 % | 0.0 / 2.3 % | right_wrist_yaw |
| dnc08 | 280 | 0.0 % | 0.0 / 0.0 % | left_ankle_pitch |
| dnc09 | 350 | 0.0 % | 0.0 / 0.0 % | right_wrist_pitch |
| dnc10 | 400 | 0.8 % | 0.0 / 3.3 % | left_ankle_pitch |
| dnc11 | 291 | 0.0 % | 0.0 / 0.0 % | left_wrist_roll |
| dnc12 | 423 | 1.2 % | 0.0 / 0.3 % | right_shoulder_roll |
| dnc13 | 383 | 0.5 % | 0.0 / 2.8 % | left_ankle_pitch |
| dnc14 | 440 | 0.7 % | 0.0 / 0.0 % | right_wrist_pitch |
| dnc15 | 365 | 0.0 % | 0.0 / 0.0 % | right_hip_pitch |
| dnc16 | 288 | 0.0 % | 0.0 / 1.3 % | right_wrist_yaw |
| dnc17 | 306 | 0.3 % | 0.0 / 0.0 % | right_wrist_yaw |
| dnc18 | 463 | 0.4 % | 0.0 / 0.3 % | right_elbow |
| dnc19 | 365 | 0.3 % | 0.0 / 0.0 % | left_wrist_roll |
| dnc20 | 301 | 0.0 % | 0.0 / 0.0 % | left_hip_roll |
| dnc21 | 273 | 0.0 % | 0.0 / 0.0 % | right_ankle_pitch |
| dnc22 | 435 | 0.0 % | 0.0 / 0.0 % | right_ankle_pitch |
| dnc23 | 350 | 0.0 % | 0.0 / 0.0 % | right_ankle_pitch |
| dnc24 | 421 | 0.0 % | 0.0 / 0.0 % | waist_pitch |
| dnc25 | 393 | 0.0 % | 0.0 / 0.0 % | waist_pitch |
| dnc26 | 433 | 0.0 % | 0.0 / 0.0 % | left_ankle_pitch |
| dnc27 | 303 | 3.0 % | 0.0 / 3.4 % | right_ankle_pitch |
| dnc28 | 471 | 1.1 % | 0.0 / 2.2 % | left_wrist_roll |
| dnc29 | 306 | 0.0 % | 0.0 / 0.8 % | left_ankle_pitch |

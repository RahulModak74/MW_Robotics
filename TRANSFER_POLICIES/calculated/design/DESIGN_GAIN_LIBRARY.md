# Calculated gain library policy (`calc_lib`) - design, 2026-11-28

Owner idea: the 8 MB MW student works because it carries far more decision numbers than our 1.8 kB calculated policy.
Build a calculated policy of ~800 kB: hundreds of physics-derived "rules" (foot, bend/lean, torso, turn), each a full gain matrix.

## 1. Evidence (measured this session)

**What the student actually is** (`r7c_mwv3ctl_s100.pt`, 8.4 MB, 2.10 M numbers):
- action path = MLP 365 -> 512 -> 512 -> 512 -> 29 (~730 k numbers); the rest is the state manifold (VAE, 16-d latent), a
  next-state head and the Bayesian last-layer covariance (513 x 513).

**How the student decides** (`calc/design/student_gains.py`: its local gain d(PD target)/d(obs) at 551 teacher states, 6 clips):

| | student | calc_band |
|---|---|---|
| d target / d joint angle, off-diagonal share | **90 %** (cross-coupled) | diagonal joint PD + support solve |
| legs <- body tilt (gravity reading) | **2.9** | small; tilt only enters through the balance force |
| legs <- joint velocity | **0.09** (almost unused) | large (1.7x env kd, through a 20 ms-held target) |
| leg gain magnitude (norm) | 4.5 | ~13 (median), with discontinuous jumps (one state: 9441) |
| one gain matrix explains | 62 % | - |
| 8 / 32 / 128 matrices explain | 83 / 91 / **97 %** | - |

Reading: the student is a smooth, cross-coupled, tilt-driven, soft, velocity-light feedback law that changes with the
situation. About 100 distinct gain matrices cover 97 % of it. calc_band is the opposite on every axis: diagonal, stiff,
velocity-heavy and non-smooth. That matches the rocking we saw (delayed velocity feedback through the held target).

**Can physics calculate such matrices?** (`calc/design/lqr_probe.py`): linearise the EVALUATOR's own 20 ms control step
(1 kHz PD, target held, MuJoCo contacts) at a teacher state, then solve discrete LQR:

| state | open loop | closed loop | off-diagonal share | legs <- pelvis tilt |
|---|---|---|---|---|
| dnc06 @120 | 1.059 (falls) | 0.991 (stable) | 79 % | 14.0 |
| dnc23 @150 | 1.050 (falls) | 0.991 (stable) | 87 % | 27.4 |

The calculated gains have the student's structure: cross-coupled, with strong tilt-to-legs feedback. The 20 ms target hold is
inside the model, so the gains are stable with it by construction. That is the thing our PD could not do. Magnitudes are 3-6x the
student's, which is set by Q/R (section 4). Each matrix is 29 x 67 = 1943 numbers.

## 2. The policy

Per mode m (one "rule"):
- `K_m` 29 x 67: d(PD target) / d(state error): pelvis height, roll, pitch, 29 joints, 35 velocities. World x/y/yaw are left out
  because no force depends on them.
- operating point: q0 (35), v0 (35), u0 (29) and a lookup key (contact mode + ~20 posture features).
- ~2.1 k float32 = 8.4 kB per mode. **96 modes = ~800 kB.**

Mode catalogue (the "rules"), chosen from the teacher's recorded states in the libraries (familiar, 30 dances, test 100) by
k-means within each contact mode, so they cover the situations we actually meet:

| family | contact mode | posture clusters | covers |
|---|---|---|---|
| foot rules | both flat / left / right / heel-off / toe-off | - | stance, step liftoff/touchdown, toe-edge COM (dance start) |
| bend/lean rules | per foot mode | squat depth, forward/back lean, sit-back | pick up, arm stretch, stretch after waking, high5 |
| torso rules | per foot mode | torso tilt bands, waist twist | dance rocking, shadow boxing, turns |
| arm-load rules | both | arm-heavy poses (reaction on base) | gestures, carry box, catch |
| total | 5 | ~20 each, pruned to 96 | |

Runtime, every 50 Hz step:
1. Contact mode from the reference plan + sensed feet (existing code).
2. Pick the 2 nearest modes in that family by posture key; blend their K by distance. Smooth by construction, which removes
   calc_band's jumps.
3. State error dx = reference - estimate. Joints and velocities come from reference block +1. Pelvis tilt comes from obs
   (reference torso relative to current). Height comes from forward kinematics on the stance soles. Base velocity comes from the
   existing no-slip estimator.
4. PD target = u_ff + K dx. u_ff = calc_band's support/gravity target (existing physics, feed-forward). K REPLACES the diagonal
   joint PD and the separate balance force.
5. Clip to joint limits and effort (existing).

## 3. Calculated, not trained

- Every K comes from the evaluator model (MJCF as calculator) by finite-difference linearisation and the discrete Riccati equation.
- Teacher states only choose WHERE to linearise, like picking grid points. Nothing is fitted to teacher or student actions.
- The student is used only to check the design (structure and how many matrices). A variant that copies the student's Jacobians
  would be "extracted", not calculated; if built, report it separately.

## 4. Q/R from physical scales (Bryson's rule, no tuning loop)

Weight = 1 / (largest acceptable error)^2:
- pelvis tilt 3 deg, height 2 cm
- joints 0.1 rad (legs) / 0.3 rad (arms)
- velocities 1 rad/s
- target change 0.3 rad

One global scale (tilt weight) may be swept on the ladder; it is the only free number.

## 5. Validation ladder (stop at the first gate that fails)

| step | what | metric | gate |
|---|---|---|---|
| 0 | 1 mode (both feet down, dnc06 @120) on the DS windows only | segment_ladder SEG=100, 15 clean dances | DS windows > 31/35 (arm_ff best) |
| 1 | 5 foot modes, 1 posture each | same, all windows | > 46/63 (current ceiling) |
| 2 | 96 modes (full library) | 2 s windows, then full runs `replay.py dnc` / `fam` | windows -> 63/63; dances > 3/30, familiar >= 9/21 |
| 3 | evaluator | `run_tasks.sh` then `run58.sh` | > 12/58 |

Compute: one linearisation is 2 x 67 + 29 = 163 rollouts of 20 ms (about 3 s on one core). 96 modes take about 5 min on cores
6-8. The 2 s ladder takes about 40 s per config.

## 6. Known risks and their handling

- LQR treats planted feet as stuck, but real feet can only push. Keep the existing support solve (push-only friction cone) as u_ff
  and clip K dx. A foot that would pull drops out (existing rule).
- Contact switches: blend with the incoming mode's K over 3 steps; the heel-off / toe-off modes exist for exactly this.
- Gain scheduling assumes the reference state is close to a mode's operating point; the key distance is logged and a far
  state falls back to the nearest mode.
- Base velocity estimate quality enters K directly. Velocity columns are lightly weighted (the student hardly uses them either).

## 7. Step 0 results (2026-11-28) - feedback half PROVEN, feed-forward half is the gap

Built: `calc/gainlib.py` (build + LibWBC runtime, cfg `{"lib": "<npz>"}`), one mode at dnc06@120 (`results/gainlib/lib0.npz`, 9 kB).
Diagnostics: `calc/design/lqr_truth.py` runs the evaluator replica from a teacher state with the TRUE state.

| test (true state, 150 steps = 3 s from step 100) | dnc06 | dnc23 |
|---|---|---|
| teacher's targets only, no feedback | falls +130 | - |
| **teacher's targets + calculated LQR K** | **survives, 9 mm from teacher** | **survives, 4 mm** |
| our support-torque feed-forward at the teacher state + K | falls +108 (u off 0.16 rad) | falls +74 (u off 0.25 rad) |
| one-step inversion of the 20 ms step (Q or cost-to-go weighted) | falls +62..98 | falls +39..66 |

2 s windows, full runtime (estimated state, reference as target): 11-28/63 (k_scale 1 / 0.5 / 0.25: 11 / 13 / 27; du_lim 0.2: 28),
vs 41 baseline. Not adopted.

Findings:
1. ONE calculated 8 kB gain matrix stabilises and tracks 3 s of dance from the teacher's state when the feed-forward is right.
   The feedback half of the design works.
2. The reference torso lean is not a feasible target (9-12 deg from the teacher's real tilt). Fixed with the flat-foot tilt target
   (`tilt_ref: flat`, default): dnc06 tilt error 12 -> 3.9 deg.
3. What breaks is the FEED-FORWARD: calc_band's support/gravity torque is 0.16-0.25 rad (~6-10 Nm per joint) away from what the
   trajectory needs, even at the exact teacher state. A one-step inversion is too greedy (underactuated base, no look-ahead).

Next (revised step 0b): the library must store feed-forward, not only gains. The calculated way to get both is iLQR (time-varying
LQR) over a short horizon (~0.4 s = 20 steps) on the evaluator model. It returns u_t and K_t together for a feasible trajectory
near the reference. Two forms:
- (a) at run time (MPC, like the FBW look-ahead; heavier compute);
- (b) offline per mode, storing u_ff corrections next to K (the ~800 kB library).

Prove (a) first on lqr_truth.py dnc06/dnc23 with the reference instead of the teacher as target.

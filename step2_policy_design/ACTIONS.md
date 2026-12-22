# ACTIONS.md — step2_policy_design (MW\* formula-based CPU policy trainer)

## Supported actions (entry points)

All scripts live in `step2_policy_design/` and run CPU-only (NumPy + MuJoCo). No GPU, no RL, no teacher, no ProtoMotions launcher.

| Action | Command | What it does |
|--------|---------|--------------|
| **Train** | `python3 cpu_policy_trainer_standalone.py [--rounds N] [--steps N] [--prior linear\|eom] [--seed S] [--out_dir D] [--name NAME]` | Conjugate Bayesian dynamics belief + closed-form H-step MPC. Round 0 acts on the physics prior alone; later rounds add transition notes and refit. Saves `<D>/<NAME>.pt` (deployable checkpoint) + `<D>/<NAME>_rounds.json` (per-round metrics). |
| **Evaluate** | `python3 run_eval_standalone.py [--steps N] [--prior linear\|eom] [--seed S] [--act-noise X] [--out D] [--tag TAG] [--fbw] [--fbw-tag TAG] [--fbw-quiet Q] [--fbw-cp-tol C] [--fbw-up-min U] [--disturb step,forward_m_s[,left_m_s]] [--ckpt FILE\|old]` | Runs one episode (student alone) and, with `--fbw`, the same student + fly-by-wire. Records per-step qpos (for video), fail_step, and FBW intervention stats. |
| **Render video** | `python3 render_side_by_side.py out.mp4 <dir> <tag> [fbw-tag]` | Side-by-side MP4: student ALONE (left) vs same student + fly-by-wire (right), with per-step "FBW correcting" badge and "FELL" overlay. |
| **Check core math** | `python3 -c "import sys; sys.path.insert(0,'step2_policy_design'); import full_cpu_trainer_mw_bayesian as M; ..."` | Unit-check of the exact formula (prior, belief refit, MPC act) — pure NumPy/CPU. |

### Environment knobs

| Var | Default | Meaning |
|-----|---------|---------|
| `MWB_ROUNDS` | 6 | training rounds |
| `MWB_STEPS` | 400 | steps per round |
| `MWB_KIN_STEPS` | 200 | kinematic-baseline steps |
| `MWB_H` | 4 | MPC look-ahead horizon (control steps) |
| `MWB_NOISE` | 0.03 | exploration noise on targets (rad) |
| `MWB_SEED` | 0 | RNG seed |
| `MWB_PRIOR` | linear | `linear` = PD prior only; `eom` = full equations of motion + residual belief |
| `MWB_PAYLOAD` | 0.0 | kg added to the torso (world differs from prior) |
| `MWB_DISTURB` | — | N push on torso at step 200 |
| `FBW_H` | 20 | FBW look-ahead horizon (control steps; 20 = 0.4 s). **To catch a slow tip-over, use H=40 (0.8 s)** |
| `FBW_QUIET` | 1.0 | act when expected violation exceeds this (lower = intervenes sooner/often) |
| `FBW_LA_NOISE` | 0.0 | actuator-noise level FBW anticipates in scoring |

### Files produced

| File | Contents |
|------|----------|
| `runs/<name>.pt` | checkpoint: `kind`, `W (97×64)`, `s2 (64,)`, `cfg`, `pd_offset`, `pd_scale`, `T_lo`, `T_hi`, `n_notes`, `stats`, `prior` |
| `runs/<name>_rounds.json` | per-round JSON: falls, track_err_rad, upright_mean, root_z_mean, pred_rmse_q/qd/g, transitions, notes_before, secs |
| `runs/<dir>/<tag>__alone_qpos.npz` | per-step qpos `[T,36]` (root + 29 joints) for the alone run |
| `runs/<dir>/<tag>__<fbw>_qpos.npz` | per-step qpos for the FBW run |
| `runs/<dir>/<tag>__<fbw>_fbw.npz` | per-step `inter` (0/1 intervention), `pred_viol_pilot`, `pred_viol_sent`, `dev`, `pfall`, `parts` |
| `runs/<dir>/<tag>__alone.json` / `__<fbw>.json` | episode summary incl. `fail_step` |
| `side_by_side.mp4` | rendered side-by-side video |

## How the formula works (one paragraph)

The belief is a conjugate Normal–Inverse-Gamma over `p_{t+1} = Wᵀφ(p_t,T_t) + noise`, where `φ = [q, qd, w_torso, g_torso, g×w, T, 1]` (NF=97 features, NY=64 outputs). The prior **mean** is the exact discretised PD + gravity physics (one `expm2` per joint); the prior **precision** is how much we trust it (pseudo-samples). Learning = pure additions to `(Sxx, Sxy, Syy, n)`; refit = 64 small linear solves (milliseconds). The policy is a closed-form H-step MPC on the posterior mean: quadratic tracking/upright/spin/smoothness laws, joint limits as a hard projection, one `(29H×29H)` solve precomputed per refit (~0.1 ms).

## How the fly-by-wire works

`fbw_standalone.py` keeps a **private copy** of the MuJoCo model (nominal robot, never the world's own data). Each control step it:

1. Scores the pilot's own plan H steps ahead under S draws of actuator noise (capture point vs support, torso upright, pelvis height, bounded spin, predicted-fall term).
2. If expected violation `<= quiet`, the pilot's command passes unchanged.
3. Otherwise scores N-1 smooth corrections around the pilot's plan, cross-entropy-refines around the best, and sends a cost-weighted blend (MPPI) — the pilot is overruled only as much as needed.

## Status (22 Dec 2026)

The policy stands. `train_balance.py` makes it in about 15 s on a CPU; `exam_balance.py` tests it on conditions it never saw.

| | 80 ms look-ahead policy | balance policy |
|---|---|---|
| Held-out exam, still standing after 30 s (14 conditions x 3 seeds) | 0 / 42 | 42 / 42 |
| Longest run tried | falls in about 1 s | 2 minutes, no fall |
| One decision | - | 37 microseconds, 105 kB checkpoint |

What was wrong, in order of effect:

1. **The motors had no power.** The robot file takes torque (Nm); the code sent joint angles (rad), so "0.25 rad" became 0.25 Nm.
2. **The policy did not know that moving a joint moves the body.** Its prior treated every joint as an isolated motor. The prior is now the full
   equations of motion with both feet planted (`balance_policy.py`), and the look-ahead is 10 s instead of 80 ms.
3. Gravity was in m/s^2 where the goal was a unit vector; torso spin was the pelvis's; the reference pose did not have flat feet.
4. The evaluator never loaded the trained checkpoint: it always tested the untrained prior.
5. The fly-by-wire simulated a fresh robot in its default pose instead of the real state.

**Scope.** It stands with both feet planted and follows a slow squat and arm wave. It takes shoves of about 0.28 m/s forwards and backwards and about 0.22 to
0.25 m/s sideways; the limit without a step is about 0.33 m/s forwards and backwards. With the repaired fly-by-wire
(`FBW_S=1`) it survived 8 of 8 shoves of 0.3 and 0.4 m/s, against 1 of 8 alone (watched for 3 to 4 s after the shove); the fly-by-wire is far
slower than real time in this Python version and reads the simulator's full state. The policy does not step or walk. All of this is simulation.

| Action | Command |
|---|---|
| Train | `python3 train_balance.py [--payload KG]` |
| Exam | `python3 exam_balance.py` |
| One episode, with a shove | `python3 run_eval_standalone.py --disturb 200,0.25 [--fbw]` (`--ckpt old` = the earlier policy) |
| Video | `MUJOCO_GL=egl python3 render_before_after.py runs/balance_demo/before_after.mp4` |

`before_fix_22dec/` holds the files as they were.

## Adding a new action

The stack is three small, independent layers. To add a new action:

1. **New policy math** — extend `Belief`/`MPC` in `cpu_policy_trainer_standalone.py` (or add a new class following the same `build(W)` / `act(x, lo, hi)` interface). Keep it formula-based (closed-form, NumPy, CPU).
2. **New entry point** — add a script (or a `--mode` flag to `run_eval_standalone.py`) that instantiates your sim (`G1Sim`), your policy, steps the loop, logs metrics, and writes qpos + JSON in the same naming convention (`<tag>__<mode>_qpos.npz`, `<tag>__<mode>.json`).
3. **Video** — `render_side_by_side.py` pairs any `__alone_qpos.npz` with a matching `__<fbw>_qpos.npz`; no changes needed if you follow the naming convention.
4. **Doc** — add a row to the table above and a note here.

Do not modify `full_cpu_trainer_mw_bayesian.py` (it's the reference ProtoMotions-facing version); all CPU-only experimentation lives in the `*_standalone.py` files.

## Public release note

This directory is open source once committed. Per `AGENT.md` rule 49: keep the `MW\*` asterisk in anything you write (MW = Modak–Walawalkar framework).

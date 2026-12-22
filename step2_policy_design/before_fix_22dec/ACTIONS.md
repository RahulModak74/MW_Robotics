# ACTIONS.md — step2_policy_design (MW\* formula-based CPU policy trainer)

## Supported actions (entry points)

All scripts live in `step2_policy_design/` and run CPU-only (NumPy + MuJoCo). No GPU, no RL, no teacher, no ProtoMotions launcher.

| Action | Command | What it does |
|--------|---------|--------------|
| **Train** | `python3 cpu_policy_trainer_standalone.py [--rounds N] [--steps N] [--prior linear\|eom] [--seed S] [--out_dir D] [--name NAME]` | Conjugate Bayesian dynamics belief + closed-form H-step MPC. Round 0 acts on the physics prior alone; later rounds add transition notes and refit. Saves `<D>/<NAME>.pt` (deployable checkpoint) + `<D>/<NAME>_rounds.json` (per-round metrics). |
| **Evaluate** | `python3 run_eval_standalone.py [--steps N] [--prior linear\|eom] [--seed S] [--act-noise X] [--out D] [--tag TAG] [--fbw] [--fbw-tag TAG] [--fbw-quiet Q] [--fbw-cp-tol C] [--fbw-up-min U] [--disturb step,rad/s]` | Runs one episode (student alone) and, with `--fbw`, the same student + fly-by-wire. Records per-step qpos (for video), fail_step, and FBW intervention stats. |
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

## Adding a new action

The stack is three small, independent layers. To add a new action:

1. **New policy math** — extend `Belief`/`MPC` in `cpu_policy_trainer_standalone.py` (or add a new class following the same `build(W)` / `act(x, lo, hi)` interface). Keep it formula-based (closed-form, NumPy, CPU).
2. **New entry point** — add a script (or a `--mode` flag to `run_eval_standalone.py`) that instantiates your sim (`G1Sim`), your policy, steps the loop, logs metrics, and writes qpos + JSON in the same naming convention (`<tag>__<mode>_qpos.npz`, `<tag>__<mode>.json`).
3. **Video** — `render_side_by_side.py` pairs any `__alone_qpos.npz` with a matching `__<fbw>_qpos.npz`; no changes needed if you follow the naming convention.
4. **Doc** — add a row to the table above and a note here.

Do not modify `full_cpu_trainer_mw_bayesian.py` (it's the reference ProtoMotions-facing version); all CPU-only experimentation lives in the `*_standalone.py` files.

## Honest status (from measured runs, not extrapolated)

- The formula runs end-to-end on CPU (~0.4 s/round for 400 steps; checkpoint saves in ~0.1 min total).
- Round-0 acts on the physics prior alone (zero data); notes accumulate across rounds (`n_notes` grows: 189 → 424 → 658 → ...).
- Measured: the standalone short-horizon (H=4, 80 ms) look-ahead pilot falls every ~0.65 s on standing balance — **this is the documented limitation** in `step2_policy_design/README.md`: "the short look-ahead controller still falls, which is why the flight computer came next."
- The fly-by-wire (`fbw_standalone.py`) implements the same envelope math as `step1_extraction/flight_computer/fbw.py` (capture point within support, torso upright, predicted-fall term, quiet threshold), ported to MuJoCo 3.17 (manual rollout, since `mujoco.rollout` was removed).
- Closing the gap so the pilot balances long enough for FBW to rescue reliably (target: the 58/58 held-out protocol) is the open problem named in `step1_extraction/cpp_student/` — **not solved here**, and I do not claim it is.

## Public release note

This directory is open source once committed. Per `AGENT.md` rule 49: keep the `MW\*` asterisk in anything you write (MW = Modak–Walawalkar framework).

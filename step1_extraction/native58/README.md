# native58 - code behind the 58/58 result

The 58-test run (student + physics fly-by-wire filter, native C++ kernel) was executed in the private EXPERIMENTA_ROBOTICA
workspace. This directory holds the code from it that is ours: nothing here is third-party.

| path | what |
|---|---|
| `scripts/fbw_native58.sh` | the 58-test runner (config D, `FBW_NATIVE=1 FBW_NATIVE_RNG=0 FBW_THREADS=4`) |
| `scripts/fbw_phase3.sh`, `common.sh`, `run_eval_prob.sh`, `run_eval.sh` | what the runner sources/calls |
| `cpp/fbw_kernel.cpp`, `fbw_fast.py` | the native filter (`FlyByWireNative`), `build.sh` builds it |
| `cpp/bench/verify_native.py` | parity check: native decisions vs Python `fbw.py` (with `FBW_NATIVE_RNG=0`) |
| `ours/` | student net, training, priors, kinematics, eval drivers (`pm_eval_fbw2.py`, `fbw.py`, `fbw_2.py`) |

## Result, as measured
- Student alone: 40/58. With the physics fly-by-wire filter: 58/58.
- The filter searches 63 candidates (~13 ms each); a correction tick takes 2.3 s on 1 thread, 1.06 s on 4, 0.79 s on 6.
  It does **not** hold 20 ms. See `../cpp_student/results/CPP_FULL_STUDENT/RESULTS.txt`.

## Reproduce 58/58 - exact files and steps

The 58 tests are: 7 dance runs (1 clean + noise 0.1/0.2 x 3 seeds) + 21 held-out familiar motions + 30 held-out Kimodo dances,
student `r7c_mwv3ctl_s100.pt`, filter config D, native C++ filter. Every file below is in this directory unless marked YOU.

**0. You supply (not in this repo, see "Not included"; the top-level README steps 1-2 generate the student and eval libs)**
- ProtoMotions checkout -> `$R/third_party/ProtoMotions` (with the G1 tracker checkpoint at `data/pretrained_models/motion_tracker/g1-bones-deploy/inference_last.ckpt`)
- `r7c_mwv3ctl_s100.pt` -> `$R/protomotions_g1_distillation/students/`
- `lib_proto_eval_familiar.pt`, `lib_proto_eval_dance.pt` -> `$R/g1_kimodo_data/m500/`
- a venv at `$R/venv_pm` (ProtoMotions deps, torch, `mujoco`, `pybind11`, plus a C++17 compiler with OpenMP and Eigen3 headers)
- the dance motion (run 7 times: clean + 2 noise levels x 3 seeds) as `data/g1-kimodo-generated/proto/output_dance.motion` inside the ProtoMotions checkout (`run_eval_prob.sh` resolves `dance` to that path)

**1. Lay out the workspace** (the scripts and bench code assume one root `$R`)
```bash
cd step1_extraction/native58
export R=$HOME/mw58                      # any empty directory
./setup_workspace.sh $R                  # symlinks cpp/, ours/, scripts/ into the expected layout; lists what is still MISSING
```

**2. Build the kernel** (`cpp/fbw_kernel.cpp` -> `cpp/fbw_kernel.cpython-*.so`, links the MuJoCo lib from the mujoco wheel)
```bash
source $R/venv_pm/bin/activate
bash $R/cpp/build.sh
```

**3. Check the kernel matches the Python filter** (`cpp/bench/verify_native.py`: parity of decisions and sent commands with `ours/fbw.py`,
quiet case, own-RNG mode, reset). Needs ProtoMotions' `g1_holo_compat.xml`; random student weights are fine for this check.
```bash
python $R/cpp/bench/verify_native.py     # expect [PASS] lines A-D, no [FAIL]
```

**4. Run the 58 tests** (`scripts/fbw_native58.sh` -> `fbw_phase3.sh` (config D, `dance_jobs`, `run_cfg`) -> `run_eval_prob.sh`
-> `ours/pm_eval_student.py --fbw` with `FBW_NATIVE=1`, which loads `cpp/fbw_fast.FlyByWireNative`, which loads `fbw_kernel`;
the Python reference filter is `ours/fbw.py`, with `ours/priors.py`, `ours/student_prob.py`, `ours/g1_kin.py` as helpers)
```bash
R=$R bash $R/protomotions_g1_distillation/scripts/fbw_native58.sh
```
Settings it fixes: `FBW_NATIVE=1 FBW_NATIVE_RNG=0 FBW_THREADS=4`, `FBW_H=20 FBW_N=64 FBW_S=4 FBW_ITERS=1`, sigmas leg/waist/arm 0.25/0.2/0.35,
config D = `FBW_CP_TOL=0.05 FBW_UP_MIN=0.643 FBW_W_CP=50 FBW_W_UP=50 FBW_FALL=1 FBW_QUIET=1.0 FBW_W_Z=0 FBW_W_SPIN=0`.
`FBW_NATIVE_RNG=0` draws noise in numpy exactly as `fbw.py` does, so decisions match the Python filter. It is resumable (`.done` files).
Time: a correction tick is ~1 s on 4 threads and the run is real-time-unconstrained (single env, MuJoCo), so budget hours, not minutes.

**5. Count** - outputs land in `$R/eval_prob/fbw_native58/*.log`
```bash
python $R/protomotions_g1_distillation/scripts/count58.py $R/eval_prob/fbw_native58      # prints per-run success and "TOTAL 58/58"
```
Running `count58.py` on the original private-workspace logs gives `TOTAL 58/58` (9 logs: 7 dance runs, held-out familiar 21/21, held-out dance 30/30).
For the student alone (40/58) run the same jobs without `--fbw` (arm names without "fbw"); the numbers are in `../cpp_student/results/CPP_FULL_STUDENT/RESULTS.txt`.

**Status of these instructions:** the paths, layout and commands were checked against the code and the original logs.
The full run has not yet been repeated from this repository copy; the first outside run will show any path that still needs adjusting
(edit `scripts/common.sh`, which sets `R`, `PY` and the ProtoMotions path).

## Not included (needed to reproduce)
- ProtoMotions install (Apache-2.0) and MuJoCo.
- The student checkpoint `r7c_mwv3ctl_s100.pt` and eval libs `lib_proto_eval_{familiar,dance}.pt`.
  These derive from NVIDIA G1 tracker weights (NVIDIA Open Model License) and motion data, so they are not redistributed
  here until the licence points in the private workspace's THIRD_PARTY.md are resolved.
- `setup_workspace.sh` builds the layout the scripts expect; override `R` and `PY` if yours differs.

`../cpp_student/kernel/` carries a different, later line of work (last-layer epistemic gate, `mw_controller.py`); it is
not the code that produced 58/58.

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

## Not included (needed to reproduce)
- ProtoMotions install (Apache-2.0) and MuJoCo.
- The student checkpoint `r7c_mwv3ctl_s100.pt` and eval libs `lib_proto_eval_{familiar,dance}.pt`.
  These derive from NVIDIA G1 tracker weights (NVIDIA Open Model License) and motion data, so they are not redistributed
  here until the licence points in the private workspace's THIRD_PARTY.md are resolved.
- Paths in the scripts point at the private workspace layout; edit `common.sh` for yours.

`../cpp_student/kernel/` carries a different, later line of work (last-layer epistemic gate, `mw_controller.py`); it is
not the code that produced 58/58.

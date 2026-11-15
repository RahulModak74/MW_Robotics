# CPP_FULL_STUDENT - the whole fly-by-wire filter in C++

Moves `FlyByWire.filter` (pilot plan, quiet check, correction search, CE refinement, elite/MPPI blend, warm start, noise draws) from
Python into `cpp/fbw_kernel.cpp`, so the student's action path and the filter both run natively. The kernel and shim stay in `cpp/`
(`fbw_fast.py::FlyByWireNative`) because `results/ASYNC_CPP` and the evaluator import them from there; this folder holds the evidence.

| File | Role |
|---|---|
| `RESULTS.txt` | the numbers: 58/58, parity, timing, caveats |
| `logs/` | the nine per-run evaluator logs + `jobs.txt` of the 58-test run |
| `score58.py` | tallies the logs -> `TOTAL 58/58` |
| `time_20ms.py` | times the native filter's quiet and correction ticks vs threads |
| `../../cpp/bench/verify_native.py` | exact-parity and behaviour checks vs `fbw.py` |
| `../../protomotions_g1_distillation/scripts/fbw_native58.sh` | runs the 58 tests (`FBW_NATIVE=1`) |

## Reproduce
```bash
cd cpp && PATH=../venv_pm/bin:$PATH ./build.sh && cd ..
venv_pm/bin/python cpp/bench/verify_native.py            # ~10 min, parity vs fbw.py
nice -n 10 protomotions_g1_distillation/scripts/fbw_native58.sh   # ~3 h, writes eval_prob/fbw_native58/
venv_pm/bin/python results/CPP_FULL_STUDENT/score58.py   # tally (point it at eval_prob/fbw_native58 for a fresh run)
venv_pm/bin/python results/CPP_FULL_STUDENT/time_20ms.py # per-tick timing; use the performance governor for full-clock numbers
```

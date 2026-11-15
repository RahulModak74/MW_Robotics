# CPP_FULL_STUDENT - the whole fly-by-wire filter in C++

Moves `FlyByWire.filter` (pilot plan, quiet check, correction search, CE refinement, elite/MPPI blend, warm start, noise draws) from
Python into `kernel/fbw_kernel.cpp`, so the student's action path and the filter both run natively. The kernel and shim live in `../../kernel/`
(`fbw_fast.py::FlyByWireNative`); this folder holds the evidence.

| File | Role |
|---|---|
| `RESULTS.txt` | the numbers: 58/58, parity, timing, caveats |
| `logs/` | the nine per-run evaluator logs + `jobs.txt` of the 58-test run |
| `score58.py` | tallies the logs -> `TOTAL 58/58` (runs standalone, no dependencies) |
| `time_20ms.py` | times the native filter's quiet and correction ticks vs threads (uses `../../kernel/`) |

## Reproduce
Tallying the recorded run needs nothing else:
```bash
python score58.py            # prints per-run results and TOTAL 58/58 from logs/
```
Timing the kernel (build it first):
```bash
cd ../../kernel && ./build.sh && cd -
python time_20ms.py          # per-tick timing; use the performance governor for full-clock numbers
```
The 58-test evaluation itself ran in the private EXPERIMENTA_ROBOTICA workspace (ProtoMotions G1 distillation, `venv_pm`, LAFAN1
motion data) and takes about 3 h. Its runner, the parity check and the workspace setup are in
[`../../../native58/`](../../../native58/README.md) (`scripts/fbw_native58.sh`, `cpp/bench/verify_native.py`, `setup_workspace.sh`);
the repository's top-level README lists the whole path from motions to the 58-test count. `logs/` is the recorded output of that run, and `RESULTS.txt` has the parity numbers.

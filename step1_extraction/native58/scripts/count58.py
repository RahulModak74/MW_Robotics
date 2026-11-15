"""count58.py <eval out dir>  - sum the 58 tests from the run logs: 7 dance runs (x1) + held-out familiar (21 motions) + dance (30)."""
import sys, glob, re
ok = n = 0
for l in sorted(glob.glob(sys.argv[1] + "/fbwDn_r7c__*.log")):
    m = re.search(r"eval/success_rate: ([\d.]+)", open(l, errors="ignore").read())
    if not m: print("no result yet:", l); continue
    k = 21 if "kfamiliar" in l else 30 if "kdance" in l else 1
    ok += round(float(m.group(1)) * k); n += k; print(f"{l.split('/')[-1]:55s} {float(m.group(1)):.3f} x {k}")
print(f"TOTAL {ok}/{n}")

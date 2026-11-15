"""score58.py - tally the 58-test run from the per-run logs (usage: python score58.py [logs dir])."""
import glob, re, sys, os
d = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
ok = n = 0
for l in sorted(glob.glob(f"{d}/*.log")):
    t = open(l, errors="ignore").read(); m = re.search(r"eval/success_rate: ([\d.]+)", t)
    if not m: print(os.path.basename(l), "NO RESULT"); continue
    k = 21 if "kfamiliar" in l else 30 if "kdance" in l else 1
    s = round(float(m.group(1)) * k); ok += s; n += k
    print(f"{os.path.basename(l)[:-4]:45s} {s}/{k}")
print(f"\nTOTAL {ok}/{n}")

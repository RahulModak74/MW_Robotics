#!/usr/bin/env python3
"""task_report.py <per_motion.tsv> - per-task pass counts from run_tasks.sh."""
import sys, collections
rows = [l.rstrip("\n").split("\t") for l in open(sys.argv[1]) if l.strip()]
by = collections.defaultdict(list)
for mid, cat, txt, r in rows: by[cat].append((mid, txt, r == "1.000000"))
tot = sum(p for v in by.values() for _, _, p in v); n = sum(len(v) for v in by.values())
for cat in sorted(by):
    v = by[cat]; print(f"{cat:11s} {sum(p for *_, p in v):2d}/{len(v):2d}   pass: " + "; ".join(t for _, t, p in v if p))
print(f"{'TOTAL':11s} {tot}/{n}")

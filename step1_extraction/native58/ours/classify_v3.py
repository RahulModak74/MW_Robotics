#!/usr/bin/env python3
"""classify_v3.py - PLAN v3 Step-0 classifier.
Reads results/fix_mw/diag_cam_v3.jsonl (id_track --diag_cam output, one line per clip)
and classifies the 15 quasi-static clips by failure cause:
  (a) CAM-recoverable  - high upper-body dH/dt (>= p70 of the set), CoM within support, low ankle saturation
  (b) stepping-needed  - reference foot travel > 30 cm (designed stepping) OR ref CoM excursion exceeds foot support
  (c) marginal         - neither
Writes diagnosis_v3.md + diagnosis_v3.csv. Prints the recommended lever per the plan's gate.
"""
import json, sys, csv, os
import numpy as np

SRC = sys.argv[1] if len(sys.argv) > 1 else "results/fix_mw/diag_cam_v3.jsonl"
OUT = sys.argv[2] if len(sys.argv) > 2 else "results/does_mw_replace_ppo/2026-11-10/diagnosis_v3.md"

STEP_FOOT_CM = 30.0      # > this reference foot travel ⇒ designed stepping clip
SAT_LOW = 0.10           # ankle saturation fraction below this ⇒ not torque-bottlenecked (CAM-shaped)
SURV_PASS = 0.95         # survived fraction ⇒ pass

rows = []
for ln in open(SRC):
    ln = ln.strip()
    if not ln.startswith("{"):
        continue
    r = json.loads(ln)
    if "ref_arm_dhdt" not in r:
        continue
    done, of = r["finished"].split("/")
    surv = r["median_steps"] / max(r["of"], 1)
    rows.append(dict(
        clip=r["clip"], passed=(r["finished"] == "1/1"), surv=surv,
        arm=r["ref_arm_dhdt"], com_exc=r["ref_com_exc"] * 100, foot_travel=r["ref_foot_travel"] * 100,
        sup_half=r["ref_sup_half"] * 100, sat=r["sat_frac"], roll_exc=r["roll_com_exc"] * 100,
    ))
rows.sort(key=lambda x: x["clip"])

# quasi-static set = the 15 with foot travel <= 30 cm; stepping = the 5 with > 30 cm
qs = [r for r in rows if r["foot_travel"] <= STEP_FOOT_CM]
step_clips = [r for r in rows if r["foot_travel"] > STEP_FOOT_CM]
arm_p70 = float(np.percentile([r["arm"] for r in qs], 70)) if qs else 0.0

def classify(r):
    if r["passed"]:
        return "pass", f"survived {r['surv']:.0%}"
    if r["foot_travel"] > STEP_FOOT_CM:
        return "stepping", f"foot travel {r['foot_travel']:.0f} cm (by design)"
    # CoM excursion exceeds the support half-size ⇒ even perfect CAM can't hold it ⇒ stepping
    if r["com_exc"] > r["sup_half"]:
        return "stepping", f"ref CoM exc {r['com_exc']:.1f} cm > support half {r['sup_half']:.1f} cm"
    # high upper-body momentum rate + CoM inside foot + ankles not saturated ⇒ CAM-recoverable
    if r["arm"] >= arm_p70 and r["sat"] < SAT_LOW:
        return "CAM", f"arm dH/dt {r['arm']:.1f} ≥ p70({arm_p70:.1f}), sat {r['sat']:.2f}, CoM exc {r['com_exc']:.1f}<{r['sup_half']:.1f}"
    if r["sat"] >= SAT_LOW:
        return "CAM", f"ankle sat {r['sat']:.2f} ≥ {SAT_LOW} (torque-bottlenecked; arms offload ankles)"
    return "marginal", f"arm dH/dt {r['arm']:.1f} < p70({arm_p70:.1f}), sat {r['sat']:.2f}, CoM exc {r['com_exc']:.1f} cm"

for r in rows:
    r["class"], r["reason"] = classify(r)

n_pass = sum(r["class"] == "pass" for r in rows)
n_cam = sum(r["class"] == "CAM" for r in qs)
n_step = sum(r["class"] == "stepping" for r in rows)
n_marg = sum(r["class"] == "marginal" for r in qs)

ab = n_cam + sum(1 for r in step_clips if r["class"] == "stepping")  # (a)+(b) over the whole set
# gate per plan §0
if n_cam + n_step >= 10:
    lever = "CAM + stepping (both levers needed for 12-14/20)"
elif n_cam < 4:
    lever = "stepping first (CAM yield too small to justify Lever A alone)"
else:
    lever = "CAM first (test before committing to stepping)"
if n_marg > 4:
    lever += "  [WARNING: marginal > 4 — a separate stability fix, not authority]"

os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
with open(OUT, "w") as f:
    f.write("# PLAN v3 Step-0 diagnosis — 2026-11-10\n\n")
    f.write("Classifies the fixed 20-clip smoke by failure cause. Source: `id_track --diag_cam`.\n")
    f.write("Upper-body dH/dt = translational centroidal angular-momentum rate of head+waist+torso+both arms\n")
    f.write("about the whole-body CoM (ranking signal for arm-swing authority; relative p70 threshold, not absolute).\n\n")
    f.write("## Summary\n\n")
    f.write(f"- pass (survived full clip) : {n_pass}\n")
    f.write(f"- CAM-recoverable  (a)      : {n_cam}  (of the {len(qs)} quasi-static)\n")
    f.write(f"- stepping-needed  (b)      : {n_step}\n")
    f.write(f"- marginal         (c)      : {n_marg}\n")
    f.write(f"- arm dH/dt p70 (quasi-static set) : {arm_p70:.2f}\n")
    f.write(f"- **(a)+(b) = {n_cam + n_step}** (gate: >=10 of the set ⇒ both levers can reach 12-14/20)\n")
    f.write(f"- **recommended lever: {lever}**\n\n")
    f.write("## Per-clip\n\n")
    f.write("| clip | class | surv | arm dH/dt | ref CoM exc (cm) | foot travel (cm) | sup half (cm) | ankle sat | reason |\n")
    f.write("|---|---|---|---|---|---|---|---|---|\n")
    for r in sorted(rows, key=lambda x: (x["class"], x["clip"])):
        f.write(f"| {r['clip']} | {r['class']} | {r['surv']:.0%} | {r['arm']:.1f} | {r['com_exc']:.1f} "
                f"| {r['foot_travel']:.1f} | {r['sup_half']:.1f} | {r['sat']:.2f} | {r['reason']} |\n")
    f.write("\n## Gate reading (plan §0)\n\n")
    f.write(f"- If (a)+(b) < 10 of 15, CAM alone cannot reach 8/15 → reassess before Lever A. Here (a)+(b)={n_cam + n_step}.\n")
    f.write(f"- If (c) > 4, that's a separate stability fix, not authority. Here (c)={n_marg}.\n")

csvp = OUT.replace(".md", ".csv")
with open(csvp, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["clip", "class", "surv", "arm_dhdt", "ref_com_exc_cm", "foot_travel_cm", "sup_half_cm", "ankle_sat", "reason"])
    for r in rows:
        w.writerow([r["clip"], r["class"], f"{r['surv']:.3f}", f"{r['arm']:.2f}", f"{r['com_exc']:.2f}",
                    f"{r['foot_travel']:.2f}", f"{r['sup_half']:.2f}", f"{r['sat']:.3f}", r["reason"]])

print(f"[classify] {len(rows)} clips  ({len(qs)} quasi-static, {len(step_clips)} stepping)")
print(f"[classify] pass {n_pass}  CAM {n_cam}  stepping {n_step}  marginal {n_marg}")
print(f"[classify] recommended lever: {lever}")
print(f"[classify] report → {OUT}")

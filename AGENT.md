# AGENT.md — MW_Robotics

*For AI coding agents. Humans: see [README.md](README.md).*

> **Point your AI coding agent at this repository, describe your problem, and let it run the workflow below.** An agent can run this workflow end to end and reach an **acceptable solution** on its own. A human who tweaks the priors, thresholds and checks makes it **much sharper**: the agent gets you to a good answer fast, your judgment turns it into a great one.

**What this repository does:** GPU-free robot control: a small student policy distilled from an NVIDIA teacher, run on a CPU, guarded by a physics fly-by-wire layer, and ported to new humanoids by calculation (TRANSFER_POLICIES).

**Example prompt to give your agent**

```text
Read README.md and TRANSFER_POLICIES/README.md in MW_Robotics. My robot is <height, mass, joint layout>.
Port the student policy to it with port_policy.py, run the examples, and report which motions pass with and without
the fly-by-wire layer. Start with examples/policy_priors_demo.py to confirm the setup.
```

**What to give the agent:** your robot's height, mass and joint layout (a shape file like `TRANSFER_POLICIES/shape.py` produces), and the motions you care about.

**The workflow the agent follows**

1. Run `examples/policy_priors_demo.py` to confirm the setup.
2. Describe the robot's shape and limits (`TRANSFER_POLICIES/shape.py`, peak speeds).
3. Port the policy by dynamic similarity (`TRANSFER_POLICIES/port_policy.py --height --mass`).
4. Evaluate the ported policy with and without the fly-by-wire layer; report pass counts per motion.
5. Report walking separately, with its own metrics.

**Entry points**

```bash
pip install -r requirements.txt
python examples/policy_priors_demo.py 0,1,2,3,4
# student_g1.npz is exported from the teacher first: see TRANSFER_POLICIES/README.md (export_npz.py)
cd TRANSFER_POLICIES && python3 port_policy.py student_g1.npz --height 0.305 --mass 10 --out student_small.npz \
    --peak-speeds examples/g1_peak_speed_p995.json
```

**What the agent should hand back:** the ported policy file, pass counts per motion with and without fly-by-wire, and the limits that were hit.

**Where human tweaking makes it much sharper**

- Joint limits, peak speeds and the safety envelope of the real robot.
- Which motions matter, and what counts as a pass on real hardware.
- Tuning the fly-by-wire envelope after the first runs.

**Rules for agents**
- Run the checks first and stop if they fail; never trust a model whose known-truth checks fail.
- Report only numbers the scripts print or write to `results/`; never edit result files by hand.
- Say clearly which numbers are measured and which are extrapolated; list what failed, not only what passed.
- *MW\** means the Modak–Walawalkar framework; keep the asterisk in anything you write.

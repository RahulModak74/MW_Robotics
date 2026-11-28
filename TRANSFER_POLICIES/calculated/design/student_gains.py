#!/usr/bin/env python3
"""student_gains.py - what decision structure does the 8 MB MW student use? Its local gain matrix d(PD target)/d(obs) along the
teacher's recorded dance/familiar states, compared with calc_band's. Answers: how cross-coupled is the feedback, and how many
distinct gain matrices cover all states (PCA / k-means on the flattened gains)."""
import os, sys, json, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); CALC = os.path.dirname(HERE); sys.path.insert(0, CALC)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "fbw"))
import student_prob, wbc, replay
ST = os.environ.get("STUDENT_PT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "students", "r7c_mwv3ctl_s100.pt"))
net = student_prob.load(ST); net.eval()
w = wbc.WBC(json.loads('{"mode":"hybrid","land_steps":0,"contact_h":0.04,"cone":1,"xi_max":0.2,"bal":1.0,"xi_band":0.06}'))
clips = sys.argv[1:] or ["dnc06", "dnc23", "dnc13", "fam08", "fam14", "fam02"]
X = np.concatenate([np.load(os.path.join(replay.DATA, f"{c}_x.npy"))[20::4] for c in clips]).astype(np.float32)
print("states", len(X))
xt = torch.tensor(X, requires_grad=True)
J = []
for i in range(0, len(X), 64):
    xb = xt[i:i + 64].detach().requires_grad_(True)
    jb = torch.func.vmap(torch.func.jacrev(lambda v: net(v[None])[0]))(xb)          # [b, 29, 349] d action / d obs
    J.append(jb.detach().numpy())
J = np.concatenate(J) * w.scale[None, :, None]                                       # -> d(PD target, rad)/d obs
def blk(Jm, r, c): return float(np.sqrt((Jm[:, r][:, :, c] ** 2).sum((1, 2))).mean())
L, WA, AR = slice(0, 12), slice(12, 15), slice(15, 29)
Q, QD, OM, GR, REF = slice(0, 29), slice(29, 58), slice(58, 61), slice(61, 64), slice(64, 349)
dq = J[:, :, Q]; diag = np.sqrt((np.einsum("kii->ki", dq) ** 2).sum(1)).mean(); tot = np.sqrt((dq ** 2).sum((1, 2))).mean()
print(f"student d target/d q: diagonal {diag:.2f}, total {tot:.2f}  (off-diagonal share {1 - diag**2/tot**2:.0%} of energy)")
for nm, r in [("legs", L), ("waist", WA), ("arms", AR)]:
    print(f"  rows {nm:5s}: q {blk(J,r,Q):6.2f}  qd {blk(J,r,QD):6.2f}  gyro {blk(J,r,OM):6.2f}  gravity {blk(J,r,GR):6.2f}  reference {blk(J,r,REF):6.2f}")
# legs driven by the OTHER body parts (cross-coupling that a joint PD cannot express)
print(f"  legs <- waist/arm q {blk(J,L,np.r_[12:29]):.2f}, legs <- other-leg q {np.mean([blk(J,slice(0,6),np.r_[6:12]), blk(J,slice(6,12),np.r_[0:6])]):.2f}")
# how many distinct gain matrices? PCA on the state-feedback part (rows all, cols q, qd, gyro, gravity = 64)
F = J[:, :, 0:64].reshape(len(J), -1); Fc = F - F.mean(0)
s = np.linalg.svd(Fc, compute_uv=False); ev = np.cumsum(s ** 2) / (s ** 2).sum()
print("feedback gains: mean-matrix share of energy %.0f%%" % (100 * (F.mean(0) ** 2).sum() / (F ** 2).sum(1).mean()))
print("PCA components for 80/90/95 %% of the state-to-state variation: %d / %d / %d" % tuple(int(np.searchsorted(ev, t)) + 1 for t in (0.8, 0.9, 0.95)))
from scipy.cluster.vq import kmeans2
for k in (1, 8, 32, 128):
    if k > len(F): break
    if k == 1: res = ((F - F.mean(0)) ** 2).sum(1).mean()
    else:
        cb, lab = kmeans2(F, k, seed=0, minit="++"); res = ((F - cb[lab]) ** 2).sum(1).mean()
    print(f"  k-means {k:4d} gain matrices: residual {res / (F ** 2).sum(1).mean():.0%} of gain energy")
# calc_band's own (finite difference, 64 state columns only, a few states)
def act(x): w.prev_q = x[0:29].astype(np.float64).copy(); w.k = 50; return w.act(x.astype(np.float64))[0] * w.scale
Jc = []
for x in X[::max(1, len(X) // 25)][:25]:
    a0 = act(x); g = np.zeros((29, 64))
    for j in range(64):
        xp = x.copy(); xp[j] += 1e-3; g[:, j] = (act(xp) - a0) / 1e-3
    Jc.append(g)
Jc = np.array(Jc)
dqc = Jc[:, :, 0:29]; dg = np.sqrt((np.einsum("kii->ki", dqc) ** 2).sum(1)).mean(); tt = np.sqrt((dqc ** 2).sum((1, 2))).mean()
print(f"calc_band d target/d q: diagonal {dg:.2f}, total {tt:.2f} (off-diagonal share {1 - dg**2/tt**2:.0%})")
for nm, r in [("legs", L), ("waist", WA), ("arms", AR)]:
    print(f"  rows {nm:5s}: q {blk(Jc,r,Q):6.2f}  qd {blk(Jc,r,QD):6.2f}  gyro {blk(Jc,r,OM):6.2f}  gravity {blk(Jc,r,GR):6.2f}")
print(f"  legs <- waist/arm q {blk(Jc,L,np.r_[12:29]):.2f}")
np.save(os.path.join(HERE, "student_gains.npy"), J[:, :, :64])

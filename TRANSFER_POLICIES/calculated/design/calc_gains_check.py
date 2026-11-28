import os, sys, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
import wbc, replay
w = wbc.WBC(json.loads('{"mode":"hybrid","land_steps":0,"contact_h":0.04,"cone":1,"xi_max":0.2,"bal":1.0,"xi_band":0.06}'))
X = np.concatenate([np.load(os.path.join(replay.DATA, f"{c}_x.npy"))[20::40] for c in ["dnc06", "dnc23", "fam08"]]).astype(np.float64)
def act(x): w.prev_q = x[0:29].copy(); w.k = 50; return w.act(x)[0] * w.scale
for eps in (1e-3, 1e-2):
    G = []
    for x in X[:20]:
        a0 = act(x); g = np.zeros((12, 29))
        for j in range(29):
            xp = x.copy(); xp[j] += eps; g[:, j] = (act(xp) - a0)[:12] / eps
        G.append(np.linalg.norm(g))
    G = np.array(G); print(f"eps {eps}: legs d target/d q norm per state: median {np.median(G):.1f}  p25 {np.percentile(G,25):.1f}  max {G.max():.0f}")

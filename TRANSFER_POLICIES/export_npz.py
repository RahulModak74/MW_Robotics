#!/usr/bin/env python3
"""export_npz.py - convert the distilled student checkpoint (.pt) to a plain .npz and verify it against PyTorch.

    python3 export_npz.py <student.pt> <unified_pipeline.yaml> <out.npz>

<student.pt>              r7c_mwv3ctl_s100.pt (the 58/58 student; not redistributed - it derives from NVIDIA's g1-bones-deploy)
<unified_pipeline.yaml>   ProtoMotions: data/pretrained_models/motion_tracker/g1-bones-deploy/compiled_models/unified_pipeline.yaml
Keeps only the driving path (encoder -> z -> action trunk -> mean head) plus the deployment constants. The dynamics head
(training only), observation decoder and last-layer Laplace factor (uncertainty monitor) are left out; --monitor keeps them.
"""
import os, sys, argparse
import numpy as np, torch, yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "step1_extraction", "native58", "ours"))
sys.path.insert(0, HERE)

DRIVE = ["xm", "xs", "ym", "ys", "enc.0.weight", "enc.0.bias", "enc.2.weight", "enc.2.bias", "z_mu.weight", "z_mu.bias",
         "body.0.weight", "body.0.bias", "body.2.weight", "body.2.bias", "body.4.weight", "body.4.bias", "mean.weight", "mean.bias"]
MONITOR = ["z_lv.weight", "z_lv.bias", "dec_o.0.weight", "dec_o.0.bias", "dec_o.2.weight", "dec_o.2.bias", "dec_o.4.weight",
           "dec_o.4.bias", "o_logsig", "logvar.weight", "logvar.bias"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pt"); ap.add_argument("yaml"); ap.add_argument("out")
    ap.add_argument("--monitor", action="store_true", help="also keep the uncertainty / MW-distance arrays")
    a = ap.parse_args()
    ck = torch.load(a.pt, map_location="cpu", weights_only=False)
    st = ck["state"]
    pre = "base." if ck["kind"] == "lastlayer" else ""
    keys = DRIVE + (MONITOR if a.monitor else [])
    out = {k.replace(".", "_"): st[pre + k].numpy() for k in keys}
    if a.monitor and ck["kind"] == "lastlayer":
        out["Linv"], out["s"] = st["Linv"].numpy(), st["s"].numpy()
    c = yaml.safe_load(open(a.yaml))["control"]
    out["pd_action_offset"] = np.array(c["pd_action_offset"], np.float32)
    out["action_scale"] = np.array(c["action_scale"], np.float32)
    out["kp"] = np.array(c["stiffness"], np.float32)
    out["kd"] = np.array(c["damping"], np.float32)
    out["effort_limit"] = np.array(c["effort_limits"], np.float32)
    np.savez(a.out, **out)
    n_all = sum(v.numel() for v in st.values())
    n_out = sum(v.size for v in out.values())
    print(f"checkpoint: {len(st)} tensors, {n_all:,} numbers  ->  npz: {len(out)} arrays, {n_out:,} numbers, "
          f"{os.path.getsize(a.out) / 1e6:.2f} MB")

    # verification: pure NumPy forward pass vs the PyTorch student on 2000 inputs drawn around the training distribution
    import student_prob
    from npz_policy import NpzPolicy
    net = student_prob.load(a.pt).eval()
    pol = NpzPolicy(a.out)
    rng = np.random.default_rng(0)
    x = (out["xm"] + out["xs"] * rng.standard_normal((2000, 349))).astype(np.float32)
    with torch.no_grad():
        a_t = net(torch.from_numpy(x)).numpy()
    a_n, _ = pol.raw_action(x)
    err = float(np.abs(a_n - a_t).max())
    print(f"verify: max |numpy - torch| over 2000 x 29 actions = {err:.2e}  ->  {'PASS' if err < 1e-4 else 'FAIL'}")
    sys.exit(0 if err < 1e-4 else 1)


if __name__ == "__main__":
    main()

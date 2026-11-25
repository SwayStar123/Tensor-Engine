"""Two runs of the same batch (other MC seed or other draw counts): relative differences of a, b, kappa, a_real, per
held row and per id V'. Usage: cmp_runs.py run_A.pt run_B.pt (reports A / B - 1)"""
import sys, numpy as np, torch
a, b = (torch.load(f, weights_only=False) for f in sys.argv[1:3])
print(" vs ".join(f.split("/")[-1] for f in sys.argv[1:3]))
for k in ("a", "b", "kappa", "a_real"):
    print(f"{k}: {a[k]:.6g} vs {b[k]:.6g} ({a[k] / b[k] - 1:+.3%})")
d = np.array(a["per_row"]) / np.array(b["per_row"]) - 1
print(f"per held row: a {d[:, 0].mean():+.3%} sd {d[:, 0].std():.3%}; b {d[:, 1].mean():+.3%} sd {d[:, 1].std():.3%}")
r = np.array([v["Vp"] for v in a["detail"].values()]) / np.array([v["Vp"] for v in b["detail"].values()]) - 1
print(f"V' per id ({len(r)}): {r.mean():+.3%} sd {r.std():.3%}")

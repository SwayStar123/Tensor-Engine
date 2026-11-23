"""Aggregate the demo-shape kernel-law values (c_kernel jsons): mean of 1/P_eff over batches, SE over batches."""
import json, glob, math, numpy as np
for mode in ("win", "iid"):
    fs = sorted(glob.glob(f"c_kernel_{mode}_B256_s*.json"))
    rs = [json.load(open(f))["res"] for f in fs]
    print(f"{mode}: {len(fs)} batches of B=256, S=1024")
    for k in sorted(set().union(*[r.keys() for r in rs])):
        v = np.array([r[k][0] for r in rs if k in r])
        m, se = v.mean(), (v.std(ddof=1) / math.sqrt(len(v)) if len(v) > 1 else float('nan'))
        print(f"   {k:26s} n={len(v)}  1/P_eff {m:.6f} +- {se:.6f}   P_eff {1/m:7.2f} [{1/(m+se):.2f}, {1/(m-se):.2f}]   h {math.pi/(2*m)-1:6.1f}")

"""P_x(s) = 1/(s^2 + (1-s^2)/P_0) against round 1's shipped-path table (width 256, S=128): s := top-1 eigen-share."""
import json, numpy as np
SP = "<scratch>"
d = json.load(open(SP + "/work/TRAIN/A_w256.json"))["probes"]
k = d["0"]["batch"]["blocks.1.mlp.w1"]
print("fields:", list(k.keys()))
P0 = {}
ratios = []
print("kind                   t    top1    P_x meas  P_x(s)   ratio   | P_G meas  1/s    P_eff_in meas  U(s) bound")
from scipy.special import erfc
def psi(c): return c * np.sqrt(np.pi / 2) * np.exp(c * c / 2) * erfc(c / np.sqrt(2))
for name in ("blocks.0.mlp.w1", "blocks.0.mlp.w2", "blocks.1.mixer.wq", "blocks.1.mlp.w1", "blocks.2.mixer.wo", "blocks.2.mlp.w2", "blocks.3.mlp.w1", "blocks.3.mixer.wq", "out"):
    for t in ("0", "2", "8", "32", "128", "256"):
        e = d[t]["batch"][name]
        s = e["eig_share_top1"]
        px = e["P_x_unweighted"]
        if t == "0":
            P0[name] = 1 / ((1 / px - s * s) / (1 - s * s))        # the residual count, read once at init
        pred = 1 / (s * s + (1 - s * s) / P0[name])
        U = 1 / (s * (1 - psi(np.sqrt((1 - s) / s))))
        if t != "0":
            ratios.append(px / pred)
        print(f"{name:22s} {t:>4s}  {s:.3f}   {px:8.2f}  {pred:8.2f}  {px/pred:5.2f}   | {e['P_G']:8.2f}  {1/s:5.2f}   {e['P_eff_in_pool']:8.2f}     {U:7.2f}")
r = np.array(ratios)
print(f"P_x measured / P_x(s): geometric mean {np.exp(np.log(r).mean()):.3f}, range {r.min():.2f}-{r.max():.2f}, n={len(r)}")

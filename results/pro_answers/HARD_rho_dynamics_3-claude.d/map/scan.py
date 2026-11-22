"""(eta, T) scan table (n = 256, L = 16, exact sign, B = 128, grid step 0.004 on rho_in in [0, 0.2])."""
import json, glob
from collections import defaultdict
import numpy as np
import an
cells = defaultdict(list)
for k in an.G:
    if k[1] != "sign" or k[3] != 256:
        continue
    if k[0] == "A":
        cells[(0.3, 5)].append(k)
    elif k[0].startswith("S_"):
        _, e, T = k[0].split("_")
        cells[(float(e), int(T))].append(k)
print("| eta | T | seeds | share of grid points with a reversed step (cos < 0) | max alpha_t | max j | min j | seeds with j > 2 | seeds with abs j > 2 | seeds with two roots > 5% apart | root rho* at c_hat = 1 |")
print("|" + "---|" * 11)
for (e, T), ks in sorted(cells.items()):
    ks = sorted(ks)[:4]
    S = [an.stats(an.G[k], 16, 0.004) for k in ks]
    rev = np.mean([any(v < 0 for v in r["agree"]) for k in ks for q, r in an.G[k].items() if abs(q / 0.004 - round(q / 0.004)) < 1e-6])
    am = max(max(r["alpha"]) for k in ks for r in an.G[k].values())
    roots = [s["roots"][0][0] for s in S if len(s["roots"]) >= 1]
    print(f"| {e} | {T} | {len(ks)} | {rev:.2f} | {am:.2f} | {an.ms([s['jmax'] for s in S])} | {an.ms([s['jmin'] for s in S])} | {sum(s['jmax'] > 2 for s in S)}/{len(S)} | {sum(max(s['jmax'], -s['jmin']) > 2 for s in S)}/{len(S)} | {sum(s['sep'] > 0.05 for s in S)}/{len(S)} | "
          + (f"{np.mean(roots):.3f} ± {np.std(roots, ddof=1):.3f} ({len(roots)})" if len(roots) > 1 else str(roots)) + " |")

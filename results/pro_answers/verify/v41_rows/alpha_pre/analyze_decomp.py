"""decomp.py's rows: per sublayer kind and depth, over seeds and live blocks: the worst relative error of the gradient
rebuilt from dev against autograd's, max |cos(g_h, h)|, and the RMS over blocks of rms(dev)/rms(h), rms(g_h) and
the read gates' spread across streams, each with its slope per doubling of depth; block 0 of enc.attn apart."""
import json, sys
from collections import defaultdict
import numpy as np

rows = [json.loads(l) for l in open(sys.argv[1])]
by = defaultdict(list)
for r in rows:
    null = r["kind"] == "enc.attn" and r["block"] == 0
    by["enc.attn block 0" if null else r["kind"], r["depth"]].append(r)
for kind in sorted({k for k, _ in by}):
    depths = sorted(L for k, L in by if k == kind)
    print(kind)
    cols = {}
    for L in depths:
        rs = by[kind, L]
        rms = lambda key: float(np.sqrt(np.mean([r[key] ** 2 for r in rs])))
        err = max(abs(r["from_dev"] - r["autograd"]) / abs(r["autograd"]) for r in rs)
        for key in ("dev_over_h", "g_h", "spread_pre", "autograd"):
            cols.setdefault(key, []).append(rms(key))
        print(f"  L={L:3d} rows {len(rs):4d}: rebuilt-from-dev rel err max {err:.1e}, max|cos(g_h,h)| "
              f"{max(r['cos_g_h'] for r in rs):.1e}, rms dev/h {rms('dev_over_h'):.3e}, g_h {rms('g_h'):.3e}, "
              f"gate spread {rms('spread_pre'):.3e}, grad {rms('autograd'):.3e}")
    if len(depths) > 2 and "block 0" not in kind:
        x = np.log2(depths)
        print("  slopes per doubling:", ", ".join(f"{k} {np.polyfit(x, np.log2(v), 1)[0]:+.2f}" for k, v in cols.items()),
              "| last three depths:", ", ".join(f"{k} {np.polyfit(x[-3:], np.log2(v[-3:]), 1)[0]:+.2f}" for k, v in cols.items()))

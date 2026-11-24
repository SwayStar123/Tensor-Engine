"""Reads the demo-shape probe's JSON (branch cl-probe-demo-fans, `probe_demo_fans/out/w{width}_s{seed}.json`): block 0's
token readers' in-batch P_eff against the floors, and their step factor sqrt(1 + h/n) across widths.

    git show origin/cl-probe-demo-fans:results/pro_answers/verify/probe_demo_fans/out/wW_sS.json > DIR/wW_sS.json  (9 files)
    python probe_read.py DIR
"""
import json
import math
import sys

import numpy as np

READERS = [f"blocks.0.mixer.{k}" for k in ("wq", "wk", "wv")]
cells = {}
for width in (256, 512, 1024):
    for seed in (1, 2, 3):
        d = json.load(open(f"{sys.argv[1]}/w{width}_s{seed}.json"))
        for t, reads in d["inbatch"].items():
            for name, found in reads.items():
                cells[width, seed, int(t), name] = found["P_eff_in_row"], found["P_eff_in_pool"]
token = {k: v for k, v in cells.items() if k[3] in READERS}
rows = np.array([v[0] for v in token.values()])
print(f"{len(token)} token-reader cells: least in-batch P_eff {rows.min():.2f} (row), "
      f"{min(v[1] for v in token.values()):.2f} (pooled); largest pooled "
      f"{max(v[1] for v in token.values()):.0f}")
print("least token-reader P_eff over seeds and reads at t = 4, 8, 16, 32 (width 256 / 512 / 1024); other matrices' largest")
for t in (4, 8, 16, 32):
    least = [min((v[0] for k, v in token.items() if k[0] == w and k[2] == t), default=float("nan")) for w in (256, 512, 1024)]
    rest = [max((v[0] for k, v in cells.items() if k[0] == w and k[2] == t and ".0." not in k[3]), default=float("nan"))
            for w in (256, 512, 1024)]
    print(f"   t = {t}: {' / '.join(f'{x:.1f}' for x in least)}; blocks 1-3 and head at most {' / '.join(f'{x:.1f}' for x in rest)}")
print("step factor sqrt(1 + h/n), h = pi P_eff / 2 - 1, token readers, t = 8..16: median, 90th percentile, per width")
stats = {}
for width in (256, 512, 1024):
    f = np.array([math.sqrt(1 + (math.pi * v[0] / 2 - 1) / width) for k, v in token.items() if k[0] == width and 8 <= k[2] <= 16])
    stats[width] = np.median(f), np.percentile(f, 90), f.max()
    print(f"   {width}: {stats[width][0]:.3f}, {stats[width][1]:.3f}, max {stats[width][2]:.2f}")
for j, label in enumerate(("median", "90th percentile")):
    print(f"   {label}: the step falls {math.log2(stats[256][j] / stats[512][j]):.3f} and "
          f"{math.log2(stats[512][j] / stats[1024][j]):.3f} octaves over the two doublings")

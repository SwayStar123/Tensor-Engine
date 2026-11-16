"""Delta_NL per cell (mean +- SE over seeds) from delta_nl.jsonl."""
import json
from collections import defaultdict

import numpy as np

cells = defaultdict(list)
for line in open("delta_nl.jsonl"):
    r = json.loads(line)
    cells[(r.get("kind", "fixed_tokens"), r["mom"], r["k0"])].append(r)
for (kind, mom, k0), rs in sorted(cells.items()):
    d = np.array([r["delta_nl"] for r in rs])
    m, l = np.mean([r["muon"] for r in rs]), np.mean([r["linear"] for r in rs])
    se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
    flags = [r["muon_boundary"] or r["linear_boundary"] for r in rs if r["muon_boundary"] or r["linear_boundary"]]
    print(f"{kind:12s} beta={mom} K0={k0:5d} seeds={len(d)}: muon {m:.3f} linear {l:.3f} Delta_NL {d.mean():+.3f} +- {se:.3f}"
          f"  per seed {np.round(d, 3).tolist()}{'  boundary: ' + str(flags) if flags else ''}")

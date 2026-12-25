"""F200-V17: width slopes (OLS of log2 seed-mean on log2 n) and per-seed slope spread."""
import json
import sys
from pathlib import Path

import numpy as np

for path in sorted(Path(sys.argv[1]).glob("*.json")):
    data = json.loads(path.read_text())
    widths = sorted({int(key.split("/")[0]) for key in data})
    seeds = sorted({int(key.split("/")[1]) for key in data})
    if path.stem == "gauge":
        print(f"gauge: max relative trajectory difference B={max(v['B'] for v in data.values()):.2e} "
              f"C={max(v['C'] for v in data.values()):.2e}")
        continue
    data = {key: {**row, "gain_grad/score_grad": row["gain_grad"] / row["score_grad"]} if row["gain_grad"] else row
            for key, row in data.items()}
    for quantity in ("init_score", "score_grad", "gain_grad", "gain_grad/score_grad", "d1", "d10", "d100"):
        if data[f"{widths[0]}/0"].get(quantity) is None:
            continue
        table = np.array([[data[f"{n}/{seed}"][quantity] for seed in seeds] for n in widths])
        slope = lambda values: np.polyfit(np.log2(widths), np.log2(values), 1)[0]
        per_seed = [slope(table[:, j]) for j in range(len(seeds))]
        means = " ".join(f"{value:.3g}" for value in table.mean(1))
        print(f"{path.stem:20s} {quantity:22s} slope {slope(table.mean(1)):+.3f}  per-seed "
              f"[{min(per_seed):+.3f}, {max(per_seed):+.3f}]  means {means}")

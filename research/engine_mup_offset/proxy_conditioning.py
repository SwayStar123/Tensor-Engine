"""Post hoc: the width-64 proxy optimum of the μP configuration (the `all` variant, logged as transfer_compare's μP, plus
`init_depth`, which has the same coefficients at width 64 and reproduces its runs bitwise) over the merged grid, against
the engine arm's; bootstrap over seeds of the parabola optimum and of the seed-mean spread within 0.005 nats."""
import sys

import numpy as np

from offset_analysis import load

sys.path.insert(0, "../transfer_compare")
from analyze import optimum  # noqa: E402

runs, _ = load()
rng = np.random.default_rng(0)
for label, arms in (("engine", ("engine",)), ("μP config (all + init_depth)", ("all", "init_depth"))):
    grid = {}
    for (arm, arch, width, k, s), v in runs.items():
        if arm in arms and width == 64:
            grid.setdefault(k, {})[s] = v
    grid = {k: v for k, v in sorted(grid.items()) if len(v) == 3}
    means = {k: np.mean(list(v.values())) for k, v in grid.items()}
    best = min(means.values())
    draws = []
    for _ in range(2000):
        seeds = rng.choice(3, 3)
        draws.append(optimum({k: np.mean([v[s] for s in seeds]) for k, v in grid.items()}))
    print(label, "| seed means:", " ".join(f"{k:+.1f}:{m:.4f}" for k, m in means.items()))
    print(f"  optimum {optimum(means):+.2f}, bootstrap 16/50/84% {np.percentile(draws, [16, 50, 84]).round(2)}, "
          f"P(|opt - median| > 0.5) {np.mean(np.abs(np.array(draws) - np.median(draws)) > 0.5):.2f}, "
          f"lr range within 0.005 nats of best: {[k for k, m in means.items() if m - best < 0.005]}")

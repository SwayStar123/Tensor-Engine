"""Focus 4: the CPU-shape lr optimum's width slope from the authors' Part B rows (and any extra rows), with its error.

Three readings of each (width, seed) curve's optimum: the release's parabola through the minimum +- 1
(`release.analyze.parabola_fit`), a quadratic through all points, and the best grid point. The slope's error is
estimated three ways: the authors' OLS residual SE, a t interval at its degrees of freedom, and a parametric
bootstrap that redraws every loss with the curves' own roughness (the residual sd of a cubic through each curve),
which carries the min +- 1 estimator's jumps between grid cells.
"""
import json
import math
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, "/tmp/ref/engine")
from experiments.release.analyze import parabola_fit

T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}
rows = [json.loads(line) for path in sys.argv[1:] for line in open(path)]
curves = defaultdict(dict)
for row in rows:
    if row["steps"] == 128 and math.isfinite(row["ema_val_loss"]):
        curves[(row["width"], row["seed"])][row["log2_lr"]] = row["ema_val_loss"]


def optima(curve):
    xs = np.array(sorted(curve))
    ys = np.array([curve[x] for x in xs])
    try:
        vertex = parabola_fit(list(xs), list(ys))[0]
    except ValueError:
        vertex = math.nan
    a, b, _ = np.polyfit(xs, ys, 2)
    return vertex, (-b / (2 * a) if a > 0 else math.nan), xs[int(np.argmin(ys))]


def roughness(curve):
    xs = np.array(sorted(curve))
    ys = np.array([curve[x] for x in xs])
    degree = min(3, len(xs) - 2)
    residual = ys - np.polyval(np.polyfit(xs, ys, degree), xs)
    return float(np.sqrt((residual ** 2).sum() / (len(xs) - degree - 1)))


def slope(points):
    """OLS slope of optimum on log2 width over (width, optimum) points, its residual SE and dof."""
    x = np.log2([w for w, _ in points])
    y = np.array([v for _, v in points])
    design = np.vstack([x, np.ones_like(x)]).T
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    dof = len(x) - 2
    sigma2 = ((y - design @ beta) ** 2).sum() / dof if dof > 0 else math.nan
    return float(beta[0]), float(math.sqrt(sigma2 / ((x - x.mean()) ** 2).sum())) if dof > 0 else math.nan, dof


print("curve optima: (width, seed) -> min+-1 parabola, all-point quadratic, best grid point; roughness sd")
sigma = {}
for key in sorted(curves):
    sigma[key] = roughness(curves[key])
    print(key, " ".join(f"{v:+.3f}" for v in optima(curves[key])), f"rough {sigma[key]:.4f}", f"points {len(curves[key])}")
pooled = float(np.sqrt(np.mean([s * s for s in sigma.values()])))
print(f"pooled roughness of a loss: {pooled:.4f} nats")

for label, keep in (("64-512", lambda w: True), ("64-256", lambda w: w <= 256), ("128-512", lambda w: w >= 128)):
    keys = [k for k in sorted(curves) if keep(k[0])]
    for kind, index in (("min+-1", 0), ("quadratic", 1), ("grid", 2)):
        points = [(k[0], optima(curves[k])[index]) for k in keys]
        points = [p for p in points if math.isfinite(p[1])]
        s, se, dof = slope(points)
        t = T975.get(dof, 2.0)
        rng = np.random.default_rng(0)
        draws = []
        for _ in range(4000):
            noisy = [(k[0], optima({x: y + rng.normal(0, pooled) for x, y in curves[k].items()})[index]) for k in keys]
            noisy = [p for p in noisy if math.isfinite(p[1])]
            draws.append(slope(noisy)[0])
        low, high = np.percentile(draws, [2.5, 97.5])
        print(f"{label:8s} {kind:9s} slope {s:+.3f}  OLS se {se:.3f} dof {dof}  t95 [{s - t * se:+.3f}, {s + t * se:+.3f}]"
              f"  bootstrap sd {np.std(draws):.3f} 95% [{low:+.3f}, {high:+.3f}]")

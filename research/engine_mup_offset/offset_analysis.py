"""logs/analysis.md: per variant (engine and μP endpoints from transfer_compare's logs, bitwise the `engine` and `all`
variants) the proxy optimum, drift / shift / regret at widths 128 and 256, and the regret the target's parabola
predicts at the proxy optimum (no grid rounding)."""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[0] / "transfer_compare"))

from analyze import boot_optimum, optimum  # noqa: E402
from driver import SEEDS, best_grid, seed_means  # noqa: E402

ORDER = ("engine", "eps", "depth", "init_input", "init_output", "init_hidden", "init", "init_depth", "all")
ENDPOINTS = {"engine": "engine", "mup": "all"}


def load():
    runs, seconds = {}, 0.0
    for line in (HERE.parents[0] / "transfer_compare" / "logs" / "runs.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["arm"] in ENDPOINTS and r["arch"] == "dense" and r["width"] in (64, 128, 256):
            runs[(ENDPOINTS[r["arm"]], "dense", r["width"], r["log2_lr"], r["seed"])] = r["excess"]
    for line in (HERE / "logs" / "runs.jsonl").read_text().splitlines():
        r = json.loads(line)
        runs[(r["arm"], r["arch"], r["width"], r["log2_lr"], r["seed"])] = r["excess"]
        seconds += r["seconds"]
    return runs, seconds


def parabola_regret(pts, x):
    """Seed-mean loss the target's local parabola predicts at log2 lr x, minus its minimum (inf if no interior fit)."""
    k = min(pts, key=pts.get)
    lo, hi = pts.get(k - 0.5, math.inf), pts.get(k + 0.5, math.inf)
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return math.inf
    a = (lo + hi - 2 * pts[k]) / 0.5  # loss = c + a (x - x*)^2 in octaves: a = curvature / (2 * 0.25)
    return a * (x - optimum(pts)) ** 2


def main():
    runs, seconds = load()
    rng = np.random.default_rng(0)
    out = ["| variant | proxy grid best | proxy optimum [68%] | proxy CE | width | target optimum [68%] | drift | shift | "
           "regret vs own best (mean ± SE [min, max]) | parabola regret at proxy optimum | curvature (nats/oct²) |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    summary = {}
    for v in ORDER:
        proxy = (v, "dense", 64)
        if not seed_means(runs, proxy):
            continue
        p_pts = seed_means(runs, proxy)
        p_opt, t = optimum(p_pts), best_grid(runs, proxy)
        p_lo, p_hi = boot_optimum(runs, proxy, rng)
        for w in (128, 256):
            cell = (v, "dense", w)
            pts = seed_means(runs, cell)
            if not pts or min(pts, key=pts.get) in (min(pts), max(pts)):
                continue
            opt = optimum(pts)
            lo, hi = boot_optimum(runs, cell, rng)
            d = np.array([runs.get((*cell, t, s), math.inf) - runs[(*cell, best_grid(runs, cell), s)] for s in SEEDS])
            k = min(pts, key=pts.get)
            curv = (pts[k - 0.5] + pts[k + 0.5] - 2 * pts[k]) / 0.5
            pr = parabola_regret(pts, p_opt)
            out.append(f"| {v} | {t:+.1f} | {p_opt:+.2f} [{p_lo:+.2f}, {p_hi:+.2f}] | {p_pts[t]:.4f} | {w} | "
                       f"{opt:+.2f} [{lo:+.2f}, {hi:+.2f}] | {opt - p_opt:+.2f} | {t - opt:+.2f} | "
                       f"{d.mean():+.4f} ± {d.std(ddof=1) / math.sqrt(3):.4f} [{d.min():+.4f}, {d.max():+.4f}] | "
                       f"{pr:.4f} | {curv:.4f} |")
            summary[f"{v}_{w}"] = dict(proxy_grid_best=t, proxy_optimum=p_opt, proxy_boot68=[p_lo, p_hi],
                                       optimum=opt, boot68=[lo, hi], drift=opt - p_opt, shift=t - opt,
                                       regret=d.tolist(), parabola_regret=pr, curvature=curv,
                                       seed_means={**{f"proxy {k}": m for k, m in p_pts.items()}, **pts})
    out.append(f"\nAblation runs: {sum(k[0] not in ENDPOINTS.values() for k in runs)}; CPU time {seconds / 3600:.2f} h.")
    text = "\n".join(out)
    (HERE / "logs" / "analysis.md").write_text(text + "\n")
    (HERE / "logs" / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print(text)


if __name__ == "__main__":
    main()

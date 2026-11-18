"""logs/analysis.md and logs/summary.json: per variant and hybrid, the proxy (own width-64) optimum, the width drift
and dense-proxied drift at 128 / 256, each with its Δ against the engine (joint seed bootstrap, paired by seed), the
curvature-predicted σ of every optimum, the regret the target's parabola predicts at the proxy's unrounded optimum, and
the resolution check (seeds 0-5 at width 64)."""
import importlib.util
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[0] / "transfer_compare"))

from analyze import optimum  # noqa: E402

_spec = importlib.util.spec_from_file_location("hybrid_driver", HERE / "driver.py")   # `driver` is transfer_compare's
hybrid_driver = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hybrid_driver)

ORDER = ("engine", "eps", "delta", "conv", "delta_proj", "delta_init", "shared", "tok", "shared_proj", "shared_init",
         "all")
SEEDS = (0, 1, 2)
# dense counterpart of each variant (engine_mup_offset / transfer_compare dense 64 optimum), for the dense-proxied drift
DENSE = {"engine": -8.20, "eps": -8.20, "delta": -8.20, "conv": -8.20, "delta_proj": -8.20, "delta_init": -8.20,
         "shared": -9.37, "shared_init": -9.37, "tok": -8.80, "all": -9.46}


def points(runs, cell, seeds):
    """{log2 lr: mean excess over seeds} over grid points every seed has run."""
    ks = sorted({key[3] for key in runs if key[:3] == cell})
    return {k: float(np.mean([runs[(*cell, k, s)] for s in seeds])) for k in ks
            if all((*cell, k, s) in runs for s in seeds)}


def interior(pts):
    k = min(pts, key=pts.get) if pts else None
    return k is not None and k - 0.5 in pts and k + 0.5 in pts


def sigma(runs, cell, seeds):
    """Curvature-predicted σ of the parabola optimum (octaves) and the curvature (nats / octave²)."""
    pts = points(runs, cell, seeds)
    k = min(pts, key=pts.get)
    lo, mid, hi = (np.array([runs[(*cell, x, s)] for s in seeds]) for x in (k - 0.5, k, k + 0.5))
    c = lo.mean() + hi.mean() - 2 * mid.mean()
    return 0.25 * np.std(lo - hi, ddof=1) / math.sqrt(len(seeds)) / c, c / 0.5


def parabola_regret(pts, x):
    k = min(pts, key=pts.get)
    return (pts[k - 0.5] + pts[k + 0.5] - 2 * pts[k]) / 0.5 * (x - optimum(pts)) ** 2


def drift(runs, v, arch, w, seeds):
    """Optimum at width w minus the variant's own width-64 optimum."""
    return optimum(points(runs, (v, arch, w), seeds)) - optimum(points(runs, (v, arch, 64), seeds))


def boot(f):
    d = np.array([f([SEEDS[i] for i in r]) for r in itertools.product(range(3), repeat=3)])
    return np.percentile(d, [16, 84])


def main():
    runs = hybrid_driver.load()
    out = ["## Per variant (3-point parabola optima, seeds 0-2; [16, 84%] over the 27 joint seed resamples)\n",
           "| arch | variant | proxy opt [68%] (σ̂) | width | target opt (σ̂) | width drift [68%] | Δ drift vs engine "
           "[68%] (σ̂) | dense-proxied drift | parabola regret at proxy opt | curvature |", "|" + "---|" * 10]
    summary = {}
    for arch in ("gdn", "kda"):
        for v in ORDER:
            proxy = (v, arch, 64)
            if not interior(points(runs, proxy, SEEDS)):
                continue
            p_opt = optimum(points(runs, proxy, SEEDS))
            p_lo, p_hi = boot(lambda s: optimum(points(runs, proxy, s)))
            p_sig = sigma(runs, proxy, SEEDS)[0]
            for w in (128, 256):
                cell = (v, arch, w)
                pts = points(runs, cell, SEEDS)
                if not interior(pts):
                    continue
                opt = optimum(pts)
                t_sig, curv = sigma(runs, cell, SEEDS)
                d_lo, d_hi = boot(lambda s: drift(runs, v, arch, w, s))
                dd = drift(runs, v, arch, w, SEEDS) - drift(runs, "engine", arch, w, SEEDS)
                dd_lo, dd_hi = boot(lambda s: drift(runs, v, arch, w, s) - drift(runs, "engine", arch, w, s))
                # σ̂ of Δ drift: the four optima's curvature-predicted σ, independent (perturbation noise unpairs runs)
                dd_sig = math.hypot(p_sig, t_sig, sigma(runs, ("engine", arch, 64), SEEDS)[0],
                                    sigma(runs, ("engine", arch, w), SEEDS)[0])
                dense = f"{opt - DENSE[v]:+.2f}" if v in DENSE else "n/a"
                pr = parabola_regret(pts, p_opt)
                out.append(f"| {arch} | {v} | {p_opt:+.2f} [{p_lo:+.2f}, {p_hi:+.2f}] ({p_sig:.2f}) | {w} | "
                           f"{opt:+.2f} ({t_sig:.2f}) | {opt - p_opt:+.2f} [{d_lo:+.2f}, {d_hi:+.2f}] | "
                           f"{dd:+.2f} [{dd_lo:+.2f}, {dd_hi:+.2f}] ({dd_sig:.2f}) | {dense} | {pr:.4f} | {curv:.4f} |")
                summary[f"{arch}_{v}_{w}"] = dict(proxy_optimum=p_opt, proxy_boot68=[p_lo, p_hi], proxy_sigma=p_sig,
                                                  optimum=opt, sigma=t_sig, drift=opt - p_opt, drift_boot68=[d_lo, d_hi],
                                                  delta_drift=dd, delta_drift_boot68=[dd_lo, dd_hi], delta_drift_sigma=dd_sig,
                                                  parabola_regret=pr, curvature=curv, seed_means=pts,
                                                  proxy_seed_means=points(runs, proxy, SEEDS))
    growth = {k: summary[f"{k}_256"]["optimum"] - summary[f"{k}_128"]["optimum"] for k in
              {key.rsplit("_", 1)[0] for key in summary} if f"{k}_128" in summary and f"{k}_256" in summary}
    g = np.array(list(growth.values()))
    out += ["\n## Drift growth 128 → 256 (optimum(256) − optimum(128); the theory and dense predict ~0)\n",
            " ".join(f"{k} {x:+.2f}" for k, x in sorted(growth.items())),
            f"\nmean {g.mean():+.2f} ± {g.std(ddof=1) / math.sqrt(len(g)):.2f} (SE), SD {g.std(ddof=1):.2f} over "
            f"{len(g)} configurations: SD / √2 is an empirical σ of one target optimum"]
    out += ["\n## Resolution check: width-64 proxy optimum with seeds 0-2, 3-5 and 0-5\n",
            "| arch | variant | seeds 0-2 (σ̂) | seeds 3-5 (σ̂) | seeds 0-5 (σ̂) | seed means 0-5 |", "|---|---|---|---|---|---|"]
    for arch in ("gdn", "kda"):
        for v in ("engine", "all"):
            cell = (v, arch, 64)
            cols = []
            for seeds in (SEEDS, (3, 4, 5), tuple(range(6))):
                pts = points(runs, cell, seeds)
                cols.append(f"{optimum(pts):+.2f} ({sigma(runs, cell, seeds)[0]:.2f})" if interior(pts) else "n/a")
            pts = points(runs, cell, tuple(range(6)))
            out.append(f"| {arch} | {v} | {' | '.join(cols)} | " + " ".join(f"{k:+.1f}:{m:.4f}" for k, m in pts.items())
                       + " |")
    eps = [(arch, w, s, runs[("eps", arch, w, k, s)] - runs[("engine", arch, w, k, s)])
           for (vv, arch, w, k, s) in runs if vv == "eps"]
    if eps:
        out.append(f"\neps paired runs: {len(eps)}, max |ΔCE| {max(abs(d) for *_, d in eps):.2e}")
    seconds = sum(json.loads(line)["seconds"] for line in (HERE / "logs" / "runs.jsonl").read_text().splitlines())
    out.append(f"\nRuns in this study: {len((HERE / 'logs' / 'runs.jsonl').read_text().splitlines())}; "
               f"CPU time {seconds / 3600:.2f} h.")
    text = "\n".join(out)
    (HERE / "logs" / "analysis.md").write_text(text + "\n")
    (HERE / "logs" / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print(text)


if __name__ == "__main__":
    main()

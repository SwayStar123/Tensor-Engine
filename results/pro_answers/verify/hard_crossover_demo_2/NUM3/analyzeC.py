"""Task C: per-(width, seed) optimum (release parabola_fit on min±1, and a quadratic through all grid points),
per-width mean ± s.e., seed-paired drifts and the least-squares slope -> F/tables.md."""
import itertools, json, math, os, sys
import numpy as np
sys.path.insert(0, "/home/user/Tensor-Engine")
from experiments.release.analyze import parabola_fit

os.chdir(os.path.dirname(os.path.abspath(__file__)))
rows = [json.loads(l) for l in open("F/F.jsonl")]
out = []


def quad_all(xs, ys):
    a, b, c = np.polyfit(xs, ys, 2)
    return -b / (2 * a) if a > 0 else math.nan


opt = {}       # (key, width, seed) -> optimum
widths = sorted({r["width"] for r in rows})
for key in ("ema_val_loss", "raw_val_loss"):
    out.append(f"\n## {key}\n")
    for w in widths:
        seeds = sorted({r["seed"] for r in rows if r["width"] == w})
        lrs = sorted({r["log2_lr"] for r in rows if r["width"] == w})
        out.append(f"\nwidth {w}\n\n| log2 lr | " + " | ".join(f"s{s}" for s in seeds) + " |\n|---|" + "---|" * len(seeds))
        for x in lrs:
            cells = []
            for s in seeds:
                v = [r[key] for r in rows if r["width"] == w and r["seed"] == s and r["log2_lr"] == x]
                cells.append(f"{v[0]:.4f}" if v else "–")
            out.append(f"| {x:g} | " + " | ".join(cells) + " |")
        for s in seeds:
            pts = sorted((r["log2_lr"], r[key]) for r in rows if r["width"] == w and r["seed"] == s)
            xs, ys = map(list, zip(*pts))
            if len(xs) < 7:
                continue
            try:
                v_par, _ = parabola_fit(xs, ys)
            except ValueError:
                v_par = math.nan
            # the quadratic through all points uses the 7 points centred on the curve's minimum
            i = int(np.argmin(ys))
            lo = min(max(0, i - 3), len(xs) - 7)
            v_all = quad_all(xs[lo:lo + 7], ys[lo:lo + 7])
            opt[(key, "par", w, s)] = v_par
            opt[(key, "all", w, s)] = v_all
    for fit in ("par", "all"):
        out.append(f"\n### {key}, fit {fit} ({'parabola_fit, min±1' if fit == 'par' else 'quadratic, 7 points'})\n")
        per = {w: {s: opt[(key, fit, ww, s)] for (k, f_, ww, s) in opt if k == key and f_ == fit and ww == w} for w in widths}
        out.append("| width | per-seed optima | mean | s.e. | n |\n|---|---|---|---|---|")
        for w in widths:
            v = [x for x in per[w].values() if math.isfinite(x)]
            if not v:
                continue
            se = np.std(v, ddof=1) / math.sqrt(len(v)) if len(v) > 1 else math.nan
            out.append(f"| {w} | " + ", ".join(f"{x:.3f}" for x in per[w].values()) + f" | {np.mean(v):.3f} | {se:.3f} | {len(v)} |")
        out.append("\n| pair | drift per doubling (mean over seeds) | s.e. (paired) | n |\n|---|---|---|---|")
        for w1, w2 in itertools.combinations(widths, 2):
            common = [s for s in per[w1] if s in per[w2] and math.isfinite(per[w1][s]) and math.isfinite(per[w2][s])]
            if len(common) < 2:
                continue
            d = [(per[w2][s] - per[w1][s]) / math.log2(w2 / w1) for s in common]
            out.append(f"| {w1}→{w2} | {np.mean(d):+.3f} | {np.std(d, ddof=1) / math.sqrt(len(d)):.3f} | {len(d)} |")
        # least squares: pooled, and with seed fixed effects
        pts = [(math.log2(w), s, v) for w in widths for s, v in per[w].items() if math.isfinite(v)]
        if len({p[0] for p in pts}) >= 2:
            x = np.array([p[0] for p in pts])
            y = np.array([p[2] for p in pts])
            seeds = sorted({p[1] for p in pts})
            for label, X in [("pooled", np.column_stack([x, np.ones_like(x)])),
                             ("seed fixed effects", np.column_stack([x] + [[1.0 if p[1] == s else 0.0 for p in pts] for s in seeds]))]:
                beta, res, rank, _ = np.linalg.lstsq(X, y, rcond=None)
                dof = len(y) - X.shape[1]
                sigma2 = float(((y - X @ beta) ** 2).sum()) / dof if dof > 0 else math.nan
                se = math.sqrt(sigma2 * np.linalg.inv(X.T @ X)[0, 0])
                out.append(f"\nLS slope ({label}): {beta[0]:+.3f} ± {se:.3f} oct/doubling (n={len(y)}, dof={dof}); "
                           f"2σ interval [{beta[0] - 2 * se:+.3f}, {beta[0] + 2 * se:+.3f}]")
open("F/tables.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))

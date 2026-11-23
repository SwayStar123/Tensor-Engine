"""Part B tables: per-width curves, parabola optimum (min +- 1, release.analyze.parabola_fit), drift per doubling."""
import json, math, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, "/home/user/Tensor-Engine")
from experiments.release.analyze import parabola_fit

TAU = 0.083
path = sys.argv[1]
steps = int(sys.argv[2]) if len(sys.argv) > 2 else 128
rows = [json.loads(l) for l in open(path)]
rows = [r for r in rows if r["steps"] == steps]
by = defaultdict(dict)
for r in rows:
    by[(r["width"], r["seed"])][r["log2_lr"]] = r["final_train_loss_mean_last8"] if math.isfinite(r["final_train_loss_mean_last8"]) else float("inf")
widths = sorted({w for w, _ in by})
seeds = sorted({s for _, s in by})
print(f"# {path}, steps {steps}")
opt = {}
for w in widths:
    lrs = sorted({x for s in seeds for x in by.get((w, s), {})})
    print(f"\n## width {w}")
    print("| log2 lr | " + " | ".join(f"seed {s}" for s in seeds) + " | mean |")
    print("|---" * (len(seeds) + 2) + "|")
    for x in lrs:
        vals = [by[(w, s)].get(x, float("nan")) for s in seeds]
        print(f"| {x:g} | " + " | ".join(f"{v:.4f}" for v in vals) + f" | {np.mean(vals):.4f} |")
    for s in seeds + ["mean"]:
        if s == "mean":
            common = [x for x in lrs if all(x in by[(w, q)] for q in seeds)]
            ys = [np.mean([by[(w, q)][x] for q in seeds]) for x in common]
            xs = common
        else:
            xs = sorted(by.get((w, s), {}))
            ys = [by[(w, s)][x] for x in xs]
        try:
            v, off = parabola_fit(xs, ys)
            opt[(w, s)] = v
            print(f"optimum ({s}): log2 lr* = {v:.3f} (offset {off:+.3f} from best grid point)")
        except ValueError as e:
            opt[(w, s)] = None
            print(f"optimum ({s}): {e}; best grid point {xs[int(np.argmin(ys))] if xs else None}")
print("\n## drift (octaves of log2 lr* per width doubling; positive = optimum rises with width)")
print("| pair | " + " | ".join(f"seed {s}" for s in seeds) + " | seed-mean curve | spread (sd over seeds) |")
print("|---" * (len(seeds) + 3) + "|")
for i, a in enumerate(widths):
    for b in widths[i + 1:]:
        d = math.log2(b / a)
        vals = [(opt[(b, s)] - opt[(a, s)]) / d if opt.get((b, s)) is not None and opt.get((a, s)) is not None else None
                for s in seeds]
        m = (opt[(b, "mean")] - opt[(a, "mean")]) / d if opt.get((b, "mean")) is not None and opt.get((a, "mean")) is not None else None
        good = [v for v in vals if v is not None]
        sd = float(np.std(good, ddof=1)) if len(good) > 1 else float("nan")
        print(f"| {a}->{b} | " + " | ".join("n/a" if v is None else f"{v:+.3f}" for v in vals)
              + f" | {'n/a' if m is None else f'{m:+.3f}'} | {sd:.3f} |")
print("\n## seed-to-seed spread of each width's optimum (sd over seeds, octaves)")
for w in widths:
    v = [opt[(w, s)] for s in seeds if opt.get((w, s)) is not None]
    print(f"width {w}: optima {[round(x, 3) for x in v]}, sd {np.std(v, ddof=1) if len(v) > 1 else float('nan'):.3f}")
print(f"\ntolerance tau = {TAU} octaves per doubling")

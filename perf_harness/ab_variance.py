"""Per row, the per-seed slope variance under the baseline and common-input designs on the same seeds (a pool from
seed_pool.py), and the seeds each design needs at the part's gate (`Check.seeds_needed` at the 48-seed checks' level).
usage: python ab_variance.py TAG MODEL AXIS [CHECKS.pkl] (COMMON_TAG: the common pool's tag, default TAG)"""
import glob
import math
import os
import pickle
import subprocess
import sys

import numpy as np

import tensor_engine.validate as V

tag, model, axis = sys.argv[1:4]
stem = f"{model.replace(' ', '_')}__{axis}"
pools = {}
for design, at in (("baseline", tag), ("common", os.environ.get("COMMON_TAG", tag))):
    listed = subprocess.run([sys.executable, "perf_harness/r2.py", "list", f"perf-ae65z5/{at}/pool/{stem}__{design}__"],
                            capture_output=True, text=True, check=True).stdout.split()
    for key in (k for k in listed if k.endswith(".pkl")):
        local = f"results/pool/{at}/{os.path.basename(key)}"
        if not os.path.exists(local):
            os.makedirs(os.path.dirname(local), exist_ok=True)
            subprocess.run([sys.executable, "perf_harness/r2.py", "get", key, local], check=True, capture_output=True)
    blocks = sorted(glob.glob(f"results/pool/{at}/{stem}__{design}__*.pkl"), key=lambda p: int(p.rsplit("__", 1)[1][:-4]))
    parts = [pickle.load(open(p, "rb")) for p in blocks]
    if parts:
        pools[design] = parts
if set(pools) != {"baseline", "common"}:
    raise SystemExit(f"pools found: {sorted(pools)}")


def slopes(parts) -> dict:
    """Per row (quantity, name): its per-seed slopes over every block, in seed order; rows not in every block left out."""
    x, ratios = np.asarray(parts[0]["x"]), parts[0]["ratios"]
    keys = set.intersection(*(set(p["data"][ratios[0]]) for p in parts))
    out = {}
    for key in keys:
        if key in parts[0]["varying"]:
            continue        # pooled: jackknife pseudo-values, not per-seed slopes
        values = np.hstack([np.asarray([p["data"][r][key] for r in ratios], dtype=float) for p in parts])
        if (values <= 0).any() or not np.isfinite(values).all():
            continue
        out[key] = V.seed_slopes(x, values, V._POWER.get(key[0], 1), varying=False)
    return out


b, c = slopes(pools["baseline"]), slopes(pools["common"])
n = min(len(next(iter(b.values()))), len(next(iter(c.values()))))
rows = sorted(set(b) & set(c))
ratio = {k: np.var(b[k][:n], ddof=1) / np.var(c[k][:n], ddof=1) for k in rows if np.var(c[k][:n], ddof=1) > 0}
by_quantity = {}
for (q, _), r in ratio.items():
    by_quantity.setdefault(q, []).append(r)
print(f"{model} {axis}: {n} paired seeds, {len(ratio)} rows; variance ratio baseline/common by quantity "
      "(median [10%, 90%], rows):")
for q, rs in sorted(by_quantity.items()):
    rs = np.asarray(rs)
    print(f"  {q:8s} {np.median(rs):6.2f} [{np.quantile(rs, 0.1):5.2f}, {np.quantile(rs, 0.9):5.2f}]  {len(rs)}")
mean_shift = {k: (b[k][:n].mean() - c[k][:n].mean()) / math.sqrt(np.var(b[k][:n], ddof=1) / n + np.var(c[k][:n], ddof=1) / n)
              for k in ratio}
print("  mean slope shift baseline - common in se units: |z| > 3 on", sum(abs(z) > 3 for z in mean_shift.values()),
      "of", len(mean_shift), "rows (expected ~", round(len(mean_shift) * 0.0027, 1), "under no shift)")
if len(sys.argv) > 4:       # the binding rows of a part's 48-seed checks
    checks = list(pickle.load(open(sys.argv[4], "rb")).values())
    level = V.ERROR_RATE / max(V.n_tests(checks), 1)
    binding = [(c.quantity, c.name, c.seeds_needed(V.SMALL_SIZES, level)) for c in checks if isinstance(c, V.Check)
               and c.undetermined is None and c.uncalibrated is None and c.seeds > 1 and not math.isnan(c.se)
               and c.seeds_needed(V.SMALL_SIZES, level) is not None]
    print(f"  binding rows at 48 seeds (level {level:.2e}): {len(binding)}; their variance ratios:")
    for q, name, need in sorted(binding, key=lambda t: -t[2]):
        r = ratio.get((q, name))
        print(f"    {q}:{name} needs {need}" + ("" if r is None else f", ratio {r:.2f} -> ~{math.ceil(need / r)}"))

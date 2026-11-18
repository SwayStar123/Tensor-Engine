"""The pre-registered predictors (PREREGISTRATION.md §3) on the replication's pairs.

Optima: `absolute_lr_adam/analyze.summary` over the first test's results (the dense / gdn references) and this
directory's results/ (the new variants). kappa: results/kappa.jsonl (`kappa.py --grid replication`), curvature:
results/curvature.jsonl (`kappa.py --curvature`).

  global          error = shift_true
  rules           error = shift_ER
  kappa           error = shift_true + log2(kappa_B / kappa_A)          (global arm's kappa, B as it trains)
  rules*kappa     error = shift_ER + log2(kappa~_B / kappa_A)          (engine arm; kappa~_B = kappa_A on batch / duration)
  rules*kappa_naive (secondary) kappa_B in place of kappa~_B
  *+f             the prediction + log2((1 + f_A) / (1 + f_B)) (dense family; f = (K - K_GN) / K_GN)

kappa is read at the source's operating base (its vertex in that arm), log-linear on the grid; the per-seed log ratio
is averaged over seeds. +-: root-sum-square of the optima's per-seed-vertex SEs and the prediction's SE over seeds.
Usage: python predict.py --predictions   (init readings only: PREDICTIONS.md's table)
       python predict.py                 (the verdict tables)
"""
import collections
import json
import math
import os
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "absolute_lr_adam")
sys.path.insert(0, SRC)
from analyze import summary  # noqa: E402

DIRS = (os.path.join(SRC, "results"), os.path.join(HERE, "results"))
PAIRS = [("dense_d8", "dense_d2"), ("dense_b64", "dense"), ("dense_s1600", "dense"), ("dense_h8", "dense"),
         ("dense_gelu", "dense"), ("dense_tied", "dense"), ("dense_out2", "dense"), ("dense_out4", "dense"),
         ("gdn_r11", "gdn")]
CONTROLS = [("dense_unit4", "dense"), ("dense_nobc", "dense")]
RETRO = [("dense_out8", "dense")]                     # seen in the first test: not pre-registered
# post hoc (REPORT.md): lr unit x16 / x64, schedule / the same; training is bit-identical to dense (power-of-two
# scalings), so the measured shift is dense's own, 0 exactly
POSTHOC = [("dense_unit16", "dense"), ("dense_unit64", "dense")]
SDE = {"dense_b64", "dense_s1600"}                    # kappa~_B = kappa_A (the graph, init and source-ratio rules are A's)
PREDICTORS = ("global", "rules", "kappa", "rules*kappa", "kappa+f", "rules*kappa+f", "rules*kappa_naive")
ARM = {"global": "global", "rules": "engine", "kappa": "global", "rules*kappa": "engine", "kappa+f": "global",
       "rules*kappa+f": "engine", "rules*kappa_naive": "engine"}
OPT = {"global": summary("true", DIRS), "engine": summary("ER", DIRS)}
SEEDS = (1, 2, 3)


def load(name, field):
    out = collections.defaultdict(dict)
    path = os.path.join(HERE, "results", name)
    for line in open(path) if os.path.exists(path) else ():
        r = json.loads(line)
        if field == "f":
            out[r["arm"], r["arch"], r["seed"]] = (r["curvature"] - r["gauss_newton"]) / r["gauss_newton"]
        else:
            out[r["arm"], r["arch"], r["seed"]][r["log2c"]] = r[field]
    return out


KAPPA = load("kappa.jsonl", "kappa_loss")
F = load("curvature.jsonl", "f")


def kappa_at(arm, variant, seed, log2c):
    k = KAPPA[arm, variant, seed]
    xs = sorted(k)
    if not xs[0] <= log2c <= xs[-1]:
        raise ValueError(f"{arm} {variant} s{seed}: c_op 2^{log2c:.2f} outside the kappa grid {xs[0]}..{xs[-1]}")
    i = max(1, next(i for i, x in enumerate(xs) if x >= log2c))
    x0, x1 = xs[i - 1], xs[i]
    t = (log2c - x0) / (x1 - x0)
    return 2 ** ((1 - t) * math.log2(k[x0]) + t * math.log2(k[x1]))


def per_seed_prediction(name, variant, ref, log2c):
    """[predicted shift per seed], or a reason it is undetermined."""
    arm = ARM[name]
    if name in ("global", "rules"):
        return [0.0] * len(SEEDS)
    out = []
    for s in SEEDS:
        if (arm, variant, s) not in KAPPA or (arm, ref, s) not in KAPPA:
            return f"no kappa for {arm} {variant} / {ref} seed {s}"
        sde = name.startswith("rules*kappa") and not name.endswith("naive") and variant in SDE
        bad = [(v, x) for v in (variant, ref) for x in sorted(KAPPA[arm, v, s]) if KAPPA[arm, v, s][x] <= 0]
        if not sde and any(abs(x - log2c) < 0.5 for _, x in bad):
            return f"kappa <= 0 (the first step raises the loss) next to c_op for {bad[0][0]} seed {s}"
        x = 0.0 if sde else -math.log2(kappa_at(arm, variant, s, log2c) / kappa_at(arm, ref, s, log2c))
        if name.endswith("+f") and not sde:
            if (arm, variant, s) not in F or (arm, ref, s) not in F:
                return "f undetermined (not a dense-family pair)"
            fa, fb = F[arm, ref, s], F[arm, variant, s]
            if fa <= -1 or fb <= -1:
                return f"f <= -1 (f_A {fa:.3f}, f_B {fb:.3f}): correction undetermined"
            x += math.log2((1 + fa) / (1 + fb))
        out.append(x)
    return out


def mean_se(xs):
    return float(np.mean(xs)), float(np.std(xs, ddof=1) / math.sqrt(len(xs)))


def measured(arm, variant, ref):
    if (variant, ref) in POSTHOC:
        return 0.0, 0.0
    a, b = OPT[arm].get(variant), OPT[arm].get(ref)
    if a is None or b is None or a["se"] is None or b["se"] is None or min(a["nseeds"], b["nseeds"]) < 3:
        return None
    return a["vertex"] - b["vertex"], math.hypot(a["se"], b["se"])


def row(variant, ref):
    """{predictor: (error, se, prediction, measured) or a reason}."""
    out = {}
    for name in PREDICTORS:
        arm = ARM[name]
        m = measured(arm, variant, ref)
        if m is None:
            out[name] = "no 3-seed optimum yet"
            continue
        p = per_seed_prediction(name, variant, ref, OPT[arm][ref]["vertex"])
        if isinstance(p, str):
            out[name] = p
            continue
        pm, pse = mean_se(p)
        out[name] = (m[0] - pm, math.hypot(m[1], pse), pm, m[0])
    return out


def cell(e):
    if isinstance(e, str):
        return "n/a"
    return f"{e[0]:+.2f} ± {e[1]:.2f} {'✓' if abs(e[0]) <= 0.5 else '✗'}"


def shuffled(rows, trials=20000):
    rng = random.Random(0)
    actual = sum(abs(t - p) <= 0.5 for t, p in rows)
    preds = [p for _, p in rows]
    counts = []
    for _ in range(trials):
        rng.shuffle(preds)
        counts.append(sum(abs(t - p) <= 0.5 for (t, _), p in zip(rows, preds)))
    return actual / len(rows), float(np.mean(counts)) / len(rows), float(np.mean([c >= actual for c in counts]))


def summarise(table, name):
    es = [e[name] for e in table.values() if not isinstance(e[name], str)]
    if not es:
        return f"{name:18s} no pairs"
    line = (f"{name:18s} pass {sum(abs(e[0]) <= 0.5 for e in es)}/{len(table)} ({len(table) - len(es)} undetermined); "
            f"rms error {math.sqrt(np.mean([e[0] ** 2 for e in es])):.2f}")
    if name not in ("global", "rules") and len(es) > 2:
        a, sh, p = shuffled([(e[3], e[2]) for e in es])
        line += f"; shuffled-prediction pass rate {sh:.2f} vs {a:.2f}, p = {p:.1e} (20000 shuffles)"
    return line


def predictions():
    """PREDICTIONS.md's table: predicted shift (mean ± SE over seeds) per pair and predictor, from init readings."""
    print("| pair | source c_op (global / engine) | κ alone | rules × κ | κ alone + f | rules × κ + f | rules × κ naive |")
    print("|---|---|---|---|---|---|---|")
    for variant, ref in PAIRS + CONTROLS + RETRO:
        if ref not in OPT["global"] or ref not in OPT["engine"]:
            continue
        cells = []
        for name in PREDICTORS[2:]:
            p = per_seed_prediction(name, variant, ref, OPT[ARM[name]][ref]["vertex"])
            cells.append(p if isinstance(p, str) else "{:+.2f} ± {:.2f}".format(*mean_se(p)))
        tag = " (retro, not pre-registered)" if (variant, ref) in RETRO else ""
        print(f"| {variant} vs {ref}{tag} | {OPT['global'][ref]['vertex']:.2f} / {OPT['engine'][ref]['vertex']:.2f} | "
              + " | ".join(cells) + " |")
    for variant, ref in PAIRS:
        if ref in OPT["global"] and ref in OPT["engine"]:
            continue
        print(f"\n{variant} vs {ref}: source optimum not yet measured; predicted shift at each grid c_op (log2 c):")
        print("| log2 c_op | " + " | ".join(PREDICTORS[2:]) + " |")
        print("|---" * (len(PREDICTORS) - 1) + "|")
        for h in range(-21, -10):
            cells = []
            for name in PREDICTORS[2:]:
                p = per_seed_prediction(name, variant, ref, h / 2)
                cells.append(p if isinstance(p, str) else "{:+.2f} ± {:.2f}".format(*mean_se(p)))
            print(f"| {h / 2:.1f} | " + " | ".join(cells) + " |")
    print("\nf = (K - K_GN) / K_GN at init, mean over seeds (global / engine):")
    for v in sorted({a for _, a, _ in F}):
        print(f"  {v:12s} " + " / ".join(f"{np.mean([F[arm, v, s] for s in SEEDS]):+.3f}"
                                         if all((arm, v, s) in F for s in SEEDS) else "-" for arm in ("global", "engine")))


def report():
    print("| pair | measured shift global | measured shift engine | " + " | ".join(PREDICTORS[2:]) + " (predicted) |")
    print("|---" * (3 + len(PREDICTORS) - 2) + "|")
    tables = {}
    for variant, ref in PAIRS + CONTROLS + RETRO + POSTHOC:
        tables[variant, ref] = row(variant, ref)
        r = tables[variant, ref]
        ms = [measured(arm, variant, ref) for arm in ("global", "engine")]
        f = lambda m: "n/a" if m is None else f"{m[0]:+.2f} ± {m[1]:.2f}"  # noqa: E731
        preds = ["n/a" if isinstance(r[k], str) else f"{r[k][2]:+.2f}" for k in PREDICTORS[2:]]
        print(f"| {variant} vs {ref} | {f(ms[0])} | {f(ms[1])} | " + " | ".join(preds) + " |")
    print("\n| pair | " + " | ".join(PREDICTORS) + " |")
    print("|---" * (1 + len(PREDICTORS)) + "|")
    for (variant, ref), r in tables.items():
        tag = (" (control)" if (variant, ref) in CONTROLS else " (retro)" if (variant, ref) in RETRO
               else " (post hoc control)" if (variant, ref) in POSTHOC else "")
        print(f"| {variant}{tag} | " + " | ".join(cell(r[k]) for k in PREDICTORS) + " |")
    test = {p: e for p, e in tables.items() if p in PAIRS}
    print("\nTest pairs (9):")
    for k in PREDICTORS:
        print(summarise(test, k))
    print("Axis pairs (depth, batch, duration):")
    for k in PREDICTORS[:4]:
        print(summarise({p: test[p] for p in PAIRS[:3]}, k))
    for (variant, _), r in tables.items():
        for k, e in r.items():
            if isinstance(e, str):
                print(f"undetermined: {variant} / {k}: {e}")


if __name__ == "__main__":
    predictions() if "--predictions" in sys.argv else report()

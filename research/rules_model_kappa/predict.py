"""Predictors x variants: the error (octaves) of each predictor's base-lr shift against the measured optimum.

Each predictor is an lr rule; its error is the shift of the optimal base constant, variant - reference, in its own
parameterization (0 = the reference's constant transfers). Measured optima: `absolute_lr_adam/analyze.summary` on
results/true.jsonl (global-lr arm) and results/ER.jsonl (engine arm). kappa: results/kappa.jsonl (`kappa.py`).

  global     one lr for every group, unchanged:            error = shift_true
  rules      engine rules x one base, unchanged:           error = shift_ER
  kappa      one lr x 1/kappa_model (global arm's kappa):  error = shift_true + log2(kappa_V / kappa_ref)
  rules*kappa  engine rules x c/kappa_model (engine arm's): error = shift_ER + log2(kappa_V / kappa_ref)

kappa is read at the reference arm's operating base (its measured optimum; finite step). +-: root-sum-square of the
optimum SEs and the kappa ratio's per-seed SE. Pass: |error| <= 1/2.
Summary lines exclude the negative controls (CONTROLS).
Usage: python predict.py [--loss] [--limit]  (--loss: the loss-rate kappa; --limit: kappa at c = 2^-24)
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

PAIRS = [("dense_w32", "dense"), ("dense_out8", "dense"), ("dense_res4", "dense"), ("dense_ffn4", "dense"),
         ("dense_noqk", "dense"), ("gdn_w32", "gdn"), ("gdn_res4", "gdn"), ("gdn_bias2", "gdn"), ("gdn_bias8", "gdn"),
         ("gdn", "dense"), ("kda", "dense"), ("kda", "gdn")]
CONTROLS = [("dense_pad8", "dense"), ("dense_pad64", "dense")]
OPT = {"global": summary("true"), "engine": summary("ER")}
FIELD = "kappa_loss" if "--loss" in sys.argv else "kappa"


def load_kappa():
    """{(arm, variant, seed): {log2c: kappa}}"""
    out = collections.defaultdict(dict)
    for line in open(os.path.join(SRC, "results", "kappa.jsonl")):
        r = json.loads(line)
        out[r["arm"], r["arch"], r["seed"]][r["log2c"]] = r[FIELD]
    return out


KAPPA = load_kappa()


def kappa_at(arm, variant, seed, log2c):
    """kappa at base 2^log2c, log-linear between grid points; the grid's finest point with --limit."""
    k = KAPPA[arm, variant, seed]
    if "--limit" in sys.argv:
        return k[min(k)]
    xs = sorted(k)
    i = next(i for i, x in enumerate(xs) if x >= log2c)
    x0, x1 = xs[i - 1], xs[i]
    t = (log2c - x0) / (x1 - x0)
    return 2 ** ((1 - t) * math.log2(k[x0]) + t * math.log2(k[x1]))


def kappa_shift(arm, variant, ref):
    """(mean, SE) over seeds of -log2(kappa_V / kappa_ref) at the reference's operating base."""
    c = OPT[arm][ref]["vertex"]
    seeds = sorted(s for a, v, s in KAPPA if a == arm and v == variant and (arm, ref, s) in KAPPA)
    if len(seeds) < 2:
        raise ValueError(f"{arm}: kappa for {variant} / {ref} on fewer than 2 seeds")
    x = [-math.log2(kappa_at(arm, variant, s, c) / kappa_at(arm, ref, s, c)) for s in seeds]
    return float(np.mean(x)), float(np.std(x, ddof=1) / math.sqrt(len(x))), len(x)


def measured_shift(arm, variant, ref):
    a, b = OPT[arm].get(variant), OPT[arm].get(ref)
    if a is None or b is None:
        raise KeyError(f"no sweep optimum for {variant} or {ref} in the {arm} arm")
    if a["se"] is None or b["se"] is None:
        raise ValueError(f"{variant}/{ref}: single-seed optimum, no SE")
    return a["vertex"] - b["vertex"], math.hypot(a["se"], b["se"]), min(a["nseeds"], b["nseeds"])


def errors(variant, ref):
    """{predictor: (error, se, prediction, measured shift)} for one pair."""
    out = {}
    for name, arm, use_kappa in (("global", "global", False), ("rules", "engine", False),
                                 ("kappa", "global", True), ("rules*kappa", "engine", True)):
        m = measured_shift(arm, variant, ref)
        pred, pse = kappa_shift(arm, variant, ref)[:2] if use_kappa else (0.0, 0.0)
        out[name] = (m[0] - pred, math.hypot(m[1], pse), pred, m[0])
    return out


def cell(e):
    err, se, pred, true = e
    return f"{err:+.2f} ± {se:.2f} {'✓' if abs(err) <= 0.5 else '✗'}"


def permutation_control(rows, trials=20000):
    """rows: [(measured shift, prediction)]. Pass rate when the predictions are shuffled across pairs (the right
    marginal, no information) and the share of shuffles passing at least as many pairs as the real assignment."""
    rng = random.Random(0)
    actual = sum(abs(t - p) <= 0.5 for t, p in rows)
    preds = [p for _, p in rows]
    counts = []
    for _ in range(trials):
        rng.shuffle(preds)
        counts.append(sum(abs(t - p) <= 0.5 for (t, _), p in zip(rows, preds)))
    return actual / len(rows), float(np.mean(counts)) / len(rows), float(np.mean([c >= actual for c in counts]))


def summarise(table, name):
    big = [e for e in table.values() if e[name] and abs(e[name][3]) > 0.5]
    es = [e[name][0] for e in table.values() if e[name]]
    line = (f"{name:12s} pass {sum(abs(x) <= 0.5 for x in es)}/{len(es)}, on shifts > 1/2 octave "
            f"{sum(abs(e[name][0]) <= 0.5 for e in big)}/{len(big)}; rms error {math.sqrt(np.mean(np.square(es))):.2f}")
    if name in ("kappa", "rules*kappa"):
        a, sh, p = permutation_control([(e[name][3], e[name][2]) for e in table.values() if e[name]])
        line += f"; shuffled-prediction pass rate {sh:.2f} vs {a:.2f}, p = {p:.1e} (20000 shuffles)"
    return line


if __name__ == "__main__":
    print(f"kappa field: {FIELD}{' (limit c = 2^-24)' if '--limit' in sys.argv else ' (at the reference optimum)'}")
    print("\n| variant | ref | true shift (global) | ER shift | κ pred (global) | κ pred (engine) |")
    print("|---|---|---|---|---|---|")
    table = {}
    for v, ref in PAIRS + CONTROLS:
        table[v, ref] = errors(v, ref)
        t = measured_shift("global", v, ref)
        r = measured_shift("engine", v, ref)
        kg = kappa_shift("global", v, ref)
        ke = kappa_shift("engine", v, ref)
        f = lambda m: f"{m[0]:+.2f} ± {m[1]:.2f} ({m[2]})"
        print(f"| {v} | {ref} | {f(t)} | {f(r)} | {f(kg)} | {f(ke)} |")
    print("\n| variant | ref | one global lr | engine rules | κ_model alone | rules × κ_model |")
    print("|---|---|---|---|---|---|")
    for (v, ref), e in table.items():
        print(f"| {v} | {ref} | " + " | ".join(cell(e[k]) for k in ("global", "rules", "kappa", "rules*kappa")) + " |")
    for k in ("global", "rules", "kappa", "rules*kappa"):
        print(summarise({p: e for p, e in table.items() if p not in CONTROLS}, k))

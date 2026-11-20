"""Optima, shifts and verdicts (PREREG.md §4-§6).

Optimum: the parabola vertex (log2 c) through the best seed-mean half-octave point and its two neighbours; per-seed
vertices on the same grid give the SE (`absolute_lr_adam/analyze.py`'s estimator, re-implemented on this file's
results). Usage: python analyze.py            (prints the tables)
             python analyze.py --edges    (variants needing a grid extension, §3)
             python analyze.py --mup-reference   (writes results/mup_reference.json from the prior ER sweeps)"""
import collections
import itertools
import json
import math
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results", "U.jsonl")
MUP = os.path.join(HERE, "results", "mup_reference.json")
REFERENCE = "dense"
SEEDS = (1, 2, 3)
NULL_SEEDS = (1, 2, 3, 4, 5, 6)
T_CRIT = 2.776                       # two-sided 95% t, 4 df (two 3-seed SEs)
PRACTICAL = 0.5                      # octave: the series' earlier criterion, reported alongside
VARIANTS = ("dense_out8", "dense_res4", "dense_ffn4", "dense_noqk", "dense_tied", "dense_b64", "dense_s1600")
PLANT = ("dense_plant", -1.25)
AXIS = {"dense_b64", "dense_s1600"}  # read under the asserted gamma_D = -1/2


def load(path=RESULTS):
    d = collections.defaultdict(lambda: collections.defaultdict(dict))
    for line in open(path):
        r = json.loads(line)
        if "error" in r:
            raise RuntimeError(f"crashed run: {r}")
        ok = math.isfinite(r["val"]) and not r.get("diverged")
        d[r["arch"]][round(2 * math.log2(r["lr"]))][r["seed"]] = r["val"] if ok else float("inf")
    return d


def vertex(curve, centre):
    """Parabola vertex (log2 c) through centre-1, centre, centre+1 (half-octave units) of {h: value}; None at a grid
    edge or a non-convex triple (the edge rule, PREREG §3, extends the grid instead)."""
    nb = [curve.get(h, float("inf")) for h in (centre - 1, centre, centre + 1)]
    den = nb[0] - 2 * nb[1] + nb[2]
    if not all(math.isfinite(y) for y in nb) or den <= 0:
        return None
    return (centre + 0.5 * (nb[0] - nb[2]) / den) / 2


def optimum(curve, seeds):
    """{vertex, se, per_seed, best, curve} on the half-octave points every seed in ``seeds`` ran."""
    hs = sorted(h for h in curve if all(s in curve[h] for s in seeds))
    means = {h: float(np.mean([curve[h][s] for s in seeds])) for h in hs}
    best = min(hs, key=means.get)
    per_seed = []
    for s in seeds:
        c = {h: curve[h][s] for h in hs}
        per_seed.append(vertex(c, min(c, key=c.get)))
    v = vertex(means, best)
    if v is None or None in per_seed:
        return dict(vertex=None, edge=True, best=best / 2, per_seed=per_seed)
    return dict(vertex=v, se=float(np.std(per_seed, ddof=1) / math.sqrt(len(seeds))), per_seed=per_seed,
                best=best / 2, curve={h / 2: round(means[h], 4) for h in hs})


def edges(data):
    """Variants whose seed-mean or any seed's best point is a grid end or a non-convex vertex: (variant, side)."""
    out = []
    for v, curve in data.items():
        seeds = NULL_SEEDS if v == REFERENCE and all(5 in c for c in curve.values()) else SEEDS
        hs = sorted(h for h in curve if all(s in curve[h] for s in seeds))
        bests = [min(hs, key=lambda h: np.mean([curve[h][s] for s in seeds]))]
        bests += [min(hs, key=lambda h: curve[h][s]) for s in seeds]
        for side, end in (("low", hs[0]), ("high", hs[-1])):
            if end in bests:
                out.append((v, side, end / 2))
    return out


def shift(a, b):
    return a["vertex"] - b["vertex"], math.hypot(a["se"], b["se"])


def null_calibration(curve):
    """z of every 3-vs-3 split of the reference's six seeds (true shift 0) and the inflation k = max(1, rms z)."""
    zs = []
    for half in itertools.combinations(NULL_SEEDS, 3):
        if 1 not in half:           # each split once
            continue
        rest = tuple(s for s in NULL_SEEDS if s not in half)
        a, b = optimum(curve, half), optimum(curve, rest)
        if a["vertex"] is None or b["vertex"] is None:
            zs.append(None)
            continue
        d, se = shift(a, b)
        zs.append(d / se)
    finite = [z for z in zs if z is not None]
    return zs, max(1.0, math.sqrt(np.mean(np.square(finite)))) if finite else None


def verdict(delta, se, prediction, k):
    """'pass' when |delta - prediction| <= T_CRIT k se; with the error in SE units."""
    z = (delta - prediction) / (k * se)
    return ("pass" if abs(z) <= T_CRIT else "FAIL"), z


def classify(unit_pass, alt_rejected):
    if unit_pass and alt_rejected:
        return "ABSORBED"
    if not unit_pass and not alt_rejected:
        return "NOT ABSORBED"
    if not unit_pass:
        return "PARTIAL"
    return "UNINFORMATIVE"


def mup_reference():
    """The prior muP-arm (ER) optima: `absolute_lr_adam/analyze.summary` (ER_ANALYZE) over both earlier
    result dirs (ER_DIRS)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("prior", os.environ["ER_ANALYZE"])
    prior = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prior)
    dirs = os.environ["ER_DIRS"].split(os.pathsep)
    s = prior.summary("ER", dirs)
    ref = s[REFERENCE]
    out = {v: {"shift": s[v]["vertex"] - ref["vertex"], "se": math.hypot(s[v]["se"], ref["se"]),
               "vertex": s[v]["vertex"], "nseeds": s[v]["nseeds"]} for v in VARIANTS}
    out[REFERENCE] = {"vertex": ref["vertex"], "se": ref["se"], "nseeds": ref["nseeds"]}
    out["provenance"] = {"ER_ANALYZE": os.environ["ER_ANALYZE"], "ER_DIRS": dirs,
                         "commit": subprocess.run(["git", "-C", os.path.dirname(os.environ["ER_ANALYZE"]), "rev-parse",
                                                   "HEAD"], capture_output=True, text=True).stdout.strip()}
    with open(MUP, "w") as f:
        json.dump(out, f, indent=1)
    return out


def report():
    data = load()
    mup = json.load(open(MUP))
    zs, k = null_calibration(data[REFERENCE])
    ref = optimum(data[REFERENCE], SEEDS)
    print(f"reference {REFERENCE} (seeds 1-3): vertex {ref['vertex']:+.2f} ± {ref['se']:.2f}, per seed "
          + " ".join(f"{x:+.2f}" for x in ref["per_seed"]))
    print("null splits z: " + " ".join("edge" if z is None else f"{z:+.2f}" for z in zs) + f"; k = {k:.2f}")
    rep = optimum(data[REFERENCE], (4, 5, 6))
    d, se = shift(rep, ref)
    print(f"null replicate (seeds 4-6 vs 1-3): {d:+.2f} ± {se:.2f}, z = {d / se:+.2f}")
    p = optimum(data[PLANT[0]], SEEDS)
    d, se = shift(p, ref)
    ok, z = verdict(d, se, PLANT[1], k)
    fire, z0 = verdict(d, se, 0.0, k)
    print(f"planted {PLANT[0]}: measured {d:+.2f} ± {se:.2f}; vs truth {PLANT[1]:+.2f}: {ok} (z {z:+.2f}); "
          f"vs 0: {fire} (z {z0:+.2f}); control {'valid' if ok == 'pass' and fire == 'FAIL' else 'INVALID'}")
    print()
    print("| variant | unit gauge: predicted | measured shift ± SE | z | verdict (±½) | muP null: predicted | "
          "muP measured ± SE | unit vs muP-carryover z | class |")
    print("|---|---|---|---|---|---|---|---|---|")
    for v in VARIANTS:
        o = optimum(data[v], SEEDS)
        if o["vertex"] is None:
            print(f"| {v} | 0 | at a grid edge {o} | | | | | | |")
            continue
        d, se = shift(o, ref)
        ok, z = verdict(d, se, 0.0, k)
        m = mup[v]
        alt, za = verdict(d, math.hypot(se, m["se"]), m["shift"], k)
        practical = "✓" if abs(d) <= PRACTICAL else "✗"
        print(f"| {v} | 0 | {d:+.2f} ± {se:.2f} | {z:+.2f} | {ok} ({practical}) | 0 | {m['shift']:+.2f} ± {m['se']:.2f} "
              f"| {za:+.2f} | {classify(ok == 'pass', alt == 'FAIL')} |")
    print()
    for v in sorted(AXIS):
        o = optimum(data[v], SEEDS)
        if o["vertex"] is not None:
            d, se = shift(o, ref)
            print(f"{v}: implied gamma_D = -1/2 + shift/2 = {-0.5 + d / 2:+.2f} ± {se / 2:.2f}")
    print()
    for v in (REFERENCE, *VARIANTS, PLANT[0]):
        o = optimum(data[v], NULL_SEEDS if v == REFERENCE else SEEDS)
        ps = " ".join("edge" if x is None else f"{x:+.2f}" for x in o["per_seed"])
        print(f"{v:12s} vertex {o['vertex'] if o['vertex'] is None else round(o['vertex'], 2)} best {o['best']:+.1f} "
              f"[{ps}] curve {o.get('curve')}")


if __name__ == "__main__":
    if "--edges" in sys.argv:
        print(edges(load()))
    elif "--mup-reference" in sys.argv:
        print(json.dumps(mup_reference(), indent=1))
    else:
        report()

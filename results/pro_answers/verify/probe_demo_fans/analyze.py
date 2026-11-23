"""Tables of the demo-shape probe: read x update -> P_eff, fans, side of width, over seeds.

usage: analyze.py OUT_DIR > tables.md
Fans per matrix and seed: h_in = pi P_eff_in / 2 - 1 (P300, the step's own batch); h1 (T2 step-1 fresh form) and
h_acc (T2.2 at the run's T_eff) on the measured rho^2, P_x, P_Gbar, evaluated at P_Gbar's 2-SE band (jackknife over
four independent half batches). Side against the model width d: "past" when every seed's largest fan (band top) is
below d; "before" when every seed's smallest fan (band bottom) is above d; else "undetermined".
"""
import json, math, re, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
sys.path.insert(0, str(Path(__file__).parent))
from experiments.release.train import _schedule
from stats import h1, h_acc


def t_eff(steps=512, halflife=32):
    """The answer's analyzeA.t_eff: schedule x EMA effective step count of the full demo run."""
    beta = 2 ** (-1 / halflife)
    w = np.array([_schedule(t - 1, steps, 0.02, 0.1) * (1 - beta ** (steps - t + 1)) for t in range(1, steps + 1)])
    return w.sum() ** 2 / (w ** 2).sum()


TE = t_eff()


def label(name):
    if name == "out":
        return "head"
    b, kind = re.match(r"blocks\.(\d+)\.\w+\.(\w+)", name).groups()
    return f"b{b}.{kind}"


def fans(r):
    """(lowest, highest) fan of one matrix at one probe over P_Gbar's band; None where a statistic is undefined."""
    lo, hi = [r["h_in"]], [r["h_in"]]
    rho, px = r["rho2"], r["P_x"]
    if not (rho > 0 and math.isfinite(px)):
        return min(lo), math.inf
    for pg, bucket in ((r["P_G_lo"], lo), (r["P_G_hi"], hi)):
        if math.isfinite(pg) and pg > 0:
            bucket += [h1(rho, pg, px), h_acc(TE, rho, pg, px)]
        else:
            bucket.append(math.inf)
    return min(lo), max(hi)


def side(intervals, d):
    if all(h < d for _, h in intervals):
        return "past"
    if all(l > d for l, _ in intervals):
        return "before"
    return "undet"


def fmt(v):
    return "inf" if not math.isfinite(v) else f"{v:.3g}"


def summary(runs):
    """read x full-probe update -> median P_eff_in, fan band over seeds (min lo, max hi), side of the width."""
    print("## Summary: P_eff_in (median over seeds) / fan [lowest, highest over seeds and P_Gbar band] / side\n")
    for (kind, w), seeds in sorted(runs.items(), key=lambda kv: (kv[0][0] == "u", kv[0][1])):
        any_run = next(iter(seeds.values()))
        names = list(next(iter(any_run["inbatch"].values())))
        ts = sorted({int(t) for r in seeds.values() for t in r["full"]})
        print(f"### {'uniform-id control, ' if kind == 'u' else ''}width {w}, seeds {sorted(seeds)}\n")
        print("| read | " + " | ".join(f"t={t}" for t in ts) + " |\n" + "|---" * (len(ts) + 1) + "|")
        for n in names:
            cells = []
            for t in ts:
                xs = [r["full"][str(t)][n] for r in seeds.values() if str(t) in r["full"]]
                ints = [fans(x) for x in xs]
                pe = np.median([x["P_eff_in_row"] for x in xs])
                cells.append(f"{fmt(pe)} / [{fmt(min(l for l, _ in ints))}, {fmt(max(h for _, h in ints))}] / "
                             f"{side(ints, w)} ({len(xs)})")
            print(f"| {label(n)} | " + " | ".join(cells) + " |")
        print()


def main(out_dir):
    runs = defaultdict(dict)
    for f in sorted(Path(out_dir).glob("[wu]*_s*.json")):
        kind, w, s = re.match(r"([wu])(\d+)_s(\d+)", f.stem).groups()
        runs[(kind, int(w))][int(s)] = json.loads(f.read_text())
    print(f"T_eff (512-step schedule x EMA half-life 32) = {TE:.1f}\n")
    summary(runs)
    for (kind, w), seeds in sorted(runs.items(), key=lambda kv: (kv[0][0] == "u", kv[0][1])):
        any_run = next(iter(seeds.values()))
        names = list(next(iter(any_run["inbatch"].values())))
        print(f"## {'uniform-id control, ' if kind == 'u' else ''}width {w}, seeds {sorted(seeds)}\n")
        print("Training loss by update (mean over seeds): " + ", ".join(
            f"{t}: {np.mean([r['loss'][t] for r in seeds.values() if t in r['loss']]):.3f}"
            for t in any_run["loss"] if int(t) % 4 == 0 or int(t) < 4) + "\n")
        print("### In-batch P_eff (P300, row mean, the step's own 256 x 1024 batch): median over seeds [min-max]\n")
        ts = sorted({int(t) for r in seeds.values() for t in r["inbatch"]})
        show = [t for t in ts if t in (0, 1, 2, 3, 4, 6, 8, 12, 16, 20, 24, 28, 31, 32)]
        print("| read | " + " | ".join(f"t={t}" for t in show) + " |\n" + "|---" * (len(show) + 1) + "|")
        for n in names:
            cells = []
            for t in show:
                v = [r["inbatch"][str(t)][n]["P_eff_in_row"] for r in seeds.values() if str(t) in r["inbatch"]]
                cells.append(f"{fmt(np.median(v))} [{fmt(min(v))}-{fmt(max(v))}]" if v else "")
            print(f"| {label(n)} | " + " | ".join(cells) + " |")
        full_ts = sorted({int(t) for r in seeds.values() for t in r["full"]})
        print(f"\n### Full probes: P_eff_in / rho^2 / P_x / P_Gbar [2-SE band] / eig_top1 / fan band / side vs d = {w}\n")
        for t in full_ts:
            print(f"\n#### t = {t}\n")
            print("| read | seed | P_eff_in | rho^2 (SE) | P_x | P_x unweighted | P_Gbar [band] | eig top1 | fan [lo, hi] |")
            print("|---|---|---|---|---|---|---|---|---|")
            for n in names:
                ints = []
                for s, r in sorted(seeds.items()):
                    if str(t) not in r["full"]:
                        continue
                    x = r["full"][str(t)][n]
                    lo, hi = fans(x)
                    ints.append((lo, hi))
                    print(f"| {label(n)} | {s} | {fmt(x['P_eff_in_row'])} | {fmt(x['rho2'])} ({fmt(x['rho2_se'])}) | "
                          f"{fmt(x['P_x'])} | {fmt(x['P_x_unweighted'])} | {fmt(x['P_G'])} [{fmt(x['P_G_lo'])}, "
                          f"{fmt(x['P_G_hi'])}] | {x['eig_top1']:.3f} | [{fmt(lo)}, {fmt(hi)}] |")
                print(f"| **{label(n)}** | all | | | | | | | **{side(ints, w)}** |")
        print()


if __name__ == "__main__":
    main(sys.argv[1])

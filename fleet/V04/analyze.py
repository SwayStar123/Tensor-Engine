"""F200-V04 verdicts from out/*.json against PREREG.md's frozen criteria; prints a markdown report."""
import glob
import json
import os
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WIDTHS = [64, 128, 256, 512, 1024]
K = 4


def load():
    """(arch, task, eta, lazy) -> n -> field -> seeds x times array, plus the time grid."""
    cells = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    times = None
    for path in sorted(glob.glob(os.path.join(HERE, "out", "*.json"))):
        with open(path) as handle:
            data = json.load(handle)
        times = [row["t"] for row in data["rows"]]
        key = (data["arch"], data["task"], data["eta"], data["lazy"])
        for field in ("loss", "share", "raw", "mid", "readout"):
            cells[key][data["n"]][field].append([row[field] for row in data["rows"]])
    return cells, times


def mean(cell, n, field):
    return np.mean(np.array(cell[n][field]), axis=0)


def seeds(cell, n):
    return len(cell[n]["loss"]) if n in cell else 0


def fit(xs, ys):
    design = np.stack([np.ones(len(xs)), xs], axis=1)
    return np.linalg.lstsq(design, ys, rcond=None)[0]


def prediction1(cell, times, read):
    inv = np.array([1 / mean(cell, n, read) for n in WIDTHS])            # widths x times
    ns = np.array(WIDTHS, float)
    errors = {"1/n": [], "n^-1/2": []}
    for power, name in ((-1.0, "1/n"), (-0.5, "n^-1/2")):
        for j in range(len(times)):
            c, a = fit(ns[:3] ** power, inv[:3, j])
            errors[name].append(np.abs(c + a * ns[3:] ** power - inv[3:, j]) / inv[3:, j])
    main = np.array(errors["1/n"])
    rival = np.array(errors["n^-1/2"])
    raw_spread = (inv.max(0) - inv.min(0)) / inv.mean(0)
    full = np.array([fit(1 / ns, inv[:, j]) for j in range(len(times))])   # times x (c, a)
    corrected = inv - full[:, 1][None, :] / ns[:, None]
    corr_spread = (corrected.max(0) - corrected.min(0)) / corrected.mean(0)
    informative = raw_spread >= 0.10
    passed = np.median(main.max(1)) <= 0.10 and main.max() <= 0.25 and (main ** 2).sum() < (rival ** 2).sum()
    verdict = ("PASS" if passed else "FAIL") if informative.sum() > len(times) / 2 else "INCONCLUSIVE(form)" if passed else "FAIL"
    return {"verdict": verdict, "median_err": float(np.median(main.max(1))), "max_err": float(main.max()),
            "sse_1/n": float((main ** 2).sum()), "sse_n^-1/2": float((rival ** 2).sum()),
            "informative_t": int(informative.sum()), "c": full[:, 0], "a": full[:, 1],
            "raw_spread": raw_spread, "corr_spread": corr_spread}


def prediction2(cell, times, read):
    i1000, i2000 = times.index(1000), times.index(2000)
    p = {n: mean(cell, n, read) for n in WIDTHS}
    loss_ratio = max(mean(cell, n, "loss")[i2000] / mean(cell, n, "loss")[0] for n in WIDTHS)
    wide = [p[n][i2000] for n in WIDTHS if n >= 256]
    checks = {
        "a_fall": all(p[n][i2000] <= 0.5 * p[n][0] for n in WIDTHS),
        "b_width_free": max(wide) / min(wide) <= 1.25,
        "c_order_k": all(K / 3 <= v <= 3 * K for v in wide),
        "d_plateau": all(abs(p[n][i2000] - p[n][i1000]) <= 0.15 * p[n][i2000] for n in WIDTHS),
    }
    return checks, loss_ratio, p


def prediction3(cells, times, arch):
    idx = [times.index(t) for t in (1000, 1414, 2000)]
    etas = (0.01, 0.03, 0.1)
    out = {}
    for n in WIDTHS:
        if not all(seeds(cells.get((arch, "fast", eta, False), {}), n) for eta in etas):
            continue
        share = {eta: mean(cells[(arch, "fast", eta, False)], n, "share") for eta in etas}
        floors = [share[eta][idx].mean() for eta in etas]
        ratios = [share[eta][idx[2]] / share[eta][idx[0]] for eta in etas]
        positive = all(f > 0 for f in floors)
        slope = float(np.polyfit(np.log(etas), np.log(floors), 1)[0]) if positive else float("nan")
        is_floor = all(0.5 <= r <= 2 for r in ratios)
        out[n] = {"floors": floors, "ratios": ratios, "slope": slope,
                  "verdict": "PASS" if is_floor and 0.7 <= slope <= 1.3 else "FAIL"}
    return out


def row(values, fmt="{:.3g}"):
    return " | ".join(fmt.format(v) for v in values)


def main():
    cells, times = load()
    print("times:", times)
    print("\n## Seeds per cell (missing runs are not imputed)\n")
    for key in sorted(cells):
        print(f"- {key}: " + ", ".join(f"n={n}:{seeds(cells[key], n)}" for n in sorted(cells[key])))
    for arch in ("mlp", "tf"):
        for task in ("fast", "slow"):
            cell = cells.get((arch, task, 0.03, False))
            if cell is None or any(seeds(cell, n) == 0 for n in WIDTHS):
                print(f"\n## {arch}/{task}: incomplete, no verdict")
                continue
            print(f"\n## {arch}/{task} (eta 0.03)\n")
            print("loss(t) by width:")
            for n in WIDTHS:
                print(f"  n={n}: {row(mean(cell, n, 'loss'))}")
            for read in ("readout", "mid"):
                tag = "primary" if read == "readout" else "secondary"
                print(f"\n### read = {read} ({tag})\nP_eff(t) by width:")
                for n in WIDTHS:
                    print(f"  n={n}: {row(mean(cell, n, read))}")
                p1 = prediction1(cell, times, read)
                print(f"P1 {p1['verdict']}: held-out median err {p1['median_err']:.3f}, max {p1['max_err']:.3f}; "
                      f"SSE 1/n {p1['sse_1/n']:.4g} vs n^-1/2 {p1['sse_n^-1/2']:.4g}; informative t: {p1['informative_t']}/{len(times)}")
                print(f"  c(t): {row(p1['c'])}\n  a(t): {row(p1['a'])}")
                print(f"  raw spread: {row(p1['raw_spread'])}\n  corrected spread: {row(p1['corr_spread'])}")
                checks, loss_ratio, _ = prediction2(cell, times, read)
                reached = task == "fast" or loss_ratio <= 0.5
                verdict = ("PASS" if all(checks.values()) else "FAIL") if reached else "NOT REACHED"
                print(f"P2 {verdict}: {checks}; worst loss(2000)/loss(0) = {loss_ratio:.3f}")
            print(f"\nraw-input read (control R): min {min(mean(cell, n, 'raw').min() for n in WIDTHS):.6g}, "
                  f"max {max(mean(cell, n, 'raw').max() for n in WIDTHS):.6g} over n and t (seed means)")
            print("signal share(t) by width:")
            for n in WIDTHS:
                print(f"  n={n}: {row(mean(cell, n, 'share'))}")
    print("\n## Prediction 3 (fast tasks; etas 0.01, 0.03, 0.1)\n")
    for arch in ("mlp", "tf"):
        for n, res in prediction3(cells, times, arch).items():
            print(f"- {arch} n={n}: {res['verdict']}; floors {row(res['floors'])}; s(2000)/s(1000) {row(res['ratios'])}; "
                  f"slope {res['slope']:.3f}")
    print("\n## Control L (lazy NTK MLP)\n")
    for task in ("fast", "slow"):
        cell = cells.get(("mlp", task, 0.03, True))
        if cell is None or any(seeds(cell, n) == 0 for n in WIDTHS):
            print(f"- {task}: incomplete")
            continue
        p = {n: mean(cell, n, "readout") for n in WIDTHS}
        drift = max(np.abs(p[n] / p[n][0] - 1).max() for n in WIDTHS if n >= 256)
        rising = all(p[a][0] < p[b][0] for a, b in zip(WIDTHS, WIDTHS[1:]))
        ratio = p[1024][-1] / mean(cell, 1024, "raw")[-1]
        ok = drift <= 0.1 and rising and 0.5 <= ratio <= 1.5
        print(f"- {task}: {'PASS' if ok else 'FAIL'}; max |P_eff(t)/P_eff(0)-1| at n>=256 = {drift:.3f}; rising in n: {rising}; "
              f"P_eff(1024,2000)/raw = {ratio:.3f}; P_eff(n,0) = {row([p[n][0] for n in WIDTHS])}; "
              f"P_eff(n,2000) = {row([p[n][-1] for n in WIDTHS])}; loss(2000)/loss(0) at 1024 = "
              f"{mean(cell, 1024, 'loss')[-1] / mean(cell, 1024, 'loss')[0]:.3f}")


if __name__ == "__main__":
    main()

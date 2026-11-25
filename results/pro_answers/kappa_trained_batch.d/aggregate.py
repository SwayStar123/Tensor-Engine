"""E[a], E[b], kappa per role over batches, stratified by the held token's id count among the step ids with the exact
weights of `strata.py`, each stratum's contribution, batch-jackknife standard errors, and the batches an empirical
Bernstein radius (Maurer-Pontil, two-sided, a-priori range) needs.

    python aggregate.py runs/b256_s64 [more run dirs]   -> printed table, <first dir>/aggregate.json
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

from strata import BINS

HERE = Path(__file__).parent
KEYS = ("a_out", "b_out", "a_norm", "b_norm")


def load(dirs):
    out = []
    for d in dirs:
        for f in sorted(Path(d).glob("batch_*.npz")):
            z = dict(np.load(f))
            z["b_norm"] = z["b_norm_coh"] + z["b_perp"]
            out.append(z)
    return out


def stratified(batches, weights):
    """Per key: (sum_j P_j mean_j, per-stratum means, contributions); strata with no tokens contribute 0 (listed)."""
    strata = [np.searchsorted(BINS, z["count"], side="right") - 1 for z in batches]
    res = {}
    for key in KEYS:
        means, contrib = [], []
        for j, w in enumerate(weights):
            vals = np.concatenate([z[key][s == j] for z, s in zip(batches, strata)])
            m = float(vals.mean()) if len(vals) else float("nan")
            means.append(m)
            contrib.append(w * m if len(vals) else 0.0)
        res[key] = (float(np.nansum(contrib)), means, contrib)
    res["tokens"] = [int(sum((s == j).sum() for s in strata)) for j in range(len(weights))]
    return res


def jackknife(batches, f):
    n = len(batches)
    full = f(batches)
    loo = np.array([f(batches[:i] + batches[i + 1:]) for i in range(n)])
    return full, math.sqrt((n - 1) / n * ((loo - loo.mean(0)) ** 2).sum(0)) if n > 1 else float("nan")


def bernstein_batches(var: float, rng: float, radius: float, delta: float = 0.01) -> int:
    """Least n with sqrt(2 var ln(4/d) / n) + 7 rng ln(4/d) / (3 (n - 1)) <= radius (rng: the a-priori range width)."""
    n = 2
    while math.sqrt(2 * var * math.log(4 / delta) / n) + 7 * rng * math.log(4 / delta) / (3 * (n - 1)) > radius:
        n = int(n * 1.05) + 1
    return n


def ranges(n_step: int = 8192) -> dict:
    """A-priori range widths of a batch's mean (`kappa_trained_batch.md` §4): |X_ac| <= 2 sqrt(2/pi) Lam (out),
    <= eta (2/pi)(1 + (K - N)^-1/2) (norm); sum over C of |pi_c - 1/K| at most its N largest terms."""
    counts = np.load(HERE / "data" / "counts.npy").astype(float)
    pi = counts / counts.sum()
    k = len(pi)
    top = np.sort(np.abs(pi - 1 / k))[::-1][:n_step].sum()
    base = json.loads((HERE / "base_50304.json").read_text())
    sw, lam = base["base"]["out.weight"], base["weight_decay"]
    eta, vn, big = 256 * sw, 256 * sw * sw, 256.0
    xn = eta * 2 / math.pi * (1 + (k - n_step) ** -0.5)
    return {"a_out": 2 * 2 * math.sqrt(2 / math.pi) * big * top, "b_out": 8 / math.pi * big ** 2 * n_step / k,
            "a_norm": 2 * xn * top, "b_norm": vn * (1 + lam) ** 2 + n_step * xn ** 2 / k}


def main():
    dirs = sys.argv[1:]
    batches = load(dirs)
    n_step = 8192
    weights = json.loads((HERE / "strata.json").read_text())[str(n_step)]["P"]
    res = stratified(batches, weights)
    per_batch = {k: np.array([z[k].mean() for z in batches]) for k in KEYS}
    report = {"batches": len(batches), "held_tokens": int(sum(len(z["a_out"]) for z in batches)),
              "stratum_tokens": res["tokens"], "weights": weights}
    print(f"{len(batches)} batches, {report['held_tokens']} held tokens")
    for key in KEYS:
        plain, se = jackknife(batches, lambda bs: np.mean([z[key].mean() for z in bs]))
        strat, sse = jackknife(batches, lambda bs: stratified(bs, weights)[key][0])
        report[key] = {"plain": plain, "plain_se": se, "stratified": strat, "stratified_se": sse,
                       "stratum_means": res[key][1], "contributions": res[key][2],
                       "batch_sd": float(per_batch[key].std(ddof=1)) if len(batches) > 1 else None}
        print(f"{key}: plain {plain:.6g} ± {se:.2g}   stratified {strat:.6g} ± {sse:.2g}")
    for role in ("out", "norm"):
        kap, se = jackknife(batches, lambda bs: np.mean([z[f"b_{role}"].mean() for z in bs])
                            / np.mean([z[f"a_{role}"].mean() for z in bs]))
        ks, sse = jackknife(batches, lambda bs: stratified(bs, weights)[f"b_{role}"][0]
                            / stratified(bs, weights)[f"a_{role}"][0])
        report[f"kappa_{role}"] = {"plain": kap, "plain_se": se, "stratified": ks, "stratified_se": sse}
        print(f"kappa_{role}: plain {kap:.6g} ± {se:.2g}   stratified {ks:.6g} ± {sse:.2g}")
    print("stratum [lo,hi)  P_j  tokens  " + "  ".join(f"{k}: mean / contribution" for k in KEYS))
    for j, (lo, hi) in enumerate(zip(BINS[:-1], BINS[1:])):
        print(f"[{lo},{hi}) {weights[j]:.5f} {res['tokens'][j]:6d}  " + "  ".join(
            f"{res[k][1][j]:.4g} / {res[k][2][j]:.4g}" for k in KEYS))
    report["bernstein"] = {}
    for key, rng in ranges().items():
        mean, var = per_batch[key].mean(), per_batch[key].var(ddof=1)
        need = {f"{r:g}": {"bernstein": bernstein_batches(var, rng, r * abs(mean)),
                            "normal_2.576sd": math.ceil((2.576 * math.sqrt(var) / (r * abs(mean))) ** 2)}
                for r in (0.01, 0.05)}
        report["bernstein"][key] = {"range": rng, **need}
        print(f"{key}: range {rng:.4g}, batch sd {math.sqrt(var):.3g}; batches for radius 1% / 5% at delta 0.01: "
              f"Bernstein {need['0.01']['bernstein']} / {need['0.05']['bernstein']}, normal "
              f"{need['0.01']['normal_2.576sd']} / {need['0.05']['normal_2.576sd']}")
    (Path(dirs[0]) / "aggregate.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()

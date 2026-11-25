"""Real-text κ per seed block and pooled: post-stratified on (n_bg, n_in) with the weights of `text_strata.py` (model
weights primary, the sampled-stream weights as the check), batch-jackknife se; plus the plain mean and each 1-D
stratification's table (weight, stratum mean, contribution).

    python aggregate_text.py runs/text   -> printed tables, runs/text/aggregate_text.json
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

from text_strata import BG, IN

HERE = Path(__file__).parent
KEYS = ("a_out", "b_out", "a_norm", "b_norm")
BLOCKS = {"A": range(300, 310), "B": range(310, 320), "C": range(320, 330)}


def load(d):
    out = {}
    for f in sorted(Path(d).glob("batch_*.npz")):
        z = dict(np.load(f))
        assert int(z.get("perp_fixed", 0)) == 2, f
        z["b_norm"] = z["b_norm_coh"] + z["b_perp"]
        z["n_in"] = z["count"]
        z["cell"] = (np.searchsorted(BG, z["n_bg"], side="right") - 1) * (len(IN) - 1) + \
            np.searchsorted(IN, z["n_in"], side="right") - 1
        out[int(f.stem.split("_")[1])] = z
    return out


def post(batches, weights, field="cell", key="a_out", cols=None):
    """sum_j w_j mean_j over the batches' pooled tokens. An empty stratum's weight is collapsed onto the nearest
    non-empty stratum of its row (``cols`` strata per row: same n_bg, nearest n_in); returns (estimate, stratum means,
    the weight collapsed)."""
    w0 = np.asarray(weights, dtype=float).ravel()
    w = w0.copy()
    cols = cols or len(w)
    vals = np.concatenate([z[key] for z in batches])
    cells = np.concatenate([z[field] for z in batches])
    means = np.array([vals[cells == j].mean() if (cells == j).any() else np.nan for j in range(len(w))])
    moved = 0.0
    for j in np.flatnonzero(np.isnan(means) & (w > 0)):
        row = np.arange(j - j % cols, j - j % cols + cols)
        live = row[~np.isnan(means[row])]
        if len(live):
            target = live[np.argmin(np.abs(live - j) + 0.5 * (live < j))]
            w[target] += w[j]
            w[j] = 0.0
            moved += float(w0[j])
    return float(np.nansum(w * means)), means, moved


def jack(batches, f):
    n = len(batches)
    full = f(batches)
    loo = np.array([f(batches[:i] + batches[i + 1:]) for i in range(n)])
    return full, math.sqrt((n - 1) / n * ((loo - loo.mean(0)) ** 2).sum(0))


def estimates(batches, weights):
    res = {}
    for key in KEYS:
        res[key] = jack(batches, lambda bs: post(bs, weights, key=key, cols=len(IN) - 1)[0])
        res[key + "_plain"] = jack(batches, lambda bs: np.mean([z[key].mean() for z in bs]))
    for role in ("out", "norm"):
        res[f"kappa_{role}"] = jack(batches, lambda bs: post(bs, weights, key=f"b_{role}", cols=len(IN) - 1)[0]
                                    / post(bs, weights, key=f"a_{role}", cols=len(IN) - 1)[0])
        res[f"kappa_{role}_plain"] = jack(batches, lambda bs: np.mean([z[f"b_{role}"].mean() for z in bs])
                                          / np.mean([z[f"a_{role}"].mean() for z in bs]))
    return res


def main():
    d = sys.argv[1]
    data = load(d)
    s = json.loads((HERE / "text_strata.json").read_text())
    report = {}
    for wname in ("w2", "w2_empirical"):
        print(f"== weights: {wname}")
        for name, seeds in [*BLOCKS.items(), ("pooled", range(300, 330))]:
            bs = [data[k] for k in seeds if k in data]
            if len(bs) < 2:
                continue
            r = estimates(bs, s[wname])
            report[f"{wname}/{name}"] = {"batches": len(bs), **{k: list(v) for k, v in r.items()}}
            print(f"{name} ({len(bs)} batches): " + "  ".join(
                f"{k} {r[k][0]:.5g}±{r[k][1]:.2g}" for k in ("a_out", "b_out", "a_norm", "b_norm",
                                                              "kappa_out", "kappa_norm", "kappa_out_plain",
                                                              "kappa_norm_plain")), flush=True)
    bs = list(data.values())
    for name, seeds in [*BLOCKS.items(), ("pooled", range(300, 330))]:
        moved = post([data[k] for k in seeds if k in data], s["w2"], cols=len(IN) - 1)[2]
        print(f"{name}: model weight of empty strata collapsed onto a neighbour: {moved:.2e}")
    print("2-D strata (n_bg bin, n_in bin): model weight, empirical weight, pooled mean a_out / b_out / a_norm, "
          "contribution to a_out / b_out / a_norm")
    w, we = np.asarray(s["w2"]).ravel(), np.asarray(s["w2_empirical"]).ravel()
    tabs = {key: post(bs, s["w2"], key=key, cols=len(IN) - 1)[1] for key in KEYS}
    for c in range(len(w)):
        a, b = divmod(c, len(IN) - 1)
        if w[c] < 1e-6 and np.isnan(tabs["a_out"][c]):
            continue
        print(f"bg[{BG[a]},{BG[a + 1]}) in[{IN[b]},{IN[b + 1]}) {w[c]:.5f} {we[c]:.5f}  " +
              " / ".join(f"{tabs[k][c]:.4g}" for k in ("a_out", "b_out", "a_norm")) + "  " +
              " / ".join(f"{w[c] * tabs[k][c]:.4g}" for k in ("a_out", "b_out", "a_norm")))
    for name in ("n_in", "n_tgt", "n_ti", "n_it", "n_bg"):
        bins = BG if name == "n_bg" else IN
        for z in bs:
            z["f"] = np.searchsorted(bins, z[name], side="right") - 1
        wm = s["marginals"][name]
        print(f"-- 1-D {name}: [lo,hi) model weight / empirical, mean a_out, contribution a_out / b_out / a_norm")
        means = {key: post(bs, wm, "f", key)[1] for key in KEYS}
        for j in range(len(bins) - 1):
            print(f"  [{bins[j]},{bins[j + 1]}) {wm[j]:.5f}/{s['marginals_empirical'][name][0][j]:.5f}  "
                  f"{means['a_out'][j]:.4g}  " + " / ".join(f"{wm[j] * means[k][j]:.4g}"
                                                           for k in ("a_out", "b_out", "a_norm")))
    Path(d, "aggregate_text.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()

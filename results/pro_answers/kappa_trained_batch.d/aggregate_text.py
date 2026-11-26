"""Real-text κ per seed block and pooled: post-stratified on (n_bg, n_in). Primary weights: the exact window-law
enumeration (`exact_strata.py`, the engine's `tp.strata.weights`: no model, no sampling); checks: the frequencies over
sampled real batches and the i.i.d.-bigram model (`text_strata.py`). Per stratum the contributions are printed. The se is the
delete-one-batch jackknife of the pooled estimate; a block's se is the pooled one scaled to the block's batch count
(sqrt(n_pooled / n_block)), since a 5-batch jackknife has 4 degrees of freedom. Blocks are checked against the pooled
value (chi^2). With several run directories (dense first), κ_first / κ_other is paired on the shared seeds. Real text
also carries a with the held target integrated over the unigram law (`*_integrated`), the input-target link removed.

    python aggregate_text.py runs/text [runs/text_gdn runs/text_kda]   -> printed tables, <dir>/aggregate_text.json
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
# run_batch.py draws starts from TOKENS - 33 of the TOKENS circular starts `exact_strata.py` enumerates: a held token's
# stratum reads 256 step windows and its own, so the two window laws are within TV 257 * 33 / TOKENS of each other
TOKENS = json.loads((HERE / "data" / "meta.json").read_text())["tokens"]
WINDOW_L1 = 2 * 257 * 33 / TOKENS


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
    non-empty stratum of its row (``cols`` strata per row: same n_bg, nearest n_in); a row with positive weight and no
    live stratum is refused. Returns (estimate, stratum means, the weight collapsed)."""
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
        if not len(live):
            raise ValueError(f"{key}: stratum row {j // cols} has weight {w0[row].sum():.3g} and no sampled token")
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


ROLES = ("kappa_out", "kappa_norm")


def kappa(bs, weights, role, key_a=None):
    cols = len(IN) - 1
    return post(bs, weights, key=f"b_{role}", cols=cols)[0] / post(bs, weights, key=key_a or f"a_{role}", cols=cols)[0]


def window_shift(bs, weights, role):
    """κ_role's range over stratum weights within L1 `WINDOW_L1` of ``weights`` (Σ Δw = 0), at the pooled stratum
    means: numerator and denominator each move by at most WINDOW_L1 / 2 times their means' range (a plug-in: the
    means' own sampling error is not bracketed)."""
    cols = len(IN) - 1
    (num, mb, _), (den, ma, _) = (post(bs, weights, key=f"{x}_{role}", cols=cols) for x in "ba")
    dn, dd = (WINDOW_L1 / 2 * (np.nanmax(m) - np.nanmin(m)) for m in (mb, ma))
    return (num - dn) / (den + dd), (num + dn) / (den - dd)


def summary(data, weights, label):
    """Per block and pooled: (value, se from the pooled spread) of a, b and κ; chi^2 of the blocks against pooled."""
    pooled = [data[k] for k in sorted(data)]
    n = len(pooled)
    rows = {"pooled": estimates(pooled, weights)}
    out = {}
    for name, seeds in BLOCKS.items():
        bs = [data[k] for k in seeds if k in data]
        if bs:
            rows[name] = {key: (estimates(bs, weights)[key][0] if len(bs) > 1 else post(bs, weights, key=key,
                                                                                         cols=len(IN) - 1)[0],
                                rows["pooled"][key][1] * math.sqrt(n / len(bs)))
                          for key in rows["pooled"] if not key.endswith("_plain")} | {"batches": len(bs)}
    for name, r in rows.items():
        r = dict(r)
        nb = r.pop("batches", n)
        out[name] = {"batches": nb, **{k: list(v) for k, v in r.items()}}
        print(f"{label} {name} ({nb} batches): " + "  ".join(
            f"{k} {r[k][0]:.5g}±{r[k][1]:.2g}" for k in ("a_out", "b_out", "a_norm", "b_norm", *ROLES)), flush=True)
    for role in ROLES:
        chi2 = sum(((rows[b][role][0] - rows["pooled"][role][0]) / rows[b][role][1]) ** 2 for b in BLOCKS if b in rows)
        print(f"{label} {role}: blocks against pooled chi^2 {chi2:.2f} on {sum(b in rows for b in BLOCKS) - 1} dof"
              f" (pooled-spread se); plain {rows['pooled'][role + '_plain'][0]:.5g}±{rows['pooled'][role + '_plain'][1]:.2g}")
    return out


def paired(first, other, weights, label):
    """κ_first / κ_other per role on the shared seeds: pooled jackknife, block se from the pooled spread."""
    seeds = sorted(set(first) & set(other))
    pairs = [(first[k], other[k]) for k in seeds]
    out = {}
    for role in ("out", "norm"):
        f = (lambda ps: kappa([p[0] for p in ps], weights, role) / kappa([p[1] for p in ps], weights, role))
        value, se = jack(pairs, f)
        out[role] = {"pooled": [value, se, len(pairs)]}
        line = f"{label} kappa_{role} ratio: pooled {value:.4g}±{se:.2g} ({len(pairs)} paired batches)"
        for name, block in BLOCKS.items():
            ps = [p for k, p in zip(seeds, pairs) if k in block]
            if ps:
                bse = se * math.sqrt(len(pairs) / len(ps))
                out[role][name] = [f(ps), bse, len(ps)]
                line += f"; {name} {f(ps):.4g}±{bse:.2g} ({len(ps)})"
        print(line, flush=True)
    return out


def main():
    dirs = sys.argv[1:]
    s = json.loads((HERE / "text_strata.json").read_text())
    runs = {d: load(d) for d in dirs}
    for d, data in runs.items():
        report = {}
        for wname, label in (("w2_exact", "exact weights (primary)"), ("w2_empirical", "sampled weights"),
                             ("w2", "model weights")):
            report[wname] = summary(data, s[wname], f"{Path(d).name} [{label}]")
        bs = [data[k] for k in sorted(data) if "a_out_integrated" in data[k]]
        if len(bs) >= 2:
            w = s["w2_exact"]
            for role in ("out", "norm"):
                a, se = jack(bs, lambda b: post(b, w, key=f"a_{role}", cols=len(IN) - 1)[0])
                ai, sei = jack(bs, lambda b: post(b, w, key=f"a_{role}_integrated", cols=len(IN) - 1)[0])
                k_i = jack(bs, lambda b: kappa(b, w, role, f"a_{role}_integrated"))
                report[f"integrated_{role}"] = [ai, sei, k_i[0], k_i[1]]
                print(f"{Path(d).name}: held target integrated over the unigram law ({len(bs)} batches): a_{role} "
                      f"{ai:.5g}±{sei:.2g} against actual {a:.5g}±{se:.2g}; kappa_{role} {k_i[0]:.5g}±{k_i[1]:.2g}")
        if d != dirs[0]:
            report["ratio"] = paired(runs[dirs[0]], data, s["w2_exact"],
                                     f"{Path(dirs[0]).name}/{Path(d).name} [exact weights]")
        for name in BLOCKS:
            moved = post([data[k] for k in BLOCKS[name] if k in data], s["w2_exact"], cols=len(IN) - 1)[2] \
                if any(k in data for k in BLOCKS[name]) else 0.0
            print(f"{Path(d).name} {name}: weight of empty strata collapsed onto a neighbour: {moved:.2e}")
        for role in ("out", "norm"):
            lo, hi = window_shift(list(data.values()), s["w2_exact"], role)
            k = kappa(list(data.values()), s["w2_exact"], role)
            report[f"window_shift_{role}"] = [lo, hi]
            print(f"{Path(d).name}: run_batch's window law vs the circular one (L1 <= {WINDOW_L1:.2e}): kappa_{role} "
                  f"{k:.5g} in [{lo:.5g}, {hi:.5g}] ({(hi - lo) / 2 / k:.2%} half-width)")
        tables(data, s, Path(d).name)
        Path(d, "aggregate_text.json").write_text(json.dumps(report, indent=1))


def tables(data, s, label):
    bs = list(data.values())
    print(f"{label}: 2-D strata (n_bg bin, n_in bin): exact weight, sampled weight, pooled mean a_out / b_out / "
          "a_norm, contribution (exact weight) to a_out / b_out / a_norm")
    w, wm = np.asarray(s["w2_exact"]).ravel(), np.asarray(s["w2_empirical"]).ravel()
    tabs = {key: post(bs, s["w2_exact"], key=key, cols=len(IN) - 1)[1] for key in KEYS}
    for c in range(len(w)):
        a, b = divmod(c, len(IN) - 1)
        if w[c] < 1e-6 and np.isnan(tabs["a_out"][c]):
            continue
        print(f"bg[{BG[a]},{BG[a + 1]}) in[{IN[b]},{IN[b + 1]}) {w[c]:.5f} {wm[c]:.5f}  " +
              " / ".join(f"{tabs[k][c]:.4g}" for k in ("a_out", "b_out", "a_norm")) + "  " +
              " / ".join(f"{w[c] * tabs[k][c]:.4g}" for k in ("a_out", "b_out", "a_norm")))
    for name in ("n_in", "n_tgt", "n_ti", "n_it", "n_bg"):
        bins = BG if name == "n_bg" else IN
        for z in bs:
            z["f"] = np.searchsorted(bins, z[name], side="right") - 1
        we = s["marginals_empirical"][name][0]
        print(f"-- {label} 1-D {name}: [lo,hi) empirical / model weight, mean a_out, contribution a_out / b_out / "
              "a_norm")
        means = {key: post(bs, we, "f", key)[1] for key in KEYS}
        for j in range(len(bins) - 1):
            print(f"  [{bins[j]},{bins[j + 1]}) {we[j]:.5f}/{s['marginals'][name][j]:.5f}  "
                  f"{means['a_out'][j]:.4g}  " + " / ".join(f"{we[j] * means[k][j]:.4g}"
                                                           for k in ("a_out", "b_out", "a_norm")))


if __name__ == "__main__":
    main()

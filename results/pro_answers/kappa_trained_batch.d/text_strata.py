"""Strata of a held position on real text and their weights.

Model of the enumeration (stated): the N = 8192 step positions are i.i.d. draws of (input, target) pairs from the
stream's measured bigram law p_ij, and the held position is an independent draw from it. Given the held pair (i, j):

    n_bg = #{step pairs = (i, j)} ~ Bin(N, p_ij),   n_in - n_bg | n_bg ~ Bin(N - n_bg, (p_i. - p_ij) / (1 - p_ij)),
    n_tgt ~ Bin(N, p_.j),  n_ti ~ Bin(N, p_j.),  n_it ~ Bin(N, p_.i)     (marginals; finite enumeration over pairs)

What the model ignores: within a window consecutive positions are dependent (the targets are the inputs shifted by one,
so a window's target and input multisets share 31 of 32 tokens; documents are bursty), and step and held windows of
one batch are independent draws. Its size is measured, not bounded: the same strata's frequencies over sampled
batches of real windows (the training batch construction) with their Monte Carlo se, against the model's weights.

    python text_strata.py   -> text_strata.json, text_strata.log
"""
import json
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).parent
K, N, ROWS, POS = 50304, 8192, 256, 32
BG = [0, 1, 2, 4, 8, 16, 10 ** 9]
IN = [0, 1, 3, 9, 33, 129, 10 ** 9]


def cell(lo, hi, n, p):
    """P(lo <= Bin(n, p) < hi), vectorised."""
    return stats.binom.cdf(hi - 1, n, p) - stats.binom.cdf(lo - 1, n, p)


def model(stream):
    pairs, cnt = np.unique(stream[:-1].astype(np.int64) * K + stream[1:], return_counts=True)
    p = cnt / cnt.sum()
    i, j = pairs // K, pairs % K
    p_in = np.bincount(i, weights=p, minlength=K)
    p_t = np.bincount(j, weights=p, minlength=K)
    r = np.clip((p_in[i] - p) / (1 - p), 0, 1)
    w2 = np.zeros((len(BG) - 1, len(IN) - 1))
    kmax = int(stats.binom.ppf(1 - 1e-15, N, p.max())) + 1
    for k in range(kmax + 1):
        pk = stats.binom.pmf(k, N, p)
        live = pk > 1e-18
        if not live.any():
            continue
        a = np.searchsorted(BG, k, side="right") - 1
        for b, (lo, hi) in enumerate(zip(IN[:-1], IN[1:])):
            w2[a, b] += (p[live] * pk[live] * cell(max(lo - k, 0), max(hi - k, 0), N - k, r[live])).sum()
    marg = {}
    for name, q in (("n_in", p_in[i]), ("n_tgt", p_t[j]), ("n_ti", p_in[j]), ("n_it", p_t[i]), ("n_bg", p)):
        bins = BG if name == "n_bg" else IN
        marg[name] = [float((p * cell(lo, hi, N, q)).sum()) for lo, hi in zip(bins[:-1], bins[1:])]
    return w2, marg, len(pairs)


def empirical(stream, batches, seed=0):
    """Stratum frequencies over sampled real batches (256 step + 256 held windows of 33 tokens)."""
    rng = np.random.default_rng(seed)
    w2 = np.zeros((batches, len(BG) - 1, len(IN) - 1))
    marg = {name: np.zeros((batches, len(IN) - 1)) for name in ("n_in", "n_tgt", "n_ti", "n_it", "n_bg")}
    for b in range(batches):
        starts = rng.integers(0, len(stream) - POS - 1, 2 * ROWS)
        win = stream[starts[:, None] + np.arange(POS + 1)].astype(np.int64)
        i_s, t_s = win[:ROWS, :-1].ravel(), win[:ROWS, 1:].ravel()
        i_h, t_h = win[ROWS:, :-1].ravel(), win[ROWS:, 1:].ravel()
        of_in, of_t = np.bincount(i_s, minlength=K), np.bincount(t_s, minlength=K)
        pk, pc = np.unique(i_s * K + t_s, return_counts=True)
        key = i_h * K + t_h
        pos = np.clip(np.searchsorted(pk, key), 0, len(pk) - 1)
        c = {"n_in": of_in[i_h], "n_tgt": of_t[t_h], "n_ti": of_in[t_h], "n_it": of_t[i_h],
             "n_bg": np.where(pk[pos] == key, pc[pos], 0)}
        a = np.searchsorted(BG, c["n_bg"], side="right") - 1
        bb = np.searchsorted(IN, c["n_in"], side="right") - 1
        np.add.at(w2[b], (a, bb), 1 / len(key))
        for name, v in c.items():
            bins = BG if name == "n_bg" else IN
            marg[name][b, :len(bins) - 1] = np.bincount(np.searchsorted(bins, v, side="right") - 1,
                                                        minlength=len(bins) - 1) / len(key)
    se = lambda x: x.std(0, ddof=1) / np.sqrt(batches)
    return (w2.mean(0), se(w2)), {k: (v.mean(0), se(v)) for k, v in marg.items()}


def main():
    stream = np.load(HERE / "data" / "stream.npy")
    w2, marg, distinct = model(stream)
    (e2, e2se), emarg = empirical(stream, 2000)
    out = {"model": "step positions i.i.d. bigram pairs from the measured law; held position an independent pair",
           "distinct_bigrams": distinct, "bins_bg": BG[:-1], "bins_in": IN[:-1], "w2": w2.tolist(),
           "w2_empirical": e2.tolist(), "w2_empirical_se": e2se.tolist(), "marginals": marg,
           "marginals_empirical": {k: [v[0].tolist(), v[1].tolist()] for k, v in emarg.items()}}
    (HERE / "text_strata.json").write_text(json.dumps(out, indent=1))
    print(f"distinct bigrams {distinct}; model total {w2.sum():.12f}")
    print("2-D strata (rows n_bg bins, cols n_in bins): model weight / empirical (se)")
    for a, lo in enumerate(BG[:-1]):
        print(f"n_bg >= {lo:3d}: " + "  ".join(f"{w2[a, b]:.5f}/{e2[a, b]:.5f}({e2se[a, b]:.0e})"
                                             for b in range(len(IN) - 1)))
    for name in marg:
        bins = BG if name == "n_bg" else IN
        print(f"{name}: " + "  ".join(f"[{lo},{hi}) {m:.5f}/{e:.5f}" for lo, hi, m, e in
                                     zip(bins[:-1], bins[1:], marg[name], emarg[name][0])))


if __name__ == "__main__":
    main()

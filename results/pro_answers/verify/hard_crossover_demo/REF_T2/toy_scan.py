"""Coarse-then-fine optimal base-lr scan for toy.py. Usage: python toy_scan.py mode V unif|zipf P tau T seeds n1 n2 ..."""
import sys
import numpy as np
import toy

mode, V, dist, P, tau, T, seeds = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4]), float(sys.argv[5]), \
    int(sys.argv[6]), int(sys.argv[7])
widths = [int(a) for a in sys.argv[8:]]
toy.MODE, toy.V, toy.ZIPF = mode, V, dist == "zipf"


def fit(octs, ls):
    ls = np.where(np.isfinite(ls), ls, 1e3)
    k = int(np.argmin(ls))
    j = slice(max(0, k - 3), min(len(octs), k + 4))
    a, b, _ = np.polyfit(octs[j], ls[j], 2)
    return -b / (2 * a), k in (0, len(octs) - 1)


res = []
for n in widths:
    co = np.arange(-5.0, 6.0, 1.0)
    lc = np.log(np.stack([toy.run(n, 2.0**co, s, tau, T, P) for s in range(2)])).mean(0)
    o0, _ = fit(co, lc)
    fo = o0 + np.arange(-1.25, 1.2501, 0.125)
    L = np.log(np.stack([toy.run(n, 2.0**fo, s, tau, T, P) for s in range(seeds)]))
    opt, edge = fit(fo, L.mean(0))
    per = np.array([fit(fo, L[s])[0] for s in range(seeds)])
    res.append((n, opt, per))
    print(f"[{mode} V={V} {dist} P={P} tau={tau} T={T}] n={n}: opt log2 eta0 {opt:.3f} (per-seed {per.mean():.3f} "
          f"se {per.std(ddof=1)/np.sqrt(seeds):.3f}){' EDGE' if edge else ''} min loss {np.exp(L.mean(0).min()):.4g}", flush=True)
for (n0, o0, p0), (n1, o1, p1) in zip(res, res[1:]):
    d = p1 - p0
    k = np.log2(n1 / n0)
    print(f"drift {n0}->{n1}: {(o1-o0)/k:+.3f} oct/doubling (paired se {d.std(ddof=1)/np.sqrt(len(d))/k:.3f})")

"""Tables for MAP.md from out/p*.jsonl. key: J (512 probe) | J2k (2048 probe) | Jtr (last train batch)."""
import json, glob, sys
from collections import defaultdict
import numpy as np
KEY = sys.argv[1] if len(sys.argv) > 1 else "J"
LL = {"A": 16, "E": 32}
rows = [json.loads(l) for f in sorted(glob.glob("out/p[0-9].jsonl")) + sorted(glob.glob("out/z*.jsonl")) for l in open(f)]
G = defaultdict(dict)
for r in rows:
    G[(r["case"], r["opt"], r["e0"], r["n"], r["seed"])][r["rho_in"]] = r


def stats(d, L, step, key=KEY):
    """d: rho_in -> row, thinned to a uniform grid of the given step. Ordered by increasing c."""
    rs = sorted((r for q, r in d.items() if abs(q / step - round(q / step)) < 1e-6), key=lambda r: r["c"])
    x = np.log([r["c"] for r in rs])
    lj = np.log([r[key] for r in rs])
    rin = np.array([r["rho_in"] for r in rs])
    F = (np.exp(lj) - 1) / (L - 1)
    lm = 2 * x + lj
    j = np.diff(lj) / np.diff(x)
    # multiplicity: levels of ln M hit at more than one c; largest separation of two roots of one level
    dd, sep, pair = 0.0, 0.0, None
    run_max = np.maximum.accumulate(lm)
    dd = float(np.max(run_max - lm))
    for i in range(len(x)):
        ks = np.nonzero(lm[i + 1:] < lm[i])[0]
        if len(ks) and x[i + 1 + ks[-1]] - x[i] > sep:
            sep = float(x[i + 1 + ks[-1]] - x[i])
            pair = (float(F[i]), float(F[i + 1 + ks[-1]]))
    lev = np.linspace(lm.min(), lm.max(), 2001)[1:-1]
    nroot = np.array([(np.diff(np.sign(lm - v)) != 0).sum() for v in lev])
    multi = float((nroot >= 3).mean())
    # instability: share of the c_hat range (uniform in ln c_hat^2) whose crossing interval has |multiplier| > 1
    up = j > 2
    unst = float(np.sum(np.diff(lm)[up]) / (lm.max() - lm.min()))
    g = F - rin
    roots = [(float(rin[i] + (rin[i + 1] - rin[i]) * g[i] / (g[i] - g[i + 1])), float(-j[i] / 2)) for i in range(len(g) - 1) if g[i] * g[i + 1] < 0]
    return dict(dd=dd, sep=sep, pair=pair, multi=multi, unst=unst, jmax=float(j.max()), jmin=float(j.min()), roots=roots,
                rise=float(np.diff(lj).max()), fall=float(-np.diff(lj).min()), med=float(np.median(np.abs(np.diff(lj)))),
                alpha=[rs[len(rs) // 2]["alpha"][-1]], x=x, lj=lj, rin=rin)


def ms(v):
    v = np.array(v, float)
    return f"{v.mean():.3f} ± {v.std(ddof=1) if len(v) > 1 else 0:.3f}"


def table(case, opt, e0, steps):
    L = LL.get(case, 16)
    for n in sorted({k[3] for k in G if k[:3] == (case, opt, e0)}):
        ks = sorted(k for k in G if k[:3] == (case, opt, e0) and k[3] == n)
        native = min(np.diff(sorted(G[ks[0]])))
        for st in steps:
            if st < native - 1e-9 or abs(st / native - round(st / native)) > 1e-6:
                continue
            S = [stats(G[k], L, st) for k in ks]
            nr = [len(s["roots"]) for s in S]
            ur = sum(any(abs(m) > 1 for _, m in s["roots"]) for s in S)
            print(f"| {case} {opt} e0={e0:g} | {n} | {len(ks)} | {st:.3f} | {sum(s['dd'] > 0 for s in S)}/{len(S)} | {sum(s['sep'] > 0.05 for s in S)}/{len(S)} | {ms([s['multi'] for s in S])} | "
                  f"{sum(s['jmax'] > 2 for s in S)}/{len(S)} | {ms([s['unst'] for s in S])} | {ms([s['jmax'] for s in S])} | {ms([s['jmin'] for s in S])} | "
                  f"{ms([s['rise'] for s in S])} | {ms([s['fall'] for s in S])} | {np.mean([s['med'] for s in S]):.4f} | {sum(v > 1 for v in nr)}/{len(S)} | {ur}/{len(S)} |")


if __name__ == "__main__":
    print(f"probe key {KEY}")
    print("| case | n | seeds | grid step | any non-monotone M | two roots > 5% apart in c | share of c_hat range with >= 3 roots | j > 2 somewhere | share of c_hat range with unstable root | max j | min j | max rise of ln J per step | max fall | median abs step of ln J | > 1 root at c_hat = 1 | abs F' > 1 at a c_hat = 1 root |")
    print("|" + "---|" * 16)
    for key in sorted({k[:3] for k in G}):
        table(*key, steps=(0.001, 0.002, 0.004, 0.005, 0.01, 0.02))
    if len(sys.argv) > 2:
        for k in sorted(G):
            L = LL.get(k[0], 16)
            native = min(np.diff(sorted(G[k])))
            s = stats(G[k], L, native)
            print(k, f"h={native:.4f} dd={s['dd']:.3f} sep={s['sep']:.3f} pair={s['pair']} multi={s['multi']:.2f} unst={s['unst']:.2f} j=[{s['jmin']:.1f},{s['jmax']:.1f}] roots=" + ",".join(f"{a:.4f}({b:+.2f})" for a, b in s["roots"]))

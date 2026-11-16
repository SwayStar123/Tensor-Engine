"""Summary of the sweep_net.py width sweep. Per (arch, group, optimizer), over n = 64..512:
  n tr Cov(T_n)          premise E's fluctuation part (not growing <=> |T_n - E T_n|_L2 = O(n^-1/2)),
  E|T_n|^4               premise M4 (not growing),
  n E|W_n|^2             premise M_W (|W| ~ n^-1/2 if flat; it is O(1/n) when n E|W|^2 -> 0),
  n E|W_n - W_n^0|       premise D at rate 1/n (flat),
  n^p E|T_n - T_n^0|^2   the realised-vs-frozen tangent gap: p = 1 flat for SGD; for sign the exponent is fitted,
  E a_n, E b_n           fitted as c0 + c1/n and as c0 + c1/sqrt(n) (chi2 of each),
and the frozen-GGN share of b. Checks are printed as PASS/FAIL with their stated thresholds."""
import glob
import re
import numpy as np

NF = 0


def check(name, ok, detail=""):
    global NF
    NF += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")


data = {}
for f in glob.glob("logs/raw/*.npz"):
    arch, n, _ = re.match(r".*/(\w+)_(\d+)_(\d+)\.npz", f).groups()
    d = np.load(f)
    for k in d.files:
        g, opt, q = k.split("|")
        data.setdefault((arch, g, opt), {}).setdefault(int(n), {}).setdefault(q, []).append(d[k])
for v in data.values():
    for n in v:
        v[n] = {q: np.concatenate(x) for q, x in v[n].items()}


def ms(x):
    return x.mean(0), x.std(0) / np.sqrt(len(x))


def wfit(ns, y, se, basis):
    X = np.stack([np.ones(len(ns)), basis(np.array(ns, float))], 1)
    w = 1 / np.asarray(se) ** 2
    cov = np.linalg.inv(X.T @ (X * w[:, None]))
    beta = cov @ X.T @ (w * np.asarray(y))
    return beta, np.sqrt(np.diag(cov)), (w * (np.asarray(y) - X @ beta) ** 2).sum()


for key in sorted(data):
    arch, g, opt = key
    v = data[key]
    ns = sorted(v)
    if len(ns) < 3:
        continue
    print(f"\n== {arch} {g} {opt}: n = {ns}, pairs = {[len(v[n]['a']) for n in ns]}")
    covT = []
    for n in ns:
        T = v[n]["T"].mean(1)                                         # pair mean of T (seeds, dims)
        covT.append(n * np.trace(np.cov(T.T)))
    rows = {q: [ms(v[n][q]) for n in ns] for q in ("a", "b", "ggn", "nc", "a0", "ggn0", "T4", "W2", "dW", "dT0")}
    fmt = lambda xs, s=1: " ".join(f"{m * s:.3g}" for m, _ in xs)
    print(f"   n trCov(T): {' '.join(f'{c:.3g}' for c in covT)}")
    print(f"   E|T|^4: {fmt(rows['T4'])};  n E|W|^2: {' '.join(f'{n * m:.3g}' for n, (m, _) in zip(ns, rows['W2']))};  "
          f"n E|W-W0|: {' '.join(f'{n * m:.3g}' for n, (m, _) in zip(ns, rows['dW']))}")
    dT = np.array([m for m, _ in rows["dT0"]])
    slope = np.polyfit(np.log(ns), np.log(dT), 1)[0] if (dT > 0).all() else float("nan")
    print(f"   E|T-T0|^2: {fmt(rows['dT0'])}  (log-log slope {slope:.2f})")
    for q in ("a", "b", "ggn0"):
        y = [m for m, _ in rows[q]]
        se = [s for _, s in rows[q]]
        b1, s1, c1 = wfit(ns, y, se, lambda n: 1 / n)
        b2, s2, c2 = wfit(ns, y, se, lambda n: n ** -0.5)
        print(f"   E{q}: {' '.join(f'{m:.4g}±{s:.1g}' for m, s in rows[q])};  1/n fit lim {b1[0]:.4g} c1 {b1[1]:.3g}±{s1[1]:.2g}"
              f" chi2 {c1:.1f};  n^-1/2 fit c {b2[1]:.3g}±{s2[1]:.2g} chi2 {c2:.1f}")
    if opt == "sgd":                                                   # premises: the quantity must not grow with n
        grow = lambda xs: xs[-1] / xs[0]
        check(f"{arch} {g} sgd premise E: n trCov(T) does not grow (n=512 / n=64 < 1.6)", grow(covT) < 1.6,
              f"{grow(covT):.2f}")
        d = [n * m for n, (m, _) in zip(ns, rows["dW"])]
        check(f"{arch} {g} sgd premise D at rate 1/n: n E|W-W0| does not grow (< 1.6)", grow(d) < 1.6, f"{grow(d):.2f}")
        t4 = [m for m, _ in rows["T4"]]
        check(f"{arch} {g} sgd premise M4: E|T|^4 does not grow (< 1.6)", grow(t4) < 1.6, f"{grow(t4):.2f}")
        w2 = [n * m for n, (m, _) in zip(ns, rows["W2"])]
        check(f"{arch} {g} sgd premise M_W: n E|W|^2 does not grow (< 1.6)", grow(w2) < 1.6, f"{grow(w2):.2f}")
        check(f"{arch} {g} sgd realised-frozen gap |T-T0|^2 = O(1/n) (slope <= -0.75)", slope <= -0.75, f"{slope:.2f}")
print(f"\nsummarize_net.py: {NF} FAIL")

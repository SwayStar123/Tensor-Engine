"""Referee toy: J2 with POPULATION kernels (mu, S known; Jacobians fixed) vs executed joint sign step.
Two families: A (one group, non-centred input), B (two groups sharing one input, non-centred).
variant 'fixed': e fixed (Premise A holds exactly).  variant 'dep': e = softmax(Z0(X)) - onehot (A violated)."""
import sys, math
import numpy as np
from scipy.special import erf
P, V = 8, 6
c = 2 / math.pi
variant, n, ndraw = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
rng = np.random.default_rng(7)
def psd(k):
    A = rng.standard_normal((k, k)) / math.sqrt(k)
    return A @ A.T + 0.3 * np.eye(k)
muA, SA = 0.8 + 0.3 * rng.standard_normal(P), psd(P)
muB, SB = 0.5 + 0.3 * rng.standard_normal(P), psd(P)
common = rng.standard_normal((P * V, P)) / math.sqrt(P)
rows = {"A": 4, "B1": 3, "B2": 2}
fam = {"A": "A", "B1": "B", "B2": "B"}
eta = {"A": 1.0, "B1": 0.7, "B2": 1.3}
J = {g: [0.6 * common + rng.standard_normal((P * V, P)) / math.sqrt(P) for _ in range(rows[g])] for g in rows}
mu, S = {"A": muA, "B": muB}, {"A": SA, "B": SB}
L = {f: np.linalg.cholesky(S[f]) for f in S}
e_fixed = rng.standard_normal(P * V)
W0 = {g: rng.standard_normal((rows[g], n)) * 1.5 / math.sqrt(n) for g in rows}
y = rng.integers(0, V, P)
pop = np.random.default_rng(123)
XI = {f: mu[f] + pop.standard_normal((40000, P)) @ L[f].T for f in S}   # population sample for the same-column term

def draw(r):
    return {f: mu[f][:, None] + L[f] @ r.standard_normal((P, n)) for f in S}

def cotangent(X):
    if variant == "fixed":
        return e_fixed
    Z = sum(J[g][i] @ (X[fam[g]] @ W0[g][i]) for g in rows for i in range(rows[g])).reshape(P, V)
    p = np.exp(Z - Z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    p[np.arange(P), y] -= 1
    return p.ravel()

def formula(e, use_mean=True, cross=True):
    d = {g: [J[g][i].T @ e for i in range(rows[g])] for g in rows}
    m, var = {}, 0.0
    for f in S:
        gs = [g for g in rows if fam[g] == f]
        a_sum = np.zeros(P * V)
        samp = np.zeros((XI[f].shape[0], P * V))
        for g in gs:
            mg = np.zeros(P * V)
            for i in range(rows[g]):
                di = d[g][i]
                sig = math.sqrt(di @ S[f] @ di)
                z = di @ mu[f] / sig if use_mean else 0.0
                a = (mu[f] * erf(z / math.sqrt(2)) if use_mean else 0) + math.sqrt(c) * math.exp(-z * z / 2) * S[f] @ di / sig
                mg += n * J[g][i] @ a
                a_sum += eta[g] * J[g][i] @ a
                xi = XI[f] if use_mean else XI[f] - mu[f]
                samp += eta[g] * np.sign(xi @ di)[:, None] * (xi @ J[g][i].T)
            m[g] = mg
        var += n * ((samp ** 2).sum(1).mean() - a_sum @ a_sum)
    if cross:
        tot = sum(eta[g] * m[g] for g in rows)
        return tot @ tot + var
    # quadrature of families' own rows (drop cross-family mean terms)
    return sum(np.sum(sum(eta[g] * m[g] for g in rows if fam[g] == f) ** 2) for f in S) + var

r = np.random.default_rng(2024)
ex, fo, fn, fq = [], [], [], []
fconst = None
for k in range(ndraw):
    X = draw(r)
    e = cotangent(X)
    dZ = np.zeros(P * V)
    for g in rows:
        for i in range(rows[g]):
            di = J[g][i].T @ e
            s = np.sign(di @ X[fam[g]])
            dZ += eta[g] * J[g][i] @ (X[fam[g]] @ s)
    ex.append(dZ @ dZ)
    if variant == "fixed":
        if fconst is None:
            fconst = (formula(e), formula(e, use_mean=False), formula(e, cross=False))
        fo.append(fconst[0]); fn.append(fconst[1]); fq.append(fconst[2])
    else:
        fo.append(formula(e)); fn.append(formula(e, use_mean=False)); fq.append(formula(e, cross=False))
ex, fo, fn, fq = map(np.array, (ex, fo, fn, fq))
se = ex.std(ddof=1) / math.sqrt(ndraw)
print(f"variant {variant} n {n} draws {ndraw}: executed E|dZ|^2 = {ex.mean():.5g} +- {se:.3g}")
for name, f in (("J2 (mean incl.)", fo), ("J2 without input mean", fn), ("families in quadrature", fq)):
    rr = ex / f
    print(f"  {name:24s} formula {f.mean():.5g}  log(exec/formula) = {math.log(ex.mean()/f.mean()):+.4f} (se {se/ex.mean():.4f}); per-draw ratio mean {rr.mean():.4f} +- {rr.std(ddof=1)/math.sqrt(ndraw):.4f}")

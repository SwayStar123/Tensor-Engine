"""Answer §3 (Stein denominator): pointwise negativity (§3.1), E[D | X] >= 0 for isotropic rows (3.2)-(3.3), the
weighted identity (3.4) for anisotropic rows, a search for a negative expected denominator with anisotropic R and
M != Gamma (left open by the answer), and Cantelli (3.7) against the measured P(tr H <= 0)."""
import math
import numpy as np
from fractions import Fraction as Fr
import ns

fails = 0


def check(name, ok, detail=""):
    global fails
    fails += not ok
    print(("PASS" if ok else "FAIL"), name, detail, flush=True)


# §3.1: m = n = K = 2, G = diag(20/101, 99/101), exact rational evaluation of (2.1) for D_11
qa, qb, qc = Fr(34445, 10000), Fr(-47750, 10000), Fr(20315, 10000)


def qf(t):
    return qa * t + qb * t ** 3 + qc * t ** 5


def dqf(t):
    return qa + 3 * qb * t ** 2 + 5 * qc * t ** 4


def pf(t):
    for _ in range(5):
        t = qf(t)
    return t


def dpf(t):
    d = Fr(1)
    for _ in range(5):
        d *= dqf(t)
        t = qf(t)
    return d


t1, t2 = Fr(20, 101), Fr(99, 101)
assert t1 ** 2 + t2 ** 2 == 1
# D_11 (r = 1): f(t)=p, column 1 of a square 2x2: c_1 = p'(t1) - t1^2 p'(t1) + (t2 p[t2,t1] + p(t1))/(t2+t1) sym form
# use the plain divided-difference form: (t2 p(t2) - t1 p(t1)) / (t2^2 - t1^2)
d11 = dpf(t1) * (1 - t1 ** 2) + (t2 * pf(t2) - t1 * pf(t1)) / (t2 ** 2 - t1 ** 2)
check("§3.1 exact rational D_11 in (-12, -11)", -12 < d11 < -11, f"D_11 = {float(d11):.6f}")
g = np.diag([20 / 101, 99 / 101])
dfd = ns.divergence_fd(g, h=1e-7, fn=lambda x: ns.ns_matrix(x, eps=0.0))
check("§3.1 executed iteration agrees", abs(dfd[0, 0] - float(d11)) < 1e-4, f"FD D_11 = {dfd[0, 0]:.6f}")

rng = np.random.default_rng(31)


def sample_x(n, k, cs, ss):
    return cs @ rng.standard_normal((n, k)) @ ss


def cond_mean_d(x, m, rr, gr, reps):
    """E[D | X] with Delta = R^1/2 Z Gamma^1/2."""
    acc = np.zeros((x.shape[0], x.shape[0]))
    for _ in range(reps):
        dl = rr @ rng.standard_normal((m, x.shape[1])) @ gr
        acc += ns.divergence(dl @ x.T)
    return acc / reps


# (3.3): isotropic R: E[D | X] PSD for fixed X, and E[X^T D X] PSD (so no PSD M gives a negative mean denominator)
for (m, n, k) in [(3, 3, 3), (4, 4, 4), (2, 3, 2)]:
    worst = []
    for _ in range(4):
        x = rng.standard_normal((n, k))
        ed = cond_mean_d(x, m, np.eye(m), np.eye(k), 40000)
        worst.append(np.linalg.eigvalsh((ed + ed.T) / 2).min() / np.abs(np.linalg.eigvalsh(ed)).max())
    check(f"(3.3) isotropic rows {m},{n},{k}: min eig E[D|X] >= 0 (4 fixed X, 4e4 Delta each)", min(worst) > -0.02,
          f"min relative eigenvalue {min(worst):+.4f}")
    # pointwise D is often indefinite here
    negs = np.mean([np.linalg.eigvalsh(ns.divergence(rng.standard_normal((m, k)) @ rng.standard_normal((k, n)))).min() < 0
                    for _ in range(4000)])
    print(f"     pointwise P(D has a negative eigenvalue) = {negs:.3f}")


def mean_xdx(m, n, k, rr, gr, cs, ss, reps):
    acc, acc2 = np.zeros((k, k)), []
    for _ in range(reps):
        x = sample_x(n, k, cs, ss)
        dl = rr @ rng.standard_normal((m, k)) @ gr
        h = x.T @ ns.divergence(dl @ x.T) @ x
        acc += h
        acc2.append(h)
    acc2 = np.array(acc2)
    return acc / reps, acc2


# anisotropic R search: min eigenvalue of E[X^T D X] (the most negative mean denominator over PSD M of unit trace)
print("anisotropic-row search for a negative expected denominator (min eig of E X^T D X over its max |eig|):")
cases = [("R=diag(100,1,1,1)", np.diag(np.sqrt([100, 1, 1, 1.]))),
         ("R=diag(1e4,1,1,1)", np.diag(np.sqrt([1e4, 1, 1, 1.]))),
         ("R=diag(1,1,1e-4,1e-4)", np.diag(np.sqrt([1, 1, 1e-4, 1e-4]))),
         ("R=random corr (cond 1e3)", None)]
for name, rr in cases:
    if rr is None:
        o, _ = np.linalg.qr(rng.standard_normal((4, 4)))
        rr = o @ np.diag(np.sqrt([1e3, 10, 1, 1.])) @ o.T
    for gname, gr in (("Gamma=I", np.eye(4)), ("Gamma=diag(50,1,1,.02)", np.diag(np.sqrt([50, 1, 1, .02])))):
        eh, hs = mean_xdx(4, 4, 4, rr, gr, np.eye(4), np.eye(4), 60000)
        w, v = np.linalg.eigh((eh + eh.T) / 2)
        proj = np.einsum("i,rij,j->r", v[:, 0], hs, v[:, 0])
        se = proj.std() / math.sqrt(proj.size)
        print(f"   {name}, {gname}: min eig {w[0]:+.4f} ± {se:.4f} (z {w[0] / se:+.1f}), max eig {w[-1]:.3f}; "
              f"P(v^T H v <= 0) = {(proj <= 0).mean():.4f}")

# (3.4) identity with anisotropic R
for name, rdiag, gdiag in (("R=diag(100,1,1,1), Gamma=I", [100, 1, 1, 1.], [1, 1, 1, 1.]),
                           ("R=diag(9,4,1,.25), Gamma=diag(5,1,1,.2)", [9, 4, 1, .25], [5, 1, 1, .2])):
    rr, gr = np.diag(np.sqrt(rdiag)), np.diag(np.sqrt(gdiag))
    lhs, rhs = [], []
    for _ in range(40000):
        x = rng.standard_normal((4, 4))
        dl = rr @ rng.standard_normal((4, 4)) @ gr
        gg = dl @ x.T
        lhs.append(np.trace(ns.divergence(gg) @ x @ (gr @ gr) @ x.T))
        f = ns.ns_matrix(gg, eps=0.0)
        rhs.append(np.trace(np.diag(1 / np.array(rdiag)) @ f @ gg.T))
    lhs, rhs = np.array(lhs), np.array(rhs)
    se = math.hypot(lhs.std(), rhs.std()) / math.sqrt(lhs.size)
    check(f"(3.4) E tr(D X Gamma X^T) = E tr(R^-1 F G^T) [{name}]", abs(lhs.mean() - rhs.mean()) < 4 * se,
          f"{lhs.mean():.4f} vs {rhs.mean():.4f} ± {se:.3f}; min tr(R^-1 F G^T) {rhs.min():.3g} >= 0")

# (3.7) Cantelli vs measured P(tr H <= 0) at flat squares (M = Gamma = S = I)
for N, reps in ((4, 200000), (6, 100000)):
    tr = np.empty(reps)
    for i in range(reps):
        x, dl = rng.standard_normal((N, N)), rng.standard_normal((N, N))
        tr[i] = np.trace(x.T @ ns.divergence(dl @ x.T) @ x)
    mu, var = tr.mean(), tr.var()
    print(f"   (3.7) {N}^3: P(tr H <= 0) = {(tr <= 0).mean():.4f}; Cantelli Var/(mu^2+Var) = {var / (mu ** 2 + var):.4f}"
          " (valid, loose)")
    check(f"(3.7) Cantelli bound holds at {N}^3", (tr <= 0).mean() <= var / (mu ** 2 + var))
print("FAILS:", fails)

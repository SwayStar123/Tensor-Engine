"""Referee probe (not in the answer): can cross-row entries avoid the Wishart x mixed-moment cost?
Route: exact degree-4 score-polynomial closure Omega^(4) = E[P4_t^T R P4_s] (P4 = sum_{k<=4} theta^k c_k, c_k the pathwise
theta-Taylor coefficients of the causal softmax; computable by Wick, polynomial cost) plus a remainder bound built only from
SAME-ROW quantities by Cauchy-Schwarz in the R inner product:
  |Omega - Omega^(4)|_ts <= |a_t^T R E[E5_s]| + |a_s^T R E[E5_t]| + sqrt(n(P4-a)_t n(E5)_s) + sqrt(n(E5)_t n(P4-a)_s) + sqrt(n(E5)_t n(E5)_s),
E5 = p - P4, n(x) = E[x^T R x]. Every ingredient is a one-row expectation (chi_8 quadrature + the section 2 floor).
Here all ingredients are Monte Carlo estimates (feasibility of the bound's size, not a certificate). Taylor coefficients by a
Cauchy contour of radius 1/range (the softmax is analytic for |theta| < pi/range), 32 points."""
import math
import time
import numpy as np
from common import check, summary, A_of, R_of
from headlaw import D, EPS, cov_C, causal_a, closure

T0 = time.time()
NC = 32
SCALE = float(__import__("os").environ.get("P127_SCALE", "1"))
KMAX = 4


def taylor_coeffs(X, mask):
    """X: (B, T, T) theta-free scores. Returns c: (KMAX+1, B, T, T) Taylor coefficients of softmax(theta X) at theta = 0."""
    rng_ = np.where(mask, X, -np.inf).max(-1) - np.where(mask, X, np.inf).min(-1)
    rad = 1.0 / np.maximum(rng_, 1e-12)                                   # (B, T)
    ang = np.exp(2j * np.pi * np.arange(NC) / NC)
    th = rad[..., None] * ang                                             # (B, T, NC)
    m4 = mask[None, :, :, None]
    Z = np.where(m4, th[:, :, None, :] * X[..., None], 0)
    Z = Z - np.where(m4, Z.real, -np.inf).max(2, keepdims=True)
    P = np.where(m4, np.exp(Z), 0)
    P = P / P.sum(2, keepdims=True)                                       # (B, T, T, NC)
    c = []
    for k in range(KMAX + 1):
        ck = (P * ang[None, None, None, :] ** (-k)).mean(-1) / rad[..., None] ** k
        c.append(ck.real)
    return np.array(c)


def run(T, N, batch, seed, th=1.0):
    C = cov_C(T)
    R, A = R_of(C, EPS), A_of(C, EPS)
    a = causal_a(T)
    mask = np.tril(np.ones((T, T), bool))
    rng = np.random.default_rng(seed)
    acc = {}

    def add(k, v):
        acc[k] = acc.get(k, 0) + v.sum(0)
        acc[k + "__sq"] = acc.get(k + "__sq", 0) + (v * v).sum(0)

    done = 0
    while done < N:
        B = min(batch, N - done)
        X = (A @ rng.standard_normal((B, T, D))) @ (A @ rng.standard_normal((B, T, D))).swapaxes(-1, -2) / D
        vals = {}
        for sgn in (1.0, -1.0):                                           # antithetic: kills odd-order terms in the means
            Xs = sgn * X
            c = taylor_coeffs(Xs, mask)
            thk = th ** np.arange(KMAX + 1)
            P4 = np.einsum("k,kbtu->btu", thk, c)
            E = np.where(mask, th * Xs, -np.inf)
            p = np.exp(E - E.max(-1, keepdims=True))
            p /= p.sum(-1, keepdims=True)
            E5 = p - P4
            dP = P4 - a
            cc = np.einsum("ibtu,uv,jbsv->ijbts", c, R, c)                # E[c_i,t^T R c_j,s] pathwise
            new = dict(ex=(p @ R) @ p.swapaxes(-1, -2), E5=E5,
                       nP=np.einsum("btu,uv,btv->bt", dP, R, dP), nE=np.einsum("btu,uv,btv->bt", E5, R, E5),
                       cl2=sum(th ** (i + j) * cc[i, j] for i in range(KMAX + 1) for j in range(KMAX + 1) if i + j <= 2),
                       cl4=sum(th ** (i + j) * cc[i, j] for i in range(KMAX + 1) for j in range(KMAX + 1) if i + j <= 4),
                       nc=np.stack([np.einsum("btt->bt", cc[k, k]) for k in range(KMAX + 1)], 1))
            for k_, v_ in new.items():
                vals[k_] = vals.get(k_, 0) + v_ / 2
        vals["d2"] = vals["ex"] - vals["cl2"]
        vals["d4"] = vals["ex"] - vals["cl4"]
        for k_, v_ in vals.items():
            add(k_, v_)
        done += B
    mean = {k: acc[k] / N for k in acc if not k.endswith("__sq")}
    se = {k: np.sqrt(np.maximum(acc[k + "__sq"] / N - mean[k] ** 2, 0) / N) for k in mean}
    cl2 = closure(C, th)
    rem2 = mean["d2"]                          # theta^2 closure error (pathwise CRN residual)
    check(f"T={T}: pathwise degree-2 coefficients reproduce the closed-form closure (67)", np.abs(mean["cl2"] - cl2).max() < 5 * se["cl2"].max() + 1e-12,
          f"max |MC - (67)| {np.abs(mean['cl2'] - cl2).max():.2e}, se {se['cl2'].max():.1e}")
    rem4 = mean["d4"]                                       # theta^4 closure error (sum_{i+j<=4} E c_i^T R c_j)
    aRE = a @ R @ mean["E5"].T                                            # (t, s): a_t^T R E[E5_s]
    nP, nE = mean["nP"], mean["nE"]
    Bd = np.abs(aRE) + np.abs(aRE.T) + np.sqrt(np.outer(nP, nE)) + np.sqrt(np.outer(nE, nP)) + np.sqrt(np.outer(nE, nE))
    nc = mean["nc"]                                                       # (KMAX+1, T): E[c_k^T R c_k] (Gaussian polynomial moments)
    for i in range(KMAX + 1):
        for j in range(KMAX + 1):
            if i + j >= 6 and (i + j) % 2 == 0:                           # odd i+j vanish in mean (x -> -x)
                Bd = Bd + th ** (i + j) * np.sqrt(np.outer(nc[i], nc[j]))
    return dict(rem2=rem2, rem4=rem4, se_ex=se["d4"], se2=se["d2"], Bd=Bd, nP=nP, nE=nE, Om=mean["ex"])


print("=== Taylor-coefficient extraction check ===")
rng = np.random.default_rng(0)
T = 6
mask = np.tril(np.ones((T, T), bool))
X = rng.standard_normal((3, T, T))
c = taylor_coeffs(X, mask)
h = 1e-3
E = lambda th: (lambda Z: Z / Z.sum(-1, keepdims=True))(np.exp(np.where(mask, th * X, -np.inf) - np.where(mask, th * X, -np.inf).max(-1, keepdims=True)))
fd2 = (E(h) - 2 * E(0.0) + E(-h)) / h ** 2 / 2
check("c_2 equals the finite-difference second derivative / 2", np.abs(c[2] - fd2).max() < 1e-5, f"{np.abs(c[2] - fd2).max():.1e}")
series = np.einsum("k,kbtu->btu", 0.1 ** np.arange(KMAX + 1), c)
check("degree-4 Taylor polynomial at theta = 0.1 matches softmax to O(theta^5)", np.abs(series - E(0.1)).max() < 1e-4,
      f"{np.abs(series - E(0.1)).max():.1e}")

print("\n=== cross-row remainder from same-row quantities (MC estimates of each ingredient) ===")
for T, N, batch in ((8, int(200_000 * SCALE), 2000), (32, int(4_000 * SCALE), 100), (64, int(300 * SCALE), 25), (128, int(60 * SCALE), 5)):
    t1 = time.time()
    o = run(T, N, batch, 30 + T)
    iu = np.tril_indices(T, -1)
    sig = np.abs(o["rem4"][iu]) > 4 * o["se_ex"][iu]
    print(f"   T={T} (N={N} antithetic, {time.time() - t1:.0f}s): max|theta^2-closure error| {np.abs(o['rem2']).max():.3e}; "
          f"max|theta^4-closure error| {np.abs(o['rem4']).max():.3e} (max se {o['se_ex'].max():.1e}, {sig.sum()}/{len(sig)} cross entries resolved)")
    print(f"      same-row n(P4-a) max {o['nP'].max():.3e}, n(E5) max {o['nE'].max():.3e}; Cauchy-Schwarz cross bound: "
          f"max {o['Bd'][iu].max():.3e}, median {np.median(o['Bd'][iu]):.3e}; Frobenius {np.linalg.norm(o['Bd']):.3e} "
          f"vs ||Omega||_F {np.linalg.norm(o['Om']):.3f} and ||theta^2-closure error||_F {np.linalg.norm(o['rem2']):.3e}")
    ok = np.all(np.abs(o["rem4"][iu]) <= o["Bd"][iu] + 4 * o["se_ex"][iu] + 1e-12)
    check(f"T={T}: bound covers the degree-4 closure error on all cross entries", ok,
          f"max |rem4|/bound {np.max(np.abs(o['rem4'][iu]) / np.maximum(o['Bd'][iu], 1e-300)):.3f}")
    rel = np.linalg.norm(o["Bd"]) / np.linalg.norm(o["Om"])
    print(f"      INFO T={T}: bound/||Omega||_F = {rel:.2e}; bound / theta^2-closure error = {np.linalg.norm(o['Bd']) / np.linalg.norm(o['rem2']):.3f}")
summary()
print(f"[{time.time() - T0:.0f}s]")

"""P129 sec 8.5: B_6 = 2^6 (m)_6 B universal bound, remainder |r(H)| <= B_6 ||H||_max^3/48, explicit constants on the toy."""
import itertools
import math
import numpy as np
from scipy.optimize import minimize
from common import check, summary, R_of
from headlaw import cov_C, EPS

rng = np.random.default_rng(7)


# ---- polynomial in p (dict exponent-tuple -> coeff); d_j p^a = p^a (a_j - |a| p_j)
def dpoly(poly, j, n):
    out = {}
    for a, c in poly.items():
        s = sum(a)
        if a[j]:
            out[a] = out.get(a, 0.0) + c * a[j]
        b = list(a); b[j] += 1; b = tuple(b)
        out[b] = out.get(b, 0.0) - c * s
    return out


def evalpoly(poly, P):
    tot = 0.0
    for a, c in poly.items():
        tot = tot + c * np.prod(P ** np.array(a), axis=1)
    return tot


def l1_D6(poly, P, n, order=6):
    """sum over all index tuples |d^order f| at each row of P, via multisets with multiplicities."""
    tot = np.zeros(len(P))
    cache = {(): poly}
    for combo in itertools.combinations_with_replacement(range(n), order):
        cur = poly
        for k in range(1, order + 1):
            key = combo[:k]
            if key not in cache:
                cache[key] = dpoly(cache[key[:-1]], combo[k - 1], n)
            cur = cache[key]
        mult = math.factorial(order)
        for j in set(combo):
            mult //= math.factorial(combo.count(j))
        tot += mult * np.abs(evalpoly(cur, P))
    return tot


def rising(m, k):
    return math.prod(range(m, m + k))


print("=== 8.5: sup ||D^6 f||_l1 vs 2^6 (m)_6 B, f = sum c_ij p_i p_j / products of m probabilities ===")
worst = {}
for m in (1, 2, 3, 4):
    bound = 2 ** 6 * rising(m, 6)
    for n in (2, 3, 4):
        best = 0.0
        # monomial products over index tuples, coefficient 1 (B = 1)
        for idx in itertools.combinations_with_replacement(range(n), m):
            a = [0] * n
            for i in idx:
                a[i] += 1
            poly = {tuple(a): 1.0}
            # random + corner + optimised points in the simplex via softmax of logits
            Z = rng.standard_normal((400, n)) * rng.choice([0.5, 1, 2, 4], (400, 1))
            P = np.exp(Z - Z.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
            P = np.vstack([P, np.full((1, n), 1 / n)])
            v = l1_D6(poly, P, n)
            k = int(np.argmax(v)); z0 = np.log(P[k] + 1e-300)
            res = minimize(lambda z: -l1_D6(poly, (np.exp(z - z.max()) / np.exp(z - z.max()).sum())[None, :], n)[0], z0, method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-10, "maxiter": 300})
            best = max(best, v.max(), -res.fun)
        worst[(m, n)] = best
        print(f"  m={m} n={n}: worst sup ||D^6 prod||_l1 found {best:.4g}; bound 2^6(m)_6 = {bound}; ratio found/bound {best / bound:.2e}", flush=True)
check("bound valid for all monomials found", all(worst[(m, n)] <= 2 ** 6 * rising(m, 6) for (m, n) in worst), f"max ratio {max(worst[(m,n)]/(2**6*rising(m,6)) for (m,n) in worst):.2e}")
check("B_6 values 322560 (m=2), 3870720 (m=4)", 2 ** 6 * rising(2, 6) == 322560 and 2 ** 6 * rising(4, 6) == 3870720, f"{2**6*rising(2,6)}, {2**6*rising(4,6)}")
# the 'falling factorial' reading would give different numbers: control
print(f"  control: falling-factorial reading (m)_6 = m(m-1)..: m=2 -> 0 (nonsense); rising reading matches the quoted numbers.")
# contracted f with dense random R, B = max|R|
for n in (3, 4):
    R = rng.standard_normal((n, n)); R = R @ R.T; R /= np.abs(R).max()
    poly = {}
    for i in range(n):
        for j in range(n):
            a = [0] * n; a[i] += 1; a[j] += 1
            poly[tuple(a)] = poly.get(tuple(a), 0) + R[i, j]
    Z = rng.standard_normal((600, n)) * rng.choice([0.5, 1, 2, 4], (600, 1))
    P = np.exp(Z - Z.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
    v = l1_D6(poly, P, n).max()
    print(f"  contracted f=p^T R p, n={n}, max|R|=1: sup found {v:.4g} vs B_6 {2**6*rising(2,6)} (ratio {v/(2**6*rising(2,6)):.2e})")

print("\n=== 8.5: |r(H)| <= B_6 ||H||_max^3/48, exact Gauss-Hermite, f = p_a^T R p_b contraction (n = 2, 3 keys) ===")
x1, w1 = np.polynomial.hermite_e.hermegauss(30); w1 = w1 / w1.sum()


def sm(Z):
    Z = Z - Z.max(-1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(-1, keepdims=True)


def fval(Z, R):
    P = sm(Z)
    return np.einsum("...i,ij,...j->...", P, R, P)


def derivs_at0(n, R, h=0.05):
    """D^2 f(0), D^4 f(0) as tensors via exact polynomial-in-p derivative at p = 1/n."""
    out = {}
    poly = {}
    for i in range(n):
        for j in range(n):
            a = [0] * n; a[i] += 1; a[j] += 1
            poly[tuple(a)] = poly.get(tuple(a), 0) + R[i, j]
    P0 = np.full((1, n), 1 / n)
    for order in (2, 4):
        T = np.zeros((n,) * order)
        for idx in itertools.product(range(n), repeat=order):
            cur = poly
            for j in idx:
                cur = dpoly(cur, j, n)
            T[idx] = evalpoly(cur, P0)[0]
        out[order] = T
    return out


ratio_max = 0.0
for n in (2, 3):
    R = rng.standard_normal((n, n)); R = R @ R.T; R /= np.abs(R).max()
    Dd = derivs_at0(n, R)
    Gm = np.stack(np.meshgrid(*[x1] * n, indexing="ij"), -1).reshape(-1, n)
    Wm = np.prod(np.stack(np.meshgrid(*[w1] * n, indexing="ij"), -1).reshape(-1, n), axis=1)
    f0 = fval(np.zeros(n), R)
    for h_ in (0.3, 1.0, 3.0):
        for trial in range(5):
            G = rng.standard_normal((n, n)); H = G @ G.T
            H *= h_ / np.abs(H).max()
            w_, Q = np.linalg.eigh(H); Hh = (Q * np.sqrt(np.clip(w_, 0, None))) @ Q.T
            Ef = (Wm * fval(Gm @ Hh.T, R)).sum()
            t2 = 0.5 * np.einsum("ij,ij->", Dd[2], H)
            t4 = 0.125 * np.einsum("ijkl,ij,kl->", Dd[4], H, H)
            rem = Ef - f0 - t2 - t4
            bound = 2 ** 6 * rising(2, 6) * h_ ** 3 / 48
            ratio_max = max(ratio_max, abs(rem) / bound)
            if trial == 0:
                print(f"  n={n} ||H||_max={h_}: |r| {abs(rem):.3e} vs bound {bound:.3e} (bound/actual {bound / max(abs(rem), 1e-300):.1e})")
check("|r(H)| <= B_6 ||H||^3/48 on the toy", ratio_max <= 1, f"max |r|/bound {ratio_max:.2e}")
# small-H scaling: |r| ~ h^3
n = 3; R = rng.standard_normal((n, n)); R = R @ R.T; R /= np.abs(R).max()
Dd = derivs_at0(n, R)
Gm = np.stack(np.meshgrid(*[x1] * n, indexing="ij"), -1).reshape(-1, n)
Wm = np.prod(np.stack(np.meshgrid(*[w1] * n, indexing="ij"), -1).reshape(-1, n), axis=1)
G = rng.standard_normal((n, n)); H0 = G @ G.T; H0 /= np.abs(H0).max()
rs = []
for h_ in (0.05, 0.1, 0.2):
    H = H0 * h_
    w_, Q = np.linalg.eigh(H); Hh = (Q * np.sqrt(np.clip(w_, 0, None))) @ Q.T
    rem = (Wm * fval(Gm @ Hh.T, R)).sum() - fval(np.zeros(n), R) - 0.5 * np.einsum("ij,ij->", Dd[2], H) - 0.125 * np.einsum("ijkl,ij,kl->", Dd[4], H, H)
    rs.append(rem)
print(f"  scaling r(h)/h^3 at h=0.05,0.1,0.2: {[f'{r/h**3:.3e}' for r, h in zip(rs, (0.05, 0.1, 0.2))]} (sixth-order coefficient; bound coefficient {2**6*rising(2,6)/48:.0f})")

print("\n=== 8.5 explicit constants on the toy (theta = 1, d = 8, K = R centred, Q = R 2x2 block) ===")
d, th = 8, 1.0
for T in (8, 32, 256):
    C = cov_C(T); R = R_of(C, EPS)
    kmax = 0.0
    for t in range(T):
        Rp = R[: t + 1, : t + 1]
        Hc = np.eye(t + 1) - np.ones((t + 1, t + 1)) / (t + 1)
        kmax = max(kmax, np.abs(Hc @ Rp @ Hc).max())
    k = th ** 2 * kmax
    # worst Q block over pairs (t,s): [[1, R_ts],[R_ts, 1]]
    c = R[np.triu_indices(T, 1)].max()
    Q = np.array([[1, c], [c, 1]])
    trQ, trQ2, trQ3 = np.trace(Q), np.trace(Q @ Q), np.trace(Q @ Q @ Q)
    M4 = (d * trQ) ** 2 + 2 * d * trQ2
    M6 = (d * trQ) ** 3 + 6 * (d * trQ) * (d * trQ2) + 8 * d * trQ3
    B6 = 2 ** 6 * rising(2, 6) * 1.0            # B = max|R| = 1
    val_coef = B6 * k ** 3 * M6 / (48 * d ** 6)
    der_K = B6 * k ** 2 * M6 / (16 * d ** 6)     # per unit delta k
    der_Q = 5 * B6 * k ** 3 * M4 / (16 * d ** 5)
    # delta k <= theta^2 ||dK_cent||_max <= 2 ||dK||_max   (centring by the row mean: |dK_cent| <= 4 max|dK| worst case; 2 for PSD-type)
    print(f"  T={T}: ||K_cent||_max {kmax:.4f} (k {k:.4f}), M4 {M4:.1f}, M6 {M6:.1f}; |delta| <= {val_coef:.2f} (entries are O(1)!); "
          f"|D_K delta| <= {der_K:.2f} * dk ; |D_Q delta| <= {der_Q:.1f} * ||dQ||_entrywise1")
    print(f"      per-entry K-Lipschitz (dk <= 2||dC||_max, centring) ~ {2 * der_K:.1f} per unit max-norm change; with alpha^2 = 1/4: {0.5 * der_K:.1f};  closure Jacobian norm 1.3; measured ||D(F-F~)|| 1e-4..3e-4")
    # aggregate Frobenius->Frobenius over all T^2 entries, each entry bounded by 2 der_K ||dC||_max <= 2 der_K ||dC||_F
    agg = 0.25 * (2 * der_K + 2 * der_Q) * T
    print(f"      aggregate over T^2 entries (alpha^2 = 1/4, K and Q parts, ||dC||_max <= ||dC||_F): z <= {agg:.1f}")
summary()

"""Exact rational checks of every certificate in T2b.md (Fractions only; scipy only to re-find the LP values)."""
from fractions import Fraction as F
import numpy as np
from scipy.optimize import linprog


def pos(x):
    return x if x > 0 else F(0)


def primal_ok(pairs, d, delta, sigma):
    """((A^(m)-I)delta)_i + e_im >= sigma for every pair, 0 <= delta <= d."""
    assert all(0 <= delta[j] <= d[j] for j in range(len(d)))
    return all(sum(A[j] * delta[j] for j in range(len(d))) - delta[i] + e >= sigma for i, A, e, _ in pairs)


def dual_value(pairs, d, y):
    """y in the simplex over pairs; value sum_j d_j w_j^+ + sum y e, w = sum y (A^(m) - I)_{i.}."""
    assert all(v >= 0 for v in y) and sum(y) == 1
    N = len(d)
    w = [F(0)] * N
    for (i, A, e, _), v in zip(pairs, y):
        for j in range(N):
            w[j] += v * (A[j] - (1 if j == i else 0))
    return sum(d[j] * pos(w[j]) for j in range(N)) + sum(v * p[2] for p, v in zip(pairs, y))


def supersolution_ok(pairs, d, s, w):
    """w in [-d, 0]; for i with w_i < 0: s + A^(m)_i . w - e_im <= w_i for every m."""
    assert all(-d[j] <= w[j] <= 0 for j in range(len(d)))
    return all(s + sum(A[j] * w[j] for j in range(len(d))) - e <= w[i] for i, A, e, _ in pairs if w[i] < 0)


def gamma_env(Pterms, lam, Aprime, eprime, d, w):
    """gamma = e' - sum lam e - sum_j (A'-Abar)_j^+ w_j - sum_j (Abar-A')_j^+ d_j  (w = 0: box version)."""
    N = len(d)
    Abar = [sum(l * A[j] for l, (A, e) in zip(lam, Pterms)) for j in range(N)]
    ebar = sum(l * e for l, (A, e) in zip(lam, Pterms))
    return eprime - ebar - sum(pos(Aprime[j] - Abar[j]) * w[j] for j in range(N)) - sum(pos(Abar[j] - Aprime[j]) * d[j] for j in range(N))


def lp_value(pairs, d):
    """max sigma s.t. (A^(m)-I)delta + e >= sigma, 0 <= delta <= d (float, to confirm the certificates)."""
    N = len(d)
    c = np.zeros(N + 1)
    c[-1] = -1
    Aub, bub = [], []
    for i, A, e, _ in pairs:
        row = [-(A[j] - (1 if j == i else 0)) for j in range(N)] + [1]
        Aub.append(row)
        bub.append(e)
    r = linprog(c, A_ub=np.array(Aub, float), b_ub=np.array(bub, float),
                bounds=[(0, float(dj)) for dj in d] + [(None, None)])
    return -r.fun


def report(name, ok):
    print(f"{name}: {'OK' if ok else 'FAIL'}")
    assert ok


if __name__ == "__main__":
    # CE-A: x' = zeta x^2 + n^-3, d = 1.  pairs (i, A_row, e, label)
    ceA = [(0, [F(2)], F(0), "U"), (0, [F(0)], F(3), "P")]
    d = [F(1)]
    report("CE-A sigma*_all = 1 primal", primal_ok(ceA, d, [F(1)], F(1)))
    report("CE-A sigma*_all = 1 dual", dual_value(ceA, d, [F(1), F(0)]) == 1)
    P = [p for p in ceA if p[3] == "P"]
    report("CE-A sigma*_P = 3 primal", primal_ok(P, d, [F(0)], F(3)))
    report("CE-A sigma*_P = 3 dual", dual_value(P, d, [F(1)]) == 3)
    report("CE-A box gamma = -3 < 0 (Dom fails)", gamma_env([([F(0)], F(3))], [F(1)], [F(2)], F(0), d, [F(0)]) == -3)
    print("  LP check:", lp_value(ceA, d), lp_value(P, d))

    # Dom_env example: row0: P n^-1, U x0 x1^2; row1: P n^-10; d = (2, 5)
    ex = [(0, [F(0), F(0)], F(1), "P"), (0, [F(1), F(2)], F(0), "U"), (1, [F(0), F(0)], F(10), "P")]
    d = [F(2), F(5)]
    P = [p for p in ex if p[3] == "P"]
    report("Env sigma*_P = 1 primal", primal_ok(P, d, [F(0), F(0)], F(1)))
    report("Env sigma*_P = 1 dual", dual_value(P, d, [F(1), F(0)]) == 1)
    report("Env sigma*_all = 1 primal", primal_ok(ex, d, [F(0), F(5)], F(1)))
    s, w = F(2), [F(0), F(-5)]
    report("Env supersolution at s=2, w=(0,-5)", supersolution_ok(ex, d, s, w))
    g_env = gamma_env([([F(0), F(0)], F(1))], [F(1)], [F(1), F(2)], F(0), d, w)
    g_box = gamma_env([([F(0), F(0)], F(1))], [F(1)], [F(1), F(2)], F(0), d, [F(0), F(0)])
    report(f"Env gamma_env = {g_env} > 0, box gamma = {g_box} < 0", g_env == 9 and g_box == -1)
    # (G1) on the same envelope: A' - e_1 = (0, 2) >= 0, gamma_G1 = e' - s - sum (A' - e_1)_j w_j; box: -s < 0
    g1 = F(0) - s - (F(0) * w[0] + F(2) * w[1])
    report(f"Env gamma_G1 = {g1} > 0 (Example 2.3 is (G1)-certified too)", g1 == 8)
    print("  LP check:", lp_value(ex, d), lp_value(P, d))

    # Log certificate for R2-G Ex (c): A = [[0,2],[1,1]], d = (1,10), sigma = 1, row i = 1 (0-based), kappa = (1+s)/2
    exc = [(0, [F(0), F(2)], F(0), "P"), (1, [F(1), F(1)], F(0), "P")]
    d = [F(1), F(10)]
    report("Ex(c) sigma* = 1 primal (delta = (1,1))", primal_ok(exc, d, [F(1), F(1)], F(1)))
    report("Ex(c) sigma* = 1 dual (y = e_2)", dual_value(exc, d, [F(0), F(1)]) == 1)
    s = F(11, 10)
    kap = (1 + s) / 2
    w = [F(-1), -kap]
    report("Ex(c) row-0 supersolution at s = 11/10 with w = (-1, -21/20)", s + 2 * w[1] <= w[0] and w[0] >= -d[0])
    A1, e1 = exc[1][1], exc[1][2]
    report("Ex(c) linear phase: A_11 >= 1 and -e + A_10 w_0 - (A_11-1) kappa <= -1", A1[1] >= 1 and -e1 + A1[0] * w[0] - (A1[1] - 1) * kap <= -1)
    print(f"  log coefficient lower bound (d_2 - kappa)/(c+ b) -> {d[1] - kap} (kappa -> 1 gives 9 = exact limit)")

    # Slaving example reduced system x2' ~ x2^2/kappa^2: d2 = 1 -> sigma = 1
    red = [(0, [F(2)], F(0), "P")]
    report("Slaved reduction sigma* = 1 (delta = 1)", primal_ok(red, [F(1)], [F(1)], F(1)) and dual_value(red, [F(1)], [F(1)]) == 1)

"""Exact (Fraction) re-derivation of T2b certificates, written independently of certs.py.
Rows 0-based. A pair is (row, A-row, e)."""
from fractions import Fraction as F
from itertools import product


def pos(v):
    return v if v > 0 else F(0)


def env_ok(pairs, d, s, w):
    return all(-d[j] <= w[j] <= 0 for j in range(len(d))) and all(
        s + sum(a * wj for a, wj in zip(A, w)) - e <= w[i] for (i, A, e) in pairs if w[i] < 0)


def gD_minimax(Pi, Ap, ep, d, w, grid=40):
    """max over lambda (grid on the simplex, |Pi| <= 2) of min over box vertices -- equals the gamma_D formula."""
    best = None
    for k in range(grid + 1):
        lam = [F(k, grid), 1 - F(k, grid)] if len(Pi) == 2 else [F(1)]
        Ab = [sum(l * A[j] for l, (A, e) in zip(lam, Pi)) for j in range(len(d))]
        eb = sum(l * e for l, (A, e) in zip(lam, Pi))
        val = min(sum((Ab[j] - Ap[j]) * v[j] for j in range(len(d))) - eb + ep
                  for v in product(*[(-d[j], w[j]) for j in range(len(d))]))
        formula = ep - eb - sum(pos(Ap[j] - Ab[j]) * w[j] for j in range(len(d))) - sum(pos(Ab[j] - Ap[j]) * d[j] for j in range(len(d)))
        assert val == formula, (val, formula)
        best = val if best is None else max(best, val)
        if len(Pi) == 1:
            break
    return best


def g1(i, Ap, ep, s, w):
    assert Ap[i] >= 1
    return ep - s - sum((Ap[j] - (j == i)) * w[j] for j in range(len(w)))


def g0(i, Ap, ep, s, w, d):
    return ep - s - d[i] - sum(Ap[j] * w[j] for j in range(len(w)))


# Example 2.3: row0: P n^-1, U x0 x1^2; row1: P n^-10; d = (2,5)
d = [F(2), F(5)]
P = [(0, [F(0), F(0)], F(1)), (1, [F(0), F(0)], F(10))]
U = (0, [F(1), F(2)], F(0))
s, w = F(2), [F(0), F(-5)]
print("Ex 2.3 envelope ok:", env_ok(P + [U], d, s, w))
print("Ex 2.3 gamma_D (box) =", gD_minimax([P[0][1:]], U[1], U[2], d, [F(0), F(0)]),
      " gamma_D (env) =", gD_minimax([P[0][1:]], U[1], U[2], d, w), " gamma_G1 (env) =", g1(0, U[1], U[2], s, w),
      " -> (G1) also certifies Example 2.3")

# CE-B: row0: P x1 (e=0), U x0 n^-3/2; row1: P n^-1; d = (1,3)
d = [F(1), F(3)]
P = [(0, [F(0), F(1)], F(0)), (1, [F(0), F(0)], F(1))]
U = (0, [F(1), F(0)], F(3, 2))
for s in [F(3, 5), F(9, 10), F(7, 5)]:
    ws = [[F(0), F(0)], [F(0), s - 1]] if s < 1 else [[F(0), F(0)]]
    for w in ws:
        print(f"CE-B s={s} w={w}: envelope {env_ok(P + [U], d, s, w)}, gamma_D={gD_minimax([P[0][1:]], U[1], U[2], d, w)}, gamma_G1={g1(0, U[1], U[2], s, w)}")
# any envelope with w0 < 0 needs s + w1 <= w0 < 0 and w1 >= s - 1 (row1), i.e. s < 1/2: so for s > 1/2, w0 = 0.

# R2-G Ex (c): row0: x1^2; row1: x0 x1; d = (1,10). Thm 4.3 with s_bar = 1 + t, kappa = (1 + s_bar)/2
d = [F(1), F(10)]
pairs = [(0, [F(0), F(2)], F(0)), (1, [F(1), F(1)], F(0))]
for t in [F(1, 10), F(1, 100), F(1, 1000)]:
    sb = 1 + t
    kap = (1 + sb) / 2
    w = [F(-1), -kap]
    ok1 = sb + 2 * w[1] - 0 <= w[0]
    ell = -0 + 1 * w[0] - (1 - 1) * kap
    print(f"Ex(c) s_bar={sb}: (1) {ok1}, (2) A_11=1, ell={ell} <= -1: {ell <= -1}; coefficient d2 - kappa = {d[1] - kap}")

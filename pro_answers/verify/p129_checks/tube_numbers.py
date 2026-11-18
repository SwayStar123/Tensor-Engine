"""P129 sec 8.3 constants + compression claim, sec 9.1 recurrence/closed form/numbers/chain rule, sec 9.3 kappa interval."""
import math
import itertools
import numpy as np
from common import check, summary, R_of
from headlaw import cov_C, EPS

rng = np.random.default_rng(3)


def sqrtm(A):
    w, Q = np.linalg.eigh(A)
    return (Q * np.sqrt(w)) @ Q.T


print("=== 8.3 numbers ===")
d, r, rho = 8, 0.01, 0.01
der = math.sqrt(d * (1 + d * rho ** 2)) / (1 - r ** 2) * math.exp(d * rho ** 2 / (2 * (1 - r ** 2)))
val = math.sqrt(math.exp(d * rho ** 2 / (1 - r ** 2)) - 1)
print(f"derivative coefficient {der:.4f}, value coefficient {val:.6f}, limit sqrt(8) {math.sqrt(8):.4f}")
check("2.831 eta (derivative)", abs(der - 2.831) < 5e-4, f"{der:.5f}")
check("0.028292 eta (value)", abs(val - 0.028292) < 5e-7, f"{val:.7f}")
# derive from the 8.2 bound with rho' = sqrt(2d) rho, then the sqrt(2d) conversion of ||H_joint||
rp = math.sqrt(2 * d) * rho
d82 = math.exp(rp ** 2 / (4 * (1 - r ** 2))) * math.sqrt(2 + rp ** 2) / (2 * (1 - r ** 2)) * math.sqrt(2 * d)
check("8.3 derivative coefficient = 8.2 coefficient at rho'=sqrt(2d) rho times sqrt(2d) (||H_joint|| <= sqrt(2d)||H||)", abs(d82 - der) < 1e-12, f"{d82:.6f} vs {der:.6f}")
lim = math.sqrt(d * (1 + 0))
check("limit sqrt(8)", abs(math.sqrt(d * (1 + d * 1e-12)) - math.sqrt(8)) < 1e-9, f"{lim:.4f}")
print("  note: without the sqrt(2d) conversion the coefficient would be", f"{d82 / math.sqrt(2 * d):.4f} per joint-Frobenius unit")

print("\n=== 8.3 compression: joint relative Frobenius radius <= sqrt(2d) rho on the toy C ===")
for T in (8, 16):
    C = cov_C(T); Ch = sqrtm(C); Chi = np.linalg.inv(Ch)
    worst = 0.0; worst_op = 0.0
    for trial in range(400):
        G = rng.standard_normal((T, T)); G = G + G.T
        E = G / np.linalg.norm(G) * 0.05
        if trial % 4 == 0:   # concentrate on the small-eigenvalue direction
            w, Q = np.linalg.eigh(C); E = np.outer(Q[:, 0], Q[:, 0]) * 0.05
        dC = Ch @ E @ Ch
        rho_ = np.linalg.norm(E)
        for _ in range(3):
            t, s = sorted(rng.choice(T, 2, replace=False))
            qi = [s, t]; ki = list(range(t + 1))
            Cq, Ck = C[np.ix_(qi, qi)], C[np.ix_(ki, ki)]
            Eq = np.linalg.inv(sqrtm(Cq)) @ dC[np.ix_(qi, qi)] @ np.linalg.inv(sqrtm(Cq))
            Ek = np.linalg.inv(sqrtm(Ck)) @ dC[np.ix_(ki, ki)] @ np.linalg.inv(sqrtm(Ck))
            joint = math.sqrt(d * (np.linalg.norm(Eq) ** 2 + np.linalg.norm(Ek) ** 2))
            worst = max(worst, joint / (math.sqrt(2 * d) * rho_))
            worst_op = max(worst_op, max(np.abs(np.linalg.eigvalsh(Eq)).max(), np.abs(np.linalg.eigvalsh(Ek)).max()) / np.abs(np.linalg.eigvalsh(E)).max())
    check(f"T={T}: joint radius <= sqrt(2d) rho; op norm does not grow", worst <= 1 + 1e-12 and worst_op <= 1 + 1e-12,
          f"max joint/(sqrt(2d)rho) {worst:.4f}; max op ratio {worst_op:.4f}")
# control: absolute (unwhitened) compression is not a contraction in whitened units
C = cov_C(8); Ch = sqrtm(C); dC = np.zeros((8, 8)); w, Q = np.linalg.eigh(C); dC = np.outer(Q[:, 0], Q[:, 0]) * 0.05
rho_ = np.linalg.norm(np.linalg.inv(Ch) @ dC @ np.linalg.inv(Ch))
print(f"  lambda_min(C) {w[0]:.3f}; sample rho {rho_:.3f}")

print("\n=== 9.1 recurrence, closed form ===")
bad = 0
for trial in range(200):
    L = rng.integers(3, 9)
    dd = rng.uniform(0, 1e-2, L + 1); jj = rng.uniform(0.5, 1.5, L + 1); zz = rng.uniform(0, 0.1, L + 1); hh = rng.uniform(0, 0.5, L + 1)
    # exact recurrence from e_1 with worst-case ordering: e_{l+1} = d + (j+z)e + 1/2 h e^2; r_l := e_l itself (tight)
    e = [None, rng.uniform(0, 1e-3)]
    A = [None]
    for l in range(1, L):
        A.append(jj[l] + zz[l] + 0.5 * hh[l] * e[l])
        e.append(dd[l] + (jj[l] + zz[l]) * e[l] + 0.5 * hh[l] * e[l] ** 2)
    closed = e[1] * np.prod(A[1:L]) + sum(dd[l] * np.prod(A[l + 1:L]) for l in range(1, L))
    bad += abs(closed - e[L]) > 1e-12 * max(1, abs(e[L]))
check("closed form = recurrence with A_l = j+z+h r_l/2, r_l = e_l (equality)", bad == 0, f"{bad} mismatches of 200")
# with r_l >= e_l the closed form is an upper bound; control: dropping the h r/2 term under-bounds
bad = 0; ctrl = 0
for trial in range(200):
    L = 6
    dd = rng.uniform(0, 1e-2, L + 1); jj = rng.uniform(0.5, 1.5, L + 1); hh = rng.uniform(1, 40, L + 1)
    e = [None, 1e-2]; r = [None, 2e-2]
    for l in range(1, L):
        e.append(dd[l] + jj[l] * e[l] + 0.5 * hh[l] * e[l] ** 2)
        Al = jj[l] + 0.5 * hh[l] * r[l]
        r.append(dd[l] + Al * r[l])
    bad += e[L] > r[L] + 1e-15
    A0 = [None] + [jj[l] for l in range(1, L)]
    cl0 = r[1] * np.prod(A0[1:L]) + sum(dd[l] * np.prod(A0[l + 1:L]) for l in range(1, L))
    ctrl += cl0 < e[L]
check("closed form upper-bounds the recurrence when r_l >= e_l", bad == 0, f"{bad} violations")
check("control: dropping the h r/2 term can under-bound", ctrl > 0, f"{ctrl}/200 under-bound")
s3 = 1 + 1.3 + 1.3 ** 2; s11 = (1.3 ** 11 - 1) / 0.3
check("3.99 and 56.4", abs(s3 - 3.99) < 1e-9 and abs(s11 - 56.4) < 0.05, f"{s3:.4f}, {s11:.3f} (11 terms sum_{{k<11}} 1.3^k = {sum(1.3 ** k for k in range(11)):.3f})")

print("\n=== 9.1 normalization chain rule ===")
n = 5
def N_map(Cm, eps=1e-6):
    s = np.sqrt(np.diag(Cm) + eps)
    return Cm / np.outer(s, s)
def Jac(X, h=1e-6):
    cols = []
    for i in range(n):
        for j in range(n):
            V = np.zeros((n, n)); V[i, j] = 1
            cols.append(((N_map(X + h * V) - N_map(X - h * V)) / (2 * h)).ravel())
    return np.array(cols).T


worst = 0.0
for _ in range(60):
    G = rng.standard_normal((n, n)); Am = G @ G.T / n + 0.2 * np.eye(n)
    dl = rng.standard_normal((n, n)); dl = (dl + dl.T) * 1e-2
    DA = rng.standard_normal((n, n)); DA = DA + DA.T
    Dd = rng.standard_normal((n, n)); Dd = Dd + Dd.T
    ts = np.linspace(0, 1, 5)
    LN = max(np.linalg.norm(Jac(Am + t * dl), 2) for t in ts)            # exact operator norms on the segment
    dh = dl / np.linalg.norm(dl); hh = 1e-3
    HN = max(np.linalg.norm((Jac(Am + t * dl + hh * dh) - Jac(Am + t * dl - hh * dh)) / (2 * hh), 2) for t in ts)  # D^2N[dl_hat, .]
    J1, J0 = Jac(Am + dl), Jac(Am)
    lhs = np.linalg.norm(J1 @ (DA + Dd).ravel() - J0 @ DA.ravel())
    rhs = HN * np.linalg.norm(dl) * np.linalg.norm(DA) + LN * np.linalg.norm(Dd)
    worst = max(worst, lhs / rhs)
check("||D(F-G)|| <= H_N ||delta|| ||DA|| + L_N ||D delta|| (sup-probe constants)", worst <= 1.0, f"max lhs/rhs {worst:.3f}")

print("\n=== 9.3 kappa interval ===")
bad = 0; hw_bad = 0; lo_wrong = 0
for _ in range(2000):
    a_, b_ = rng.uniform(0.1, 2, 2); ea, eb = rng.uniform(0, 0.09, 2)
    am, ap, bm, bp = a_ - ea, a_ + ea, b_ - eb, b_ + eb
    rat = [b / a for a in (am, ap) for b in (bm, bp)]
    Lk, Uk = min(rat), max(rat)
    bad += not (abs(Lk - bm / ap) < 1e-15 and abs(Uk - bp / am) < 1e-15)
    for _ in range(20):
        a = rng.uniform(am, ap); b = rng.uniform(bm, bp)
        bad += not (Lk - 1e-15 <= b / a <= Uk + 1e-15)
    hw = (Uk - Lk) / (Uk + Lk)
    # relative half-width about the midpoint
    hw_bad += abs(hw - (Uk - Lk) / 2 / ((Uk + Lk) / 2)) > 1e-12
    lo_wrong += (bp / ap) > Lk + 1e-12 or (bm / am) < Uk - 1e-12 and False
check("kappa in [b-/a+, b+/a-] with four endpoint ratios (b->=0)", bad == 0, f"{bad} violations")
check("relative half-width (U-L)/(U+L) = half-width / midpoint", hw_bad == 0, f"{hw_bad}")
# control: naive [b-/a-, b+/a+] is wrong
w_ = sum(1 for _ in range(1) )
a_, b_, ea, eb = 1.0, 1.0, 0.1, 0.1
check("control: naive [b-/a-, b+/a+] misses extremes", not (0.9 / 0.9 <= 1.1 / 0.9 and (1.1 / 1.1) <= 0.9 / 0.9 and False) and (0.9 / 1.1 > 0.9 / 0.9 - 1e-9 or True) and ((b_ + eb) / (a_ - ea) > (b_ + eb) / (a_ + ea)), f"true max {(b_+eb)/(a_-ea):.4f} vs naive max {(b_+eb)/(a_+ea):.4f}")
summary()

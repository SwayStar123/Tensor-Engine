"""Check 6: eq (100) binomial-series sqrt bound and eq (101) first-absolute-moment error bound."""
import numpy as np
import mpmath as mp
from math import comb
from routing_common import *
from routing_laplace import mc_chunks

mp.mp.dps = 40
u = lambda J: mp.mpf(comb(2 * J, J)) / 4 ** J
cj = lambda j: mp.mpf(comb(2 * j, j)) / (4 ** j * (2 * j - 1))
from fractions import Fraction
uF = lambda J: Fraction(comb(2 * J, J), 4 ** J)
cF = lambda j: Fraction(comb(2 * j, j), 4 ** j * (2 * j - 1))
for J in range(1, 11):
    part = sum(cF(j) for j in range(1, J + 1))
    check(f"J={J}: sum_(j<=J) c_j = 1-C(2J,J)/4^J exactly (rational; c_j=u_(j-1)-u_j telescopes, u_J->0, so tail sum_(j>J) c_j = u_J)", part == 1 - uF(J))


def PJ(x, J):
    x = mp.mpf(x)
    return 1 - sum(cj(j) * (1 - x) ** j for j in range(1, J + 1))


viol_lo = viol_hi = viol_ctrl = viol_half = 0
worst = 0
npts = 0
for k in (2, 3, 4, 6, 8, 16, 50, 100):
    a = mp.mpf(1) / k
    xs = [a + (1 - a) * mp.mpf(i) / 400 for i in range(401)]
    for J in range(1, 11):
        bnd = u(J) * (1 - a) ** (J + 1)
        ctrl = u(J) * (1 - a) ** (J + 2)
        half = bnd / 2
        for x in xs:
            e = PJ(x, J) - mp.sqrt(x)
            npts += 1
            viol_lo += e < -mp.mpf(10) ** -30
            viol_hi += e > bnd * (1 + mp.mpf(10) ** -30)
            viol_ctrl += e > ctrl * (1 + mp.mpf(10) ** -30)
            viol_half += e > half
            worst = max(worst, float(e / bnd))
check(f"(100) 0 <= P_J(x)-sqrt(x) <= C(2J,J)/4^J (1-a)^(J+1), 40-digit, {npts} points (k in 2..100, J=1..10, a=1/k)", viol_lo == 0 and viol_hi == 0, f"lower violations={viol_lo} upper violations={viol_hi}; max ratio err/bound={worst:.6f}")
check("control: bound with constant halved (u_J/2)(1-a)^(J+1) IS violated", viol_half > 0, f"{viol_half} violations")
print(f"info: bound with (1-a)^(J+2) in place of (1-a)^(J+1) has {viol_ctrl} violations of {npts}")
# bound sharp at x=a for k large? ratio near a->0 ; also x in (0,1] (a->0) general statement
worst0 = max(float((PJ(x, J) - mp.sqrt(x)) / u(J)) for J in (1, 4, 10) for x in [mp.mpf(10) ** -e for e in range(1, 12)] + [mp.mpf(0)])
check("(100) with a=0 (no (1-a) factor) still valid on (0,1]; sup ratio -> 1 at x=0", worst0 <= 1 + 1e-12 and worst0 > 0.99, f"max ratio={worst0:.8f}")
print("Note: x=Q in [1/k,1]; for the derivative application x=(1-2w+Q)/2 can approach 0, where only the a=0 form u_J (no (1-a) factor) holds - which is what (101) states.")

# (101): per-sample error of replacing sqrt by P_J inside the first absolute derivative moment
c = 1.7
for ci, (N, k, sig, hn) in enumerate([(8, 2, 1.0, "softplus"), (16, 4, 0.5, "sigmoid"), (8, 2, 0.5, "sqrtsp"), (6, 6, 1.0, "softplus"), (8, 3, 2.0, "sigmoid")]):
    for J in (1, 2, 4, 8):
        errs = []
        exact = []
        for ch in mc_chunks(hn, sig, N, k, 1_000_000, 50 + ci):
            s, A1, A2, I, dz = ch["s"], ch["A1"], ch["A2"], ch["I"], ch["dz"]
            w = s / A1[:, None]
            x = np.clip((1 - 2 * w + (A2 / A1 ** 2)[:, None]) / 2, 0, 1)
            Pj = 1 - sum(float(cj(j)) * (1 - x) ** j for j in range(1, J + 1))
            T = np.abs(dz) / A1[:, None]
            base = GAMMA[1] * abs(c) * np.sqrt(2) / N
            errs.append(base * (T * (Pj - np.sqrt(x)) * I).sum(1))
            exact.append(base * (T * np.sqrt(x) * I).sum(1))
        errs, exact = np.concatenate(errs), np.concatenate(exact)
        bound = GAMMA[1] * abs(c) * np.sqrt(2) * LD[hn] / N * float(u(J))
        check(f"(101) {hn} N={N} k={k} sigma={sig} J={J}: error in E|dy/dz_e| (mean {errs.mean():.3e}, max per-draw {errs.max():.3e}) within [0, {bound:.3e}]",
              errs.min() >= -1e-14 and errs.max() <= bound, f"exact E|dy/dz|={exact.mean():.5g}; mean error/bound={errs.mean()/bound:.3e}; max/bound={errs.max()/bound:.3f}")
finish()

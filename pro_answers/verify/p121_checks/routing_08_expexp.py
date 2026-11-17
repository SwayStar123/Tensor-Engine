"""Remark after (93): h(z)=exp(-exp(-z)) makes inverse selected-sum moments infinite. Check what is and is not infinite."""
import numpy as np
from scipy.integrate import quad
from scipy.stats import norm
from routing_common import *

sig, N = 1.0, 4
print("Exact lower bound: k h(z_max) >= A1 >= h(z_max)  =>  E A1^-q >= k^-q E h(z_max)^-q,  E h(z_max)^-q = int N phi Phi^(N-1) exp(q e^-t) dt.")
for q in (1, 2):
    vals = []
    for T in (2, 4, 6, 8, 10, 12):
        lg = np.log(N) + norm.logpdf(-T, scale=sig) + (N - 1) * norm.logcdf(-T, scale=sig) + q * np.exp(T)
        vals.append(lg)
        print(f"   q={q}  log integrand at t=-{T}: {lg:12.2f}  (phi*Phi^(N-1) is e^-{(N)*T*T/2:.0f}-ish, exp(q e^T)={q*np.exp(T):.1f} in the exponent)")
    check(f"q={q}: log integrand -> +inf as t->-inf (exponent q e^T beats -N T^2/2), so E A1^-{q} = inf for every k", vals[-1] > vals[-2] > vals[-3] and vals[-1] > 1000)
# (89): E A_r/A1^r <= 1 finite;  (88): Q in [1/k,1] bounded => finite.  (91): >= (k-1)E A1^-2 = inf for k>=2.
print("(88),(89): Q=A2/A1^2 in [1/k,1] and A_r/A1^r <= 1 for positive h, so they stay finite for this h (claim after (93) concerns only inverse-sum moments).")
print("(91): A2>=A1^2/k => (k-2)/A1^2 + k A2/A1^4 >= (k-1)/A1^2, expectation infinite for k>=2 (score derivative d=1). At k=1 it vanishes identically.")
# z-chain derivative for this h: d = h e^-z, d/A1 = w e^-z  -> finite moments although L_d = sup e^-z = inf
for (k, M) in [(2, 10 ** 5), (2, 10 ** 6), (2, 10 ** 7)]:
    rng = np.random.default_rng(1)
    z = sig * rng.standard_normal((M, N))
    h = np.exp(-np.exp(-np.clip(z, -30, None)))
    I = topk_mask(z, k)
    s = h * I
    A1 = s.sum(1)
    w = s / A1[:, None]
    Y = rng.standard_normal((M, N))
    dz_over_A = w * np.exp(-z)
    f = dz_over_A[:, 0] * (Y[:, 0] - (w * Y).sum(1))
    m2, se2 = stat(f ** 2)
    print(f"   k={k} M={M:.0e}: E(dy/dz_0)^2 (c=1) = {m2:.5g} +- {se2:.2g}   (stable => finite)")
H1 = lambda t: sum(__import__('math').comb(N - 1, j) * (1 - norm.cdf(t)) ** j * norm.cdf(t) ** (N - 1 - j) for j in range(k))
bound = 2 * quad(lambda t: norm.pdf(t) * np.exp(-2 * t) * H1(t), -40, 40, epsabs=1e-13)[0] / N
check("z-chain second moment finite: <= (2/N) int phi e^(-2t) H_(N,k) (finite Gaussian integral)", m2 < bound, f"MC={m2:.4g} <= bound={bound:.4g}")
finish()

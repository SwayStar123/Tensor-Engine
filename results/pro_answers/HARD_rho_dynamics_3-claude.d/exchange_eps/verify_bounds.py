"""Check Theorem A_eps's inequalities on the recursion (NUMERICAL; not an input to the proofs)."""
import numpy as np, itertools
from math import sqrt, pi, erf
from rec_eps import recursion
K0, P1 = 0.0861214, erf(1 / sqrt(2))
worst = dict(sign=0.0, rho=np.inf, step=np.inf, tau=np.inf, pair=np.inf, diag_up=np.inf, diag_lo=np.inf)
cnt = 0
for (s1, s2), (h1, h2), c, L, (ea, eb) in itertools.product(((1, 1), (1.2, 1.3), (0.5, 2.0)), ((0, .7), (.5, .7), (3, 3), (.05, .05)),
                                                (0.05, 0.5, 2.0), (4, 16), ((.01, .01), (1, 1), (10, 10), (.01, 10), (10, .01))):
    o = recursion(L, c, h1, h2, ea, eb, s1, s2); cnt += 1
    e1, e2 = h1 / s1, h2 / s2
    el = eb / (s1 * np.sqrt(o["p"][1:]))                     # e_l, l = 1..L
    emax = el.max()
    Cd = s1**2 * s2**2 * (1 + (1 + e1 / sqrt(pi))**2) * (1 + (1 + e2 / sqrt(2))**2)
    c1 = sqrt(2) / 3 * K0**2 * P1**2 * e2**2 / ((1 + (1 + e1 / sqrt(pi))**2) * (1 + (1 + e2 / sqrt(2))**2) * (1 + emax)**2)
    worst["sign"] = max(worst["sign"], o["nus"].max(), o["mus"].max())
    worst["rho"] = min(worst["rho"], o["rho1"] / c1)
    step = c * L * h2 * s1 * (2 * K0 * P1 / 3) / (1 + emax)
    worst["step"] = min(worst["step"], abs(o["rU"]) / step)
    worst["tau"] = min(worst["tau"], (o["taus"] * np.sqrt(o["p"][1:]) * (1 + el) / (s1 * K0 * P1)).min())
    DG = o["G"] / c**2; diag = np.diag(DG).copy()
    worst["diag_up"] = min(worst["diag_up"], (Cd / diag).min()); worst["diag_lo"] = min(worst["diag_lo"], (diag / (s1**2 * s2**2 / (4 * pi))).min())
    for l in range(L):
        for k in range(l):
            r = sqrt(o["q"][k + 1] / o["q"][l + 1])
            lb = h2**2 * s1**2 * K0**2 * P1**2 * r / ((1 + el[k]) * (1 + el[l]))
            worst["pair"] = min(worst["pair"], DG[k, l] / lb)
print(cnt, "configurations")
print("max over configs of max_l(nu_l, mu_l) (must be <= 0):", worst["sign"])
print("min rho1 / c1_eps (must be >= 1):", worst["rho"])
print("min |<r,sum U>| / bound (>= 1):", worst["step"])
print("min tau_l / bound (>= 1):", worst["tau"])
print("min E[D_l D_l'] / bound (>= 1):", worst["pair"])
print("min C_d / diag (>= 1):", worst["diag_up"], " min diag / (sigma1^2 sigma2^2/(4 pi)) [Lemma 3e lower bound, >= 1]:", worst["diag_lo"])

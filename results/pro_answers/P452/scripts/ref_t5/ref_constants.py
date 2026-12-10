"""Referee P452 T5: exact constants, independent of the author's scripts (mpmath / sympy only).
Checks: kappa_2, kappa_3, E3 step-3 Adam weight, chi-bars, Model T rho-bar_3 limits, Ex Z orthant law,
odd-d product sign law, Prop 4.2 algebra, Thm 6 constant C_m (closed form vs extremal history)."""
import mpmath as mp
import sympy as sp
import numpy as np

mp.mp.dps = 30
phi = lambda x: mp.npdf(x)
Phi = lambda x: mp.ncdf(x)


def w(beta, m):
    """bias-corrected weights a_l (l = 1..m) for one beta (0**0 = 1)."""
    return [(1 - beta) * beta ** (m - l) / (1 - beta ** m) if beta > 0 else (1.0 if l == m else 0.0)
            for l in range(1, m + 1)]


b1, b2 = mp.mpf("0.9"), mp.mpf("0.999")
a3, bb3 = w(b1, 3), w(b2, 3)
print("kappa2 =", mp.sqrt(1 + b2) / (1 + b1))
k3 = (1 - b1 ** 2) / (1 - b1 ** 3) * mp.sqrt((1 - b2 ** 3) / (1 - b2 ** 2))
print("kappa3 =", k3, " (direct sum of weights:", (a3[1] + a3[2]) / mp.sqrt(bb3[1] + bb3[2]), ")")
print("E3 step-3 Adam limit -a2/sqrt(b2) at m=3:", -a3[1] / mp.sqrt(bb3[1]))

# E3 chi-bars, t = 0.7
t = mp.mpf("0.7")
chi1 = t * (1 + mp.sqrt(2 / mp.pi)) - 1
chi2 = 2 * t * (phi(0) - phi(t)) - 1
print("E3: chi1 =", chi1, " gamma1 =", chi1 * t / 2, " chi2 =", chi2,
      " (check E[R 1(-t<R<0)] =", mp.quad(lambda r: r * phi(r), [-t, 0]), "= -(phi0-phi t) =", -(phi(0) - phi(t)), ")")

# Model T, t = 0.3: E c2, E c2^2 by quadrature vs closed form
t = mp.mpf("0.3")
sg = lambda x: mp.sign(x)
Ec2 = t * mp.quad(lambda r: (sg(r) + sg(r + t)) * phi(r), [-mp.inf, -t, 0, mp.inf])
Ec22 = t ** 2 * mp.quad(lambda r: (sg(r) + sg(r + t)) ** 2 * phi(r), [-mp.inf, -t, 0, mp.inf])
print("Model T: E c2 =", Ec2, "closed", t * (2 * Phi(t) - 1), "; E c2^2 =", Ec22, "closed", t ** 2 * (2 + 4 * Phi(-t)))
EU2, MU, VU = mp.mpf(1) / 3, mp.mpf(1) / 2, mp.mpf(1) / 12


def rho3(al):
    return al * VU / (mp.sqrt(al ** 2 * EU2 + 2 * al * MU * Ec2 + Ec22) * mp.sqrt(VU))


kap = mp.sqrt(1 + b2) / (1 + b1)
print("Model T (a) Adam rho3 limits:", rho3(t * (1 + kap)), rho3(t * (-1 + kap)), "; sign:", rho3(2 * t), rho3(0))
print("Model T (a) rho2 limit:", mp.sqrt(VU) / mp.sqrt(EU2 + 1))
g10 = (t * (1 + mp.sqrt(2 / mp.pi)) - 1) * t * MU
al2d = t * abs(g10) / (abs(g10) + mp.mpf("0.5"))
print("Model T (d) sign e=0.5: alpha2/t =", al2d / t, " rho3 =", rho3(al2d))
print("Model T (c) rho3 sign / Adam:", rho3(t), rho3(t * kap))
# descent threshold of Thm 2: t(1 + sqrt(2/pi) + m_u t) < 1
print("Thm 2 descent bound: t* =", mp.findroot(lambda s: s * (1 + mp.sqrt(2 / mp.pi) + s / 2) - 1, 0.45))

# Ex Z orthant law
rho = mp.mpf("0.6")
print("Ex Z: P(g>0) limit = 1/2 + asin(rho)/pi =", mp.mpf(1) / 2 + mp.asin(rho) / mp.pi,
      "; direct 2*P(X>0,Y>0) by quadrature =",
      2 * mp.quad(lambda x: phi(x) * (1 - Phi(-rho * x / mp.sqrt(1 - rho ** 2))), [0, mp.inf]))
print("Ex Z: sd(n g) limit sqrt(1+rho^2) =", mp.sqrt(1 + rho ** 2))

# odd-d products: centrally symmetric law => P(prod > 0) = 1/2 exactly, any covariance
rng = np.random.default_rng(1)
C = np.array([[1, .6, .5], [.6, 1, .7], [.5, .7, 1]])
Z = rng.multivariate_normal(np.zeros(3), C, size=4_000_000)
print("d=3 correlated Gaussian product: P(>0) =", np.mean(Z.prod(1) > 0), "(1/2 for every odd d)")
Z4 = rng.multivariate_normal(np.zeros(2), [[1, 0], [0, 1]], size=4_000_000)
print("d=2 independent factors: P(>0) =", np.mean(Z4.prod(1) > 0), "(1/2: even d with rho = 0)")

# Prop 4.2 example
z, e, c, tt = sp.symbols("z e c t", positive=True)
D3 = -tt * z * (-1 / (z + e) + c / (c * z + e))
print("Prop 4.2 example D3 simplified:", sp.factor(sp.simplify(D3)))

# Thm 6: C_m closed form, attained at eps = 0 by h_l = a_l / b_l
for (B1, B2) in ((0.9, 0.999), (0.9, 0.5), (0.0, 0.99), (0.5, 0.2)):
    for m in (1, 2, 3, 7):
        a = np.array(w(B1, m), float)
        b = np.array(w(B2, m), float)
        Cm = np.sqrt(np.sum(a ** 2 / b))
        closed = np.sqrt((1 - B1) ** 2 * (1 - B2 ** m) / ((1 - B1 ** m) ** 2 * (1 - B2)) *
                         sum((B1 ** 2 / B2) ** j for j in range(m))) if B1 > 0 else np.sqrt(1 / b[-1])
        h = a / b
        Q0 = a @ h / np.sqrt(b @ h ** 2)
        print(f"  C_m (b1,b2)=({B1},{B2}) m={m}: sum {Cm:.6f} closed {closed:.6f} attained Q0 {Q0:.6f}")

"""Referee check of Prop R(iii)-(iv): leading term c^q mu_q(t), computed independently.

c(t) from the exact conditional mean: CE1 c = E|V|^(1+g) s^(g-1); CE2 c = 2 E[|V| h(s|V|)]/s, h(r) = Phi(r^(1/3)) - 1/2.
mu_k(t) = E relu(U - t)^k in closed form via the Gaussian tail recursion (not quadrature).
Thresholds: t^2 = log n (base) and t^2 = log(sqrt n) (variant (vi) at |N| = 1).
Also compares with the Laplace asymptotics k! phi(t)/t^(k+1) and the claimed exponent of phi.
"""
import mpmath as mp

mp.mp.dps = 400
phi = lambda x: mp.exp(-x * x / 2) / mp.sqrt(2 * mp.pi)
Phi = lambda x: mp.ncdf(x)


def mu(k, t):  # E (U - t)_+^k = sum_j C(k,j) (-t)^(k-j) E[U^j; U > t]
    I = [1 - Phi(t), phi(t)]  # I_j = E[U^j 1{U>t}]; I_j = t^(j-1) phi(t) + (j-1) I_{j-2}
    for j in range(2, k + 1):
        I.append(t ** (j - 1) * phi(t) + (j - 1) * I[j - 2])
    return mp.fsum(mp.binomial(k, j) * (-t) ** (k - j) * I[j] for j in range(k + 1))


def mabs(r):
    return 2 ** (mp.mpf(r) / 2) * mp.gamma((mp.mpf(r) + 1) / 2) / mp.sqrt(mp.pi)


g = mp.mpf(1) / 4
import sys
sel = sys.argv[1:] or ["base", "vi"]
for label, tf in (("base t^2=log n", lambda L: mp.sqrt(L)), ("(vi) t^2=log n/2", lambda L: mp.sqrt(L / 2))):
    if label.split()[0].strip("()") not in sel:
        continue
    print(label)
    for e in (3, 7, 20, 50, 100, 200):
        L = e * mp.log(10)
        t = tf(L)
        s = mp.sqrt(mu(2, t))
        c1 = mabs(1 + g) * s ** (g - 1)
        c2 = 2 * mp.quad(lambda w: w * (Phi(mp.cbrt(abs(s * w))) - mp.mpf(1) / 2) * 2 * phi(w), [0, 1, 6, mp.inf]) / s
        k2 = 2 * phi(0) * mabs(1 + mp.mpf(1) / 3) * s ** (mp.mpf(1) / 3 - 1)
        lap = mu(6, t) / (720 * phi(t) / t ** 7)
        print(f"  n=1e{e:<4d} t={float(t):6.3f} n*s^2={float(10**e * s**2):9.3g} laplace mu6 ratio={float(lap):.3f} "
              f"CE2 c/kappa s^(b-1)={float(c2 / k2):.4f} c^4mu4={float(c2**4*mu(4,t)):9.3g} c^6mu6={float(c2**6*mu(6,t)):9.3g} | "
              f"CE1 c^4mu4={float(c1**4*mu(4,t)):9.3g} c^6mu6={float(c1**6*mu(6,t)):9.3g}")

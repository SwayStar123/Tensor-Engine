# Referee: Thm A (a)+(b) on a non-symmetric example with x- and t-dependent H_+-, J_+- and a y-dependent density.
# Exact Lambda(t) = E[J Delta_t] by root finding + quadrature, against t Lam1 + t^2 Lam2 from the stated formula.
import numpy as np
from math import sqrt, pi, exp, cos, sin
from scipy import integrate, optimize
pdfY = lambda y: exp(-y * y / 2) / sqrt(2 * pi)
p = lambda x, y: exp(-(x - 0.3 * y) ** 2 / 2) / sqrt(2 * pi)
Hm = lambda x, y, t: 0.5 + y + 0.7 * x + t * y
Hp = lambda x, y, t: -0.3 + 0.4 * y + 0.5 * x - 0.8 * t
Jm = lambda x, y, t: cos(x + y) + 2 * t * x
Jp = lambda x, y, t: sin(x) + 1 + t

def Lam(t):
    def inner(y):
        v = 0.0
        # minus side: x<0 with x + t Hm(x) > 0  -> (x_t, 0), Delta = +1
        f = lambda x: x + t * Hm(x, y, t)
        if f(0) > 0 and f(-5) < 0:
            xt = optimize.brentq(f, -5, 0, xtol=1e-15)
            v += integrate.quad(lambda x: Jm(x, y, t) * p(x, y), xt, 0, epsabs=1e-15)[0]
        g = lambda x: x + t * Hp(x, y, t)
        if g(0) < 0 and g(5) > 0:
            xt = optimize.brentq(g, 0, 5, xtol=1e-15)
            v -= integrate.quad(lambda x: Jp(x, y, t) * p(x, y), 0, xt, epsabs=1e-15)[0]
        return v * pdfY(y)
    brk = [-0.5, 0.75 + 2.0 * t]   # sign changes of Hm(0,y,t) (y=-0.5/(1+t)) and Hp(0,y,t)
    e = [-9, -0.5 / (1 + t), (0.3 + 0.8 * t) / 0.4, 9]
    return sum(integrate.quad(inner, a, b_, limit=200, epsabs=1e-14)[0] for a, b_ in zip(e[:-1], e[1:]))

def pred():
    h = 1e-5
    def d(fn, var, x, y, t):
        return (fn(x + h, y, t) - fn(x - h, y, t)) / (2 * h) if var == "x" else (fn(x, y, t + h) - fn(x, y, t - h)) / (2 * h)
    def L1(y):
        gm, gp = p(0, y) * Jm(0, y, 0), p(0, y) * Jp(0, y, 0)
        return (gm * max(Hm(0, y, 0), 0) - gp * max(-Hp(0, y, 0), 0)) * pdfY(y)
    def L2(y):
        v = 0.0
        for H, J, cond in ((Hm, Jm, lambda h0: h0 > 0), (Hp, Jp, lambda h0: h0 < 0)):
            if cond(H(0, y, 0)):
                gH = lambda x, yy, t: p(x, yy) * J(x, yy, t) * H(x, yy, t)
                gH2 = lambda x, yy, t: p(x, yy) * J(x, yy, t) * H(x, yy, t) ** 2
                v += d(gH, "t", 0, y, 0) - 0.5 * d(gH2, "x", 0, y, 0)
        return v * pdfY(y)
    e = [-9, -0.5, 0.75, 9]
    q = lambda F: sum(integrate.quad(F, a, b_, limit=200, epsabs=1e-13)[0] for a, b_ in zip(e[:-1], e[1:]))
    return q(L1), q(L2)
L1, L2 = pred()
print(f"Lam1={L1:.8f} Lam2={L2:.8f}")
for t in (0.04, 0.02, 0.01, 0.005, 0.0025):
    v = Lam(t)
    print(f"t={t}: Lam/t={v/t:.8f}  (Lam - t Lam1)/t^2={(v - t*L1)/t**2:.6f}  vs Lam2  ; remainder/t^3={(v - t*L1 - t*t*L2)/t**3:.4f}")

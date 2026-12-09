# E[G log|psi'(G)|]/s^2 (= PV E[psi''(G)/psi'(G)]) for G ~ N(0, s^2): Theorem M2's Adam term D for smooth psi.
from math import log
from scipy import integrate
from limit import PSI, gstar, phi
for name in ("silu", "gelu"):
    dpsi, gs = PSI[name][1], gstar(name)
    out = []
    for s in (0.25, 0.5, 1.0, 1.5, 2.5):
        f = lambda g: g * log(abs(dpsi(g))) * phi(g / s) / s
        v = integrate.quad(f, -min(12 * s, 30), gs, limit=400)[0] + integrate.quad(f, gs, min(12 * s, 30), limit=400)[0]
        out.append("s=%g: %.5f" % (s, v / s ** 2))
    print(name, "g* = %.6f" % gs, " ".join(out))

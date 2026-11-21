import numpy as np
from math import sqrt, pi
from mlp import ode, Phi, phi
R = lambda e1, e2, A, m=400, **k: ode(sqrt(A), 1.0, 1.0, e1, e2, 1.0, m=m, **k)[0]
def lead(e1, e2): return (2 / pi ** 2) * (e1 * e1 + 2 * e1 * e2) + e2 * e2 / pi
def cub(e1, e2, A):
    """e^3 coefficient term with its A-dependence (through sqrt(1-omega^2) = O(e))."""
    al = e1 * sqrt(2 / pi)
    s1 = sqrt(A * lead(e1, e2) / 2)
    if s1 == 0: return -(2 / pi ** 3) * e1 * e1 * (e1 + e2)
    a = np.exp(np.linspace(np.log(al / s1), np.log(1e7), 400001))
    Gam = (1 + a * a) * (2 * Phi(a) - 1) + 2 * a * phi(a)
    y = Gam / a ** 3                                  # d a = a d(log a)
    I = np.sum((y[1:] + y[:-1]) / 2 * np.diff(np.log(a))) + 1e-7
    return -((e1 + e2) / pi ** 2) * (al ** 3 / s1) * I
print("small eta, e1=e2=e: (rho - e^2 term)/e^3 vs predicted coefficient")
for A in (0.0, 1.0, 4.0):
    print(f"  A={A}: predicted {cub(1.0, 1.0, A):+.5f}; ODE:", [f"{(R(e, e, A, m=800) - lead(e, e)) / e ** 3:+.5f}" for e in (.1, .05, .025, .0125)])
print("  e1=2e2: A=4 predicted %.5f; ODE:" % (cub(1.0, .5, 4.0)), [f"{(R(e, e / 2, 4.0, m=800) - lead(e, e / 2)) / e ** 3:+.5f}" for e in (.05, .025, .0125)])
print("large e2 (e1=.4): 1-rho, m=6000")
for A in (0.0, 4.0):
    print(f"  A={A}:", [(e2, round(1 - R(.4, e2, A, m=6000), 5)) for e2 in (8, 32, 128)], " 4pi/e2^2:", [round(4 * pi / e2 ** 2, 5) for e2 in (8, 32, 128)])
print("e1=e2=e large, A=4, m=6000:", [(e, round(R(e, e, 4.0, m=6000), 5)) for e in (4, 16, 64, 256)])
print("e1 large, e2=0, A=4, m=6000:", [(e, round(R(e, 0.0, 4.0, m=6000), 5)) for e in (8, 128, 2048)])

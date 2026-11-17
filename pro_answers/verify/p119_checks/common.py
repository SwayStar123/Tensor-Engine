import numpy as np
from scipy import integrate, special

FAILS = []


def check(name, ok, detail):
    print(("PASS " if ok else "FAIL ") + name + ": " + detail)
    if not ok:
        FAILS.append(name)


def summary():
    print(f"{len(FAILS)} FAIL" + (": " + ", ".join(FAILS) if FAILS else ""))


def psi(g, eps):
    return np.sign(g) if eps == 0 else g / (np.abs(g) + eps)


def L(v, eps):
    """L_eps(v) = E[eps/(eps+sqrt(v)|Z|)^2] by quadrature (eps>0) or closed form (eps=0)."""
    if v <= 0:
        return 1 / eps
    if eps == 0:
        return np.sqrt(2 / np.pi / v)
    f = lambda z: 2 * np.exp(-z * z / 2) / np.sqrt(2 * np.pi) * eps / (eps + np.sqrt(v) * z) ** 2
    return integrate.quad(f, 0, np.inf, epsabs=1e-14, epsrel=1e-12)[0]

"""Flagged case [14] of ref_thm22.py (G0 margin <= 1/8): adversarial forcing -2 n^-2 in row 1. Check it is a
finite-n effect: at large n, min x1/x1(0) -> 1 and ln T/ln n -> sigma*_P = 11/8 (up to the log)."""
import math
import numpy as np
from scipy.integrate import solve_ivp

P = [(0, [2, 1], 0), (0, [0, 0.5], 2), (1, [2, 2], 2), (1, [0.5, 2], 1)]
U = [(1, [0, 0], 2)]
d = [1, 0.5]
cP = [1.0, 1.0, 1.0, 1.0]


def run(L):  # n = 10^L, log variables v = log x, time variable s = ln(1+t)
    ln_n = L * math.log(10)
    u0 = np.array([-d[0] * ln_n, -d[1] * ln_n]) + math.log(0.75)

    def rhs(s, u):
        t1 = math.exp(s)  # dt/ds = 1+t = e^s
        du = np.zeros(2)
        for k, (i, A, e) in enumerate(P):
            du[i] += cP[k] * math.exp(min(700.0, -e * ln_n + A[0] * u[0] + A[1] * u[1] - u[i]))
        for (i, A, e) in U:
            du[i] += -2.0 * math.exp(min(700.0, -e * ln_n + A[0] * u[0] + A[1] * u[1] - u[i]))
        return du * t1

    ev = lambda s, u: max(u) - math.log(0.5)
    ev.terminal = True
    low = lambda s, u: min(u - u0) + 20
    low.terminal = True
    sol = solve_ivp(rhs, [0, 400], u0, method="LSODA", events=[ev, low], rtol=1e-8, atol=1e-9)
    mn = math.exp(min(np.min(sol.y[j] - u0[j]) for j in range(2)))
    if sol.t_events[1].size:
        return None, mn
    s = sol.t_events[0][0]
    return math.expm1(s), mn


prev = None
for L in [7, 10, 15, 20, 25, 30, 40]:
    try:
        T, mn = run(L)
    except Exception as ex:
        print(f'n=1e{L}: integrator failure ({type(ex).__name__})')
        continue
    msg = f"n=1e{L}: T={T:.4e} min x/x0={mn:.4f}" if T else f"n=1e{L}: x collapsed (min x/x0={mn:.3e})"
    if T and prev:
        msg += f"  local slope={math.log(T / prev[1]) / ((L - prev[0]) * math.log(10)):.4f}"
    if T:
        msg += f"  T/(n^1.375 ln n)={T / (10 ** (1.375 * L) * L * math.log(10)):.4e}"
        prev = (L, T)
    print(msg)

"""kappa = 2 (c = -2, |m| = 1) inside slaving.py's system: Euler vs ODE exponents depend on the x1 seed.
Euler: x1 += -2 x1 + x2, x2 += x1^2; ODE: x1' = -2 x1 + x2, x2' = x1^2; x(0) = (n^-g, n^-1); onset max|x| >= 1/2."""
import math
from scipy.integrate import solve_ivp


def euler(N, g):
    x1, x2, k = N**-g, N**-1.0, 0
    while max(abs(x1), abs(x2)) < .5 and k < 10**9:
        x1, x2 = -x1 + x2, x2 + x1 * x1
        k += 1
    return k


def ode(N, g):
    ev = lambda t, x: max(abs(x[0]), abs(x[1])) - .5
    ev.terminal = True
    s = solve_ivp(lambda t, x: [-2 * x[0] + x[1], x[0] ** 2], [0, 100 * N], [N**-g, N**-1.0], method="LSODA",
                  events=ev, rtol=1e-10, atol=1e-30)
    return s.t_events[0][0]


for g in [2.0, 0.5, 0.25]:
    rows = []
    for N in [10**3, 10**4, 10**5]:
        TE, TO = euler(N, g), ode(N, g)
        rows.append((N, TE, TO))
        print(f"g={g} n={N}: Euler T={TE} ODE T={TO:.1f}")
    (n1, e1, o1), (n2, e2, o2) = rows[0], rows[-1]
    print(f"  slopes over n=1e3..1e5: Euler {math.log(e2 / e1) / math.log(n2 / n1):.3f}, ODE {math.log(o2 / o1) / math.log(n2 / n1):.3f}")

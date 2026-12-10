"""Item 4: gain-1 row x1 with multiplier m = 1 - kappa, forced by x2; x2 fed by x1^2.
Euler: x1 += -kappa x1 + x2, x2 += x1^2 (i.e. x1_{k+1} = (1-kappa) x1_k + x2_k).  ODE: dx1 = -kappa x1 + x2, dx2 = x1^2.
x1(0) = n^-2 (n^-g in the kappa = 2 block), x2(0) = n^-1, onset = first time max|x| >= 1/2."""
import math
from scipy.integrate import solve_ivp


def euler_T(n, kappa, kmax=10 ** 8, g=2.0):
    x1, x2, k = n ** -g, n ** -1.0, 0
    while max(abs(x1), abs(x2)) < 0.5 and k < kmax:
        x1, x2 = (1 - kappa) * x1 + x2, x2 + x1 * x1
        k += 1
    return k


def ode_T(n, kappa, g=2.0):
    ev = lambda t, x: max(abs(x[0]), abs(x[1])) - 0.5
    ev.terminal = True
    s = solve_ivp(lambda t, x: [-kappa * x[0] + x[1], x[0] ** 2], [0, 100 * n], [n ** -g, n ** -1.0],
                  method="LSODA", events=ev, rtol=1e-10, atol=1e-30)
    return s.t_events[0][0]


if __name__ == "__main__":
    print("slaved (0 < kappa < 2): T/n -> kappa^2 (Euler and ODE)")
    for kappa in [0.5, 1.0, 1.5, 1.9]:
        for n in [10 ** 3, 10 ** 4, 10 ** 5]:
            print(f"  kappa={kappa} n={n}: Euler T/n={euler_T(n, kappa) / n:.4f}  ODE T/n={ode_T(n, kappa) / n:.4f}  kappa^2={kappa ** 2:.4f}")
    print("overshoot (kappa > 2), Euler: T - ln(n)/ln(kappa-1) bounded; ODE stays slaved (T/n -> kappa^2)")
    for kappa in [2.5, 3.0]:
        for n in [10 ** 3, 10 ** 6, 10 ** 12]:
            TE = euler_T(n, kappa)
            print(f"  kappa={kappa} n={n:.0e}: Euler T={TE}, T-ln n/ln(kappa-1)={TE - math.log(n) / math.log(kappa - 1):.3f}")
        print(f"  kappa={kappa} n=1e4: ODE T/n={ode_T(10 ** 4, kappa) / 10 ** 4:.4f} (kappa^2={kappa ** 2})")
    print("marginal kappa_n = 2 +- n^-1/2, Euler")
    for n in [10 ** 4, 10 ** 5, 10 ** 6]:
        Tp = euler_T(n, 2 + n ** -0.5)
        Tm = euler_T(n, 2 - n ** -0.5, kmax=10 ** 9)
        print(f"  n={n:.0e}: kappa=2+n^-1/2: T/(n^1/2 ln n)={Tp / (n ** 0.5 * math.log(n)):.4f};  kappa=2-n^-1/2: T/n={Tm / n:.4f}")
    print("kappa = 2 exactly (|m| = 1), x1(0) = n^-g: two-point slopes of ln T over n = 1e3..1e5")
    for g in [2.0, 0.5, 0.25]:
        TE = [euler_T(n, 2.0, g=g) for n in (10 ** 3, 10 ** 5)]
        TO = [ode_T(n, 2.0, g=g) for n in (10 ** 3, 10 ** 5)]
        print(f"  g={g}: Euler T={TE} slope {math.log(TE[1] / TE[0]) / math.log(100):.3f};  "
              f"ODE T={[round(float(t), 1) for t in TO]} slope {math.log(TO[1] / TO[0]) / math.log(100):.3f}")

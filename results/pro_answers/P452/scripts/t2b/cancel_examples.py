"""Item 2(c): x' = zeta*x^2 + n^-3, x(0) = n^-1, eps0 = 1/2 (ODE closed forms; unit Euler steps simulated)."""
import mpmath as mp

mp.mp.dps = 50
EPS0 = mp.mpf(1) / 2


def ode_T(n, zeta):
    n = mp.mpf(n)
    x0 = 1 / n
    if zeta == 1:  # x = n^-3/2 tan(n^-3/2 t + atan(n^3/2 x0))
        return n ** 1.5 * (mp.atan(EPS0 * n ** 1.5) - mp.atan(x0 * n ** 1.5))
    if zeta == 0:
        return (EPS0 - x0) * n ** 3
    return mp.inf  # zeta = -1: x decreases monotonically to n^-3/2 < x0


def euler_T(n, zeta, kmax=10 ** 8, exact=False):
    from fractions import Fraction
    x, k = (Fraction(1, n), 0) if exact else (1.0 / n, 0)
    f = Fraction(1, n ** 3) if exact else float(n) ** -3
    while x < 0.5 and k < kmax:
        x = x + zeta * x * x + f
        k += 1
    return k, x


if __name__ == "__main__":
    for n in [10 ** 2, 10 ** 3, 10 ** 4, 10 ** 6]:
        T1 = ode_T(n, 1)
        print(f"ODE zeta=+1 n={n}: T={mp.nstr(T1, 12)}  T-n={mp.nstr(T1 - n, 10)}  (pred -7/3={-7/3:.6f})")
    for n in [10, 10 ** 2]:
        print(f"ODE zeta=0 n={n}: T={mp.nstr(ode_T(n, 0), 12)} = (1/2 - 1/n) n^3")
    for n in [10 ** 2, 10 ** 3, 10 ** 4]:
        k, x = euler_T(n, 1)
        print(f"Euler zeta=+1 n={n}: T={k}  T/n={k / n:.5f}  T-T_ode={k - float(ode_T(n, 1)):.4f}")
    for n in [10 ** 2, 10 ** 3]:
        k, x = euler_T(n, -1, kmax=5 * 10 ** 6)
        print(f"Euler zeta=-1 n={n}: after {k} steps x={x:.6e}, x*n^1.5={x * n ** 1.5:.6f} (fixed point n^-1.5)")
    for n in [10, 20]:
        k, x = euler_T(n, 0, exact=True)
        print(f"Euler zeta=0 n={n}: T={k}, ceil((1/2-1/n) n^3)={int(mp.ceil((mp.mpf(1)/2 - mp.mpf(1)/n) * n ** 3))}")

"""Item 4, Thm 4.2: x' = c n^-e x + c2 n^-e2 x^p, x(0) = n^-d, eps0 = 1/2.
ODE: closed form T = (1/a)[ln(eps0/x0) - (1/q) ln((1+(eps0/xc)^q)/(1+(x0/xc)^q))], a = c n^-e, q = p-1,
xc^q = a/b, b = c2 n^-e2.  Unit Euler: simulated in log variables."""
import math


def ode_T(n, c, e, c2, e2, p, d, eps0=0.5):
    a, b, q = c * n ** -e, c2 * n ** -e2, p - 1
    x0 = n ** -d
    r = a / b  # xc^q
    return (math.log(eps0 / x0) - (1 / q) * (math.log1p(eps0 ** q / r) - math.log1p(x0 ** q / r))) / a


def euler_T(n, c, e, c2, e2, p, d, eps0=0.5, kmax=10 ** 8):
    x, k = n ** -d, 0
    a, b = c * n ** -e, c2 * n ** -e2
    while x < eps0 and k < kmax:
        x = x + a * x + b * x ** p
        k += 1
    return k


def kappa(e, e2, p):
    return (e - e2) / (p - 1)


if __name__ == "__main__":
    print("ODE, e=1, e2=0, p=2 (kappa=1): log present iff d>1; T/(n^e ln n) -> (d-max(kappa,0))/c")
    for d in [3.0, 1.0, 0.5]:
        for n in [1e2, 1e4, 1e8]:
            T = ode_T(n, 1.0, 1.0, 1.0, 0.0, 2.0, d)
            k = kappa(1, 0, 2)
            if d > k:
                print(f"  d={d} n={n:.0e}: T/(n ln n)={T / (n * math.log(n)):.5f}  (pred (d-kappa)/c={d - k:.3f})")
            elif d == k:
                print(f"  d={d} n={n:.0e}: T/n={T / n:.6f}  (pred ln2/(q c)={math.log(2):.6f})")
            else:
                print(f"  d={d} n={n:.0e}: T/n^(e2+qd)={T / n ** (0 + d):.6f}  (pred 1/(q c2)=1)")
    print("Unit Euler, e=0 (gain-1 at unit rate), c=0.5, superlinear x^2: T/ln n -> d/ln(1+c) (ODE: d/c)")
    for d in [1.0, 2.0]:
        for n in [1e4, 1e8, 1e16]:
            TE = euler_T(n, 0.5, 0.0, 1.0, 0.0, 2.0, d)
            TO = ode_T(n, 0.5, 0.0, 1.0, 0.0, 2.0, d)
            print(f"  d={d} n={n:.0e}: Euler T/ln n={TE / math.log(n):.4f}, T-d ln n/ln1.5={TE - d * math.log(n) / math.log(1.5):.3f}; ODE T/ln n={TO / math.log(n):.4f}, T-d ln n/0.5={TO - d * math.log(n) / 0.5:.4f}")

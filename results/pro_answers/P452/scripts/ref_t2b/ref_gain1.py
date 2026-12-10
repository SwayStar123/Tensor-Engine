"""Referee checks for T2b §4: Thm 4.2(i) closed form vs quadrature (random parameters); Thm 4.2(v) Euler/ODE ratio;
Thm 4.1 boundary c = -2 and c in (-2,-1) alone and inside the slaving.py system; Thm 4.4(b) effective seed."""
import math, random
import mpmath as mp

rng = random.Random(4521)
mp.mp.dps = 30
print("Thm 4.2(i): closed form vs quadrature")
worst = 0
for _ in range(30):
    c, c2 = rng.uniform(.3, 3), rng.uniform(.3, 3)
    e, e2, p, d = rng.uniform(0, 2), rng.uniform(0, 2), rng.uniform(1.2, 3), rng.uniform(.3, 3)
    N = mp.mpf(10) ** rng.uniform(2, 6)
    a, b, q, x0, eps0 = c * N**-e, c2 * N**-e2, p - 1, N**-d, mp.mpf('0.5')
    closed = (mp.log(eps0 / x0) - (1 / q) * mp.log((1 + (b / a) * eps0**q) / (1 + (b / a) * x0**q))) / a
    quad = mp.quad(lambda lx: mp.e**lx / (a * mp.e**lx + b * mp.e**(p * lx)), [mp.log(x0), mp.log(eps0)])
    worst = max(worst, abs(closed / quad - 1))
print(f"  max relative error over 30 draws: {mp.nstr(worst, 5)}")

print("Thm 4.2(v): Euler/ODE ratio, e > 0 (c=c2=1, e2=0, p=2)")
for (e, d) in [(1.0, 3.0), (0.5, 2.0), (1.0, 0.5)]:
    for N in [1e3, 1e5, 1e7]:
        a, b = N**-e, 1.0
        x, k = N**-d, 0
        while x < .5:
            x += a * x + b * x * x
            k += 1
        q = 1.0
        TO = (math.log(.5 / N**-d) - math.log((1 + .5 / a) / (1 + N**-d / a))) / a
        print(f"  e={e} d={d} n={N:.0e}: T_E/T_ODE={k / TO:.5f}")

print("Thm 4.1 scalar: c=-2 and c in (-2,-1): Euler |x_k| for x0=1e-3")
for c in [-2.0, -1.5, -1.9, -2.1]:
    x, mx = 1e-3, 0
    for k in range(2000):
        x = (1 + c) * x
        mx = max(mx, abs(x))
    print(f"  c={c}: max|x| over 2000 steps = {mx:.3e}")

print("c = -2 (kappa = 2) inside slaving.py's system: Euler x1+=-2x1+x2, x2+=x1^2 ; x(0)=(n^-2, n^-1)")
for N in [10**3, 10**4, 10**5]:
    x1, x2, k = N**-2.0, N**-1.0, 0
    while max(abs(x1), abs(x2)) < .5 and k < 10**8:
        x1, x2 = -x1 + x2, x2 + x1 * x1
        k += 1
    print(f"  n={N}: T/n={k / N:.4f} (ODE slaved: T/n -> 4)")
print("same system at kappa = 2 with x1(0) = n^-1/2 (seed above forcing/2)")
for N in [10**3, 10**4, 10**5]:
    x1, x2, k = N**-0.5, N**-1.0, 0
    while max(abs(x1), abs(x2)) < .5 and k < 10**8:
        x1, x2 = -x1 + x2, x2 + x1 * x1
        k += 1
    print(f"  n={N}: T={k}, T/n^0.5={k / N**.5:.4f}, T/n={k / N:.4f}")

print("Thm 4.4(b): x_{k+1} = m x_k + F_k, m=-1.5, F_k = n^-f cos(k), x0 = n^-1/2 z")
for N in [1e4, 1e8]:
    f, m, x0 = 0.3, -1.5, 0.7 * N**-0.5
    F = lambda k: N**-f * math.cos(k)
    Sinf = x0 + sum(m**(-l - 1) * F(l) for l in range(200))
    x, k = x0, 0
    while abs(x) < .5:
        x = m * x + F(k)
        k += 1
    print(f"  n={N:.0e}: T={k}, ln(eps0/|S_inf|)/ln r={math.log(.5 / abs(Sinf)) / math.log(1.5):.3f}, f ln n/ln r={f * math.log(N) / math.log(1.5):.3f}")

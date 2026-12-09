"""Exact checks for the depth-2, normaliser-free zeros D1 (moment swap) and D2 (Stein).

Base limit Gaussians: h = Z^{U xi} ~ N(0, s^2); g = Z^{W x}, g' = Z^{W h} jointly Gaussian with covariance
sigma^2 [[E x^2, E x h], [E x h, E h^2]], independent of h (W fresh).
D1: x = h*h,  H = g^2 h^2 - g'^2 x^2.          D2: x = phi(h) = h^3, H = g g' - g'^2 phi'(h).
"""
import sympy as sp

s, sg = sp.symbols('s sigma', positive=True)
X, Y, Z = sp.symbols('X Y Z')


def gm(k):  # E[N(0,1)^k]
    return 0 if k % 2 else sp.factorial2(k - 1) if k > 0 else 1


def E(poly, vars_):
    """Expectation of a polynomial in independent standard normals vars_."""
    p = sp.Poly(sp.expand(poly), *vars_)
    return sp.simplify(sum(c * sp.prod([gm(e) for e in m]) for m, c in p.terms()))


# ---- D1: h, g, g' independent (E[x h] = E h^3 = 0) ----
a, b, c = s**2, sg**2 * 3 * s**4, sg**2 * s**2          # var h, var g = sigma^2 E h^4, var g'
h, g, gp = sp.sqrt(a) * X, sp.sqrt(b) * Y, sp.sqrt(c) * Z
H1 = g**2 * h**2 - gp**2 * h**4
F1 = sp.expand(H1 / (sg**2 * s**6))
R2 = X**2 + Y**2 + Z**2
print('D1  E[H]              =', E(H1, [X, Y, Z]))
print('D1  F (whitened)      =', F1)
print('D1  E[F R^2]          =', E(F1 * R2, [X, Y, Z]))
print('D1  E[F^3]            =', E(F1**3, [X, Y, Z]))

# ---- D2: phi = cube. cov(g, g') = sigma^2 [[15 s^6, 3 s^4],[3 s^4, s^2]] ----
K = sp.Matrix([[15 * s**6, 3 * s**4], [3 * s**4, s**2]]) * sg**2
L = K.cholesky()                                      # (g, g') = L (Y, Z)
g2, gp2 = L * sp.Matrix([Y, Z])
h2 = s * X
H2 = sp.expand(g2 * gp2 - gp2**2 * 3 * h2**2)
print('D2  E[H]              =', E(H2, [X, Y, Z]))
print('D2  E[H R^2]          =', E(H2 * R2, [X, Y, Z]), '   (predicted -sigma^2 s^4 E[phi\'\'\'] = -6 sigma^2 s^4)')
F2 = sp.expand(H2.subs({s: 1, sg: 1}))
print('D2  E[F^3] (s=sg=1)   =', E(F2**3, [X, Y, Z]))
print('D2  E[F^3] general    =', sp.factor(E(H2**3, [X, Y, Z])))
# homogeneous parts in whitened coordinates (radial means; a nonzero one excludes every linear group average)
P2 = sp.Poly(F2, X, Y, Z)
for d in sorted({sum(m) for m in P2.monoms()}):
    part = sum(cf * X**m[0] * Y**m[1] * Z**m[2] for m, cf in P2.terms() if sum(m) == d)
    print(f'D2  degree-{d} part mean =', E(part, [X, Y, Z]))
# moment-copy form after integrating out W: sigma^2 (E[h phi] - E[h^2] E[phi']) as two iid copies h, h'
hp = sp.symbols('hp')
print('D2  copy form = -L(h\' phi(h)) with L = h\'d_h - h d_h\':',
      sp.expand(-(hp * sp.diff(hp * X**3, X) - X * sp.diff(hp * X**3, hp))))

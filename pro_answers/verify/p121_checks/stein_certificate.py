"""Answer eq. (40)-(41): the m = n = K = 16 counterexample. Exact rational c1, c0 (Fractions), then the matrix check that
tr(X*^T D(G*) X*) = 0 with tr A*^2 = 240 c0^2, D from the batched Daleckii-Krein code and from finite differences of the
executed matrix iteration (eps = 0 and the executed eps = 1e-7)."""
from fractions import Fraction as Fr
import numpy as np
import ns

fails = 0


def check(name, ok, detail=""):
    global fails
    fails += not ok
    print(("PASS" if ok else "FAIL"), name, detail)


a, b, c = Fr(34445, 10000), Fr(-47750, 10000), Fr(20315, 10000)


def H_and_dH(x):
    """p(t) = t H(t^2); H <- H (a + b x H^2 + c x^2 H^4), and dH/dx along."""
    h, dh = Fr(1), Fr(0)
    for _ in range(5):
        inner = a + b * x * h * h + c * x * x * h ** 4
        dinner = b * (h * h + 2 * x * h * dh) + c * (2 * x * h ** 4 + 4 * x * x * h ** 3 * dh)
        h, dh = h * inner, dh * inner + h * dinner
    return h, dh


x1, x0 = Fr(1, 25), Fr(8, 125)
H1, dH1 = H_and_dH(x1)
H0, dH0 = H_and_dH(x0)
d0 = (x0 * H0 - x1 * H1) / (x0 - x1)
c1 = (1 - x1) * (H1 + 2 * x1 * dH1) + 15 * d0
c0 = (1 - x0) * (H0 + 2 * x0 * dH0) + d0 + 14 * (H0 + x0 * dH0)
print("c1 =", float(c1), " c0 =", float(c0))
check("(40) 6.55 < c1 < 6.57 (exact rational)", Fr(655, 100) < c1 < Fr(657, 100))
check("(40) -11.73 < c0 < -11.71 (exact rational)", Fr(-1173, 100) < c0 < Fr(-1171, 100))
check("x1 + 15 x0 = 1 (||G*||_F = 1)", x1 + 15 * x0 == 1)

# matrix check
s = np.array([0.2] + [np.sqrt(8 / 125)] * 15)
g = np.diag(s)
dk = ns.divergence(g)
check("Daleckii-Krein diag(D(G*)) matches c1, c0", np.allclose(np.diag(dk), [float(c1)] + [float(c0)] * 15, rtol=1e-9),
      f"{dk[0, 0]:.10f} {dk[1, 1]:.10f}")
fd0 = ns.divergence_fd(g, h=1e-6, fn=lambda x: ns.ns_matrix(x, eps=0.0))
check("finite differences of the executed iteration (eps=0) match", np.abs(fd0 - dk).max() < 1e-6,
      f"max diff {np.abs(fd0 - dk).max():.2e}")
fd = ns.divergence_fd(g, h=1e-6)
print("  executed eps = 1e-7 shifts D by", f"{np.abs(fd - dk).max():.2e}")
xs = np.eye(16)
xs[0, 0] = np.sqrt(-15 * float(c0) / float(c1))
A_ = xs.T @ dk @ xs
check("tr A* = 0", abs(np.trace(A_)) < 1e-9 * np.abs(A_).max(), f"tr = {np.trace(A_):.2e}")
check("tr A*^2 = 240 c0^2", np.isclose(np.trace(A_ @ A_), 240 * float(c0) ** 2, rtol=1e-9))
check("d tr / dX11 = 2 c1 X11 != 0", 2 * float(c1) * xs[0, 0] > 1)
print("FAILS:", fails)

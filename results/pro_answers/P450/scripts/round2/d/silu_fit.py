# Fits r_j = b_j |u*|^j (from silu_coeffs.out) to the pinch shape a j^-g cos(j theta + p), theta = arg(u*) = 0.708282 pi
# with theta held at the pinch value; reports the fit residual. A different rate or phase would leave O(1) residuals.
import numpy as np
from scipy.optimize import least_squares
rows = [l.split() for l in open("silu_coeffs.out") if "b_j" in l]
j = np.array([int(r[0]) for r in rows]); r = np.array([float(r[-1]) for r in rows])
m = j >= 8
theta = 0.708282 * np.pi
f = lambda p, jj: p[0] * jj**(-p[1]) * np.cos(jj*theta + p[2])
fit = least_squares(lambda p: f(p, j[m]) - r[m], [0.3, 0.0, 0.0])
print("a, g, phase =", fit.x, " max |resid| =", np.abs(fit.fun).max(), " max |r| =", np.abs(r[m]).max())
for jj, rr in zip(j[m], r[m]):
    print(jj, f"{rr:+.5f}", f"{f(fit.x, jj):+.5f}")
for th in [0.65, 0.70, 0.75]:   # wrong phase: the fit should degrade
    g = least_squares(lambda p: p[0]*j[m]**(-p[1])*np.cos(j[m]*th*np.pi + p[2]) - r[m], [0.3, 0, 0])
    print(f"theta={th}pi: max |resid| = {np.abs(g.fun).max():.4f}")

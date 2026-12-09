# Referee: fit r_j = b_j |u*|^j (all j >= 5, both parities; silu_odd_*.out plus the author's even j to 30) to
# a j^-g cos(j theta + p) for theta = 0.708282 pi (author's pinch) and the even-j alias theta' = pi - theta.
import numpy as np, glob
from scipy.optimize import least_squares
r = {}
for fn in sorted(glob.glob("silu_odd_*.out")):
    for l in open(fn):
        p = l.split(); r[int(p[0])] = float(p[-1])
for l in open("../d/silu_coeffs.out"):
    p = l.split(); r.setdefault(int(p[0]), float(p[-1]))
j = np.array(sorted(k for k in r if k >= 5)); y = np.array([r[k] for k in j])
print("j used:", list(j))
for th in [0.708282, 1 - 0.708282, 0.70, 0.72]:
    best = None
    for p0 in np.linspace(0, 2*np.pi, 13):
        f = least_squares(lambda p: p[0]*j**(-p[1])*np.cos(j*th*np.pi + p[2]) - y, [0.3, 0.0, p0])
        if best is None or f.cost < best.cost: best = f
    print(f"theta={th:.6f}pi: a,g,phase={np.round(best.x, 4)} max|resid|={np.abs(best.fun).max():.4f} (max|r|={np.abs(y).max():.3f})")

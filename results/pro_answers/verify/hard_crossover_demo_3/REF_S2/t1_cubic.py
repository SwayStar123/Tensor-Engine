"""Referee check of T1 (shift = -w.delta), T2 (regret, retuned cost) on random non-quadratic F; plus grid-offset transfer."""
import numpy as np
from scipy.optimize import minimize_scalar
rng = np.random.default_rng(424242)
G = 3

def make():
    A = rng.standard_normal((G, G)); H = A @ A.T / G + 0.3 * rng.standard_normal((G, G)); H = (H + H.T) / 2
    g = rng.standard_normal(G); g -= g.mean()                 # 1'grad = 0 at theta0 = 0, grad itself nonzero
    T = rng.standard_normal((G, G, G)); T = sum(np.transpose(T, p) for p in [(0,1,2),(0,2,1),(1,0,2),(1,2,0),(2,0,1),(2,1,0)]) / 6
    Q = 0.05
    F = lambda th: g @ th + 0.5 * th @ H @ th + np.einsum('ijk,i,j,k', T, th, th, th) / 6 + Q * (th @ th) ** 2
    return F, g, H

def smin(F, d, lo=-1.5, hi=1.5):
    r = minimize_scalar(lambda s: F(s * np.ones(G) + d), bounds=(lo, hi), method='bounded', options=dict(xatol=1e-12))
    return r.x, r.fun

ok = 0
rows = []
while ok < 20:
    F, g, H = make()
    one = np.ones(G); c = one @ H @ one
    if c <= 0.2: continue
    s0, _ = smin(F, np.zeros(G), -0.5, 0.5)
    if abs(s0) > 1e-6: continue                                # local min at 0 inside the bracket
    w = H @ one / c
    ok += 1
    for eps in (0.4, 0.2, 0.1, 0.05, 0.025):
        for _ in range(5):
            u = rng.standard_normal(G); d = eps * u / np.linalg.norm(u)
            ss, Fmin = smin(F, d, -1.0, 1.0)
            pred = -w @ d
            reg = F(d) - Fmin; preg = 0.5 * (one @ H @ d) ** 2 / c
            ret = Fmin - F(np.zeros(G)); pret = g @ d + 0.5 * d @ (H - np.outer(H @ one, one @ H) / c) @ d
            # grid-offset transfer: proxy tuned at s0+e (e = 0.25 octave), regret at target vs naive formula
            e = 0.25
            rows.append((eps, abs(ss - pred), abs(pred), abs(reg - preg), preg, abs(ret - pret), abs(ret)))
rows = np.array(rows)
print("T1 shift: |delta| | median |err| | median |pred| | err/|delta|^2")
for eps in (0.4, 0.2, 0.1, 0.05, 0.025):
    R = rows[rows[:, 0] == eps]
    print(f"  {eps:5.3f} | {np.median(R[:,1]):.2e} | {np.median(R[:,2]):.2e} | {np.median(R[:,1])/eps**2:.3f}")
print("T2 regret 1/2(1'H d)^2/c: |delta| | median |err| | median pred | err/|delta|^3")
for eps in (0.4, 0.2, 0.1, 0.05, 0.025):
    R = rows[rows[:, 0] == eps]
    print(f"  {eps:5.3f} | {np.median(R[:,3]):.2e} | {np.median(R[:,4]):.2e} | {np.median(R[:,3])/eps**3:.3f}")
print("T2 retuned cost g'd + 1/2 d'(H - H11'H/c)d: |delta| | median |err| | median |cost| | err/|delta|^3")
for eps in (0.4, 0.2, 0.1, 0.05, 0.025):
    R = rows[rows[:, 0] == eps]
    print(f"  {eps:5.3f} | {np.median(R[:,5]):.2e} | {np.median(R[:,6]):.2e} | {np.median(R[:,5])/eps**3:.3f}")

# grid-offset transfer: quadratic-exact demonstration of the cross term
print("\nGrid-offset transfer (exact quadratic in s, c = 1): proxy point s0+e, shift Delta; regret at target = c(e-Delta)^2/2")
for e in (0.0, 0.125, 0.25):
    for D in (0.083, -0.083):
        print(f"  e={e:+.3f} Delta={D:+.3f}: target regret {0.5*(e-D)**2:.4f}, proxy regret {0.5*e*e:.4f}, excess {0.5*(e-D)**2-0.5*e*e:+.4f}, formula 1/2 c Delta^2 = {0.5*D*D:.4f}")

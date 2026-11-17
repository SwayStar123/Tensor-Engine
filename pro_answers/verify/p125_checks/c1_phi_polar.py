"""Claim 1: phi_P(d) = (2/pi)[(1 - 1/d^2) arctan d + 1/d], analytic through d = 1, phi_P(1) = 2/pi.
Against: (5.1) quadrature, the PR #308 deterministic equivalent, Monte Carlo of the executed polar factor (square
n = 64, 256, 1024, rank-one mean), and the rectangular (5.1) / (5.2) at c = 1/3. Controls: linear response
8d/(3 pi) and the outlier-only response (1 - d^-2)_+ must be rejected by the same Monte Carlo."""
import math
import sys

import numpy as np

from common import engine, mu1, phi_c, phi_square, polar, report

fails = 0
D = np.array([0.0, 0.25, 0.5, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0, 3.0, 4.0, 5.0])

# closed form == (5.1) at c = 1, and the anchors
err = max(abs(phi_square(d) - phi_c(d, 1.0)) for d in D)
fails += report("closed form == (5.1) at c=1", err < 1e-10, f"max |diff| {err:.2e}")
fails += report("phi(1) == 2/pi", abs(phi_square(1.0) - 2 / math.pi) < 1e-15, f"{float(phi_square(1.0)):.15f}")
fails += report("mu1(1) == 8/(3pi)", abs(mu1(1.0) - 8 / (3 * math.pi)) < 1e-14)

# analyticity at d = 1: second differences of phi vs those of the outlier-only (1 - d^-2)_+
h = np.array([1e-2, 5e-3, 2.5e-3])
second = [(phi_square(1 + x) - 2 * phi_square(1.0) + phi_square(1 - x)) / x ** 2 for x in h]
kink = [((1 - (1 + x) ** -2) - 0 + 0) / x ** 2 for x in h]   # outlier-only: 0 left of 1
print("  d^2 phi at 1 (h->0):", np.round(second, 6), " outlier-only second difference:", np.round(kink, 1))
fails += report("phi smooth at d=1", np.ptp(second) < 1e-3 and abs(second[-1]) < 10)
fails += report("control: outlier-only has a kink (second diff blows up)", kink[-1] > 100)

# series anchors (small / large d)
for d in (0.05, 0.1):
    ser = 8 / (3 * math.pi) * d - 16 / (15 * math.pi) * d ** 3
    fails += report(f"small-d series d={d}", abs(phi_square(d) - ser) < 2 * d ** 5)
for d in (8.0, 20.0):
    ser = 1 - d ** -2 + 8 / (3 * math.pi) * d ** -3 - 16 / (15 * math.pi) * d ** -5
    fails += report(f"large-d series d={d}", abs(phi_square(d) - ser) < 2 * d ** -7)

# bounds (5.3), (5.4), (5.5) on a grid, c in {1, 1/3, 1/10}
for c in (1.0, 1 / 3, 0.1):
    m1 = mu1(c)
    bad = []
    for d in np.concatenate([np.linspace(0.01, 10, 400), [20, 50]]):
        f = phi_c(d, c)
        if not (m1 * d / (1 + d * d) - 1e-12 <= f <= m1 * d + 1e-12):
            bad.append(("5.3", d))
        lo = d / math.sqrt(d * d + 1 + c)
        if not (lo - 1e-12 <= f <= lo + c * m1 / d ** 3 + 1e-12):
            bad.append(("5.4", d))
        if d >= 1 and abs(f - (1 - (1 + c) / (2 * d * d) + c * m1 / d ** 3)) > (3 * (1 + c) ** 2 / 8 + 8 * c / math.pi) / d ** 4 + 1e-12:
            bad.append(("5.5", d))
    fails += report(f"bounds 5.3/5.4/5.5 at c={c:.3g}", not bad, str(bad[:3]))

# engine's deterministic equivalent (PR #308), square n = 1024, rank one
om, Orth = engine()
n = 1024
eng = []
for d in D[1:]:
    theta = np.zeros(n)
    theta[0] = d * math.sqrt(n)
    eng.append(om.expected_step(om.Spectrum(theta, n, n, 1.0), Orth.EXACT_POLAR).phi[0])
eng = np.array(eng)
diff = np.abs(eng - phi_square(D[1:]))
print("  engine DE n=1024:", np.round(eng, 5))
print("  closed form     :", np.round(phi_square(D[1:]), 5))
fails += report("engine DE == closed form (n=1024)", diff.max() < 2e-3, f"max |diff| {diff.max():.2e}")

# Monte Carlo
rng = np.random.default_rng(125)
print(f"\n  {'n':>5} {'d':>5} {'MC':>9} {'se':>7} {'closed':>8} {'z_closed':>9} {'z_linear':>9} {'z_outlier':>9}")
reps = {64: 4000, 256: 600, 1024: 48}
zc, zl, zo = [], [], []
for n, r in reps.items():
    for d in D:
        theta = d * math.sqrt(n)
        vals = np.empty(r)
        for i in range(r):
            x = rng.standard_normal((n, n))
            x[0, 0] += theta
            vals[i] = polar(x)[0, 0]
        m, se = vals.mean(), vals.std(ddof=1) / math.sqrt(r)
        se = max(se, 1e-12)
        cf, lin, out = float(phi_square(d)), 8 * d / (3 * math.pi), max(0.0, 1 - d ** -2) if d else 0.0
        z = [(m - v) / se for v in (cf, lin, out)]
        print(f"  {n:5d} {d:5.2f} {m:9.5f} {se:7.5f} {cf:8.5f} {z[0]:9.2f} {z[1]:9.2f} {z[2]:9.2f}")
        if n == 1024 and d > 0:
            zc.append(z[0])
            zl.append(z[1])
            zo.append(z[2])
        sys.stdout.flush()
zc, zl, zo = map(np.array, (zc, zl, zo))
fails += report("MC n=1024 agrees with closed form (all |z| < 4)", np.abs(zc).max() < 4, f"max |z| {np.abs(zc).max():.2f}")
fails += report("control: linear response rejected at n=1024", np.abs(zl).max() > 10, f"max |z| {np.abs(zl).max():.1f}")
fails += report("control: outlier-only rejected at n=1024", np.abs(zo).max() > 10, f"max |z| {np.abs(zo).max():.1f}")

# rectangular c = 1/3: (5.1) and the outlier formulas (5.2) vs MC, n = 256 x 768
n, m, c = 256, 768, 1 / 3
print("\n  rectangular 256x768 (c=1/3), d = theta/(s sqrt(M))")
zr = []
for d in (0.5, c ** 0.25, 1.0, 2.0, 4.0):
    theta = d * math.sqrt(m)
    vals, sv, ov = [], [], []
    for _ in range(200):
        x = rng.standard_normal((n, m))
        x[0, 0] += theta
        u, s, vt = np.linalg.svd(x, full_matrices=False)
        vals.append((u @ vt)[0, 0])
        sv.append(s[0] / math.sqrt(m))
        ov.append(u[0, 0] ** 2)
    vals = np.array(vals)
    f = phi_c(d, c)
    z = (vals.mean() - f) / (vals.std(ddof=1) / math.sqrt(len(vals)))
    zr.append(z)
    line = f"  d={d:5.3f} MC {vals.mean():.5f} (5.1) {f:.5f} z {z:+.2f}"
    if d > c ** 0.25 + 0.1:
        y = math.sqrt((d * d + 1) * (d * d + c) / d ** 2)
        ell = (1 - c / d ** 4) / (1 + c / d ** 2)
        line += f" | top sv {np.mean(sv):.4f} vs y_out {y:.4f}; |<u^,u>|^2 {np.mean(ov):.4f} vs l {ell:.4f}"
    print(line)
    # engine on the same shape
    th = np.zeros(n)
    th[0] = theta
    e = om.expected_step(om.Spectrum(th, n, m, 1.0), Orth.EXACT_POLAR).phi[0]
    print(f"     engine DE {e:.5f}")
fails += report("rectangular (5.1) agrees with MC (|z| < 4)", np.abs(zr).max() < 4, f"max |z| {np.abs(zr).max():.2f}")
print(f"\nFAILS {fails}")

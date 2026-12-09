"""Thm 1 numbers via the (verified) row system: Var/Cov of sqrt(n)(f0, f1 - f1lim) at large n, the 'naive' variance
with conditioning scalars frozen at their limits, and the mean sqrt(n)(f1 - f1lim) across n (bias order)."""
import numpy as np
from numpy.polynomial.hermite_e import hermegauss
from rowsys import rowsA, rowsB, chunked, phi, dphi
eta, y = 0.7, 1.0
xg, wg = hermegauss(90); wg = wg / wg.sum()
k2 = (wg * dphi(xg) ** 2).sum()
V, E1, E3 = np.meshgrid(xg, xg, xg, indexing='ij')
Wt = wg[:, None, None] * wg[None, :, None] * wg[None, None, :]
fA = (Wt * (V + eta * y * phi(E1)) * phi(E1 + eta * y * (2 * V * dphi(E1) + np.sqrt(k2) * E3))).sum()
print('kappa2 %.7f  f1lim(A) %.7f' % (k2, fA))
rng = np.random.default_rng(7)
# f1 limit of B by large-n row system mean (n = 2e6 rows, 20 reps) -- also cross-check vs author's 0.445555
fB_s = chunked(rowsB, 2_000_000, 20, 1, eta, y, rng)[1]
print('f1lim(B) by rows at n=2e6: %.5f +- %.5f' % (fB_s.mean(), fB_s.std() / np.sqrt(20)))
fB = 0.445555  # author's quadrature, checked against the line above
for name, fn, fl, frz in [('A', rowsA, fA, {'A': 0.0, 'B': 0.0, 'E3': 0.0}), ('B', rowsB, fB, None)]:
    n, reps = 20000, 30000
    f0, f1 = chunked(fn, n, reps, 250, eta, y, rng)
    Z = np.sqrt(n) * np.vstack([f0, f1 - fl])
    C = np.cov(Z)
    print('%s rows n=%d reps=%d: Var f0 %.4f  Var f1 %.4f  Cov %.4f  (se var f1 ~ %.4f)' % (
        name, n, reps, C[0, 0], C[1, 1], C[0, 1], C[1, 1] * np.sqrt(2 / reps)), flush=True)
    if name == 'B':
        # limits of Dr for freezing: from a big sample
        frz = {'A': 0.0, 'B': 0.0, 'E3': 0.0}
    f0n, f1n = chunked(fn, n, reps, 250, eta, y, rng, freeze=frz) if name == 'A' else (None, None)
    if name == 'A':
        print('   naive (A,B,E3 frozen at 0): Var f1 %.4f' % (n * f1n.var()), flush=True)
for name, fn, fl in [('A', rowsA, fA)]:
    for n, reps in [(60, 400000), (250, 400000), (1000, 200000), (4000, 100000)]:
        f0, f1 = chunked(fn, n, reps, max(1, 2_000_000 // n), eta, y, rng)
        z = np.sqrt(n) * (f1 - fl)
        print('%s n=%5d mean sqrt n (f1-lim) = %+.4f (se %.4f);  n*mean(f1-lim) = %+.3f (se %.3f)' % (
            name, n, z.mean(), z.std() / np.sqrt(reps), np.sqrt(n) * z.mean(), np.sqrt(n) * z.std() / np.sqrt(reps)),
            flush=True)

"""Theorem 9 (sec 7) and (8.9): the correlated 2x2 law Sigma_delta (dominant plane: traceless symmetric matrices,
whose two singular values are equal), plus the prompt's law 1/2 vec(I) vec(I)^T + delta I.
1. Sigma_delta from (7.1) equals (7.3); eigenvalues 1, 1, delta, delta.
2. j_+ by the 1-D integral (7.6) (float midpoint) against direct Monte Carlo through the executed iteration (pathwise
   and Stein estimators) at delta = 1/1000: both must land in (7.2) = [-0.17172, -0.031784].
3. The delta -> 0 limit j_+ -> sqrt(pi/2) q'(1/sqrt 2) (D Phi on the weak plane at a point of the strong plane is
   q'(1/sqrt2)/R; E[1/chi_2] = sqrt(pi/2)), and the threshold delta* where j_+ changes sign.
4. (8.9) polar j_+^P against Monte Carlo with the exact polar factor.
5. The prompt's law: least eigenvalue of J by Stein Monte Carlo over delta and eps0."""
import numpy as np
from ns import q, dq, phi, stein_j

rng = np.random.default_rng(3)
s2 = np.sqrt(2)
H = [np.eye(2) / s2, np.diag([1, -1]) / s2, np.array([[0, 1], [1, 0]]) / s2, np.array([[0, 1], [-1, 0]]) / s2]
basis = np.stack([h.ravel() for h in H])         # rows: vec H0..H3


def sigma(delta):
    scale = np.array([np.sqrt(delta), 1, 1, np.sqrt(delta)])   # G = X H1 + Y H2 + sqrt(delta)(Z H0 + W H3)
    S = basis.T * scale
    return S @ S.T, S


d = 1e-3
Sig, S = sigma(d)
expect = 0.5 * np.array([[1 + d, 0, 0, d - 1], [0, 1 + d, 1 - d, 0], [0, 1 - d, 1 + d, 0], [d - 1, 0, 0, 1 + d]])
assert np.allclose(Sig, expect) and np.allclose(np.sort(np.linalg.eigvalsh(Sig)), [d, d, 1, 1])
print("1. (7.3) and its spectrum: ok")


def F(psi):
    return (q((np.sin(psi) + np.cos(psi)) / s2) + q((np.sin(psi) - np.cos(psi)) / s2)) / s2


def j_plus_quad(delta, n=2_000_000):
    t = (np.arange(n) + 0.5) / n
    I = np.mean(t ** 2 * F(np.arctan(np.sqrt(delta) * t / np.sqrt(1 - t ** 2))))
    return 3 * np.sqrt(np.pi / 2) / (2 * np.sqrt(delta)) * I, I


jq, I = j_plus_quad(d)
print(f"2. quadrature: I = {I:.6e} (answer: [-2.862e-3, -5.48e-4]), j_+ = {jq:.5f}")
assert -2862e-6 <= I <= -548e-6 and -0.17172 <= jq <= -0.031784
n = 400_000
w = rng.standard_normal((n, 4))
g = (w @ S.T).reshape(n, 2, 2)
h = 1e-6 * np.linalg.norm(g, axis=(1, 2))[:, None, None]
fd = ((phi(g + h * H[0]) - phi(g - h * H[0])) * H[0]).sum((1, 2)) / (2 * h[:, 0, 0])
print(f"   pathwise MC j_+ = {fd.mean():.5f} +- {fd.std() / np.sqrt(n):.5f}")
J, se = stein_j(S, (2, 2), 2_000_000, rng=rng)
jp = basis[0] @ J @ basis[0]
print(f"   Stein MC j_+ = {jp:.5f}; J in the H basis:\n{np.round(basis @ J @ basis.T, 4)}")
assert abs(fd.mean() - jq) < 5 * fd.std() / np.sqrt(n) and jp < 0
assert np.allclose(basis @ J @ basis.T, np.diag(np.diag(basis @ J @ basis.T)), atol=0.03)
lim = np.sqrt(np.pi / 2) * dq(np.array(1 / s2))
print(f"3. q'(1/sqrt2) = {dq(np.array(1 / s2)):.4f}; delta->0 limit sqrt(pi/2) q'(1/sqrt2) = {lim:.4f}; "
      f"quadrature at delta=1e-8: {j_plus_quad(1e-8)[0]:.4f}")
assert abs(j_plus_quad(1e-8)[0] - lim) < 1e-2 * abs(lim)
lo, hi = 1e-6, 1.0                      # j_+ < 0 at lo, > 0 at hi (checked), bisect in log
assert j_plus_quad(lo)[0] < 0 < j_plus_quad(hi)[0]
for _ in range(40):
    mid = np.sqrt(lo * hi)
    lo, hi = (mid, hi) if j_plus_quad(mid, 400_000)[0] < 0 else (lo, mid)
print(f"   sign change at delta* = {lo:.4g} (condition number {1 / lo:.4g}); j_+ < 0 for all delta < delta* on the grid:",
      all(j_plus_quad(x, 400_000)[0] < 0 for x in np.geomspace(1e-8, lo * 0.99, 40)))
# 4. polar (8.9)
x = np.sqrt(d) * np.linalg.norm(rng.standard_normal((n, 2)), axis=1)
y = np.linalg.norm(rng.standard_normal((n, 2)), axis=1)
w = rng.standard_normal((n, 4))
g = (w @ S.T).reshape(n, 2, 2)
u, sv, vt = np.linalg.svd(g)
P = u @ vt
inv = np.linalg.inv(S)
score = (w @ inv)
mc = (P.reshape(n, 4) @ basis[0]) * (score @ basis[0])
form = np.sqrt(np.pi) / (2 * np.sqrt(d)) * (1 - (1 + d) ** -1.5)
print(f"4. polar j_+^P: formula {form:.5f}, Stein MC {mc.mean():.5f} +- {mc.std() / np.sqrt(n):.5f}")
assert abs(mc.mean() - form) < 5 * mc.std() / np.sqrt(n)
# 5. the prompt's law
for delta in (1e-2, 1e-3, 1e-4, 1e-5):
    for eps0 in (0.0, 1e-7, 1e-3):
        Sig = 0.5 * np.outer(np.eye(2).ravel(), np.eye(2).ravel()) + delta * np.eye(4)
        S5 = np.linalg.cholesky(Sig)
        J, se = stein_j(S5, (2, 2), 400_000, eps=eps0 * np.sqrt(np.trace(Sig)), rng=rng)
        ev, vec = np.linalg.eigh(J)
        print(f"5. prompt law delta={delta:g} kappa={(1 + delta) / delta:.3g} eps0={eps0:g}: least eig*rms = "
              f"{ev[0] * np.sqrt(np.trace(Sig)):+.3f} along {np.round(vec[:, 0], 2)}")

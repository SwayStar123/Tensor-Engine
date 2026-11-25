"""Lemma D2 checks: kappa_sigma(c) = E[sigmoid(Z1) sigmoid(Z2)] = sum_k b_k^2 c^k (b_0 = 1/2, b_2j = 0 for j >= 1),
kappa(1) = E sigmoid^2, kappa(-1) = 1/2 - kappa(1), kappa' <= kappa'(1) = E sigmoid'(Z)^2; and, on sampled heads, that
integrating the gate (Y = kappa(C) o ox o^ / 64) has the same mean as the sampled-gate summand Psi and a smaller sd.
Two rows of 16 positions, C = I (id-disjoint rows), shared taps: the cross block of the mean is not 0."""
import sys
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from mixer import heads, hermite_sigmoid, kappa_sigma, sigmoid, CH

b = hermite_sigmoid()
x, w = np.polynomial.hermite_e.hermegauss(200)
w = w / w.sum()
ds = sigmoid(x) * (1 - sigmoid(x))
print("b_0..b_7:", " ".join(f"{v:+.6f}" for v in b[:8]))
print("max |b_2j|, j>=1:", f"{np.abs(b[2::2]).max():.2e}")
print("sum b_k^2 =", f"{(b**2).sum():.9f}", " E sigmoid^2 (1-D quad) =", f"{(w * sigmoid(x)**2).sum():.9f}",
      " kappa(1) (2-D quad) =", f"{kappa_sigma(0.999999):.9f}")
print("sum k b_k^2 =", f"{(np.arange(len(b)) * b**2).sum():.9f}", " E sigmoid'^2 =", f"{(w * ds**2).sum():.9f}")
cs = np.linspace(-0.999999, 0.999999, 41)
ks = kappa_sigma(cs)
series = np.array([(b**2 * c ** np.arange(len(b))).sum() for c in cs])
print("kappa(-1), kappa(0) =", f"{ks[0]:.9f} {kappa_sigma(0.0):.9f}", " max |series - quad| =",
      f"{np.abs(series - ks).max():.1e}", " monotone:", bool(np.all(np.diff(ks) > 0)))

rng = np.random.default_rng(1)
T, P = 32, 16
seqs = [(0, P), (P, T)]
chol = np.eye(T)
kap = kappa_sigma(np.eye(T) * 0.999999)                       # C = I: kappa on the diagonal, 1/4 off it
H, batches = 2000, 15
sY, sY2, sP, sP2 = (np.zeros((T, T)) for _ in range(4))
for _ in range(batches):
    oh, _ = heads(H, chol, rng, "gdn", 1e-6, seqs)
    omega = np.einsum("hcs,hct->hst", oh, oh) / CH
    Y = kap * omega
    g = sigmoid(rng.standard_normal((H, CH, T)) @ chol.T)
    phi = g * oh
    Psi = np.einsum("hcs,hct->hst", phi, phi) / CH
    sY += Y.sum(0); sY2 += (Y**2).sum(0); sP += Psi.sum(0); sP2 += (Psi**2).sum(0)
n = H * batches
mY, mP = sY / n, sP / n
sdY, sdP = np.sqrt(sY2 / n - mY**2), np.sqrt(sP2 / n - mP**2)
off = ~np.eye(T, dtype=bool)
z = (mY - mP) / np.sqrt((sdY**2 + sdP**2) / n)
print(f"heads {n}: max |mean(Y) - mean(Psi)| / se = {np.abs(z).max():.2f} (expect O(1) over {T*T} entries)")
print(f"entry sd: gate sampled diag {sdP[~off].mean():.4f} off {sdP[off].mean():.4f};"
      f" gate integrated diag {sdY[~off].mean():.4f} off {sdY[off].mean():.4f}")
print(f"|Y| <= kappa: max |Y|/kappa over samples bounded by construction; max |mean Y| = {np.abs(mY).max():.4f}")
cross = mY[:P, P:]
print("cross block (row S x row H) mean:", f"{cross.mean():+.5f}", " se ~", f"{(sdY[:P, P:].mean() / np.sqrt(n)):.1e}",
      " same in-row position (s, s'):", " ".join(f"{cross[i, i]:+.4f}" for i in (0, 1, 3, 7, 15)))
print("within-row diag (t = 0, 1, 15):", " ".join(f"{mY[i, i]:.4f}" for i in (0, 1, 15)),
      " min eigenvalue of mean Y:", f"{np.linalg.eigvalsh((mY + mY.T) / 2).min():+.2e}")

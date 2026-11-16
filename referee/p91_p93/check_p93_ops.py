"""P93 Theorems 1-2 and the single-sample spectral table: the matrix-free H_eps(G) against central differences of the
executed map, at several shapes and dampings."""
import numpy as np
from cert93 import Sample
from jac import dphi

rng = np.random.default_rng(930)
for shape, eps in (((5, 3), 0.0), ((3, 5), 0.0), ((6, 6), 0.0), ((6, 6), 0.7), ((4, 7), 0.2)):
    G = rng.standard_normal(shape)
    D = dphi(G[None], eps, rel=1e-6)[0]
    Hs = (D + D.T) / 2
    smp = Sample(G, eps)
    d = G.size
    M = np.stack([smp(e.reshape(shape)).ravel() for e in np.eye(d)], axis=1)
    err = np.abs(M - Hs).max() / np.abs(Hs).max()
    print(f"{shape} eps={eps}: max rel. error of matrix-free H_eps vs finite differences {err:.1e}")
    assert err < 1e-5

from cert93 import spectrum
for shape, eps in (((6, 6), 0.0), ((7, 4), 0.3), ((3, 8), 0.0)):
    G = rng.standard_normal(shape)
    smp = Sample(G, eps)
    M = np.stack([smp(e.reshape(shape)).ravel() for e in np.eye(G.size)], axis=1)
    err = np.abs(np.linalg.eigvalsh((M + M.T) / 2) - np.sort(spectrum(smp))).max()
    print(f"{shape} eps={eps}: single-sample spectral table (4) vs dense eigenvalues, max error {err:.1e}")
    assert err < 1e-10

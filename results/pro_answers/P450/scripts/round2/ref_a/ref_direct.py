"""Referee check of Prop R(vi): the literal program with an n x n Gaussian W and n-independent kernels.

theta' = mean(u3) (Moment), z = relu(u - tau(theta')) with tau(th) = sqrt(log+(1/|th|)) (continuous kernel in (u, th),
tau(0) := +inf so z = 0), v = W^T z, x = sign(u2^3 + v) (CE2) or sign(v)|v|^(1/4) (CE1), g = W x.
Also checks the decomposition g = c z + xi: xi orthogonal to z, (1/n) sum xi^6 vs 15 ||x||_2^6 (Gaussian).
"""
import numpy as np

for n in (1000, 2000, 4000, 8000):
    out = {"CE2": [], "CE1": []}
    for s in range(10):
        rng = np.random.default_rng([n, s, 5])
        W = (rng.standard_normal((n, n), dtype=np.float32) / np.float32(np.sqrt(n))).astype(np.float64)
        u, u2, u3 = rng.standard_normal((3, n))
        th = u3.mean()
        t = np.sqrt(max(0.0, np.log(1 / abs(th))))
        z = np.maximum(u - t, 0.0)
        v = W.T @ z
        for name, x in (("CE2", np.sign(u2 ** 3 + v)), ("CE1", np.sign(v) * np.abs(v) ** 0.25)):
            g = W @ x
            zz = z @ z
            c = (v @ x) / zz if zz else 0.0
            xi = g - c * z
            out[name].append((t, np.count_nonzero(z), np.mean(g ** 4), np.mean(g ** 6),
                              abs(xi @ z) / (np.linalg.norm(xi) * np.sqrt(zz) + 1e-300),
                              np.mean(xi ** 6) / (15 * np.mean(x ** 2) ** 3)))
    for name in ("CE2", "CE1"):
        a = np.median(np.array(out[name]), axis=0)
        print(f"n={n:5d} {name} t={a[0]:.2f} count={a[1]:5.1f} m4={a[2]:8.3f} m6={a[3]:9.1f} "
              f"|cos(xi,z)|={a[4]:.1e} xi6/(15|x|^6)={a[5]:.3f}", flush=True)

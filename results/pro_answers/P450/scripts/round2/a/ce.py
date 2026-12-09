"""P450 round 2 A: counterexamples to (MB) for K-programs.

Program (W n x n iid N(0,1/n); u, u2 initial N(0,1) vectors; t_n -> inf):
  z = relu(u - t_n)          (Nonlin, K, limit kernel 0)
  v = W^T z                  (MatMul, transpose)
  CE2: x = sign(u2^3 + v)    (bounded Nonlin, D = {u2 = 0} at the limit row, null)
  CE1: x = sign(v)|v|^gam    (continuous Nonlin, D empty, linear growth)
  g = W x                    (MatMul)
Reports empirical moments of g, the exact coefficient c_n = <v,x>/|z|^2 of the
decomposition g = c_n z + (I - zz^T/|z|^2) W x, and the shape ratio of z.
"""
import sys
import numpy as np
from math import gamma, sqrt, pi, log

def m_abs(r):  # E|N(0,1)|^r
    return 2 ** (r / 2) * gamma((r + 1) / 2) / sqrt(pi)

def run(n, seed, tn, gam=0.25):
    rng = np.random.default_rng(seed)
    W = rng.standard_normal((n, n), dtype=np.float32) / np.float32(sqrt(n))
    u = rng.standard_normal(n)
    u2 = rng.standard_normal(n)
    z = np.maximum(u - tn, 0.0)
    v = (W.T @ z.astype(np.float32)).astype(np.float64)
    nz = np.count_nonzero(z)
    out = {"count": nz}
    s2 = np.mean(z ** 2)
    out["S6"] = (np.mean(z ** 6) ** (1 / 6)) / sqrt(s2) if nz else 0.0
    for name, x in (("CE2", np.sign(u2 ** 3 + v)), ("CE1", np.sign(v) * np.abs(v) ** gam)):
        g = (W @ x.astype(np.float32)).astype(np.float64)
        c = (v @ x) / (z @ z) if nz else 0.0
        out[name] = (np.mean(g ** 2), np.mean(g ** 4), np.mean(g ** 6), c)
    s = sqrt(s2)
    out["c2_pred"] = 2 / sqrt(2 * pi) * m_abs(4 / 3) * s ** (-2 / 3) if nz else 0.0
    out["c1_pred"] = m_abs(1 + gam) * s ** (gam - 1) if nz else 0.0
    return out

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "vanish"
    seeds = 10
    for n in (1000, 2000, 4000, 8000, 16000):
        tn = sqrt(log(n)) if mode == "vanish" else 1.0
        rs = [run(n, 1000 * n + k, tn) for k in range(seeds)]
        med = lambda f: float(np.median([f(r) for r in rs]))
        print(f"n={n:6d} t={tn:.3f} count={med(lambda r: r['count']):7.1f} S6(z)={med(lambda r: r['S6']):6.2f} | "
              f"CE2 m2={med(lambda r: r['CE2'][0]):.3f} m4={med(lambda r: r['CE2'][1]):8.2f} "
              f"m6={med(lambda r: r['CE2'][2]):10.1f} c={med(lambda r: r['CE2'][3]):6.2f} "
              f"(pred {med(lambda r: r['c2_pred']):6.2f}) | "
              f"CE1 m2={med(lambda r: r['CE1'][0]):.4f} m6={med(lambda r: r['CE1'][2]):10.3g} "
              f"c={med(lambda r: r['CE1'][3]):6.2f} (pred {med(lambda r: r['c1_pred']):6.2f})", flush=True)

"""Eq. (9) pointwise: S2 - 2 S3 + S2^2 = 2 sum_{i!=j} p_i^2 p_j^2 + sum_{i,j,k distinct} p_i^2 p_j p_k when sum p = 1
(no sink); the wrong-variant control drops the factor 2, and a sink (sum p < 1) must break it."""
import itertools

import numpy as np

rng = np.random.default_rng(0)


def sides(p):
    s2, s3 = (p ** 2).sum(), (p ** 3).sum()
    lhs = s2 - 2 * s3 + s2 ** 2
    n = len(p)
    pairs = sum(p[i] ** 2 * p[j] ** 2 for i in range(n) for j in range(n) if i != j)
    triples = sum(p[i] ** 2 * p[j] * p[k] for i, j, k in itertools.permutations(range(n), 3))
    return lhs, 2 * pairs + triples, pairs + triples


for n in (2, 3, 5, 7):
    x = np.exp(3 * rng.standard_normal(n))
    p = x / x.sum()
    lhs, rhs, wrong = sides(p)
    q = x / (x.sum() + 2.0)
    lhs_s, rhs_s, _ = sides(q)
    print(f"n={n} lhs={lhs:.15e} rhs={rhs:.15e} diff={lhs - rhs:.1e} | control (no factor 2) diff={lhs - wrong:.1e}"
          f" | with sink diff={lhs_s - rhs_s:.1e}")

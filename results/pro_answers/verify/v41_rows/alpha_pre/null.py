"""The two statistics on a synthetic stack whose answer is known: one scalar gradient per block, independent
N(0, L^(2 e)) (e the planted exponent), block 0 exactly zero or live. 2000 replicates of `seeds` seeds."""
import sys
import numpy as np
rng = np.random.default_rng(0)
seeds, reps = int(sys.argv[1]), 2000
for depths in ([2, 4, 8], [8, 16, 32], [16, 32, 64], [32, 64, 128]):
    x = np.log2(depths)
    w = (x - x.mean()) / ((x - x.mean()) ** 2).sum()
    for e in (-2.0, -1.0):
        for null in (False, True):
            per = np.stack([(rng.standard_normal((reps, seeds, L)) ** 2 * L ** (2 * e))[:, :, 1 if null else 0:].sum(-1) / L
                            for L in depths])                                   # depth x rep x seed
            check = (w[:, None, None] * np.log2(per)).sum(0).mean(-1) / 2
            ens = (w[:, None] * np.log2(per.mean(-1))).sum(0) / 2
            print(f"depths {depths} planted {e:+.0f} block0 {'null' if null else 'live'}: check {check.mean():+.3f} "
                  f"(sd {check.std():.3f}) ens {ens.mean():+.3f} (sd {ens.std():.3f})")

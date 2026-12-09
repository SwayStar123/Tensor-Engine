"""Referee check: Prop R with gamma = 1 (PL consumer x = v) keeps bounded moments although S_q(z) -> inf."""
import numpy as np
from ref_exact import one

for e in (3, 5, 7):
    n = 10 ** e
    rows = [one(n, np.random.default_rng([e, s, 99]), np.sqrt(np.log(n)), "CE1", gam=1.0) for s in range(20)]
    m = np.median(np.array(rows), axis=0)
    print(f"gamma=1 n=1e{e} m2={m[0]:.4g} m4={m[1]:.4g} m6={m[2]:.4g}")

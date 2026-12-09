"""Rerun of the n = 30 Model A f0/f1 comparison with fresh seeds (one KS p = 0.009 in lemmaR_check.out)."""
import numpy as np
from scipy.stats import ks_2samp
from rowsys import execA, rowsA, chunked
for seed in [1, 2, 3]:
    rng = np.random.default_rng(seed)
    E = chunked(execA, 30, 100000, 20000, 0.7, 1.0, rng)
    R = chunked(rowsA, 30, 100000, 20000, 0.7, 1.0, rng)
    print('seed %d  KS p f0 %.3f  f1 %.3f' % (seed, ks_2samp(E[0], R[0]).pvalue, ks_2samp(E[1], R[1]).pvalue))

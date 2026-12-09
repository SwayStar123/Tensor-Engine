"""Lemma R check: executed network and iid-row representation have the same law at finite n (n = 30)."""
import numpy as np
from scipy.stats import ks_2samp
from models import exec_A, exec_A_rep, exec_B, exec_B_rep

rng = np.random.default_rng(0)
n, reps, eta, y = 30, 20000, 0.7, 1.0
for name, ex, rep in [('A', exec_A, exec_A_rep), ('B', exec_B, exec_B_rep)]:
    E = np.array([ex(n, eta, y, rng) for _ in range(reps)])
    Rr = np.array([rep(n, eta, y, rng) for _ in range(reps)])
    for j, lab in enumerate(['f0', 'f1']):
        print(name, lab, 'mean exec %.4f rep %.4f  sd exec %.4f rep %.4f  KS p=%.3f' % (
            E[:, j].mean(), Rr[:, j].mean(), E[:, j].std(), Rr[:, j].std(), ks_2samp(E[:, j], Rr[:, j]).pvalue))

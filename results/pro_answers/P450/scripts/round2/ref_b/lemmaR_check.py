"""Lemma R at small n: executed vs row system (exact law identity), with power checks: deliberately wrong row
systems (projection terms dropped; transpose coefficient replaced by its limit 1)."""
import numpy as np
from scipy.stats import ks_2samp
from rowsys import execA, rowsA, execB, rowsB, chunked
eta, y = 0.7, 1.0
rng = np.random.default_rng(12345)
for n, reps in [(3, 200000), (6, 200000), (30, 100000)]:
    E = chunked(execA, n, reps, 20000, eta, y, rng)
    R = chunked(rowsA, n, reps, 20000, eta, y, rng)
    Wp = chunked(rowsA, n, reps, 20000, eta, y, rng, wrong='noproj')
    Wz = chunked(rowsA, n, reps, 20000, eta, y, rng, wrong='zdot1')
    for j, lab in enumerate(['f0', 'f1']):
        print('A n=%d %s exec mean %.4f sd %.4f | rows mean %.4f sd %.4f KS p=%.3f | noproj KS p=%.2g | zdot=1 KS p=%.2g'
              % (n, lab, E[j].mean(), E[j].std(), R[j].mean(), R[j].std(), ks_2samp(E[j], R[j]).pvalue,
                 ks_2samp(E[j], Wp[j]).pvalue, ks_2samp(E[j], Wz[j]).pvalue), flush=True)
    # 20000-rep power at the author's operating point
    if n == 30:
        for lab, Wx in [('noproj', Wp), ('zdot1', Wz)]:
            print('  n=30, 20000 reps: %s KS p on f1 = %.3g' % (lab, ks_2samp(E[1][:20000], Wx[1][:20000]).pvalue))
for n, reps in [(3, 200000), (6, 200000)]:
    E = chunked(execB, n, reps, 20000, eta, y, rng)
    R = chunked(rowsB, n, reps, 20000, eta, y, rng)
    for j, lab in enumerate(['f0', 'f1']):
        print('B n=%d %s exec mean %.4f sd %.4f | rows mean %.4f sd %.4f KS p=%.3f'
              % (n, lab, E[j].mean(), E[j].std(), R[j].mean(), R[j].std(), ks_2samp(E[j], R[j]).pvalue), flush=True)

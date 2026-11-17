"""Reconcile (7.13) limit with P121's gain/F* numbers: P121 normalises by an extra 1/sqrt(K)."""
import sys
sys.argv = ['x', '0']
from adamuon_common import *
from scipy.special import gamma as Gm
for K, v, mc in ((2, 1.0609, 1.0561), (3, 1.12536, 1.1447), (4, 1.99884, 1.989)):
    ek = np.sqrt(2) * Gm((K + 1) / 2) / Gm(K / 2)
    lim = ek ** 2 * float(ns.p(np.array(a_l(K, 1))))
    print(f'  K={K}: (7.13) limit {lim:.5f}; /sqrt(K) = {lim/np.sqrt(K):.5f}; P121 limit {v}; P121 MC at 2048 {mc}')
    report(f'(7.13) limit/sqrt(K) equals P121 gain limit K={K}', abs(lim / np.sqrt(K) - v) < 5e-5)
finish()

import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ns
from scipy.special import gammaln

ALPHA = np.sqrt(2 / np.pi)
BETA = np.sqrt(1 - 2 / np.pi)
FAILS = 0


def report(name, ok, detail=''):
    global FAILS
    FAILS += 0 if ok else 1
    print(('PASS ' if ok else 'FAIL ') + name + ('  | ' + detail if detail else ''), flush=True)


def finish():
    print(f'FAILS: {FAILS}', flush=True)


def mean_se(x):
    x = np.asarray(x, float)
    return x.mean(), (x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0)


def sample_G(rng, m, n, K, dtype=np.float64):
    return rng.standard_normal((m, K)).astype(dtype) @ rng.standard_normal((n, K)).astype(dtype).T


def ns_fast(S, dtype=np.float32):
    """executed NS5 (same iteration as ns.ns_matrix) in float32, returns float64"""
    x = (S / (np.linalg.norm(S.astype(np.float64)) + ns.EPS)).astype(dtype)
    a_, b_, c_ = dtype(ns.A), dtype(ns.B), dtype(ns.C)
    for _ in range(5):
        a = x @ x.T
        x = a_ * x + (b_ * a + c_ * (a @ a)) @ x
    return x.astype(np.float64)


def a_l(K, l):
    """sign-kernel eigenvalue at odd degree l=2j+1 (answer 7.10)"""
    j = (l - 1) // 2
    la = gammaln(K / 2) - 0.5 * np.log(np.pi) - gammaln((K + 1) / 2)
    r = np.exp(gammaln(j + 0.5) - gammaln(0.5) - gammaln(j + (K + 1) / 2) + gammaln((K + 1) / 2))
    return (-1) ** j * np.exp(la) * r


def d_mult(K, l):
    if K == 2:
        return 2.0 + 0 * l
    return np.exp(np.log(2 * l + K - 2) + gammaln(l + K - 2) - gammaln(l + 1) - gammaln(K - 1))
